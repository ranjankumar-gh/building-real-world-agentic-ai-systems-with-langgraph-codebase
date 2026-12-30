"""Chapter 23, "Security, Privacy, Cost, and Governance" - a cumulative
per-tenant cost ceiling.

See "A cumulative cost ceiling". Chapter 12's `ContextBudget`
(`atlas/context.py`) bounds what a *single* model call sees - a per-turn
allocation, enforced on the hot path. It says nothing about the tenth call,
or the thousandth, from the same customer in the same month. A cumulative
cap needs to persist across calls, which means it belongs in the same
`BaseStore` Chapter 13 already wired up (`atlas/memory.py`'s `profile_ns`
convention), under its own namespace: `budget_ns` below.

`degrade` is Atlas's own choice, not a framework default: this module ships
the simplest safe one - a clear refusal explaining the tenant is over its
monthly allocation, returned as a real `ModelResponse` so `wrap_model_call`
never has to call the underlying model once the cap is hit. A production
deployment might instead retry against a cheaper model. Either beats the
third option - silently continuing to spend past a cap nobody is watching,
which is what "no per-tenant ceiling" actually means in practice.

The counter lives in the store the graph was compiled with (`graph_store`),
so an operator reading or resetting it sees the same rows the guard
writes."""

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.store.base import BaseStore

from atlas.containment import arevoke, revoke
from atlas.security import graph_store

MONTHLY_TOKEN_CAP = 2_000_000

# --- The bill for the day, in dollars, which atlas/guard.py keeps ------------------

# Claude Sonnet 5, in dollars for a million tokens (Anthropic's price page, 2026-12-30)
ASKED, REPLIED, REREAD, STORED = 2.00, 10.00, 0.20, 2.50
REPLY = 2_000  # tokens we expect at most in a reply, the thinking included
DAILY_LIMIT = 1.00  # dollars for one customer: pick yours
PAGE = 1000  # rows that are read at once


def price(asked: int, replied: int, reread: int = 0, stored: int = 0) -> float:
    whole = asked * ASKED + replied * REPLIED + reread * REREAD + stored * STORED
    return whole / 1_000_000


def today(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")


def spend_ns(customer_id: str | None, day: str) -> tuple[str, ...]:
    """A row for each model call. Work that's nobody's, such as the judge's, goes on
    Atlas's own bill, which has no limit here."""
    return ("customer", customer_id, "spend", day) if customer_id else ("spend", day)


def spent(store: BaseStore, customer_id: str | None, day: str | None = None) -> float:
    """The bill of one day. Its rows have the conversation, for the price of a case."""
    return add_up(store, spend_ns(customer_id, day or today()), "dollars")


def add_up(store: BaseStore, ns: tuple[str, ...], what: str) -> float:
    found, read, page = {}, 0, None
    while page is None or len(page) == PAGE:  # a call that's written now moves the rest
        page = store.search(ns, limit=PAGE, offset=read)
        read += len(page)
        found |= {r.key: r.value[what] for r in page if r.namespace == ns}
    return sum(found.values())


async def aadd_up(store: BaseStore, ns: tuple[str, ...], what: str) -> float:
    found, read, page = {}, 0, None
    while page is None or len(page) == PAGE:
        page = await store.asearch(ns, limit=PAGE, offset=read)
        read += len(page)
        found |= {r.key: r.value[what] for r in page if r.namespace == ns}
    return sum(found.values())


def current_period(now: datetime | None = None) -> str:
    """The billing window this call belongs to, as `YYYY-MM`.

    Injectable so a test can roll the clock without waiting for a month."""
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m")


def budget_ns(customer_id: str, period: str) -> tuple:
    """One namespace per tenant per period.

    The period is part of the namespace, so the counter starts at zero on
    the first of the month because nothing is there yet - not because a
    reset job remembered to run. Without it, MONTHLY_TOKEN_CAP is a lifetime
    cap that permanently degrades the first tenant to reach it."""
    return ("customer", customer_id, "budget", period)


def degrade(request: ModelRequest) -> ModelResponse:
    """The over-cap response: a clear refusal, not a silent overspend. See
    the module docstring - swap this for a cheaper-model retry if that
    fits your product's degradation policy better."""
    return ModelResponse(
        result=[
            AIMessage(
                "This account has reached its monthly usage allocation. "
                "Contact support to raise the limit before continuing."
            )
        ]
    )


class TenantBudgetGuard(AgentMiddleware):
    """A CUMULATIVE, per-tenant ceiling - Ch12's budget bounds one call;
    this bounds the sum of all of them, this month."""

    # Each call has a row of its own, written before the rows are added up, as in
    # atlas/guard.py. It used to be one number that was read, added to, and written back,
    # so of two calls at the same moment, only one was counted (Chapter 24). It's still an
    # estimate: of what a call sends, and not of the reply.

    def __init__(
        self, store: BaseStore | None = None, revoke_on_breach: bool = False
    ) -> None:
        self.store = store  # only for an agent run with no store of its own
        # Off by default, deliberately. The chapter's own listing above
        # argues a soft ceiling and a graceful refusal, and a printed
        # listing that quietly revoked would contradict the paragraph
        # explaining it. A deployment that wants the harder behavior asks
        # for it - see "Stopping a run that is already doing damage".
        self.revoke_on_breach = revoke_on_breach

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        customer_id: str = request.runtime.context.customer_id
        store = graph_store(request.runtime, self.store)
        ns, key = budget_ns(customer_id, current_period()), uuid4().hex
        tokens = count_tokens_approximately(request.messages)  # <3>
        store.put(ns, key, {"tokens": tokens}, index=False)  # first the row, then the sum
        if add_up(store, ns, "tokens") - tokens >= MONTHLY_TOKEN_CAP:
            store.delete(ns, key)
            if self.revoke_on_breach:  # <1>
                revoke(store, customer_id, reason="monthly token cap exceeded")
            return degrade(request)  # <2>
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        customer_id: str = request.runtime.context.customer_id
        store = graph_store(request.runtime, self.store)
        ns, key = budget_ns(customer_id, current_period()), uuid4().hex
        tokens = count_tokens_approximately(request.messages)
        await store.aput(ns, key, {"tokens": tokens}, index=False)
        if await aadd_up(store, ns, "tokens") - tokens >= MONTHLY_TOKEN_CAP:
            await store.adelete(ns, key)
            if self.revoke_on_breach:
                await arevoke(store, customer_id, reason="monthly token cap exceeded")
            return degrade(request)
        return await handler(request)


# 1. Climbing a rung: refusing each call one at a time leaves the run
#    alive and trying. Revoking moves the tenant out of reach of every
#    later call, in every thread, until a human puts them back. The two
#    are not alternatives - the refusal below still happens, so this turn
#    ends the same graceful way whether or not the authority was taken.
# 2. `degrade` is Atlas's own choice, not a framework default: route to a
#    cheaper model, or return a clear refusal explaining the tenant is over
#    its monthly allocation. Either beats the third option - silently
#    continuing to spend past a cap nobody is watching, which is what "no
#    per-tenant ceiling" actually means in practice.
# 3. Counted from the *request*, before the call: an estimate of the input
#    messages only, with the same approximate-and-headroom discipline
#    Chapter 12 established. It leaves out the system message and every
#    output token. The response carries exact usage in
#    `AIMessage.usage_metadata`; adding it after `handler` returns is the
#    natural next step (the chapter's Exercise 3).
