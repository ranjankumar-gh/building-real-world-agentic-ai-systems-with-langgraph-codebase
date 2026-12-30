"""Chapter 23, "Security, Privacy, and Governance" - two checks that go wherever a run
goes.

A rule on one agent holds for that agent. A run of Atlas also calls Triage's model, the
model that writes summaries, and the one that reads for notes, and its last step pays a
refund without any model. `guarded` puts a `Guard` on everything that's started inside
it, at any depth, whoever's model it is. It uses the same hook as Chapter 19's `Teller`.

- Before each model call, each tool, and the step that pays, it asks whether somebody has
  stopped this customer, or everybody (`atlas/containment.py`).
- Before each model call it also puts the most that call should cost on the customer's
  bill for the day, adds up the bill, and refuses if it's over the limit. Afterwards, the
  real price replaces the estimate. A call that dies leaves its estimate there.

Each call has a row of its own, written before anything is added up. So of two copies that
ask at the same moment, at least one sees both rows, and a limit can stop one call too many
and never let both through because neither saw the other.

If the store can't be read, the check fails and so does the call. Both errors are kinds of
`PermissionError`, which LangGraph's default policy doesn't try again.

What it doesn't do. A call that's going on isn't cut off, and it's billed. A reply longer
than `REPLY` tokens can go past the limit by what's above that. And code that starts a graph
outside `guarded` has neither check: `Copy` (Chapter 22) puts it on its own runs, on the
reader of notes, and on the judge.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tracers.context import register_configure_hook
from langgraph.store.base import BaseStore

from atlas.containment import is_revoked
from atlas.cost import DAILY_LIMIT, REPLY, price, spend_ns, spent, today

log = logging.getLogger(__name__)
ACTS = {"refund"}  # steps of the graph that act on the world without a tool


class Stopped(PermissionError):
    """A person has stopped this customer's runs, or everybody's."""


class TooMuch(PermissionError):
    """This customer's bill for today is full."""


class Guard(BaseCallbackHandler):
    raise_error = True  # or LangChain would log the refusal and make the call

    def __init__(self, store: BaseStore, customer_id: str | None, chat: str) -> None:
        self.store, self.customer_id, self.chat = store, customer_id, chat
        self.day: dict[Any, tuple[str, ...]] = {}  # a call that ends after midnight

    def check(self) -> None:
        if is_revoked(self.store, self.customer_id):
            raise Stopped(self.customer_id)

    def on_chat_model_start(self, serialized, messages, *, run_id, **about) -> None:
        self.check()
        ns = self.day[run_id] = spend_ns(self.customer_id, today())
        asked = count_tokens_approximately(messages[0])
        row = {"dollars": price(asked, REPLY), "over": False, "chat": self.chat}
        self.store.put(ns, str(run_id), row, index=False)  # first the row, then the sum
        if self.customer_id and spent(self.store, self.customer_id) > DAILY_LIMIT:
            self.store.delete(ns, str(run_id))
            raise TooMuch(self.customer_id)

    def on_llm_end(self, response, *, run_id, **about) -> None:
        try:
            used = response.generations[0][0].message.usage_metadata
            if used:  # else the estimate stays
                real = {"dollars": price(**bill(used)), "over": True, "chat": self.chat}
                self.store.put(self.day.pop(run_id), str(run_id), real, index=False)
        except Exception:  # the reply is there and paid for, so she gets it
            log.exception("couldn't write down what a call cost")

    def on_tool_start(self, serialized, input_str, **about) -> None:
        self.check()

    def on_chain_start(self, serialized, inputs, **about) -> None:
        if about.get("name") in ACTS:
            self.check()


def bill(used: Any) -> dict[str, int]:
    """What a provider counted, in the parts that have a price of their own."""
    cached = used.get("input_token_details") or {}
    reread, stored = cached.get("cache_read") or 0, cached.get("cache_creation") or 0
    return {
        "asked": used["input_tokens"] - reread - stored,
        "replied": used["output_tokens"],
        "reread": reread,
        "stored": stored,
    }


guarding: ContextVar[Guard | None] = ContextVar("guarding", default=None)
register_configure_hook(guarding, inheritable=True)


@contextmanager
def guarded(store: BaseStore, customer_id: str | None, chat: str = "") -> Iterator[None]:
    """Everything that's started inside is checked. None is for work that's nobody's."""
    before = guarding.set(Guard(store, customer_id, chat))
    try:
        yield
    finally:
        guarding.reset(before)


def may_spend(store: BaseStore, customer_id: str) -> bool:
    """For work that can wait, before it starts: neither stopped nor out of money."""
    return not is_revoked(store, customer_id) and spent(store, customer_id) < DAILY_LIMIT


__all__ = ["Guard", "Stopped", "TooMuch", "guarded", "may_spend"]
