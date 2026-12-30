"""Chapter 23, "Security, Privacy, Cost, and Governance" - a durable audit
log, deliberately separate from the trace.

See "A durable audit log, deliberately separate from the trace". Chapter
20 (`atlas/tracing.py`) was explicit that a trace is not a log - a
debugging tool, walkable as a tree, built to explain one run. It is also,
by the same design, sampleable (Chapter 21) and redactable (Chapter 20's
own PII fix). Neither property is a defect; a trace was never meant to be
a compliance record. An auditor asking "who approved this refund, and
when" needs something a trace's own retention policy was never built to
guarantee - a complete, durable record that lives in Atlas's own store,
not in LangSmith's.

Two writers share one namespace, `audit_ns(customer_id)`:

- `AuditGate` records every tool call the resolve agent makes, refused or
  not: tool, args, role, result status, time.
- `record_approval` records every Chapter 11 approval decision (event
  "approval": decision, approver, time, the ticket id, customer and amount
  the approver confirmed, what they were shown, or the refusal) and every
  outcome of the refund node, which checks again before it charges (event
  "refund": charged, replayed, refused, provider refused, failed).
  Append-only: every write has its own key. The approval row is also the
  refund's authority: the gate puts its key in `state["approval"]`, and
  `refund` charges only against that row, once. The refund is a graph node,
  not a tool,
  so `AuditGate` never sees it; and Chapter 11's `approval` record lives in
  graph state, which is a checkpoint, and checkpoints are the first thing
  an erasure deletes (`atlas/erasure.py`). So `atlas/graph.py`'s
  `audited_approval_gate` copies the decision here as well.

Both write to the store the graph was compiled with - Chapter 13's
`BaseStore`, the same underlying Postgres in production - through
`atlas/security.py`'s `graph_store`. That path never goes through
LangSmith's ingestion at all. A sampling rate tuned for cost (Chapter 21's
online monitor) or a redaction rule tuned for compliance (Chapter 20) can
change without anyone realizing the audit trail changed with it, because
they were never the same record."""

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any, get_args
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.store.base import BaseStore, Item
from langgraph.types import Command

from atlas.memory import SAFE_ID
from atlas.security import NOT_HERS, ROLE_TOOL_PERMISSIONS, graph_store
from atlas.tools import READS, TicketStatus, ticket_owner

EVERYBODY = "*"  # no customer's number can be this: see SAFE_ID


def audit_ns(customer_id: str) -> tuple[str, ...]:
    """One audit namespace per customer, outside every thread."""
    return ("audit", customer_id)


STARTED = "started"  # with no second line, nobody knows whether it was done
REFUSED = "refused: not hers"  # a ticket or a conversation of somebody else
TOOLS = set().union(*ROLE_TOOL_PERMISSIONS.values())


def bare(args: dict[str, Any]) -> dict[str, str]:
    """These lines outlive an erasure, so no words may get in. The model picks the
    arguments, and it could put a sentence anywhere, also in a name. So a line has a
    number that the ticket system knows, a status that Atlas has, and nothing else."""
    kept = {}
    if ticket_owner(str(args.get("ticket_id"))) is not None:
        kept["ticket_id"] = str(args["ticket_id"])
    if args.get("status") in get_args(TicketStatus):
        kept["status"] = args["status"]
    return kept


def fact(value: Any) -> Any:
    """What somebody sent back as a number or an ID, if it can be one."""
    number = isinstance(value, int | float) or value is None
    return value if number or SAFE_ID.fullmatch(str(value)) else "(left out)"


def came_of(response: ToolMessage | Command) -> str:
    if isinstance(response, ToolMessage) and response.content == NOT_HERS:
        return REFUSED
    return getattr(response, "status", "command")


def _ns(customer_id: str | None) -> tuple[str, ...]:
    return audit_ns(EVERYBODY if customer_id is None else customer_id)


def write_line(
    store: BaseStore, customer_id: str | None, event: str, by: str, **facts: Any
) -> None:
    """One more line about what a person did. It has a key of its own, so it can't land
    on another one. `customer_id` is None for something about everybody."""
    now = datetime.now(timezone.utc).isoformat()
    line = {"event": event, "by": by, "at": now, **facts}
    key = f"{event}:{uuid4().hex}"
    store.put(_ns(customer_id), key, line, index=False)


def lines(store: BaseStore, customer_id: str | None) -> list[dict[str, Any]]:
    """Everything on record about one customer, the oldest first."""
    ns, found = _ns(customer_id), []
    while page := store.search(ns, limit=1000, offset=len(found)):
        found += page
    own = [item for item in found if item.namespace == ns]

    def when(item: Item) -> tuple[str, datetime]:  # a coarse clock can give two alike
        said = item.value.get("at") or item.value.get("recorded_at")
        return said or item.created_at.isoformat(), item.created_at

    return [item.value for item in sorted(own, key=when)]


ASKED, ERASED, STAYS = "asked to be forgotten", "erased", "wants to stay after all"


def open_requests(store: BaseStore) -> dict[str, str]:
    """Who asked to be forgotten and is still here, and since which day."""
    asks, page = [], None
    while page is None or len(page) == 1000:
        page = store.search(
            ("audit",), filter={"event": ASKED}, limit=1000, offset=len(asks)
        )
        asks += page
    since = {}
    for customer_id in sorted({ask.namespace[1] for ask in asks}):
        for line in lines(store, customer_id):
            if line.get("event") == ASKED:
                since.setdefault(customer_id, line["at"][:10])
            elif line.get("event") in (ERASED, STAYS):
                since.pop(customer_id, None)
    return since


class AuditGate(AgentMiddleware):
    """Records every tool call in Atlas's OWN store rather than a trace that can be
    sampled/redacted: a change gets a line before it's made and one after, and a
    lookup gets one."""

    def __init__(self, store: BaseStore | None = None) -> None:
        self.store = store  # only for an agent run with no store of its own

    def _entry(
        self, request: ToolCallRequest, mine: str, status: str
    ) -> tuple[tuple[str, ...], str, dict[str, Any]]:
        context, call = request.runtime.context, request.tool_call
        return (
            audit_ns(context.customer_id),
            f"{mine}:{status}",  # never on top of another line
            {
                "call": mine,
                "tool": call["name"] if call["name"] in TOOLS else "unknown",
                "args": bare(call["args"]),
                "role": context.role,
                "result_status": status,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        store, mine = graph_store(request.runtime, self.store), uuid4().hex
        if request.tool_call["name"] not in READS:  # if this fails, nothing is done
            store.put(*self._entry(request, mine, STARTED), index=False)
        response = handler(request)
        store.put(*self._entry(request, mine, came_of(response)), index=False)
        return response

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        store, mine = graph_store(request.runtime, self.store), uuid4().hex
        if request.tool_call["name"] not in READS:
            await store.aput(*self._entry(request, mine, STARTED), index=False)
        response = await handler(request)
        await store.aput(*self._entry(request, mine, came_of(response)), index=False)
        return response


def record_approval(
    store: BaseStore,
    customer_id: str | None,
    thread_id: str,
    checkpoint_id: str,
    record: dict[str, Any],
    event: str = "approval",
) -> str:
    """Append one approval or refund event to a customer's audit namespace.

    Append-only by construction: every write gets a fresh key - the thread,
    the checkpoint the event happened at, and a random suffix - so no write
    can land on another's row and nothing is read first. A gate or refund
    node that runs again (a retry, a replay, a fork from an earlier
    checkpoint) logs its own row; a reader sorts by `at` and reads them all.
    `customer_id` is the customer the approver confirmed (the approval
    record's), not whatever the ticket in state says now. Returns the key."""
    key = f"{event}:{thread_id}:{checkpoint_id}:{uuid4().hex}"
    if shown := record.get("shown"):  # the slip has her words on it, too
        fields = ("ticket_id", "customer_id", "amount")
        record = {**record, "shown": {field: fact(shown.get(field)) for field in fields}}
    store.put(
        audit_ns(customer_id or "unknown"),
        key,
        {
            **record,
            "event": event,
            "ticket": record.get("ticket_id"),
            "thread": thread_id,
        },
        index=False,
    )
    return key


def approval_on_record(
    store: BaseStore, customer_id: str | None, key: str | None
) -> dict[str, Any] | None:
    """The approval row the gate wrote under `key`, or None.

    `refund` authorizes from this row, not from `state["approval"]`: state
    is caller-writable, and the audit namespace is not (no caller reaches
    the store except through `atlas/auth.py`'s store handler, which refuses
    every "audit" namespace). A key that names no row, or a row that is not
    an approval, authorizes nothing."""
    if not key:
        return None
    item = store.get(audit_ns(customer_id or "unknown"), key)
    if item is None or item.value.get("event") != "approval":
        return None
    return item.value


def charged_rows(
    store: BaseStore, customer_id: str | None, **match: Any
) -> list[dict[str, Any]]:
    """The "charged" refund rows in a customer's namespace matching `match`
    (exact field values, e.g. approval_key=..., or thread=..., ticket=...)."""
    found = store.search(
        audit_ns(customer_id or "unknown"),
        filter={"event": "refund", "outcome": "charged", **match},
        limit=10,
    )
    return [item.value for item in found]
