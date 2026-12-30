"""The Chapter 3 whiteboard, wired into a real, running StateGraph.

See Chapter 4, "StateGraph, Nodes, and Edges". This module supersedes
atlas/graph_sketch.py's role as Atlas's *executable* graph - graph_sketch.py
stays in the repo unchanged as the Chapter 3 node-SHAPE artifact (no
StateGraph, no compile()); this is the transcription of that whiteboard into
something `compile()` validates and the runtime actually runs. The straight
line Chapter 4 prints is kept in atlas/graph_linear.py; this file has grown.

Chapter 5 moved the state schema out to atlas/state.py and gave every channel
its own deliberately chosen reducer - `AtlasState` is imported from there now,
not defined inline.

Chapter 6, "Conditional Edges and Dynamic Control Flow", turns the linear
START -> triage -> retrieve -> answer -> END chain into the branching
topology of Chapter 3's "The Atlas graph topology" figure: `triage`
validates the model's proposed route against `ALLOWED_ROUTES` (off-menu ->
"escalate", the routing boundary from that chapter), `add_conditional_edges`
replaces the fixed triage->retrieve and retrieve->answer edges, and a new
`escalate` node gives the graph a graceful exit. `retrieve` is now a bounded
retry cycle guarded by the explicit `retrieve_attempts` state counter - not
by LangGraph's `recursion_limit` - which `triage` resets (with `error` and
`retrieved`) at the start of every question, and records a
`KnowledgeBaseUnavailable` failure in state instead of crashing or answering
on top of it. Each pass sends a different search, and the loop ends early when
there's no different one left (`atlas/queries.py`). The chapter's own graph,
before the later chapters' steps, is kept in atlas/graph_branching.py.
`triage_with_command` is the chapter's `Command` alternative:
update state and route in one move. It is intentionally not wired into
`builder` below, the same way Chapter 4's `retrieve_async` is defined but
unused - the chapter's own guidance is to default to conditional edges and
reach for `Command` only when the update and the route are genuinely one
decision.

The node bodies originally called stubs in atlas.helpers
(classify/search_kb/compose_answer), which raised NotImplementedError.

Chapter 7, "Tools, Models, MCP, and create_agent", replaces `classify` with
the real, structured-output version in `atlas/triage.py` - `triage` below
now reads a validated `TriageResult` instead of parsing a raw string, but
still validates `.route` against `ALLOWED_ROUTES` (the routing boundary
holds; structured output narrows the input, it does not dissolve the
boundary). `search_kb` also went real in that chapter, as a `@tool` in
`atlas/tools.py` - along with `KnowledgeBaseUnavailable`, imported from
there now instead of atlas.helpers - but `retrieve` and `answer` below still
call the atlas.helpers functions, not the tool directly. At the chapter tags
those functions are stubs; in the finished repo they are thin, model-free
adapters onto the Chapter 7 tool (see atlas/helpers.py's module docstring), so
the retrieve/answer path runs end to end. `answer` is also an injectable seam
via `build_graph(resolve_node=...)` so a middleware-equipped agent can be
mounted there; see Chapter 17's mounting section for the pattern.

Chapter 9, "Persistence and Checkpointing", compiles `graph` onto a
checkpointer so state survives past a single `invoke` call. `InMemorySaver`
is the dev/test backend - RAM only, gone on process restart, but it
exercises the exact checkpointing code path with no external dependency.
With a checkpointer attached, every `invoke`/`ainvoke` now requires a
`thread_id` in `config["configurable"]` - see atlas/run.py for the
thread-scoped call shape and `get_state` inspection. `run_durable` below is
the production seam: the same graph, compiled for the lifetime of one call
onto `AsyncPostgresSaver` instead, so checkpoints outlive the process. Select
between them by environment behind one factory, per the chapter's "one seam
for dev and prod" - the graph-building code itself never branches on which
backend is live.

Chapter 10, "Durable Execution, Long-Running Workflows, and State
Migration", is Atlas's first crossing of the checkpoint membrane: `refund`
is a real side-effecting node, so it earns the `retry_policy` Chapter 4
forbade side-effecting nodes ("don't retry side-effecting nodes" meant "earn
the retry via idempotency first," not "never retry") plus an `error_handler`
(`refund_failed`) that compensates by routing to `escalate` once the retry
policy stops (attempts exhausted, or an exception `retry_on` does not
cover). Triage and the search carry `hand_over` for the same reason: when their
tries run out, the customer is told and passed to a person. The chapter's own
graph, before the later chapters' steps, is in atlas/graph_refund.py.
`ALLOWED_ROUTES` grows to include `"refund"`. The idempotency key
and the idempotent operation itself live in `atlas/effects.py`, isolated
from the graph so the side-effecting code is testable on its own -
`refund_already_done` is the additive-migration-safe read
(`state.get("refund_done", False)`) that lets a checkpoint written before
this chapter keep resuming without raising. `TimeoutPolicy` is async-only
(sync-node timeouts are rejected at compile); Atlas has no async node in its
compiled topology yet, so `retrieve_async` - already defined-but-unused
since Chapter 6 - is what the chapter's `TimeoutPolicy` example is exercised
against in tests, rather than inventing a node Atlas does not have.

Chapter 11, "Human-in-the-Loop", places `approval_gate` in front of `refund`:
Triage's "refund" route goes there (see the `path_map` on `triage`'s conditional
edges), and only the gate decides whether `refund` runs. The gate itself, with
the shapes of the question and of the answers it takes, is in
atlas/graph_approved.py, beside the chapter's own graph. It pauses the run with
`interrupt()`, records the decision in `approval`, and routes: approve, and an
edit that passes its check, to `refund`, and everything else to `escalate`. It
does nothing else, because a paused step runs again from the top when the
answer comes. A refund with no ticket goes straight to `escalate`.

Chapter 12, "Context Engineering", puts the graph's model call and its
documents on the budget. `triage` hands `classify` the view
`atlas/context.py`'s `trim_history` cuts to `BUDGET.history`, so however
long the thread grows, the classifier sees only the recent turns that fit
the history slice; `state["messages"]` itself keeps every turn. A message
larger than the whole slice raises `DoesNotFit`, and `hand_over` passes the
customer to a person.
(`triage_with_command` takes the same view.) `retrieve` passes the search
results through `select_docs` with `BUDGET.retrieved` before it writes
`retrieved`, so the best-scored documents that fit the slice are all that
`route_after_retrieve` and `answer` ever see. A best article larger than the
whole slice leaves the list empty, even if a worse one would fit, which is Chapter 6's "nothing usable"
path: retry, then escalate - never a reply that found nothing. The log names
the article. Because the
cap lives in `retrieve`, `retrieved` is capped whatever node is mounted at
"answer" through `build_graph` (Chapter 17's pattern); `atlas/resolve.py`'s
adapter hands that mounted agent the capped documents and the profile as
reference text appended to its system message, and the agent's own
`ContextBudget` bounds its history.

Chapter 13, "Short-Term vs Long-Term Memory", adds `recall` and `remember` -
the node-facing side of the cross-thread store (`atlas/memory.py` holds the
store's own shape: `profile_ns`, `relevant_memories`, the dev/prod backend
swap) - and wires both into Atlas. Both reach the store through
`runtime.store`, the same `Runtime` handle every node already receives.
`recall` runs first on every turn (START -> recall -> triage). It saves what
the new messages say about being called, texted, or emailed, and then loads
`customer_profile`: those wishes by key, and the notes that fit the question.
Each step fails alone (`attempt`). A wish that couldn't be saved or loaded
leaves `contact_unknown` in the profile, for whoever reads it next.
`answer` passes that profile to `compose_answer`, which names the last issue.
`remember` runs after `answer` (answer -> remember -> END) and keeps the
question that opened the ticket under `last_issue`, masked and cut to one
line. It keeps nothing for a "thanks" (the route "answer"). The escalate and
refund paths end without it: a person has the ticket, or it's recorded by the
payment backend and the Chapter 11 approval record. The customer comes from
`ticket["customer_id"]`, which the support system's input carries (see
atlas/run.py's `inputs`); a run with no customer on its ticket (Chapter 9's
two-turn example sends none) skips both nodes' store calls.

Chapter 14, "Advanced Memory: Extraction, Compaction, and LangMem", adds no
node: a model reads the conversation once it has gone quiet (atlas/reflect.py),
and its suggestions go into the same profile namespace, so `recall` above loads
them on the next thread.

Chapter 17, "Subgraphs, Parallelism, and Map-Reduce", shows how a compiled
subgraph is mounted, using `atlas/research.py`'s `research_graph`.
`ResearchState` shares `messages` with `AtlasState`, but the key the
map-reduce reads, `sources`, does not exist here (Atlas has no native notion
of one), so a direct mount would hand the subgraph nothing to work on.
`research` below is the wrapping node the chapter shows for that case,
adapting in with `derive_sources` (from `ticket`, the same free-form
per-request dict `approval_gate`/`refund` read) and back out with
`summarize_findings`. Like `triage_with_command`, it is defined but not added
to the builder: no triage route leads to research, and an unreachable node
is dead weight. Research stays its own compiled graph - `atlas/run.py`'s
`run_research` runs it directly, compiled onto a checkpointer.

Chapter 17 also factors the builder-assembly wiring into `_make_builder` and
adds `build_graph(resolve_node=...)`, the seam `atlas/resolve.py` uses to
mount a middleware-equipped agent in the "answer" position. If Resolve raises, in
that position, `unfinished` says so and calls a person.

Chapter 21, "Evaluation and Testing", gives `build_graph`'s `model=`
parameter its use: `atlas/replay.py`'s checkpoint-replay fixture substitutes
Chapter 1's `ScriptedModel` for the triage step's decision source without
touching `builder`/`graph` (still built exactly as before, via
`_make_builder(triage)`), which `tests/test_graph.py` and every other
chapter's tests continue to depend on unchanged.

Chapter 22, "Deployment and Scaling": the Agent Server supplies the
checkpointer and the store, and `langgraph dev` refuses a graph compiled with
its own, so `atlas/deploy/server.py` (the module `langgraph.json` serves)
compiles `_make_builder`'s wiring with neither. Every other caller,
`atlas/resolve.py`'s in-process `build_resolved_graph` included, keeps
`InMemorySaver`/`InMemoryStore`.

Chapter 23, "A durable audit log, deliberately separate from the trace",
mounts `make_approval_gate(served)` in the "approval_gate" position and
`make_authorized_refund(served)` in the "refund" position. The gate is
Chapter 11's `approval_gate`, unchanged, plus an approval record that carries
the amount and is appended to the audit namespace (`atlas/audit.py`'s
`record_approval`), where an erasure keeps it, rather than only into state,
which an erasure deletes. The refund authorizes itself immediately before
the charge, because a caller's `Command(goto="refund")` can reach it without
the gate: it charges only an approved amount, through Chapter 10's
`refund`. The served build (`served=True`, `atlas/deploy/server.py`) fails
closed: at both nodes the approver is the run's authenticated identity, never
the payload's `by`, and must hold an approver role."""

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import takewhile
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.pregel import Pregel
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Overwrite, RetryPolicy, TimeoutPolicy

from atlas.audit import approval_on_record, charged_rows, record_approval
from atlas.auth import role_of
from atlas.containment import is_old
from atlas.context import BUDGET, select_docs, trim_history
from atlas.effects import RefundError, RefundRefused, charge_refund, idempotency_key
from atlas.graph_approved import approval_gate
from atlas.graph_refund import escalate, hand_over, look_up
from atlas.helpers import compose_answer, search_kb
from atlas.memory import (
    as_note,
    contact_wishes,
    load_notes,
    load_wishes,
    profile_ns,
    save_wishes,
)
from atlas.naive import ChatModel
from atlas.queries import next_search
from atlas.research import research_graph
from atlas.security import APPROVER_ROLES
from atlas.state import AtlasState
from atlas.tools import KnowledgeBaseUnavailable, text_of
from atlas.triage import classify

log = logging.getLogger(__name__)

ALLOWED_ROUTES = ("answer", "retrieve", "escalate", "refund")
MAX_RETRIEVE_ATTEMPTS = 3

# Chapter 10's TimeoutPolicy example: a hard wall clock plus an idle timeout,
# attached to Atlas's async node candidate, Chapter 4's retrieve_async, below
# - see tests/test_graph.py for the async-only behavior this policy
# demonstrates.
RETRIEVE_TIMEOUT = TimeoutPolicy(run_timeout=30.0, idle_timeout=10.0)


def triage(state: AtlasState) -> dict:
    """Chapter 6, "The bounded retry": triage runs once at the start of every
    question, so it is where the per-question loop guard starts over. Without
    the reset, a checkpointed thread (Chapter 9 onward) carries
    `retrieve_attempts`, `error`, and `retrieved` into the next question:
    that question starts at the cap and gets no retries, a stale error
    escalates it outright, and an empty search "answers" on the previous
    question's documents. `retrieved` has a reducer (dedup_by_id), which
    would merge an empty list into the old one, so its reset is an
    `Overwrite` - one per channel per superstep, and triage is the only
    writer in its superstep.

    Chapter 12: the classifier sees the history slice, not the whole thread.
    `trim_history` returns a new list, so state keeps every turn."""
    view = trim_history(state["messages"], BUDGET.history)  # Chapter 12: bounded
    decision = classify(view)  # typed; route is already constrained
    route = decision.route if decision.route in ALLOWED_ROUTES else "escalate"
    # a new question starts clean: no attempts, no failure, no documents
    return {
        "route": route,
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),  # bypass dedup_by_id: start empty
        "approval": None,  # Chapter 11: a yes covers one refund, and not the next
        "refund_done": False,
    }


def triage_with_command(
    state: AtlasState,
) -> Command[Literal["answer", "retrieve", "escalate", "refund"]]:
    """The `Command` alternative to `triage` + `route_from_triage`: update
    state and name the next node in one move, for when the two are genuinely
    the same decision. Not wired into `builder` - `triage` above stays the
    default, since it keeps routing visible on a separate edge."""
    decision = classify(trim_history(state["messages"], BUDGET.history))
    route = decision.route if decision.route in ALLOWED_ROUTES else "escalate"
    update = {
        "route": route,
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),
        "approval": None,
        "refund_done": False,
    }
    return Command(update=update, goto=route)


def route_from_triage(
    state: AtlasState,
) -> Literal["answer", "retrieve", "escalate", "refund"]:
    if state["route"] == "refund" and not (state.get("ticket") or {}).get("id"):
        return "escalate"  # Chapter 11: nothing to approve, so a person sorts it out
    return state["route"]


def retrieve(state: AtlasState) -> dict:
    """Plain `def`, on purpose. `retrieve` does network I/O (it hits the
    knowledge base); under `ainvoke` the runtime offloads a sync node like
    this one to a worker thread, so a blocking call inside it never touches
    the event loop. See Chapter 4, "Twenty questions at once" - marking this
    `async def` while still calling `search_kb` directly is the mistake in
    that table's last row (every concurrent run stalls behind one blocking
    request).

    Chapter 6 adds the bounded-retry counter and the failure path: a
    `KnowledgeBaseUnavailable` is caught and recorded in `error` rather than
    left to crash the run, and every successful call increments
    `retrieve_attempts` so `route_after_retrieve` can cap the retry loop.

    Chapter 12 caps the results to the retrieved slice here, before routing:
    a best article too large for the slice leaves nothing usable, and the bounded
    retry and escalation handle it like any other empty search.

    v1.3: each pass sends a different search (`atlas/queries.py`), because the
    same search of the same articles returns the same nothing."""
    query = next_search(state["messages"], state.get("retrieve_attempts", 0))
    try:
        hits = search_kb([HumanMessage(query or "")])
    except KnowledgeBaseUnavailable as exc:
        return {"error": str(exc)}  # record the failure - do not pretend it worked
    docs = select_docs(hits, BUDGET.retrieved)  # Chapter 12: cap before routing
    attempts = state.get("retrieve_attempts", 0) + 1
    return {"retrieved": docs, "retrieve_attempts": attempts}


async def retrieve_async(state: AtlasState) -> dict:
    """The correct shape if `retrieve` genuinely needed `async` (say, to
    `await` several I/O calls): offload the blocking call explicitly with
    `asyncio.to_thread` instead of calling it directly on the event loop.
    Not wired into `builder` below - Atlas's `retrieve` has no other await
    work yet, so the plain `def` version above is the right default."""
    hits = await asyncio.to_thread(search_kb, state["messages"])
    return {"retrieved": hits}


def route_after_retrieve(
    state: AtlasState,
) -> Literal["answer", "retrieve", "escalate"]:
    if state.get("error"):
        return "escalate"  # tool failure -> human, not a fake answer
    if state["retrieved"]:
        return "answer"  # got results -> answer
    if state["retrieve_attempts"] >= MAX_RETRIEVE_ATTEMPTS:
        return "escalate"  # gave up -> human, gracefully
    if next_search(state["messages"], state["retrieve_attempts"]) is None:
        return "escalate"  # nothing new to try -> human, without another wait
    return "retrieve"  # bounded retry


def answer(state: AtlasState) -> dict:
    """`retrieve` already capped `retrieved` to the slice (Chapter 12), so
    the reply uses what is there. Chapter 13: the profile `recall` loaded
    reaches the reply too.

    v1.3: Triage can send a customer straight here ("Thanks, that's all"). Then
    nothing was looked up, so the reply mustn't say that nothing was found."""
    if state["route"] == "answer":
        return {"messages": [AIMessage(content="Glad to help. Anything else?")]}
    profile = state.get("customer_profile")          # Chapter 13: recall wrote it
    reply = compose_answer(state["messages"], state["retrieved"], profile=profile)
    # compose_answer returns a str, and add_messages coerces a bare str into a
    # HumanMessage - wrap it so the reply is recorded as the assistant's turn.
    return {"messages": [AIMessage(content=reply)]}


def refund_already_done(state: AtlasState) -> bool:
    """Chapter 10, "State migration without downtime": the additive-
    migration-safe read. A checkpoint written before this chapter has no
    `refund_done` key at all, and neither does a new run that has not reached
    the refund (only the refund node writes it) - `state["refund_done"]` would
    raise KeyError on both; `.get` with a default does not."""
    return state.get("refund_done", False)  # resumes old checkpoints safely


def served_approver(runtime: Runtime) -> tuple[str | None, str | None]:
    """(who, why refused) for a run the Agent Server is executing.

    The approver is the identity `@auth.authenticate` proved for THIS run
    (`runtime.server_info.user`), never the `by` a payload carries and never
    `state["approval"]`, which a caller can write. Fails closed: no server
    info, no user, or no approver role is a refusal."""
    user = runtime.server_info.user if runtime.server_info else None
    identity = getattr(user, "identity", None)
    if identity is None:
        return None, "refused: no authenticated approver"
    if role_of(user) not in APPROVER_ROLES:
        return identity, f"refused: {identity} may not approve refunds"
    return identity, None


def _audit(
    runtime: Runtime,
    config: RunnableConfig,
    customer_id: str | None,
    record: dict,
    event: str = "approval",
) -> str | None:
    """Append one row; returns its key (None when the graph has no store)."""
    if runtime.store is None:
        return None
    return record_approval(
        runtime.store,
        customer_id,
        config["configurable"]["thread_id"],
        runtime.execution_info.checkpoint_id,
        record,
        event=event,
    )


def shown_mismatch(shown: dict | None, ticket: dict, required: bool) -> str | None:
    """Why a decision does not bind to the ticket now in state, or None.

    The resume echoes what the approver was shown - `{"shown": {"ticket_id":
    ..., "customer_id": ..., "amount": ...}}`, the interrupt's own fields -
    and the gate, which re-runs on resume from whatever state holds NOW,
    compares the two. A ticket rewritten while the run was paused, even
    only its customer, no longer matches."""
    if shown is None:
        if required:
            return "refused: the decision does not echo what was shown"
        return None
    fields = ("ticket_id", "customer_id", "amount")
    if tuple(shown.get(f) for f in fields) != (
        ticket.get("id"),
        ticket.get("customer_id"),
        ticket.get("amount"),
    ):
        return "refused: the ticket changed after the approver saw it"
    return None


def make_approval_gate(served: bool) -> Callable[..., Command]:
    """Chapter 23: Chapter 11's gate, bound and audited. On the served build
    the approver is the authenticated identity, must hold an approver role,
    and must echo the ticket, customer and amount the interrupt showed."""

    def audited_approval_gate(
        state: AtlasState, config: RunnableConfig, runtime: Runtime
    ) -> Command[Literal["refund", "escalate"]]:
        ticket = state.get("ticket") or {}
        if "id" not in ticket or ticket.get("status") == "escalated":
            # nothing to approve, or a person has this ticket already: end
            # cleanly rather than wedge the thread or ask again
            return Command(update={"error": "no ticket to refund"}, goto="escalate")
        command = approval_gate(state)  # raises GraphInterrupt until a human decides
        approved = command.update.get("ticket", ticket)
        approval = {
            **command.update["approval"],
            "ticket_id": ticket["id"],
            "customer_id": ticket.get("customer_id"),
            "amount": approved["amount"] if command.goto == "refund" else None,
        }  # <1>
        refusal = shown_mismatch(approval["shown"], ticket, required=served)  # <2>
        if served:  # <3>
            identity, role_refusal = served_approver(runtime)
            user = runtime.server_info.user if runtime.server_info else None
            approval = {**approval, "by": identity, "role": role_of(user)}
            refusal = refusal or role_refusal
        if refusal is not None and command.goto == "refund":
            approval = {**approval, "amount": None, "refused": refusal}
            command = Command(
                update={"approval": approval, "error": refusal}, goto="escalate"
            )
        key = _audit(runtime, config, approval["customer_id"], approval)  # <4>
        approval = {**approval, "audit_key": key}
        return Command(
            update={**command.update, "approval": approval}, goto=command.goto
        )

    return audited_approval_gate


audited_approval_gate = make_approval_gate(served=False)


def make_authorized_refund(served: bool) -> Callable[..., dict | Command]:
    """Chapter 23: the refund authorizes itself, immediately before the
    charge, and writes an audit row on every outcome. A run can reach this
    node without passing the gate - a caller's `Command(goto="refund")`, with
    or without an `update`, or a thread created with `supersteps` - so the
    gate's routing decision is not enough, and neither is the approval in
    state: it charges only against the gate's own audit row."""

    def authorized_refund(
        state: AtlasState, config: RunnableConfig, runtime: Runtime
    ) -> dict | Command[Literal["escalate", "approval_gate"]]:
        approval = state.get("approval") or {}
        ticket = state.get("ticket") or {}
        thread_id = config["configurable"]["thread_id"]
        identity, refusal = (
            served_approver(runtime) if served else (approval.get("by"), None)
        )  # <5>
        on_record, record = approval_refusal(
            runtime, approval, ticket, thread_id, identity, served
        )  # <6>
        refusal = refusal or on_record
        record = record or {}
        amount = record.get("amount")
        customer_id = record.get("customer_id") or ticket.get("customer_id")
        row = {
            "by": identity,
            "at": datetime.now(UTC).isoformat(),
            "ticket_id": ticket.get("id"),
            "amount": amount,
            "approval_key": approval.get("audit_key"),
        }
        earlier = (
            charged_rows(runtime.store, customer_id, ticket=ticket.get("id"))
            if refusal is None and runtime.store is not None
            else []
        )  # <7>
        if earlier and earlier[0]["amount"] != amount:
            refusal = f"refused: already refunded {earlier[0]['amount']:.2f}"
        old = runtime.store is not None and refusal is None and not earlier
        if old and is_old(runtime.store, customer_id, approval["audit_key"]):
            # Somebody stopped this after the yes. Unless it's paid, ask again.
            if look_up({**ticket, "amount": amount}) is None:
                _audit(runtime, config, customer_id,
                       {**row, "outcome": "asked again: stopped after the yes"},
                       event="refund")
                return Command(goto="approval_gate")
        if refusal is not None:
            _audit(runtime, config, customer_id,
                   {**row, "amount": None, "outcome": refusal}, event="refund")
            return Command(
                update={"messages": [AIMessage(f"Refund not issued: {refusal}")]},
                goto="escalate",
            )
        try:
            out = refund({**state, "ticket": {**ticket, "amount": amount}})
        except RefundRefused:  # <8>
            log.exception("the refund for %s was refused", ticket["id"])
            _audit(runtime, config, customer_id,
                   {**row, "outcome": "provider refused"}, event="refund")
            return refund_failed(state, refused=True)
        except RefundError as exc:
            _audit(runtime, config, customer_id,
                   {**row, "outcome": f"failed: {type(exc).__name__}"}, event="refund")
            raise  # retried by the node's RetryPolicy, then refund_failed
        outcome = "replayed: already charged" if earlier else "charged"
        _audit(runtime, config, customer_id, {**row, "outcome": outcome},
               event="refund")  # <9>
        return {**out, "error": None}  # a stale error does not outlive a charge

    return authorized_refund


def approval_refusal(
    runtime: Runtime,
    approval: dict,
    ticket: dict,
    thread_id: str,
    identity: str | None,
    served: bool,
) -> tuple[str | None, dict | None]:
    """Which approval this refund may spend: (why not, or None; the record).

    The record is the gate's own audit row when the graph has a store, and
    the approval in state only when it has none (in process, as in Chapters
    10 and 11). The served build refuses rather than fall back to state."""
    key = approval.get("audit_key")  # state only says where to look
    if runtime.store is None:
        if served:
            return "refused: no audit store to verify the approval", approval
        return row_refusal(approval, ticket, None), approval  # Chapter 11's record
    record = approval_on_record(runtime.store, approval.get("customer_id"), key)
    refusal = row_refusal(record, ticket, thread_id)
    if refusal is None and served and (
        record.get("role") not in APPROVER_ROLES or record.get("by") != identity
    ):
        refusal = "refused: the approval on record is not this approver's"
    if refusal is None and charged_rows(
        runtime.store, record["customer_id"], approval_key=key
    ):
        refusal = "refused: this approval has already been charged"
    return refusal, record


def row_refusal(record: dict | None, ticket: dict, thread_id: str | None) -> str | None:
    """Why an approval record does not authorize charging `ticket`, or None.

    `record` is the gate's audit row (or, in process with no store, the
    approval in state). It must be an approve or edit with a positive
    amount, not refused, for this thread, and for exactly this ticket: its
    id, its customer, and the amount state now holds (an edit already wrote
    the edited amount to the ticket)."""
    if not record:
        return "refused: no approval on record for this refund"
    if thread_id is not None and record.get("thread") != thread_id:
        return "refused: no approval on record for this refund"
    amount = record.get("amount")
    if (
        record.get("decision") not in ("approve", "edit")
        or record.get("refused")
        or amount is None
        or amount <= 0
    ):
        return "refused: no approved amount for this refund"
    if (record.get("ticket_id"), record.get("customer_id")) != (
        ticket.get("id"),
        ticket.get("customer_id"),
    ) or (thread_id is not None and amount != ticket.get("amount")):
        return "refused: the approval is for a different ticket"
    return None


# 1. The approval record binds the decision to a ticket: its id, its
#    customer, and the amount the gate sends on to `refund` (after an edit),
#    or None. `refund` charges that amount, for that ticket, and no other.
# 2. On resume the gate re-runs from the state as it is NOW. A ticket
#    rewritten while the run was paused (the threads state API is a write
#    path that is not a run) no longer matches what the approver echoed.
#    The served build requires the echo; in process it is checked when given.
# 3. On the served build (`atlas/deploy/server.py`), the approver is the
#    authenticated user of the run that resumed the gate, and a resume from
#    anyone else - a thread owner typing {"by": "ceo@corp"}, or an anonymous
#    caller - is refused and escalated. The in-process build keeps the
#    payload's `by` (Chapter 11): Atlas's own code resumes the run there,
#    and that graph is not something to expose to callers.
# 4. Reached only once `interrupt()` has returned a decision, so the write
#    happens on the resumed run, after the human acted, never before. Every
#    execution appends its own row (`record_approval`), refusals included,
#    in the namespace of the customer the approver confirmed. The row's key
#    goes into `state["approval"]`: it is how `refund` finds the row.
# 5. Served: the identity of THIS run, checked again here, so a caller who
#    routes straight to `refund` meets the same role check the gate applies.
# 6. `approval_refusal` reads the record. `state["approval"]` is
#    caller-writable (run input, a `goto` with an `update`, a thread created
#    with `supersteps`), so it only says where to look. The authority is the
#    gate's own audit row, which no caller can write: it must exist for this
#    thread, be an approve or edit, match this ticket's id, customer and
#    amount, and - served - be by an approver role and by THIS run's
#    identity. One charge per row: an approval that already has a "charged"
#    row authorizes nothing more. The refusal goes in a message, not
#    `error`: the gate may be refusing in the same step.
# 7. The provider dedupes on the ticket, so a second approval for it, on this
#    thread or another, can never move money again. At the same amount
#    (a fork, or another conversation, re-approving what was charged) the row says "replayed", with
#    the amount actually charged, and a reader summing "charged" rows counts
#    the money once. At a different amount it is refused and escalated:
#    the provider refuses a known name that asks for another amount.
# 8. The provider's cap (`RefundRefused`) can never succeed on retry, so the
#    node compensates on the spot with `refund_failed`, the same result the
#    error handler gives a `RefundError` once its retries run out. The service's
#    own words go to the log, which expires: they can be about the customer.
# 9. Every outcome is on record, success included: a charge with no row
#    would be a money movement the audit log cannot account for.


def refund(state: AtlasState) -> dict:
    """Atlas's first crossing of the checkpoint membrane. The idempotency
    key names the job, the ticket's refund, so a retry, a resume, or another
    conversation about the ticket asks for the SAME refund and `charge_refund`
    answers with the first result instead of paying twice. The amount comes from state, so
    an approver's edit at the Chapter 11 gate is what gets charged."""
    ticket_id = state["ticket"]["id"]
    amount = state["ticket"]["amount"]  # read from state, not the backend
    key = idempotency_key(ticket_id)
    result = charge_refund(key, ticket_id, amount)  # safe to re-run: keyed
    return {"messages": [AIMessage(result)], "refund_done": True}


def refund_failed(state: AtlasState, refused: bool = False) -> Command:
    # No receipt, so nobody here can say whether the refund was made. It says
    # that much to the customer, and a person looks the refund up by its key.
    sorry = "I couldn't confirm your refund, so a person will check it."
    if refused:  # the service said no, so it wasn't made (the log has why)
        sorry = "I can't make that refund, so a person will help."
    return Command(
        update={
            "error": "refund not confirmed; needs manual review",
            "messages": [AIMessage(sorry)],
        },
        goto="escalate",
    )


def unfinished(state: AtlasState, error: NodeError) -> Command[Literal["escalate"]]:
    """Resolve stopped halfway. It may have changed something first, so this doesn't
    say that it hasn't, and nobody runs it again before a person has looked. A mistake
    of the caller's, such as a missing context, and Chapter 23's stop both still raise."""
    if isinstance(error.error, (AttributeError, RuntimeError)):
        raise error.error
    log.error("%s failed", error.node, exc_info=error.error)
    sorry = (
        "Sorry, I couldn't finish this, so I'm passing you to a person, "
        "who will check what's been done."
    )
    return Command(
        update={"error": f"{error.node} failed", "messages": [AIMessage(sorry)]},
        goto="escalate",
    )


def attempt(step: Callable, *args) -> dict | None:
    """None means that the step failed. Notes aren't worth losing an answer over."""
    try:
        return step(*args)
    except Exception:  # any error of the store or the embedding service
        log.exception("%s failed", step.__name__)
        return None


def recall(state: AtlasState, runtime: Runtime) -> dict:
    """Save a wish in the new messages, then load what's known. If one step fails,
    the others still count."""
    ticket = state.get("ticket") or {}
    if "customer_id" not in ticket:
        return {"customer_profile": {}}  # nobody to look up, and nobody's notes
    store, customer, ticket_id = runtime.store, ticket["customer_id"], ticket.get("id")
    new = [*takewhile(lambda m: m.type == "human", reversed(state["messages"]))]
    question = "\n".join(text_of(m) for m in reversed(new))
    said = contact_wishes(question)
    saved = attempt(save_wishes, store, customer, said, ticket_id)
    wishes = attempt(load_wishes, store, customer)
    notes = attempt(load_notes, store, customer, question, ticket_id)
    profile = {**(notes or {}), **(wishes or {}), **said}
    if saved is None or wishes is None:
        profile["contact_unknown"] = "A wish couldn't be saved or loaded. Ask first."
    return {"customer_profile": profile}


def remember(state: AtlasState, runtime: Runtime) -> dict:
    """After an answer: keep the question that opened the ticket."""
    ticket = state.get("ticket") or {}
    if "customer_id" not in ticket or state.get("route") == "answer":
        return {}  # nobody to remember, or only a "thanks"
    ns, ticket_id = profile_ns(ticket["customer_id"]), ticket.get("id")
    last = runtime.store.get(ns, "last_issue")
    if last and ticket_id and last.value.get("ticket") == ticket_id:
        return {}  # "What about the other one?" says less than the first question
    question = [m for m in state["messages"] if m.type == "human"][-1]
    note = {"value": as_note(text_of(question)), "ticket": ticket_id}
    runtime.store.put(ns, "last_issue", note)
    return {}


def without_memory(state: AtlasState, error: NodeError) -> Command[Literal["__end__"]]:
    """`remember` failed. The customer has the answer already."""
    log.error("%s failed", error.node, exc_info=error.error)
    return Command(goto=END)


def derive_sources(state: AtlasState) -> list[str]:
    """Chapter 17: the parent-to-subgraph input adapter. `AtlasState` has no
    native "sources" concept, so pull the list from `ticket` - the same
    free-form, per-request dict `approval_gate`/`refund` already read
    ticket-scoped fields from."""
    ticket = state.get("ticket") or {}
    return ticket.get("sources", [])


def summarize_findings(findings: list[dict]) -> AIMessage:
    """Chapter 17: the subgraph-to-parent output adapter - fold N findings
    (each a result or a partial-failure error) into one message for the
    transcript."""
    lines = [
        f"- {f['source']}: {f['result']}"
        if "result" in f
        else f"- {f['source']}: unavailable ({f['error']})"
        for f in findings
    ]
    return AIMessage("Research findings:\n" + "\n".join(lines))


def research(state: AtlasState) -> dict:
    """Adapt Atlas state to the research subgraph and back. `research_graph`
    is the Chapter 17 map-reduce pipeline - `plan` -> `Send`-fanned
    `research_worker`s -> `meet` - independently testable and internally
    parallel. Defined, not mounted: see the module docstring."""
    out = research_graph.invoke({"sources": derive_sources(state)})
    return {"messages": [summarize_findings(out["findings"])]}


def _make_builder(
    triage_node: Callable[[AtlasState], dict],
    resolve_node: Callable[[AtlasState], dict] = answer,
    served: bool = False,
) -> StateGraph:
    """Chapter 17, "Mounting the resolve agent": the wiring shared by the
    module-level `builder` below and every graph `build_graph` constructs -
    the same Chapter 6-14 topology, parameterized on the "triage" callable
    and on `resolve_node`, the callable in the answering position (the
    model-free `answer` by default). Chapter 21's replay fixture reuses it
    with a scripted triage. Chapter 23 adds `served`: True mounts the
    fail-closed approval gate and refund the Agent Server build uses, which
    take the approver from the run's authenticated identity; False (every
    in-process build) keeps the payload's `by`."""
    b = StateGraph(AtlasState)
    # Chapter 13: memory on both sides of the turn - recall before triage,
    # remember after answer. Neither is worth losing an answer over.
    b.add_node("recall", recall)
    b.add_node("remember", remember, error_handler=without_memory)
    b.add_node(
        "triage",
        triage_node,
        # Chapter 4, "What does it try again?": triage makes the first live
        # model call in the graph, and a model call is a read - safe to
        # retry, and previously not retried at all. NOTE the absent
        # retry_on: the default predicate (langgraph.types.default_retry_on)
        # retries a provider rate-limit error and declines to retry a
        # ValueError. Naming retry_on=(ConnectionError,) here would REPLACE
        # that judgement with a whitelist of one, and a 429 arrives as
        # anthropic.RateLimitError, which is not a ConnectionError.
        retry_policy=RetryPolicy(max_attempts=3),
        # Chapter 10: a model that stays busy hands the customer to a person.
        error_handler=hand_over,
    )
    b.add_node(
        "retrieve",
        retrieve,
        # First look at durable execution (full treatment: Chapter 10). Safe
        # here because retrieve is a read; do not add a retry_policy to a
        # side-effecting node without the discipline Chapter 10 covers. No
        # retry_on=(ConnectionError,), which Chapter 4's table warns about:
        # the default predicate also retries a knowledge-base 5xx and a
        # provider SDK error, which that whitelist of one would decline.
        retry_policy=RetryPolicy(max_attempts=3),
        error_handler=hand_over,  # Chapter 10: a search that stays busy
    )
    # Chapter 17: Resolve goes here, and `answer` stands in for it when there's no model
    b.add_node("answer", resolve_node, error_handler=unfinished)
    b.add_node("escalate", escalate)
    # Chapter 11: the approval gate - no retry_policy, no side effect. It
    # only interrupts and routes; retrying a suspended interrupt is not the
    # same kind of retry Chapter 10 earned for refund.
    b.add_node("approval_gate", make_approval_gate(served))
    b.add_node(
        "refund",
        make_authorized_refund(served),
        # Chapter 10: safe now that refund is idempotent (earns the retry
        # Chapter 4 held back on side-effecting nodes). error_handler runs once
        # the retry policy stops - retries exhausted, or an exception retry_on
        # does not cover - and compensates by routing to escalate.
        retry_policy=RetryPolicy(max_attempts=3, retry_on=(RefundError,)),
        error_handler=refund_failed,
    )
    b.add_edge(START, "recall")
    b.add_edge("recall", "triage")
    # Chapter 11: triage's "refund" route now lands on the approval gate, not
    # on refund directly - the gate decides whether refund ever runs.
    # ALLOWED_ROUTES and route_from_triage are unchanged; only the physical
    # destination for the "refund" route moves behind the gate.
    b.add_conditional_edges(
        "triage",
        route_from_triage,
        {
            "answer": "answer",
            "retrieve": "retrieve",
            "escalate": "escalate",
            "refund": "approval_gate",
        },
    )
    b.add_conditional_edges("retrieve", route_after_retrieve)  # cycle + exit
    b.add_edge("answer", "remember")
    b.add_edge("remember", END)
    b.add_edge("escalate", END)
    b.add_edge("refund", END)
    # approval_gate has no static outgoing edge - it always returns a
    # Command with goto="refund" or goto="escalate", the same
    # dynamic-routing shape triage_with_command uses above. Its
    # Command[Literal["refund", "escalate"]] return type is the only place
    # the graph learns those destinations, so get_graph() draws them.
    return b


def build_graph(
    model: ChatModel | None = None,
    resolve_node: Callable[[AtlasState], dict] | None = None,
) -> Pregel:
    """Chapter 17 adds `resolve_node`: the callable mounted as "answer"
    (`atlas/resolve.py`'s `make_resolve_node` builds one); None keeps the
    model-free `answer`. Chapter 21, "Testing non-determinism: replaying a
    checkpoint", gives `model=` its use: the model is a parameter, the way
    `create_agent` already takes one, instead of the module-level `classify`
    every node closes over. `model=None` reconstructs the exact same graph
    as the module-level `graph` below (the real, `create_agent`-backed
    `classify`); passing Chapter 1's `atlas.breaks.ScriptedModel` swaps ONLY
    the triage step's decision source - `triage_node` below reads the
    scripted model's next response directly, the same one-call-per-turn
    contract `ScriptedModel` already provides - so a replay fixture can force
    a specific route deterministically, with zero real model calls, without
    touching `builder`/`graph` any other test or CI depends on."""
    if model is None:
        triage_node = triage
    else:

        def triage_node(state: AtlasState) -> dict:
            ai = model.invoke(trim_history(state["messages"], BUDGET.history))
            text = text_of(ai)  # content may be blocks: thinking, then text
            route = text if text in ALLOWED_ROUTES else "escalate"
            return {
                "route": route,
                "retrieve_attempts": 0,
                "error": None,
                "retrieved": Overwrite([]),
                "approval": None,
                "refund_done": False,
            }

    return _make_builder(
        triage_node, resolve_node=resolve_node or answer
    ).compile(checkpointer=InMemorySaver(), store=InMemoryStore())


builder = _make_builder(triage)

# Chapter 9: compiled onto a checkpointer, so every superstep is saved. The
# dev/test default - RAM-backed, gone on restart, but the right tool for
# tests: it exercises the real checkpointing path with no external service.
#
# Chapter 13 configures the store BESIDE the checkpointer, not instead of it:
# they do different jobs (in-thread state vs cross-thread facts). Passing it
# here is what makes `runtime.store` non-None inside `recall`/`remember`;
# `graph.store` is the same instance (atlas/run.py and atlas/reflect.py use it).
graph = builder.compile(checkpointer=InMemorySaver(), store=InMemoryStore())

DB_URI = "postgresql://atlas:atlas@localhost:5432/atlas"


async def run_durable(message: str, config: dict, db_uri: str = DB_URI) -> AtlasState:
    """The production seam from "Swap to a durable backend": compile this
    same `builder` onto `AsyncPostgresSaver` instead of `InMemorySaver`, so
    checkpoints outlive the process. The Postgres instance is a seeded local
    service in the companion repo - see README.md for how to point `db_uri`
    at it; no cloud account is needed.

    `AsyncPostgresSaver.from_conn_string` is an async context manager, so the
    compiled graph (and its checkpointer connection) only lives for the
    duration of this call - a real deployment keeps that context open for
    the life of the process instead of opening and closing it per call."""
    # Imported HERE, not at module scope. atlas/memory.py's build_prod_store
    # already does this for the same class of dependency, and graph.py was
    # the odd one out. The cost of the module-level version was concrete:
    # importing atlas.graph required psycopg's binary extra even on paths
    # that never touch Postgres, so `langgraph dev` - the Docker-free server
    # this book points readers at - could not load the graph at all. It
    # failed with `no pq wrapper available`, which is precisely the import
    # failure Chapter 9 warns about two paragraphs before it prints this
    # function. A production-only dependency should not be a hard
    # requirement for loading the module.
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(db_uri) as checkpointer:
        durable_graph = builder.compile(
            checkpointer=checkpointer, store=InMemoryStore()
        )
        return await durable_graph.ainvoke(
            {"messages": [{"role": "user", "content": message}]},
            config,
        )
