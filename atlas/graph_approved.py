"""Atlas as Chapter 11 runs it: Chapter 10's graph, with a person asked first.

See Chapter 11, "Human-in-the-Loop". The finished agent, in atlas/graph.py, uses the
same `approval_gate`. Chapter 23 wraps it there, to check who is answering and to keep
the decision in an audit log.

What this module adds to atlas/graph_refund.py:

- `approval_gate`, a step that asks a person and does nothing else. Its answers are
  checked against a schema before they're saved, so a wrong one can be sent again;
- `approval` in the state, the record of who decided what, and when;
- `decide`, the way in for an answer. It names the question it answers, and an answer
  that comes too late counts as a no;
- `hear`, the way in for a customer's message. While a person is deciding, the message
  goes onto the slip, and the person is asked again.

`decide` works for Resolve's pauses too (atlas/resolve_guarded.py). `hear` doesn't.

Importing this module needs no API key. The tests put a scripted choice in Triage.
"""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, RetryPolicy, interrupt
from typing_extensions import TypedDict

from atlas import graph_refund
from atlas.effects import RefundError
from atlas.graph_branching import answer, route_after_retrieve
from atlas.graph_refund import (
    escalate,
    hand_over,
    question,
    refund,
    refund_unsure,
    retrieve,
)
from atlas.graph_saved import standing


class AtlasState(graph_refund.AtlasState):
    approval: dict | None  # who decided the refund, and when: read it with a default


# --- The question, and the answers it takes --------------------------------------


class Signed(TypedDict, total=False):
    by: str | None  # a claim, until Chapter 23 checks it
    shown: dict | None  # what the approver saw, sent back. Chapter 23 insists on it


class Approve(Signed):
    type: Literal["approve"]


class Edit(Signed):
    type: Literal["edit"]
    amount: float


class Reject(Signed, total=False):
    type: Literal["reject"]
    reason: str


def slip(state: AtlasState) -> dict:
    """What the person sees. The facts come from the ticket, not from the model."""
    ticket = state["ticket"]
    wrote = [m.text for m in state["messages"] if isinstance(m, HumanMessage)]
    return {
        "action": "issue_refund",
        "ticket_id": ticket["id"],
        "customer_id": ticket.get("customer_id"),
        "amount": ticket["amount"],
        "customer_wrote": wrote[-3:],  # a customer's words, and not a fact
    }


def approval_gate(state: AtlasState) -> Command[Literal["refund", "escalate"]]:
    # The run stops here. When the answer comes, this step starts again from the top.
    said = interrupt(slip(state), response_schema=Approve | Edit | Reject)
    ticket = state["ticket"]
    record = {
        "decision": said["type"],
        "by": said.get("by"),
        "at": datetime.now(UTC).isoformat(),
        "shown": said.get("shown"),
    }
    if said["type"] == "approve":
        return Command(update={"approval": record}, goto="refund")
    if said["type"] == "reject":
        why = f"refund rejected: {said.get('reason', '')}"
    elif 0 < said["amount"] <= ticket["amount"]:  # an edit is checked like any input
        changed = {**ticket, "amount": said["amount"]}
        return Command(update={"approval": record, "ticket": changed}, goto="refund")
    else:
        why = f"edited amount {said['amount']} out of policy"
    return Command(update={"approval": record, "error": why}, goto="escalate")


def triage(state: AtlasState) -> dict:
    """Chapter 10's Triage. The last question's approval doesn't cover this one."""
    return {**graph_refund.triage(state), "approval": None}


def route_from_triage(
    state: AtlasState,
) -> Literal["answer", "retrieve", "escalate", "approval_gate"]:
    return "approval_gate" if state["route"] == "refund" else state["route"]


builder = StateGraph(AtlasState)
three_tries = RetryPolicy(max_attempts=3)
builder.add_node("triage", triage, retry_policy=three_tries, error_handler=hand_over)
builder.add_node(
    "retrieve", retrieve, retry_policy=three_tries, error_handler=hand_over
)
builder.add_node("answer", answer)
builder.add_node("approval_gate", approval_gate)
builder.add_node(
    "refund",
    refund,
    retry_policy=RetryPolicy(max_attempts=3, retry_on=RefundError),
    error_handler=refund_unsure,
)
builder.add_node("escalate", escalate)

builder.add_edge(START, "triage")
builder.add_conditional_edges("triage", route_from_triage)
builder.add_conditional_edges("retrieve", route_after_retrieve)
builder.add_edge("answer", END)
builder.add_edge("refund", END)
builder.add_edge("escalate", END)


def approving_atlas(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    return builder.compile(checkpointer=checkpointer)


# --- The two ways in while a person is deciding ----------------------------------

TWO_DAYS = timedelta(days=2)
TOO_LATE = {"type": "reject", "reason": "nobody answered in time", "by": "the clock"}


def fits(asked: Interrupt, said: dict) -> bool:
    """Resolve's rule saves an answer before it checks it, and a bad one jams the
    pause. So check its shape first: one decision for each call, of a kind that's
    allowed. The refund's question has a schema, and LangGraph checks that."""
    calls = asked.value.get("review_configs")
    if calls is None:
        return True
    given = said.get("decisions", [])
    return len(given) == len(calls) and all(
        decision.get("type") in call["allowed_decisions"]
        for decision, call in zip(given, calls)
    )


def no_to(asked: Interrupt) -> dict:
    """The answer when nobody gave one, in the shape that this question takes."""
    calls = asked.value.get("review_configs")
    if calls is None:
        return TOO_LATE
    no = {"type": "reject", "message": "Nobody answered in time."}
    return {"decisions": [no for _ in calls]}


def decide(
    atlas: CompiledStateGraph,
    config: dict,
    question_id: str,
    said: dict,
    limit: timedelta = TWO_DAYS,
    **options: Any,
) -> str:
    """Pass one answer to the one question it was given for."""
    now = atlas.get_state(config)
    asked = next((i for i in now.interrupts if i.id == question_id), None)
    if asked is None:
        return "not waiting"  # answered, replaced by a newer question, or never asked
    if not fits(asked, said):
        return "unusable"
    late = datetime.now(UTC) - datetime.fromisoformat(now.created_at) > limit
    resume = {question_id: no_to(asked) if late else said}
    atlas.invoke(Command(resume=resume), config, durability="sync", **options)
    return "expired" if late else standing(atlas.get_state(config))


def hear(
    atlas: CompiledStateGraph, config: dict, text: str, ticket: dict | None = None
) -> dict:
    """One message from the customer. While a person is deciding, it's added to what
    they're looking at, and they're asked again: the old question can't be answered
    any more. It doesn't look for a run whose program died. Chapter 10's `carry_on`
    does, and has to come first."""
    if standing(atlas.get_state(config)) != "paused":
        return atlas.invoke(question(text, ticket), config, durability="sync")
    atlas.update_state(config, {"messages": [HumanMessage(text)]}, as_node="triage")
    return atlas.invoke(None, config, durability="sync")
