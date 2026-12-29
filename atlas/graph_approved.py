"""Atlas as Chapter 11 runs it: Chapter 10's graph, with a person asked first.

See Chapter 11, "Human-in-the-Loop". The finished agent, in atlas/graph.py, uses the
same `approval_gate`. Chapter 23 wraps it there, to check who is answering and to keep
the decision in an audit log.

What this module adds to atlas/graph_refund.py:

- `approval_gate`, a step that asks a person and does nothing else. Its answers are
  checked against a schema before they're saved, so a wrong one can be sent again. Its
  own check of a changed amount is for a program that answers the graph directly;
- `approval` in the state, the record of who decided what, and when;
- `decide`, the way in for an answer. It names the question it answers, an answer that
  comes too late counts as a no, and one that can't be used leaves the question open;
- `hear`, the way in for a customer's message. While a person is deciding, the message
  goes onto the slip, and the person is asked again.

Both work for Resolve's pauses inside the finished graph (atlas/resolve.py). Pass them
its `context`. With Resolve on its own (atlas/resolve_guarded.py), only `decide` does.

Importing this module needs no API key. The tests put a scripted choice in Triage.
"""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, RetryPolicy, interrupt
from pydantic import TypeAdapter, ValidationError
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
from atlas.middleware import same_job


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


ANSWERS = TypeAdapter(Approve | Edit | Reject)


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


NOT_APPROVED = (  # true for a no, for silence, and for a change that isn't allowed
    "This refund wasn't approved, so I haven't made it. I'm passing you to a person."
)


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
    told = [AIMessage(NOT_APPROVED)]
    left = {"approval": record, "error": why, "messages": told}
    return Command(update=left, goto="escalate")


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

THREE_DAYS = timedelta(days=3)
TOO_LATE = {"type": "reject", "reason": "nobody answered in time", "by": "the clock"}


def usable(decision: Any, call: dict, allowed: list[str]) -> bool:
    """One of a reviewer's decisions, about one of Resolve's calls."""
    if not isinstance(decision, dict) or decision.get("type") not in allowed:
        return False
    if decision["type"] != "edit":
        return True
    edit = decision.get("edited_action")
    whole = isinstance(edit, dict) and isinstance(edit.get("args"), dict)
    return whole and "name" in edit and same_job(call, edit)


def fits(asked: Interrupt, said: Any) -> bool:
    """Can this answer be used? If it can't, the question stays open, and the person
    can try again. Resolve's rule saves an answer before it checks it, and a bad one
    jams the pause, so nothing that could do that gets past here."""
    calls = asked.value.get("action_requests")
    if calls is None:  # the refund
        try:
            answer = ANSWERS.validate_python(said, strict=True)
        except ValidationError:
            return False
        return answer["type"] != "edit" or 0 < answer["amount"] <= asked.value["amount"]
    given = said.get("decisions") if isinstance(said, dict) else None
    allowed = [config["allowed_decisions"] for config in asked.value["review_configs"]]
    return (
        isinstance(given, list)
        and len(given) == len(calls)
        and all(map(usable, given, calls, allowed))
    )


def no_to(asked: Interrupt) -> dict:
    """The answer when nobody gave one, in the shape that this question takes."""
    calls = asked.value.get("action_requests")
    if calls is None:
        return TOO_LATE
    no = {"type": "reject", "message": "Nobody answered in time."}
    return {"decisions": [no for _ in calls]}


def decide(
    atlas: CompiledStateGraph,
    config: dict,
    question_id: str,
    said: dict,
    limit: timedelta = THREE_DAYS,
    **options: Any,
) -> str:
    """Pass one answer to the one question it was given for."""
    now = atlas.get_state(config)
    asked = next((i for i in now.interrupts if i.id == question_id), None)
    if asked is None:
        return "not waiting"  # answered, replaced by a newer question, or never asked
    late = datetime.now(UTC) - datetime.fromisoformat(now.created_at) > limit
    if not late and not fits(asked, said):
        return "unusable"  # still open, so they can try again
    resume = {question_id: no_to(asked) if late else said}
    atlas.invoke(Command(resume=resume), config, durability="sync", **options)
    return "expired" if late else standing(atlas.get_state(config))


def hear(
    atlas: CompiledStateGraph,
    config: dict,
    text: str,
    ticket: dict | None = None,
    **options: Any,
) -> dict:
    """One message from the customer. While a person is deciding, it's added to what
    they're looking at, and they're asked again: the old question can't be answered
    any more. It doesn't look for a run whose program died. Chapter 10's `carry_on`
    does, and has to come first."""
    if standing(atlas.get_state(config)) != "paused":
        return atlas.invoke(
            question(text, ticket), config, durability="sync", **options
        )
    atlas.update_state(config, {"messages": [HumanMessage(text)]}, as_node="triage")
    return atlas.invoke(None, config, durability="sync", **options)
