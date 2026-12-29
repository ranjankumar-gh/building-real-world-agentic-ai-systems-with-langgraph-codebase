"""Atlas as Chapter 10 runs it: Chapter 9's graph, with a refund that's safe to repeat.

See Chapter 10, "Durable Execution, Long-Running Workflows, and State Migration".
The refund service and the refund's name are in atlas/effects.py. The finished agent,
in atlas/graph.py, puts Chapter 11's approval in front of this refund.

What this module adds to atlas/graph_triage.py:

- a refund step, tried up to three times under one name;
- a way out for a step that has failed for good: `hand_over` for the steps that only
  read, and `refund_unsure` for the one that pays;
- `question`, which says with every message which ticket it's about, or that there's
  none, so that the last question's ticket can't be refunded by mistake;
- `carry_on`, which counts how often a run has been carried on from one save, and
  `give_up`, which ends it after the last try and says what's known about a refund.

Importing this module needs no API key. The tests put a scripted choice in Triage.
"""

import logging
from collections.abc import MutableMapping
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Overwrite, RetryPolicy

from atlas import graph_branching
from atlas.effects import (
    RefundError,
    RefundRefused,
    charge_refund,
    find_refund,
    idempotency_key,
    receipt_text,
)
from atlas.graph_branching import answer, route_after_retrieve
from atlas.graph_saved import standing
from atlas.helpers import search_kb
from atlas.queries import next_search
from atlas.triage import classify

log = logging.getLogger(__name__)

ALLOWED_ROUTES = ("answer", "retrieve", "escalate", "refund")


class AtlasState(graph_branching.AtlasState):
    refund_done: bool  # new in this chapter: read it with a default


def question(text: str, ticket: dict | None = None) -> dict:
    """One customer message, with the ticket it's about. It says None out loud,
    because a field that's left out keeps the last question's value."""
    return {"messages": [HumanMessage(text)], "ticket": ticket}


def triage(state: AtlasState) -> dict:
    proposed = classify(state["messages"]).route
    route = proposed if proposed in ALLOWED_ROUTES else "escalate"
    if route == "refund" and not state.get("ticket"):
        route = "escalate"  # nothing to refund, so a person sorts it out
    return {
        "route": route,
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),
        "refund_done": False,
    }


def route_from_triage(
    state: AtlasState,
) -> Literal["answer", "retrieve", "escalate", "refund"]:
    return state["route"]


def retrieve(state: AtlasState) -> dict:
    """Chapter 6's step without its `except`: the retry policy sees the error now,
    and `hand_over` deals with it once the tries are used up."""
    done = state["retrieve_attempts"]
    query = next_search(state["messages"], done) or ""
    return {
        "retrieved": search_kb([HumanMessage(query)]),
        "retrieve_attempts": done + 1,
    }


def escalate(state: AtlasState) -> dict:
    """Marks the ticket and keeps the rest of it: whoever picks it up needs its ID.
    If no step has answered the customer yet, it does."""
    update: dict = {"ticket": {**(state.get("ticket") or {}), "status": "escalated"}}
    if not isinstance(state["messages"][-1], AIMessage):
        update["messages"] = [AIMessage("I'm passing you to a person.")]
    return update


def refund(state: AtlasState) -> dict:
    ticket = state["ticket"]
    key = idempotency_key(ticket["id"])  # the same on every try
    receipt = charge_refund(key, ticket["id"], ticket["amount"])
    return {"messages": [AIMessage(receipt)], "refund_done": True}


def hand_over(state: AtlasState, error: NodeError) -> Command[Literal["escalate"]]:
    """For a step that only reads: nothing was changed, so say sorry and pass it on."""
    log.error("%s failed for good", error.node, exc_info=error.error)
    sorry = "Sorry, I can't answer that right now, so I'm passing you to a person."
    return Command(
        update={"error": f"{error.node} failed", "messages": [AIMessage(sorry)]},
        goto="escalate",
    )


UNSURE = "I couldn't confirm your refund. It may have been made, so a person will check."
MAYBE = (  # the same, for somebody who may not have asked for a refund
    "Sorry, I couldn't finish this. I also can't tell whether a refund was made on "
    "your ticket, so I'm passing you to a person who will check."
)


def look_up(ticket: dict) -> str | None:
    """The receipt, if the service can show one for this ticket and this amount. A
    receipt for another amount is an earlier refund. Looking changes nothing. It
    raises whatever the service's client raises."""
    if not {"id", "amount"} <= ticket.keys():
        return None  # no refund could have been made from this ticket
    found = find_refund(idempotency_key(ticket["id"]))
    return found if found == receipt_text(ticket["id"], ticket["amount"]) else None


def receipt_for(ticket: dict) -> str | None:
    """`look_up`, for a caller that says the same thing when the look fails as when it
    finds nothing. The stand-in raises only `RefundError`, and a real client raises
    more, so every failure is caught: this runs where nothing else would catch it."""
    try:
        return look_up(ticket)
    except Exception:
        log.exception("couldn't look up the refund")
        return None  # still nobody knows


def refund_unsure(
    state: AtlasState, error: NodeError
) -> Command[Literal["escalate", "__end__"]]:
    key = idempotency_key(state["ticket"]["id"])
    log.error("%s: no receipt", key, exc_info=error.error)
    note, sorry = "may or may not have been paid", UNSURE
    if isinstance(error.error, RefundRefused):
        note, sorry = "was refused", "I can't make that refund, so a person will help."
    elif receipt := receipt_for(state["ticket"]):  # paid, and the replies were lost
        done = {"messages": [AIMessage(receipt)], "refund_done": True}
        return Command(update=done, goto=END)
    return Command(
        update={"error": f"{key} {note}", "messages": [AIMessage(sorry)]},
        goto="escalate",
    )


builder = StateGraph(AtlasState)
three_tries = RetryPolicy(max_attempts=3)
builder.add_node("triage", triage, retry_policy=three_tries, error_handler=hand_over)
builder.add_node(
    "retrieve", retrieve, retry_policy=three_tries, error_handler=hand_over
)
builder.add_node("answer", answer)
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


def refunding_atlas(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    return builder.compile(checkpointer=checkpointer)


def give_up(atlas: CompiledStateGraph, config: dict, step: str) -> None:
    """End a run that keeps dying in one step, and tell the customer what's known. The
    save is written as if Escalate had made it (or the refund step, if the service has
    a receipt), so the run is finished and the step won't run again.

    Any other step may be waiting only because the save after a refund was lost, so the
    look is made for each. A receipt may also be last week's, and then the customer has
    asked something else, so outside the refund step a person gets it all the same."""
    ticket = atlas.get_state(config).values.get("ticket") or {}
    sorry = "Sorry, I couldn't finish this, so I'm passing you to a person."
    if step == "refund":
        if receipt := receipt_for(ticket):
            done = {"messages": [AIMessage(receipt)], "refund_done": True}
            atlas.update_state(config, done, as_node="refund")
            return
        sorry = UNSURE
    else:
        try:
            if receipt := look_up(ticket):
                sorry = f"{receipt} {sorry}"
        except Exception:  # any failure: this must end with somebody told
            log.exception("couldn't look up the refund")
            sorry = MAYBE
    left = {
        "error": f"stuck in {step}, which may have acted",
        "messages": [AIMessage(sorry)],
        "ticket": {**ticket, "status": "escalated"},
    }
    atlas.update_state(config, left, as_node="escalate")


def carry_on(
    atlas: CompiledStateGraph,
    config: dict,
    tries: MutableMapping,
    limit: int = 3,
    **options: Any,
) -> str:
    """Carry on a run whose program died, at most `limit` times from one save.
    `tries` has to outlive the program too: a table, say, and not a dict.
    `options` go to the run. The finished Atlas needs its `context`."""
    stopped = atlas.get_state(config)
    if standing(stopped) != "unfinished":
        return standing(stopped)
    save = stopped.config["configurable"]["checkpoint_id"]
    tries[save] = tries.get(save, 0) + 1  # written before the try, not after
    if tries[save] > limit:
        give_up(atlas, config, stopped.tasks[0].name)
        return "stuck"
    atlas.invoke(None, config, durability="sync", **options)
    return standing(atlas.get_state(config))
