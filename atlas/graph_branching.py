"""Atlas as Chapter 6 runs it: a branch after Triage, and a limited way back.

See Chapter 6, "Conditional Edges and Dynamic Control Flow". atlas/graph.py holds
the finished agent, which has grown memory, refunds, and an approval gate since;
this module keeps the graph as the chapter leaves it. It runs with no API key:
`python -m atlas.graph_branching`.

`classify` is a stand-in that returns a word, as a model would. Chapter 7 gives
Triage a real one. Nothing downstream trusts either.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Overwrite, RetryPolicy

from atlas.helpers import compose_answer, search_kb
from atlas.queries import next_search
from atlas.state import Doc, dedup_by_id
from atlas.tools import KnowledgeBaseUnavailable, text_of

ALLOWED_ROUTES = ("answer", "retrieve", "escalate")
MAX_RETRIEVE_ATTEMPTS = 3


class AtlasState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    retrieved: Annotated[list[Doc], dedup_by_id]
    ticket: dict | None
    route: str
    retrieve_attempts: int  # searches so far; triage resets it, retrieve counts
    error: str | None  # what broke; triage clears it, retrieve records it


def classify(messages: list) -> str:
    """A stand-in for the model: three patterns, and a word for each."""
    text = text_of(messages[-1]).lower()
    if "somebody" in text or "person" in text:
        return "escalate"
    return "answer" if "thank" in text else "retrieve"


def triage(state: AtlasState) -> dict:
    proposed = classify(state["messages"])
    route = proposed if proposed in ALLOWED_ROUTES else "escalate"
    return {
        "route": route,
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),
    }


def route_from_triage(state: AtlasState) -> Literal["answer", "retrieve", "escalate"]:
    return state["route"]


def retrieve(state: AtlasState) -> dict:
    done = state["retrieve_attempts"]
    query = next_search(state["messages"], done) or ""
    try:
        hits = search_kb([HumanMessage(query)])
    except KnowledgeBaseUnavailable as exc:
        return {"error": str(exc)}
    return {"retrieved": hits, "retrieve_attempts": done + 1}


def route_after_retrieve(
    state: AtlasState,
) -> Literal["answer", "retrieve", "escalate"]:
    done = state["retrieve_attempts"]
    if state["error"]:
        return "escalate"  # something broke
    if state["retrieved"]:
        return "answer"  # found it
    if done >= MAX_RETRIEVE_ATTEMPTS:
        return "escalate"  # out of tries
    if next_search(state["messages"], done) is None:
        return "escalate"  # nothing new to try
    return "retrieve"


def answer(state: AtlasState) -> dict:
    if state["route"] == "answer":  # nothing was looked up, so claim nothing
        return {"messages": [AIMessage(content="Glad to help. Anything else?")]}
    reply = compose_answer(state["messages"], state["retrieved"])
    return {"messages": [AIMessage(content=reply)]}


def escalate(state: AtlasState) -> dict:
    return {"ticket": {"status": "escalated"}}


builder = StateGraph(AtlasState)
builder.add_node("triage", triage, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("retrieve", retrieve, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("answer", answer)
builder.add_node("escalate", escalate)

builder.add_edge(START, "triage")
builder.add_conditional_edges("triage", route_from_triage)
builder.add_conditional_edges("retrieve", route_after_retrieve)
builder.add_edge("answer", END)
builder.add_edge("escalate", END)

graph = builder.compile()


if __name__ == "__main__":
    for question in (
        "What's the refund window?",
        "How do I reset my password?",
        "Do you sell submarines?",
    ):
        print(question)
        for chunk in graph.stream(
            {"messages": [("user", question)]},
            {"recursion_limit": 7},
            stream_mode="updates",
        ):
            print("  ", chunk)
