"""Atlas as Chapter 4 runs it: a straight path from Triage to Retrieve to Answer.

See Chapter 4, "StateGraph, Nodes, and Edges". atlas/graph.py holds the
finished agent, which has grown branches, memory, and an approval gate since;
this module keeps the first graph, small enough to read whole. It runs with no
API key: `python -m atlas.graph_linear`.

Three things differ from the Chapter 3 sketch (atlas/graph_sketch.py):
`messages` carries a rule that adds instead of replacing, `triage` is a
stand-in that always chooses the search (Chapter 7 gives it a model), and
`answer` labels its reply as the assistant's.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import RetryPolicy

from atlas.helpers import compose_answer, search_kb


class AtlasState(TypedDict):
    messages: Annotated[list, add_messages]  # adds; the other fields replace
    ticket: dict | None
    retrieved: list
    route: str


def triage(state: AtlasState) -> dict:
    return {"route": "retrieve"}  # nothing reads it until Chapter 6


def retrieve(state: AtlasState) -> dict:
    return {"retrieved": search_kb(state["messages"])}


def answer(state: AtlasState) -> dict:
    # A bare string would be filed as a HumanMessage: the customer's own words.
    reply = compose_answer(state["messages"], state["retrieved"])
    return {"messages": [AIMessage(content=reply)]}


builder = StateGraph(AtlasState)
builder.add_node("triage", triage, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("retrieve", retrieve, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("answer", answer)

builder.add_edge(START, "triage")
builder.add_edge("triage", "retrieve")
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", END)

graph = builder.compile()


if __name__ == "__main__":
    question = {"messages": [("user", "What's the refund window?")]}
    for chunk in graph.stream(question, stream_mode="updates"):
        print(chunk)
