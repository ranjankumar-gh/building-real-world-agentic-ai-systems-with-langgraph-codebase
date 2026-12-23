"""Chapter 4: the straight-line graph, and what LangGraph does when a rule for
steps is broken. No network, no API key, no model."""

import asyncio
import operator
import threading
from collections.abc import Callable
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from atlas.graph import retrieve_async
from atlas.graph_linear import AtlasState, answer, graph, retrieve, triage
from atlas.state import AtlasState as FinishedState

QUESTION = {"messages": [("user", "What's the refund window?")]}
STEPS = {"triage": triage, "retrieve": retrieve, "answer": answer}
EDGES = [
    (START, "triage"),
    ("triage", "retrieve"),
    ("retrieve", "answer"),
    ("answer", END),
]
FAST = RetryPolicy(max_attempts=3, initial_interval=0.01, jitter=False)


def _build(edges: list[tuple[str, str]], steps: dict = STEPS) -> StateGraph:
    builder = StateGraph(AtlasState)
    for name, step in steps.items():
        builder.add_node(name, step)
    for source, target in edges:
        builder.add_edge(source, target)
    return builder


def _steps_run(compiled) -> list[str]:
    chunks = compiled.stream(QUESTION, stream_mode="updates")
    return [name for chunk in chunks for name in chunk]


# --- One run of Atlas


def test_each_step_hands_back_one_field() -> None:
    chunks = list(graph.stream(QUESTION, stream_mode="updates"))

    assert [list(c) for c in chunks] == [["triage"], ["retrieve"], ["answer"]]
    assert chunks[0]["triage"] == {"route": "retrieve"}
    assert list(chunks[1]["retrieve"]) == ["retrieved"]
    assert len(chunks[1]["retrieve"]["retrieved"]) == 1
    assert list(chunks[2]["answer"]) == ["messages"]


def test_the_reply_joins_the_conversation_as_the_assistants() -> None:
    result = graph.invoke(QUESTION)

    first, last = result["messages"]
    assert isinstance(first, HumanMessage)
    assert isinstance(last, AIMessage)
    assert "Refunds are available within 30 days of purchase." in last.content


def test_a_field_nobody_wrote_is_missing_from_the_result() -> None:
    assert set(graph.invoke(QUESTION)) == {"messages", "route", "retrieved"}


def test_a_bare_string_is_filed_as_the_customers() -> None:
    steps = {**STEPS, "answer": lambda state: {"messages": ["30 days"]}}

    result = _build(EDGES, steps).compile().invoke(QUESTION)

    assert isinstance(result["messages"][-1], HumanMessage)


# --- What compile() finds, and what it doesn't


def test_an_edge_to_an_unknown_node_does_not_compile() -> None:
    with pytest.raises(ValueError, match="unknown node"):
        _build([*EDGES[:1], ("triage", "retreive"), *EDGES[2:]]).compile()


def test_a_graph_with_no_way_in_does_not_compile() -> None:
    with pytest.raises(ValueError, match="entrypoint"):
        _build(EDGES[1:]).compile()


def test_a_node_no_edge_leads_to_never_runs_and_nothing_says_so() -> None:
    compiled = _build([EDGES[0], ("triage", "answer"), EDGES[3]]).compile()

    # `answer` needs `retrieved`, which the forgotten step would have written.
    state = {**QUESTION, "retrieved": []}
    ran = [n for c in compiled.stream(state, stream_mode="updates") for n in c]
    assert ran == ["triage", "answer"]


def test_without_an_edge_to_the_end_the_run_stops_after_the_last_node() -> None:
    assert _steps_run(_build(EDGES[:-1]).compile()) == list(STEPS)


# --- Where a step runs


class Seen(TypedDict):
    thread: int


def _one_step(step: Callable, policy: RetryPolicy | None = None):
    builder = StateGraph(Seen)
    builder.add_node("step", step, retry_policy=policy)
    builder.add_edge(START, "step")
    return builder.compile()


def _plain(state: Seen) -> dict:
    return {"thread": threading.get_ident()}


async def _labelled_async(state: Seen) -> dict:
    return {"thread": threading.get_ident()}


def test_a_plain_step_goes_to_a_worker_only_in_an_asynchronous_run() -> None:
    here = threading.get_ident()
    compiled = _one_step(_plain)

    assert compiled.invoke({"thread": 0})["thread"] == here
    assert asyncio.run(compiled.ainvoke({"thread": 0}))["thread"] != here


def test_an_async_step_runs_on_the_event_loop_itself() -> None:
    compiled = _one_step(_labelled_async)

    result = asyncio.run(compiled.ainvoke({"thread": 0}))
    assert result["thread"] == threading.get_ident()


def test_a_graph_with_an_async_step_needs_ainvoke() -> None:
    builder = StateGraph(FinishedState)  # the state retrieve_async is written for
    builder.add_node("retrieve", retrieve_async)
    builder.add_edge(START, "retrieve")
    compiled = builder.compile()

    with pytest.raises(TypeError):
        compiled.invoke(QUESTION)
    result = asyncio.run(compiled.ainvoke(QUESTION))
    assert len(result["retrieved"]) == 1


# --- What is tried again, and what a failed try leaves behind


def test_with_no_policy_the_first_failure_ends_the_run() -> None:
    calls = []

    def fails(state: Seen) -> dict:
        calls.append(1)
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        _one_step(fails).invoke({"thread": 0})
    assert len(calls) == 1


class Shared(TypedDict):
    found: list
    word: str
    log: Annotated[list, operator.add]


def test_only_the_failed_step_repeats_and_its_list_edits_stay() -> None:
    """The edit in place is what the chapter warns about: an addition to a
    list survives the tries that failed. A replaced string doesn't reach the
    final state, although the later tries see it."""
    calls = {"steady": 0, "shaky": 0}
    words = []

    def steady(state: Shared) -> dict:
        calls["steady"] += 1
        return {"log": ["steady"]}

    def shaky(state: Shared) -> dict:
        calls["shaky"] += 1
        state["found"].append("half an answer")
        state["word"] += "x"
        words.append(state["word"])
        if calls["shaky"] < 3:
            raise ConnectionError("down")
        return {"log": ["shaky"]}

    builder = StateGraph(Shared)
    builder.add_node("steady", steady)
    builder.add_node("shaky", shaky, retry_policy=FAST)
    builder.add_edge(START, "steady")
    builder.add_edge(START, "shaky")
    result = builder.compile().invoke({"found": [], "word": "", "log": []})

    assert calls == {"steady": 1, "shaky": 3}
    assert result["found"] == ["half an answer"] * 3
    assert words == ["x", "xx", "xxx"]
    assert result["word"] == ""
