"""Chapter 3: atlas/graph_sketch.py - node SHAPES obey the state-transition
discipline (read state, return a delta, decide nothing about what runs next).
No StateGraph exists yet; that is Chapter 4.

Chapter 7 fills in `classify` for real (atlas.triage), so `triage` here no
longer propagates a NotImplementedError when called unmocked. `retrieve`
reaches the same chapter's knowledge-base tool through `atlas.helpers`."""

from copy import deepcopy

import pytest
from langchain_core.messages import HumanMessage

from atlas import graph_sketch
from atlas.graph_sketch import (
    AtlasState,
    answer,
    escalate,
    retrieve,
    route_from_triage,
    triage,
)


def _state(**overrides) -> AtlasState:
    base: AtlasState = {"messages": [], "ticket": None, "retrieved": [], "route": ""}
    base.update(overrides)
    return base


def test_escalate_returns_a_delta_only_and_does_not_touch_the_input_state():
    state = _state(ticket=None)

    delta = escalate(state)

    assert delta == {"ticket": {"status": "escalated"}}
    assert state["ticket"] is None  # escalate did not mutate what it read


def test_route_from_triage_reads_the_route_key_and_decides_nothing_else():
    for route in ("answer", "retrieve", "escalate"):
        assert route_from_triage(_state(route=route)) == route


@pytest.mark.parametrize("node", [triage, retrieve, answer])
def test_the_other_nodes_do_not_touch_the_input_state_either(node, monkeypatch):
    """`retrieve` and `answer` run their real helpers; only `classify`, which
    would call a live model, is replaced."""
    monkeypatch.setattr(graph_sketch, "classify", lambda messages: "retrieve")
    state = _state(
        messages=[HumanMessage("what is the refund window?")],
        ticket={"id": "T-1001"},
        retrieved=[{"id": "kb-1", "text": "Refunds within 30 days.", "score": 1.0}],
        route="answer",
    )
    before = deepcopy(state)

    delta = node(state)

    assert delta  # it did its work...
    assert state == before  # ...and left what it read alone


def test_triage_calls_classify_and_wraps_its_result_in_a_delta(monkeypatch):
    monkeypatch.setattr(graph_sketch, "classify", lambda messages: "retrieve")

    delta = triage(_state(messages=["hi"]))

    assert delta == {"route": "retrieve"}


def test_retrieve_calls_search_kb_and_wraps_its_result_in_a_delta(monkeypatch):
    monkeypatch.setattr(graph_sketch, "search_kb", lambda messages: ["hit-1"])

    delta = retrieve(_state(messages=["hi"]))

    assert delta == {"retrieved": ["hit-1"]}


def test_answer_calls_compose_answer_and_wraps_its_result_in_a_delta(monkeypatch):
    monkeypatch.setattr(
        graph_sketch, "compose_answer", lambda messages, retrieved: "reply"
    )

    delta = answer(_state(messages=["hi"], retrieved=["hit-1"]))

    assert delta == {"messages": ["reply"]}


def test_retrieve_returns_a_retrieved_delta_from_the_real_knowledge_base():
    """classify went real in Chapter 7 (see atlas/triage.py); `search_kb` is
    now the adapter onto that chapter's tool, so the whiteboard's retrieve
    node returns a real delta instead of raising."""
    delta = retrieve(_state(messages=[HumanMessage("what is the refund window?")]))

    assert delta["retrieved"]
    assert "30 days" in delta["retrieved"][0]["text"]
