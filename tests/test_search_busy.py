"""Chapter 7: a search that hears "too many requests" waits and tries again.
Chapter 4 shows that LangGraph's default policy wouldn't."""

import httpx
import pytest
from langgraph.graph import START, StateGraph
from langgraph.types import RetryPolicy, default_retry_on

from atlas import graph_branching as branching
from atlas import tools
from atlas.tools import KnowledgeBaseBusy, search_kb


def _refusal(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://kb.example.invalid/search")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("refused", request=request, response=response)


def _backend(monkeypatch: pytest.MonkeyPatch, status: int, failures: int) -> list:
    calls = []

    def _find(query: str) -> str:
        calls.append(query)
        if len(calls) <= failures:
            raise _refusal(status)
        return "Refunds are available within 30 days of purchase."

    monkeypatch.setattr(tools, "_find_article", _find)
    return calls


def _search_step():
    """Chapter 6's Retrieve, with its three tries and no waiting."""
    parts = StateGraph(branching.AtlasState)
    policy = RetryPolicy(max_attempts=3, initial_interval=0.01, jitter=False)
    parts.add_node("retrieve", branching.retrieve, retry_policy=policy)
    parts.add_edge(START, "retrieve")
    return parts.compile()


QUESTION = {"messages": [("user", "What's the refund window?")], "retrieve_attempts": 0}


def test_the_default_policy_gives_up_on_the_error_and_not_on_ours() -> None:
    assert default_retry_on(_refusal(429)) is False
    assert default_retry_on(KnowledgeBaseBusy()) is True


def test_a_busy_search_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _backend(monkeypatch, 429, failures=2)
    result = _search_step().invoke(QUESTION)
    assert len(calls) == 3
    assert "30 days" in result["retrieved"][0]["text"]


def test_a_search_that_stays_busy_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the third try nobody hands the customer over. Chapter 10's error
    handler is the way to do that."""
    calls = _backend(monkeypatch, 429, failures=9)
    with pytest.raises(KnowledgeBaseBusy):
        _search_step().invoke(QUESTION)
    assert len(calls) == 3


def test_other_refusals_pass_through_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _backend(monkeypatch, 404, failures=9)
    with pytest.raises(httpx.HTTPStatusError):
        search_kb.invoke({"query": "refund window"})
    assert len(calls) == 1
