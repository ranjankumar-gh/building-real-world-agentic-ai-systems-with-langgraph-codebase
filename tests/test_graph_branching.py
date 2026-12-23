"""Chapter 6: the branch, the limited way back, and what LangGraph does when a
choice names a step that isn't there. No network, no API key, no model."""

import logging
import operator
from collections.abc import Callable, Iterator
from typing import Annotated, Literal, TypedDict

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.managed import RemainingSteps
from langgraph.types import Command, RetryPolicy

from atlas import graph_branching as module
from atlas.graph_branching import MAX_RETRIEVE_ATTEMPTS, builder, graph
from atlas.queries import next_search, searches
from atlas.tools import KnowledgeBaseUnavailable

FAST = RetryPolicy(max_attempts=3, initial_interval=0.01, jitter=False)


def _ask(*said: str) -> dict:
    return {"messages": [("user", text) for text in said]}


def _steps(question: dict, compiled=graph, config: dict | None = None) -> list[str]:
    chunks = compiled.stream(question, config, stream_mode="updates")
    return [name for chunk in chunks for name in chunk]


# --- Atlas: the routes the chapter's table prints


@pytest.mark.parametrize(
    ("said", "steps"),
    [
        (["What's the refund window?"], ["triage", "retrieve", "answer"]),
        (["Thanks, that's all"], ["triage", "answer"]),
        (["I want to speak to somebody"], ["triage", "escalate"]),
        (
            ["How do I reset my password?"],
            ["triage", "retrieve", "retrieve", "answer"],
        ),
        (
            ["I'd like a refund", "What's the window?"],
            ["triage", *["retrieve"] * 3, "answer"],
        ),
        (
            ["Do you sell submarines?"],
            ["triage", "retrieve", "retrieve", "escalate"],
        ),
        (
            ["Hello there, Atlas", "Do you have submarines?"],
            ["triage", *["retrieve"] * 3, "escalate"],
        ),
    ],
)
def test_the_route_each_question_takes(said: list[str], steps: list[str]) -> None:
    assert _steps(_ask(*said)) == steps


@pytest.mark.parametrize(
    "earlier", ["What's the refund window?", "How do I reset my password?"]
)
def test_a_new_subject_is_not_answered_from_the_last_one(earlier: str) -> None:
    """The third search borrows the message before only when the newest one has
    a single main word. Otherwise the old subject finds the old article."""
    atlas = builder.compile(checkpointer=InMemorySaver())
    atlas.invoke(_ask(earlier), THREAD)

    steps = _steps(_ask("Do you sell submarines?"), atlas, THREAD)
    assert steps == ["triage", "retrieve", "retrieve", "escalate"]
    assert atlas.get_state(THREAD).values["retrieved"] == []


def test_a_one_word_change_of_subject_still_finds_the_old_article() -> None:
    """A known weak spot, stated in the chapter."""
    result = graph.invoke(_ask("What's the refund window?", "Submarines?"))
    assert "Refunds are available" in result["messages"][-1].content


def test_no_search_is_sent_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []

    def _empty(messages: list) -> list:
        sent.append(messages[-1].content)
        return []

    monkeypatch.setattr(module, "search_kb", _empty)
    graph.invoke(_ask("I'd like a refund", "What's the window?"))

    assert sent == ["What's the window?", "window", "refund window"]


def test_a_question_with_no_other_wording_gets_one_search() -> None:
    assert searches([HumanMessage("Submarines?")]) == ["Submarines?"]
    assert next_search([HumanMessage("Submarines?")], 1) is None
    assert searches([]) == []


@pytest.mark.parametrize("word", ["lookup_order", "", "RETRIEVE ", "Let me check."])
def test_a_word_off_the_list_goes_to_a_person(
    monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    monkeypatch.setattr(module, "classify", lambda messages: word)
    assert _steps(_ask("hi")) == ["triage", "escalate"]


def test_a_broken_search_goes_to_a_person_at_the_first_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step catches the error, so its retry policy never sees one."""
    calls = []

    def _down(messages: list) -> list:
        calls.append(1)
        raise KnowledgeBaseUnavailable("search is down")

    monkeypatch.setattr(module, "search_kb", _down)
    result = graph.invoke(_ask("What's the refund window?"))

    assert len(calls) == 1
    assert result["error"] == "search is down"
    assert result["ticket"] == {"status": "escalated"}


def test_the_longest_run_is_five_steps_and_needs_a_limit_of_six() -> None:
    longest = _ask("Hello there, Atlas", "Do you have submarines?")

    assert len(_steps(longest, config={"recursion_limit": 6})) == 5
    with pytest.raises(GraphRecursionError):
        graph.invoke(longest, {"recursion_limit": 5})


# --- What a missing reset does to the second question


def _without(*keys: str):
    """Atlas on an in-memory saver, with some of Triage's resets left out."""

    def triage(state: module.AtlasState) -> dict:
        return {k: v for k, v in module.triage(state).items() if k not in keys}

    parts = StateGraph(module.AtlasState)
    parts.add_node("triage", triage)
    parts.add_node("retrieve", module.retrieve)
    parts.add_node("answer", module.answer)
    parts.add_node("escalate", module.escalate)
    parts.add_edge(START, "triage")
    parts.add_conditional_edges("triage", module.route_from_triage)
    parts.add_conditional_edges("retrieve", module.route_after_retrieve)
    return parts.compile(checkpointer=InMemorySaver())


THREAD = {"configurable": {"thread_id": "one conversation"}}
START_VALUES = {"retrieve_attempts": 0, "error": None}


def test_without_the_count_reset_the_second_question_has_no_searches_left() -> None:
    atlas = _without("retrieve_attempts")
    atlas.invoke({**_ask("Hello", "Do you have submarines?"), **START_VALUES}, THREAD)

    # Retrieve still runs once, with nothing left to ask, and finds nothing.
    steps = _steps(_ask("How do I reset my password?"), atlas, THREAD)
    assert steps == ["triage", "retrieve", "escalate"]


def test_without_the_error_reset_a_repaired_search_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _down(messages: list) -> list:
        raise KnowledgeBaseUnavailable("search is down")

    atlas = _without("error")
    with monkeypatch.context() as patch:
        patch.setattr(module, "search_kb", _down)
        atlas.invoke({**_ask("What's the refund window?"), **START_VALUES}, THREAD)

    steps = _steps(_ask("What's the refund window?"), atlas, THREAD)
    assert steps == ["triage", "retrieve", "escalate"]


def test_without_emptying_the_passages_the_old_ones_answer() -> None:
    atlas = _without("retrieved")
    atlas.invoke({**_ask("What's the refund window?"), **START_VALUES}, THREAD)

    result = atlas.invoke(_ask("Do you sell submarines?"), THREAD)
    assert "Refunds are available" in result["messages"][-1].content


def test_with_the_resets_each_question_starts_clean() -> None:
    atlas = builder.compile(checkpointer=InMemorySaver())
    atlas.invoke(_ask("Hello", "Do you have submarines?"), THREAD)

    steps = _steps(_ask("How do I reset my password?"), atlas, THREAD)
    assert steps == ["triage", "retrieve", "retrieve", "answer"]


# --- A choice that names a step that isn't there


class Log(TypedDict):
    log: Annotated[list, operator.add]


def _branch(router: Callable, policy: RetryPolicy | None = None) -> StateGraph:
    parts = StateGraph(Log)
    parts.add_node("first", lambda state: {"log": ["first"]}, retry_policy=policy)
    parts.add_node("second", lambda state: {"log": ["second"]})
    parts.add_edge(START, "first")
    parts.add_conditional_edges("first", router)
    return parts


@pytest.mark.parametrize("word", ["lookup_order", "second ", "Second", ""])
def test_an_undeclared_choice_that_names_nothing_ends_the_run_as_a_success(
    word: str, caplog: pytest.LogCaptureFixture
) -> None:
    compiled = _branch(lambda state: word).compile()  # no complaint here

    with caplog.at_level(logging.WARNING, logger="langgraph"):
        assert compiled.invoke({"log": []}) == {"log": ["first"]}
    assert "unknown channel" in caplog.text


def test_declaring_a_step_that_does_not_exist_is_refused_at_compile() -> None:
    def choose(state: Log) -> Literal["second", "secnod"]:
        return "second"

    with pytest.raises(ValueError, match="unknown target"):
        _branch(choose).compile()


def test_a_declared_choice_that_leaves_its_list_stops_the_run() -> None:
    def choose(state: Log) -> Literal["second"]:
        return "lookup_order"

    with pytest.raises(KeyError):
        _branch(choose).compile().invoke({"log": []})


def _jump(target: str, declared: object, static: bool = False):
    def first(state: Log):
        return Command(update={"log": ["first"]}, goto=target)

    first.__annotations__["return"] = declared
    parts = StateGraph(Log)
    parts.add_node("first", first)
    parts.add_node("second", lambda state: {"log": ["second"]})
    parts.add_node("third", lambda state: {"log": ["third"]})
    parts.add_edge(START, "first")
    if static:
        parts.add_edge("first", "third")
    return parts.compile()


def test_a_command_to_nowhere_is_ignored_even_when_its_targets_are_declared() -> None:
    declared = Command[Literal["second"]]
    assert _jump("lookup_order", declared).invoke({"log": []}) == {"log": ["first"]}


def test_a_command_does_not_replace_a_fixed_edge_out_of_the_same_node() -> None:
    result = _jump("second", Command[Literal["second"]], static=True).invoke({"log": []})
    assert sorted(result["log"]) == ["first", "second", "third"]


class Odd(Exception):
    """An error LangGraph has never seen, so its default policy retries it."""


@pytest.mark.parametrize(
    ("error", "runs"),
    [
        (ConnectionError, 3),
        (Odd, 3),
        (KeyError, 1),
        (ValueError, 1),
        (TypeError, 1),
        (RuntimeError, 1),
    ],
)
def test_a_choice_that_raises_a_retried_error_repeats_the_node_before_it(
    error: type[Exception], runs: int
) -> None:
    ran = []

    def first(state: Log) -> dict:
        ran.append(1)
        return {"log": ["first"]}

    def choose(state: Log) -> str:
        raise error("the choice broke")

    parts = StateGraph(Log)
    parts.add_node("first", first, retry_policy=FAST)
    parts.add_edge(START, "first")
    parts.add_conditional_edges("first", choose, [END])
    with pytest.raises(error):
        parts.compile().invoke({"log": []})
    assert len(ran) == runs


def test_a_write_to_an_undeclared_field_is_dropped_in_silence() -> None:
    parts = StateGraph(Log)
    parts.add_node("first", lambda state: {"log": ["first"], "attempts": 1})
    parts.add_edge(START, "first")
    assert parts.compile().invoke({"log": []}) == {"log": ["first"]}


# --- The step limit


@tool
def ping() -> str:
    """Answers at once."""
    return "pong"


def _restless_agent(calls: list):
    """An agent whose scripted model asks for a tool on every turn."""

    class Restless(GenericFakeChatModel):
        def bind_tools(self, *args: object, **kwargs: object) -> "Restless":
            return self

    def replies() -> Iterator[AIMessage]:
        while True:
            calls.append(1)
            call = {"name": "ping", "args": {}, "id": str(len(calls))}
            yield AIMessage(content="", tool_calls=[call])

    agent = create_agent(Restless(messages=replies()), [ping])
    assert agent.config["recursion_limit"] == 9_999
    return agent


def _run_inside(step: object) -> None:
    parts = StateGraph(MessagesState)
    parts.add_node("ask", step)
    parts.add_edge(START, "ask")
    parts.compile().invoke(_ask("go"), {"recursion_limit": 10})


def test_an_agent_called_inside_a_step_keeps_its_own_limit() -> None:
    """The outer run allows 10 rounds. The agent runs to its own limit of 31."""
    calls = []
    agent = _restless_agent(calls).with_config(recursion_limit=31)

    with pytest.raises(GraphRecursionError, match="limit of 31"):
        _run_inside(lambda state: agent.invoke(state))
    assert len(calls) == 16


def test_an_agent_added_as_the_node_keeps_to_the_outer_limit() -> None:
    calls = []
    with pytest.raises(GraphRecursionError, match="limit of 10 "):
        _run_inside(_restless_agent(calls))
    assert len(calls) == 5


def test_an_agent_called_with_the_config_keeps_to_the_outer_limit() -> None:
    calls = []
    agent = _restless_agent(calls)

    def ask(state: MessagesState, config: RunnableConfig) -> dict:
        return agent.invoke(state, config)

    with pytest.raises(GraphRecursionError, match="limit of 10 "):
        _run_inside(ask)
    assert len(calls) == 5


@pytest.mark.parametrize(("left", "leaves"), [(2, True), (1, False)])
def test_a_graph_can_leave_while_two_steps_are_left(left: int, leaves: bool) -> None:
    class Counted(TypedDict):
        log: Annotated[list, operator.add]
        left: RemainingSteps

    def choose(state: Counted) -> Literal["work", "wrap_up"]:
        return "wrap_up" if state["left"] <= left else "work"

    parts = StateGraph(Counted)
    parts.add_node("work", lambda state: {"log": ["work"]})
    parts.add_node("wrap_up", lambda state: {"log": ["wrap_up"]})
    parts.add_edge(START, "work")
    parts.add_conditional_edges("work", choose)

    if not leaves:
        with pytest.raises(GraphRecursionError):
            parts.compile().invoke({"log": []}, {"recursion_limit": 10})
        return
    result = parts.compile().invoke({"log": []}, {"recursion_limit": 10})
    assert result["log"][-1] == "wrap_up"


def test_the_reply_is_the_assistants() -> None:
    assert isinstance(graph.invoke(_ask("Thanks!"))["messages"][-1], AIMessage)
    assert MAX_RETRIEVE_ATTEMPTS == 3
