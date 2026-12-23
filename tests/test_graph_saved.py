"""Chapter 9: what is saved, when, under whose name, and what stays behind.

Triage's choice is scripted, and so are the model's replies, so these tests say what
LangGraph does and nothing about a real model. The addresses and secrets are invented.
Tests that need a database run only when ATLAS_POSTGRES_TEST_DSN names one."""

import asyncio
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from operator import add
from typing import Annotated, Any, TypedDict

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import RemoveMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.errors import EmptyInputError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from atlas import graph_triage
from atlas.graph_saved import ask_saved, conversation, saved_atlas, standing
from atlas.graph_triage import TriageResult
from atlas.middleware import redact_email
from atlas.resolve_guarded import guarded_resolve
from tests.test_shared_point import call, scripted, unanswered

DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")
requires_postgres = pytest.mark.skipif(not DSN, reason="needs a live Postgres")
ADDRESS = "jane.doe@example.com"
WINDOW = "What's the refund window?"


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    chosen = {"route": "retrieve"}
    monkeypatch.setattr(
        graph_triage, "classify", lambda messages: TriageResult(reason="r", **chosen)
    )
    return chosen


def ask(text: str) -> dict:
    return {"messages": [("user", text)]}


def on(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


# --- A small graph that can be made to die in its second step ------------------


class Log(TypedDict):
    log: Annotated[list, add]


class Line:
    """first, second, third. `second` acts, then dies while `broken` is set."""

    def __init__(self, checkpointer: Any = None) -> None:
        self.did: list[str] = []
        self.broken = True
        builder = StateGraph(Log)
        builder.add_node("first", lambda state: self.step("first"))
        builder.add_node("second", lambda state: self.step("second"))
        builder.add_node("third", lambda state: self.step("third"))
        builder.add_edge(START, "first")
        builder.add_edge("first", "second")
        builder.add_edge("second", "third")
        builder.add_edge("third", END)
        self.saver = checkpointer or InMemorySaver()
        self.graph = builder.compile(checkpointer=self.saver)

    def step(self, name: str) -> dict:
        self.did.append(name)
        if name == "second" and self.broken:
            raise RuntimeError("login failed for password hunter2")
        return {"log": [name]}

    def die(self, config: dict) -> None:
        with pytest.raises(RuntimeError):
            self.graph.invoke({"log": []}, config)
        self.broken = False


def test_carrying_on_repeats_only_the_step_that_did_not_finish() -> None:
    line = Line()
    line.die(on("t"))
    stopped = line.graph.get_state(on("t"))
    assert (stopped.values["log"], stopped.next) == (["first"], ("second",))
    assert standing(stopped) == "unfinished"

    assert line.graph.invoke(None, on("t"))["log"] == ["first", "second", "third"]
    assert line.did == ["first", "second", "second", "third"]  # acted twice
    assert standing(line.graph.get_state(on("t"))) == "finished"


def test_a_new_question_starts_again_and_drops_the_unfinished_one() -> None:
    line = Line()
    line.die(on("t"))
    line.graph.invoke({"log": ["new"]}, on("t"))
    assert line.did == ["first", "second", "first", "second", "third"]


def test_a_finished_neighbour_in_the_same_round_is_not_repeated() -> None:
    did, broken = [], [True]

    def good(state: Log) -> dict:
        did.append("good")
        return {"log": ["good"]}

    def bad(state: Log) -> dict:
        did.append("bad")
        time.sleep(0.2)
        if broken.pop() if broken else False:
            raise RuntimeError("down")
        return {"log": ["bad"]}

    builder = StateGraph(Log)
    builder.add_node("good", good)
    builder.add_node("bad", bad)
    builder.add_edge(START, "good")
    builder.add_edge(START, "bad")
    graph = builder.compile(checkpointer=InMemorySaver())
    with pytest.raises(RuntimeError):
        graph.invoke({"log": []}, on("t"))
    assert sorted(graph.invoke(None, on("t"))["log"]) == ["bad", "good"]
    assert did.count("good") == 1 and did.count("bad") == 2


def test_no_name_is_refused_and_an_unknown_name_has_nothing_to_carry_on() -> None:
    line = Line()
    with pytest.raises(ValueError, match="thread_id"):
        line.graph.invoke({"log": []})
    with pytest.raises(EmptyInputError):
        line.graph.invoke(None, on("never used"))


def test_a_live_run_looks_like_a_dead_one_and_can_be_run_twice() -> None:
    did = []

    def slow(state: Log) -> dict:
        did.append("slow")
        time.sleep(0.5)
        return {"log": ["slow"]}

    builder = StateGraph(Log)
    builder.add_node("slow", slow)
    builder.add_edge(START, "slow")
    graph = builder.compile(checkpointer=InMemorySaver())
    alive = threading.Thread(target=graph.invoke, args=({"log": []}, on("t")))
    alive.start()
    time.sleep(0.2)
    assert standing(graph.get_state(on("t"))) == "unfinished"
    graph.invoke(None, on("t"))
    alive.join()
    assert did == ["slow", "slow"]


def _two_at_once(saver: Any) -> list[str]:
    def slow(state: Log) -> dict:
        question = state["log"][-1]
        time.sleep(0.5 if question == "one?" else 0.1)
        return {"log": [f"answer to {question}"]}

    builder = StateGraph(Log)
    builder.add_node("slow", slow)
    builder.add_edge(START, "slow")
    graph, config = builder.compile(checkpointer=saver), on(str(uuid.uuid4()))
    runs = [
        threading.Thread(target=graph.invoke, args=({"log": [q]}, config))
        for q in ("one?", "two?")
    ]
    for run in runs:
        run.start()
        time.sleep(0.1)
    for run in runs:
        run.join()
    return graph.get_state(config).values["log"]


def test_two_questions_at_once_lose_one_with_no_error() -> None:
    assert _two_at_once(InMemorySaver()) == ["one?", "answer to one?"]


# --- Which conversation --------------------------------------------------------


def test_two_customers_under_one_name_share_a_conversation(route) -> None:
    atlas = saved_atlas(InMemorySaver())
    atlas.invoke(ask(f"I'm {ADDRESS}. {WINDOW}"), on("chat-1"))
    seen_by_ben = atlas.invoke(ask(WINDOW), on("chat-1"))["messages"]
    assert ADDRESS in seen_by_ben[0].content


def test_the_login_is_part_of_the_name(route) -> None:
    atlas = saved_atlas(InMemorySaver())
    atlas.invoke(ask(f"I'm {ADDRESS}. {WINDOW}"), conversation("C-1", "chat-1"))
    ben = atlas.invoke(ask(WINDOW), conversation("C-2", "chat-1"))
    assert ADDRESS not in str(ben["messages"])
    for pair in (("C-1/chat", "1"), ("C-1", "chat/1"), ("", "chat-1"), ("C-1", "")):
        with pytest.raises(ValueError):
            conversation(*pair)


# --- Atlas, asked more than once -----------------------------------------------


def test_what_atlas_clears_for_the_next_question_and_what_it_keeps(route) -> None:
    atlas, config = saved_atlas(InMemorySaver()), conversation("C-1", "chat-1")
    atlas.invoke(ask(WINDOW), config)
    assert len(atlas.get_state(config).values["retrieved"]) == 1

    after = atlas.invoke(ask("Do you sell submarines?"), config)
    assert (after["retrieved"], after["error"]) == ([], None)
    assert after["ticket"] == {"status": "escalated"}

    route["route"] = "answer"
    thanks = atlas.invoke(ask("Thanks, that's all"), config)
    assert thanks["retrieve_attempts"] == 0
    assert thanks["ticket"] == {"status": "escalated"}  # Triage doesn't clear it
    assert len(thanks["messages"]) == 5


def test_a_follow_up_uses_the_message_before(route) -> None:
    atlas, config = saved_atlas(InMemorySaver()), conversation("C-1", "chat-1")
    atlas.invoke(ask("I'd like a refund"), config)
    reply = atlas.invoke(ask("What's the window?"), config)["messages"][-1]
    assert "30 days" in reply.content
    alone = saved_atlas(InMemorySaver()).invoke(ask("What's the window?"), config)
    assert "30 days" not in str(alone["messages"])


def test_five_saves_for_a_three_step_question(route) -> None:
    atlas, config = saved_atlas(InMemorySaver()), conversation("C-1", "chat-1")
    atlas.invoke(ask(WINDOW), config)
    saves = [s.next for s in atlas.get_state_history(config)][::-1]
    assert saves == [("__start__",), ("triage",), ("retrieve",), ("answer",), ()]


# --- A change that broke, in a conversation that lasts -------------------------


class Change:
    """Resolve, with a tool that changes a ticket and loses the reply once."""

    def __init__(self) -> None:
        self.ran: list[str] = []

        @tool
        def set_ticket_status(ticket_id: str, status: str) -> str:
            """Change a ticket's status."""
            self.ran.append(status)
            if len(self.ran) == 1:
                raise ConnectionError("no reply")
            return "changed"

        wants = call("set_ticket_status", ticket_id="T-1001", status="pending")
        self.model = scripted(wants, "Hello again.")
        self.agent = guarded_resolve(self.model, [set_ticket_status], InMemorySaver())
        self.agent.invoke(ask("Please mark it pending"), on("t"))

    def approve(self) -> None:
        yes = Command(resume={"decisions": [{"type": "approve"}]})
        with pytest.raises(ConnectionError):
            self.agent.invoke(yes, on("t"))


def test_paused_then_unfinished() -> None:
    change = Change()
    assert standing(change.agent.get_state(on("t"))) == "paused"
    change.approve()
    assert standing(change.agent.get_state(on("t"))) == "unfinished"


def test_a_question_during_a_pause_drops_the_pause_and_leaves_the_call() -> None:
    change = Change()
    change.agent.invoke(ask("Are you there?"), on("t"))
    snapshot = change.agent.get_state(on("t"))
    assert standing(snapshot) == "finished" and not change.ran
    assert unanswered(change.model.seen[-1]) == {"c1"}


def test_after_a_failed_change_a_question_sends_the_loose_call() -> None:
    change = Change()
    change.approve()
    change.agent.invoke(ask("Another question"), on("t"))
    assert unanswered(change.model.seen[-1]) == {"c1"}


def test_after_a_failed_change_carrying_on_makes_it_again() -> None:
    change = Change()
    change.approve()
    change.agent.invoke(None, on("t"))
    assert change.ran == ["pending", "pending"]


def test_the_saved_conversation_can_be_repaired() -> None:
    change = Change()
    change.approve()
    note = ToolMessage("Nobody knows whether this was done.", tool_call_id="c1")
    change.agent.update_state(on("t"), {"messages": [note]}, as_node="tools")
    change.agent.invoke(ask("Another question"), on("t"))
    assert unanswered(change.model.seen[-1]) == set()
    assert change.ran == ["pending"]


def test_going_back_to_an_earlier_save_repeats_what_came_after_it() -> None:
    line = Line()
    line.broken = False
    line.graph.invoke({"log": []}, on("t"))
    earlier = next(
        s for s in line.graph.get_state_history(on("t")) if s.next == ("second",)
    )
    line.graph.invoke(None, earlier.config)
    assert line.did == ["first", "second", "third", "second", "third"]


# --- What gets saved that you didn't mean to save ------------------------------


def _stored(saver: InMemorySaver) -> str:
    return repr((dict(saver.storage), dict(saver.blobs), dict(saver.writes)))


def test_an_error_and_every_setting_are_saved() -> None:
    line = Line()
    config = on("t")
    config["configurable"] |= {"customer_email": ADDRESS, "api_key": "sk-invented"}
    line.die(config)
    assert "hunter2" in _stored(line.saver)
    kept = line.graph.get_state(on("t")).metadata
    assert (kept["customer_email"], kept["api_key"]) == (ADDRESS, "sk-invented")


def test_run_context_is_not_saved() -> None:
    builder = StateGraph(Log, context_schema=dict)
    builder.add_node("one", lambda state, runtime: {"log": [len(runtime.context)]})
    builder.add_edge(START, "one")
    saver = InMemorySaver()
    graph = builder.compile(checkpointer=saver)
    result = graph.invoke({"log": []}, on("t"), context={"api_key": "sk-invented"})
    assert result["log"] == [1] and "sk-invented" not in _stored(saver)


class Anything(TypedDict):
    value: Any


def _round_trip(value: Any) -> tuple[Any, str]:
    builder = StateGraph(Anything)
    builder.add_node("write", lambda state: {"value": value})
    builder.add_edge(START, "write")
    saver = InMemorySaver()
    graph = builder.compile(checkpointer=saver)
    graph.invoke({"value": None}, on("t"))
    return graph.get_state(on("t")).values["value"], _stored(saver)


def test_what_a_value_comes_back_as() -> None:
    assert _round_trip((1, 2))[0] == [1, 2]
    assert _round_trip({1, 2})[0] == {1, 2}
    with pytest.raises(TypeError, match="not msgpack serializable"):
        _round_trip(threading.Lock())
    client = ChatAnthropic(model="claude-sonnet-5", api_key="sk-invented")
    back, stored = _round_trip(client)
    assert isinstance(back, ChatAnthropic) and "sk-invented" in stored


def test_strict_loading_returns_your_own_types_as_plain_data() -> None:
    strict = {**os.environ, "LANGGRAPH_STRICT_MSGPACK": "true"}
    code = """
from atlas.graph_triage import TriageResult
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
serde = JsonPlusSerializer()
form = TriageResult(reason="r", route="answer")
print(type(serde.loads_typed(serde.dumps_typed(form))).__name__)
"""
    for env, came_back in ((os.environ, "TriageResult"), (strict, "dict")):
        run = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert run.stdout.strip() == came_back


def test_masking_by_a_rule_leaves_the_first_save_and_masking_before_does_not() -> None:
    for text, left in ((f"I'm {ADDRESS}", True), (redact_email(f"I'm {ADDRESS}"), False)):
        saver = InMemorySaver()
        agent = guarded_resolve(scripted("Hello."), checkpointer=saver)
        agent.invoke(ask(text), on("t"))
        assert ADDRESS not in str(agent.get_state(on("t")).values["messages"])
        assert (ADDRESS in _stored(saver)) is left


# --- On a real database --------------------------------------------------------


@pytest.fixture
def postgres() -> Iterator[Any]:
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        yield saver


def _rows_with(text: str, thread_id: str) -> int:
    import psycopg

    found = 0
    with psycopg.connect(DSN) as conn:
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
            query = f"SELECT * FROM {table} WHERE thread_id = %s"  # noqa: S608
            for row in conn.execute(query, (thread_id,)):
                raw = b"|".join(
                    bytes(v) if isinstance(v, bytes | memoryview) else str(v).encode()
                    for v in row
                )
                found += text.encode() in raw
    return found


DIE = """
import os, sys, time
from langgraph.checkpoint.postgres import PostgresSaver
from atlas import graph_triage
from atlas.graph_saved import saved_atlas
dsn, thread, mode, wait = sys.argv[1:]
graph_triage.classify = lambda m: graph_triage.TriageResult(reason="r", route="retrieve")
def die(state):
    time.sleep(float(wait))
    os._exit(9)
graph_triage.builder.nodes["answer"].runnable.func = die
with PostgresSaver.from_conn_string(dsn) as saver:
    saved_atlas(saver).invoke(
        {"messages": [("user", "What's the refund window?")]},
        {"configurable": {"thread_id": thread}}, durability=mode)
"""


@requires_postgres
@pytest.mark.parametrize(
    ("mode", "wait", "steps"),
    [
        ("async", 0.5, ["answer"]),  # the default: saves landed while it worked
        ("async", 0, None),  # the default: how much landed is a race
        ("sync", 0, ["answer"]),
        ("exit", 0.5, []),  # nothing was saved, not even the question
    ],
)
def test_a_killed_process_is_carried_on_by_another(
    postgres, route, mode, wait, steps
) -> None:
    thread = str(uuid.uuid4())
    child = subprocess.run([sys.executable, "-c", DIE, DSN, thread, mode, str(wait)])
    assert child.returncode == 9
    atlas = saved_atlas(postgres)
    if steps == []:
        assert atlas.get_state(on(thread)).values == {}
        return
    chunks = atlas.stream(None, on(thread), stream_mode="updates")
    ran = [name for chunk in chunks for name in chunk]
    assert ran == steps if steps else ran[-1] == "answer"
    assert "30 days" in atlas.get_state(on(thread)).values["messages"][-1].content


@requires_postgres
def test_two_questions_at_once_lose_one_on_postgres_too(postgres) -> None:
    assert _two_at_once(postgres) == ["one?", "answer to one?"]


@requires_postgres
def test_removing_pruning_and_deleting(postgres, route) -> None:
    atlas, thread = saved_atlas(postgres), str(uuid.uuid4())
    atlas.invoke(ask(f"I'm {ADDRESS}. {WINDOW}"), on(thread))
    first = atlas.get_state(on(thread)).values["messages"][0]
    atlas.update_state(on(thread), {"messages": [RemoveMessage(first.id)]})
    assert ADDRESS not in str(atlas.get_state(on(thread)).values["messages"])
    assert _rows_with(ADDRESS, thread) > 1  # the earlier saves
    postgres.prune([thread])
    # One copy left: the stand-in search names a passage after the question.
    assert _rows_with(ADDRESS, thread) == 1
    postgres.delete_thread(thread)
    assert _rows_with(ADDRESS, thread) == 0


class Flip:
    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        return "flip", bytes(b ^ 90 for b in plaintext)

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        return bytes(b ^ 90 for b in ciphertext)


class Mixed(TypedDict):
    note: str
    items: list


@requires_postgres
def test_encryption_misses_plain_text_and_settings(postgres, route) -> None:
    postgres.serde = EncryptedSerializer(Flip())
    builder = StateGraph(Mixed)
    builder.add_node("one", lambda state: {"note": "in-a-note", "items": ["in-a-list"]})
    builder.add_edge(START, "one")
    config = on(str(uuid.uuid4()))
    thread = config["configurable"]["thread_id"]
    config["configurable"]["customer"] = "in-a-setting"
    builder.compile(checkpointer=postgres).invoke({"note": "", "items": []}, config)
    assert _rows_with("in-a-list", thread) == 0
    assert _rows_with("in-a-note", thread) > 0
    assert _rows_with("in-a-setting", thread) > 0

    atlas, thread = saved_atlas(postgres), str(uuid.uuid4())
    atlas.invoke(ask(f"I'm {ADDRESS}. {WINDOW}"), on(thread))
    assert _rows_with(ADDRESS, thread) == 0  # messages are covered


@requires_postgres
def test_ask_saved_remembers_on_a_new_connection(postgres, route) -> None:
    from scripts.setup_checkpointer import use_selector_event_loop

    use_selector_event_loop()
    config = conversation("C-1", str(uuid.uuid4()))
    asyncio.run(ask_saved("I'd like a refund", config, DSN))
    second = asyncio.run(ask_saved("What's the window?", config, DSN))
    assert "30 days" in second["messages"][-1].content
