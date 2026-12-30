"""Chapter 22, "Deployment and Scaling" - atlas/serve.py, with real programs.

Each `copy` is a process of its own (tests/one_copy.py) on one real Postgres, and it's
really killed. The models are scripted, and the refund service is a table.
"""

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import langsmith as ls
import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command, Send, interrupt
from psycopg_pool import ConnectionPool
from typing_extensions import TypedDict

from atlas import reflect, serve
from atlas.live import NOT_DONE, WAITING, NotTheirs
from atlas.memory import load_wishes
from atlas.reflect import read_quiet
from atlas.serve import Copy, NotHere, Tries, lost, open_copy
from tests.one_copy import TABLES
from tests.test_resolve_mounted import finished_atlas, on
from tests.test_shared_point import scripted

DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")
pytestmark = pytest.mark.skipif(not DSN, reason="needs a live Postgres")
TICKET = {"id": "T-1001", "amount": 49.0, "customer_id": "C-7"}
ME, YES = "C-7", {"type": "approve", "by": "lee"}
PAID = "Refund of $49.00 issued for T-1001."
ASKED = "I want a refund"


def rows(ask: str) -> list[tuple]:
    with psycopg.connect(DSN, autocommit=True) as books:
        return books.execute(ask).fetchall()


class Program:
    """One copy, in a process of its own. It takes ten seconds and more to start."""

    def __init__(self) -> None:
        self.p = subprocess.Popen(
            [sys.executable, "-m", "tests.one_copy", DSN],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.killed = False

    def read(self) -> Any:
        line = self.p.stdout.readline()
        return json.loads(line) if line else "dead"

    def tell(self, *command: Any) -> None:
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()

    def do(self, *command: Any) -> Any:
        self.tell(*command)
        while (said := self.read()) == "warm":
            pass
        return said

    def kill(self) -> None:
        self.killed = True
        self.p.kill()
        self.p.wait()
        self.p.stdin.close()
        self.p.stdout.close()

    def end(self, chat: str) -> str:
        return self.do("watch", chat, ME)[-1]

    def paused(self) -> tuple[str, str]:
        chat = self.do("message", None, ME, ASKED, TICKET)
        assert self.end(chat) == WAITING
        return chat, self.do("ask", chat)


warm: list[Program] = []


@pytest.fixture
def copy(request: pytest.FixtureRequest) -> Iterator[Callable[..., Program]]:
    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
    with PostgresStore.from_conn_string(DSN) as store:
        store.setup()
    with psycopg.connect(DSN, autocommit=True) as books:
        for table in TABLES:
            books.execute(table)
        books.execute(
            "TRUNCATE checkpoints, checkpoint_writes, checkpoint_blobs, store, paid, asked"
        )
    used: list[Program] = []
    failed = request.session.testsfailed

    def begin(**given: Any) -> Program:
        used.append(warm.pop(0) if warm else Program())
        while len(warm) + len(used) < 3:
            warm.append(Program())  # they start side by side
        assert used[-1].do("become", given) == "ready"
        return used[-1]

    yield begin
    after_a_failure = request.session.testsfailed > failed  # it may have an answer left
    for one in used:
        gone = one.killed or one.p.poll() is not None
        one.kill() if gone or after_a_failure else warm.append(one)


@pytest.fixture(scope="module", autouse=True)
def none_left() -> Iterator[None]:
    yield
    while warm:
        warm.pop().kill()


@pytest.fixture
def held(tmp_path: Path) -> Iterator[Callable[[], None]]:
    """A file that a scripted model waits for, inside Resolve."""
    file = tmp_path / "hold"
    file.touch()
    yield file
    file.unlink(missing_ok=True)


def there(file: Path) -> None:
    end = time.monotonic() + 30
    while not Path(f"{file}.here").exists():
        assert time.monotonic() < end, "the run never got there"
        time.sleep(0.02)


# --- One conversation, and two copies ----------------------------------------------


def test_a_second_message_on_another_copy_waits_its_turn(copy, held):
    a, b = copy(says=[f"HOLD {held} First."]), copy(says=["Second."])
    chat = a.do("message", None, ME, "Hello", TICKET)
    there(held)
    assert b.do("message", chat, ME, "Me again", None) == "Busy"
    assert b.do("message", chat, "C-9", "Whose is it?", None) == "NotTheirs"
    b.do("pick_up")  # it's running, not dead, so this leaves it alone
    assert b.do("watch", chat, ME) == [NOT_DONE]
    held.unlink()
    assert a.end(chat) == "First."
    assert b.do("message", chat, ME, "Me again", None) == chat
    assert b.end(chat) == "Second."


def test_two_answers_at_once_and_one_counts(copy):
    a, b = copy(), copy()
    chat, question = a.paused()
    a.tell("answer", chat, question, YES)
    b.tell("answer", chat, question, {"type": "reject", "by": "kim"})
    said = sorted([a.read(), b.read()])
    assert said in (["Busy", "finished"], ["finished", "not waiting"])
    assert len(rows("SELECT * FROM paid")) <= 1
    assert b.do("answer", chat, question, YES) == "not waiting"


def test_her_message_while_a_person_decides_goes_onto_the_slip_from_any_copy(copy):
    a, b = copy(), copy()
    chat, question = a.paused()
    assert a.do("answer", chat, question, {"type": "maybe"}) == "unusable"
    assert b.do("message", chat, ME, "It arrived broken", None) == chat
    assert b.end(chat) == WAITING
    assert a.do("answer", chat, question, YES) == "not waiting"
    assert a.do("answer", chat, a.do("ask", chat), YES) == "finished"
    assert b.end(chat) == PAID


def test_a_full_copy_says_so_before_it_takes_the_message(copy, held):
    a = copy(says=[f"HOLD {held} First."], claims=1)
    chat = a.do("message", None, ME, "Hello", TICKET)
    there(held)
    assert a.do("message", None, ME, "Another one", TICKET) == "NotHere"
    held.unlink()
    assert a.end(chat) == "First."


# --- How a copy leaves, and how it dies ----------------------------------------------


def test_a_copy_that_leaves_stops_at_a_save_and_another_one_goes_on(copy, held):
    a, b = copy(says=[f"HOLD {held} First."]), copy(says=["Wrong: asked twice."])
    chat = a.do("message", None, ME, "Never call me", TICKET)
    there(held)
    a.tell("leave", 20)
    time.sleep(0.3)
    held.unlink()
    assert a.read() == []  # nothing needed longer than the limit
    assert a.do("message", None, ME, "Hello", TICKET) == "NotHere"
    assert b.end(chat) == NOT_DONE
    assert b.do("message", chat, ME, "Hello?", None) == "Busy"  # the old run is first
    assert b.end(chat) == "First."  # its reply was saved, so no model was asked again
    wishes = rows("SELECT key FROM store WHERE prefix LIKE '%profile%'")
    assert ("contact_call",) in wishes
    assert rows("SELECT key FROM store WHERE prefix LIKE '%to_read%'") == [(chat,)]


def test_what_the_limit_cut_off_is_picked_up_by_the_clock(copy, held):
    a, b = copy(says=[f"HOLD {held} First."]), copy(says=["Again."])
    chat = a.do("message", None, ME, "Hello", TICKET)
    there(held)
    assert a.do("leave", 0.5) == [chat]
    a.kill()
    time.sleep(0.5)  # until the database has noticed
    assert b.do("tick")[0] == "sent"  # the first report of the day
    assert b.read() is None
    assert b.end(chat) == "Again."


def test_a_program_killed_after_paying_doesnt_pay_twice(copy):
    a, b = copy(dies_after_paying=True), copy()
    chat, question = a.paused()
    assert a.do("answer", chat, question, YES) == "dead"
    time.sleep(0.5)
    assert b.end(chat) == NOT_DONE
    b.do("pick_up")
    assert b.end(chat) == PAID
    assert rows("SELECT count(*) FROM asked") == [(2,)]
    assert rows("SELECT * FROM paid") == [("refund:T-1001", PAID)]


def test_the_tries_are_counted_across_programs(copy):
    first = copy(says=["DIE"])
    chat = first.do("message", None, ME, "Hello", TICKET)
    first.p.wait(30)
    for _ in range(3):
        time.sleep(0.5)
        an_hour_later()
        next_one = copy(says=["DIE"])
        next_one.tell("pick_up")
        next_one.p.wait(30)
    time.sleep(0.5)
    last = copy(says=["DIE"])
    last.do("pick_up")
    assert "passing you to a person" in last.end(chat)


def an_hour_later() -> None:
    rows(
        "UPDATE store SET updated_at = updated_at - interval '1 hour'"
        " WHERE prefix = 'tries' RETURNING 1"
    )


def test_a_run_that_kills_its_copy_doesnt_hold_up_the_others(copy):
    bad = copy(says=["DIE"])
    one = bad.do("message", None, ME, "Hello", TICKET)
    bad.p.wait(30)
    time.sleep(0.5)
    first = copy(says=["DIE"])
    first.tell("pick_up")
    first.p.wait(30)
    other = copy(says=["DIE"])
    two = other.do("message", None, ME, "Hi", TICKET)
    other.p.wait(30)
    time.sleep(0.5)
    b = copy(says=["Here you are.", "And you."])
    b.do("pick_up")
    assert b.end(two) == "Here you are."
    assert b.end(one) == NOT_DONE  # tried a moment ago, so its next try can wait
    an_hour_later()
    b.do("pick_up")
    assert b.end(one) == "And you."


def test_her_messages_dont_hurry_the_next_try(copy):
    a, b = copy(says=["DIE"]), copy(says=["DIE"])
    chat = a.do("message", None, ME, "Hello", TICKET)
    a.p.wait(30)
    time.sleep(0.5)
    b.tell("message", chat, ME, "Hello?", None)  # this starts the first try
    b.p.wait(30)
    time.sleep(0.5)
    c = copy(says=["Here you are."])
    for _ in range(3):
        assert c.do("message", chat, ME, "Hello?", None) == "Busy"
    assert c.end(chat) == NOT_DONE
    an_hour_later()
    assert c.do("message", chat, ME, "Hello?", None) == "Busy"
    assert c.end(chat) == "Here you are."


def test_runs_that_died_together_dont_come_back_together():
    store = InMemoryStore()
    tries = Tries(store)
    for run in "abcdefgh":
        tries[run] = 1
    begun = store.get(("tries",), "a").updated_at.timestamp()
    assert all(tries.too_soon(run, begun + 299) for run in "abcdefgh")
    assert not any(tries.too_soon(run, begun + 601) for run in "abcdefgh")
    at_7 = {tries.too_soon(run, begun + 60 * 7) for run in "abcdefgh"}
    assert at_7 == {True, False}


def grow_old(hours: float) -> None:
    """As if every save had been made that long ago."""
    rows(
        "UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', to_jsonb("
        f"((checkpoint->>'ts')::timestamptz - interval '{hours} hours')::text))"
        " RETURNING 1"
    )


@pytest.mark.parametrize(("hours", "asked"), [(22, 2), (23.5, 1)])
def test_an_old_run_goes_to_a_person_and_isnt_paid_again(copy, hours, asked):
    a, b = copy(dies_after_paying=True), copy()
    chat, question = a.paused()
    assert a.do("answer", chat, question, YES) == "dead"
    time.sleep(0.5)
    grow_old(hours)
    b.do("pick_up")
    said = b.end(chat)
    assert rows("SELECT count(*) FROM asked") == [(asked,)]
    assert PAID in said  # it looked the payment up, or asked for it by name
    assert b.do("stands", chat) == "finished"


def test_an_old_run_without_a_receipt_waits_for_a_person(copy):
    a, b = copy(says=["DIE"]), copy(says=["Again."])
    chat = a.do("message", None, ME, "Hello", TICKET)
    a.p.wait(30)
    time.sleep(0.5)
    grow_old(100)
    assert b.do("message", chat, ME, "Hello?", None) == "Busy"  # the same on this way
    assert "passing you to a person" in b.end(chat)
    assert b.do("waiting") == [[chat, "promised a person"]]


# --- The clock -----------------------------------------------------------------------


def test_the_clock_strikes_once_for_two_copies(copy):
    a, b = copy(), copy()
    a.tell("on_time", "job", 10**9, 2)
    assert a.read() == "struck"
    assert b.do("on_time", "job", 10**9, 0) is False  # it's being done
    assert a.read() is True
    assert b.do("on_time", "job", 10**9, 0) is False  # it's done


def test_a_job_cut_off_by_a_kill_is_done_by_the_next_copy(copy):
    a, b = copy(), copy()
    a.tell("on_time", "job", 10**9, 60)
    assert a.read() == "struck"
    a.kill()
    time.sleep(0.5)
    assert b.do("on_time", "job", 10**9, 0) == "struck"
    assert b.read() is True


def test_a_job_that_kills_three_copies_is_told_to_a_person(copy):
    for _ in range(3):
        assert copy().do("deadly", "job", 10**9) == "dead"
        time.sleep(0.5)
    last = copy()
    said = last.do("deadly", "job", 10**9)
    assert said == ["sent", "The clock's job 'job' failed 3 times. It rests an hour."]
    assert last.read() is False
    assert last.do("deadly", "job", 10**9) is False  # and it's still alive


# --- Two versions at once -------------------------------------------------------------


def test_a_renamed_step_makes_a_waiting_run_look_finished(copy):
    old, new = copy(), copy(change="renamed")
    chat, question = old.paused()
    assert new.do("lost") == [[chat, "approval_gate"]]
    assert old.do("lost") == []
    assert new.do("stands", chat) == "finished"
    assert new.do("waiting") == [[chat, "never answered"]]  # Chapter 20's list has her
    assert new.do("answer", chat, question, YES) == "not waiting"  # and no error
    assert rows("SELECT * FROM paid") == []
    assert old.do("answer", chat, question, YES) == "finished"  # the old one still can
    assert old.end(chat) == PAID


def test_keeping_the_old_name_helps_one_way_only(copy):
    old, new = copy(), copy(change="renamed, and the old name still works")
    chat, question = old.paused()
    assert new.do("answer", chat, question, YES) == "finished"
    assert new.end(chat) == PAID
    chat, _ = new.paused()
    assert old.do("lost") == [[chat, "ask_a_person"]]
    assert old.do("message", chat, ME, "Hello? I want a refund", None) == chat
    assert old.end(chat) == WAITING  # asked a second time, and the first is gone


def test_going_back_loses_a_run_that_stopped_in_a_new_step(copy):
    old, new = copy(), copy(change="one more step, dies there")
    chat, question = new.paused()
    assert new.do("answer", chat, question, YES) == "dead"
    time.sleep(0.5)
    assert old.do("lost") == [[chat, "check"]]
    old.do("pick_up")
    assert old.do("stands", chat) == "finished"
    assert rows("SELECT * FROM paid") == []  # approved, and nobody will pay it
    assert old.do("waiting") == [[chat, "never answered"]]  # Chapter 20's list has her
    again = copy(change="one more step")
    again.do("pick_up")
    assert again.end(chat) == PAID


def test_two_faults_at_once_a_kill_after_paying_and_a_deadly_clock(copy):
    a, b, c = copy(dies_after_paying=True), copy(), copy()
    chat, question = a.paused()
    assert a.do("answer", chat, question, YES) == "dead"
    time.sleep(0.5)
    assert b.do("deadly", "job", 10**9) == "dead"
    time.sleep(0.5)
    c.do("pick_up")
    assert c.end(chat) == PAID
    assert len(rows("SELECT * FROM paid")) == 1


def test_two_faults_at_once_going_back_and_coming_back_too_late(copy):
    old, new = copy(), copy(change="one more step, dies there")
    chat, question = new.paused()
    assert new.do("answer", chat, question, YES) == "dead"
    time.sleep(0.5)
    old.do("pick_up")
    assert old.do("stands", chat) == "finished"
    grow_old(30)
    again = copy(change="one more step")
    again.do("pick_up")
    assert "passing you to a person" in again.end(chat)
    assert rows("SELECT * FROM asked") == []


def test_a_pause_from_before_a_new_step_goes_through_it(copy):
    old, new = copy(), copy(change="one more step")
    chat, question = old.paused()
    assert new.do("answer", chat, question, YES) == "finished"
    assert new.end(chat) == PAID


@pytest.mark.parametrize(
    ("value", "dropped"), [("museum", True), (3, True), (True, True), (["a"], False)]
)
@pytest.mark.parametrize("real", [True, False])
def test_an_old_copy_drops_a_field_it_doesnt_know(copy, value, dropped, real):
    """Two small graphs, because Atlas has no new field to show it with. A list is in a
    table of its own, and in memory nothing is dropped, so try it on the real thing."""

    class Old(TypedDict, total=False):
        text: str

    class New(Old, total=False):
        glass: Any

    def version(shape: type, saver: Any, does: dict) -> Any:
        b = StateGraph(shape)
        b.add_node("step", lambda state: does)
        b.add_edge(START, "step")
        b.add_edge("step", END)
        return b.compile(checkpointer=saver)

    with PostgresSaver.from_conn_string(DSN) as saver:
        saver = saver if real else InMemorySaver()
        new = version(New, saver, {"glass": value})
        old = version(Old, saver, {"text": "from the old one"})
        new.invoke({"text": "hello"}, on("chat"))
        assert new.get_state(on("chat")).values["glass"] == value
        old.invoke({"text": "hello again"}, on("chat"))
        still = "glass" in new.get_state(on("chat")).values
        assert still is not (dropped and real)


def start_over(state: dict) -> dict:
    return {}


@pytest.mark.parametrize("kind", ["join", "send"])
def test_lost_sees_a_step_that_waits_for_several_and_one_that_was_sent(copy, kind):
    def version(name: str, saver: PostgresSaver) -> Any:
        b = StateGraph(MessagesState)
        b.add_node("a", start_over)
        b.add_node("b", start_over)
        b.add_node(name, start_over)
        b.add_edge(START, "a")
        b.add_edge(START, "b")
        if kind == "join":
            b.add_edge(["a", "b"], name)
        else:
            b.add_conditional_edges("a", lambda state: [Send(name, state)], [name])
        return b.compile(checkpointer=saver, interrupt_before=[name])

    with PostgresSaver.from_conn_string(DSN) as saver:
        old, new = version("x", saver), version("y", saver)
        old.invoke({"messages": ["hi"]}, on("chat"))
        assert old.get_state(on("chat")).next == ("x",)
        assert new.get_state(on("chat")).next == ()
        assert lost(old) == []
        assert lost(new) == [("chat", "join:a+b:x" if kind == "join" else "x")]
        old.invoke(None, on("chat"))
        assert lost(new) == []  # it's done, so nobody waits


@pytest.mark.parametrize("kind", ["edge", "send"])
def test_lost_sees_what_comes_after_a_step_while_another_one_waits(copy, kind):
    def version(name: str, saver: PostgresSaver) -> Any:
        b = StateGraph(MessagesState)
        b.add_node("a", start_over)
        b.add_node("b", lambda state: {"messages": [str(interrupt("?"))]})
        b.add_node(name, start_over)
        b.add_edge(START, "a")
        b.add_edge(START, "b")
        if kind == "edge":
            b.add_edge("a", name)
        else:
            b.add_conditional_edges("a", lambda state: [Send(name, state)], [name])
        return b.compile(checkpointer=saver)

    with PostgresSaver.from_conn_string(DSN) as saver:
        old, new = version("x", saver), version("y", saver)
        old.invoke({"messages": ["hi"]}, on("chat"))
        assert lost(old) == []
        assert lost(new) == [("chat", "x")]
        old.invoke(Command(resume="yes"), on("chat"))
        assert lost(new) == []


# --- In this process -------------------------------------------------------------------


@pytest.fixture
def pool(copy) -> Iterator[ConnectionPool]:
    with ConnectionPool(DSN, min_size=1, max_size=3, timeout=2) as claims:
        yield claims


def test_somebody_elses_ticket_is_refused(pool):
    here = Copy(finished_atlas(scripted("Hello.")), pool)
    with pytest.raises(NotTheirs):
        here.message(None, "C-9", ASKED, TICKET)


def test_her_wish_is_kept_whichever_copy_hears_it(pool):
    atlas = finished_atlas(scripted("Hello."))
    here = Copy(atlas, pool)
    here.message(None, ME, "Please don't call me.")
    assert here.leave(10) == []
    assert "call" in " ".join(load_wishes(atlas.store, ME).values())


def test_a_connection_that_breaks_doesnt_fail_a_finished_run(pool):
    here, chats = Copy(finished_atlas(scripted("Hello.")), pool), []

    def cut(config: dict, options: dict) -> None:
        chats.append(config["configurable"]["thread_id"])
        rows(
            "SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory'"
        )

    here.begin(None, ME, cut)
    assert here.leave(10) == []
    assert not serve.finish(1)
    assert chats[0] not in serve.start.__globals__["LIVE"]  # a failed run would stay
    with pytest.raises(NotHere):
        here.message(None, ME, "Hello", TICKET)


def test_an_error_in_one_job_of_the_clock_doesnt_stop_the_rest(pool, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(serve, "read_quiet", lambda atlas, tries: 1 / 0)
    here = Copy(finished_atlas(scripted()), pool, sent.append)
    here.tick()
    here.tick()
    assert len(sent) == 1
    assert "longest wait" not in sent[0]  # that number came in
    assert sent[0].count("No number came in") == 6


def test_three_failures_in_a_row_and_a_job_rests_for_an_hour(pool, monkeypatch):
    sent: list[str] = []
    here, clock = Copy(finished_atlas(scripted()), pool, sent.append), [10.0**9]
    monkeypatch.setattr(here, "now", lambda: clock[0])
    tried: list[int] = []

    def ask(does: Callable = lambda: tried.append(1) or 1 / 0) -> bool | None:
        clock[0] += 60
        try:
            return here.on_time("job", 60, does)
        except ZeroDivisionError:
            return None

    assert [ask() for _ in range(6)] == [None, None, None, False, False, False]
    assert len(sent) == 1
    clock[0] += serve.HOUR
    assert [ask() for _ in range(3)] == [None, False, False]  # once more, and told again
    assert (len(sent), len(tried)) == (2, 4)
    clock[0] += serve.HOUR
    assert ask(lambda: None) is True  # repaired, so it's back to every minute
    assert ask(lambda: None) is True


def test_a_release_can_change_how_often_a_job_runs(pool, monkeypatch):
    here, clock = Copy(finished_atlas(scripted()), pool), [10.0**9]
    monkeypatch.setattr(here, "now", lambda: clock[0])

    def ran(every: int, ticks: int) -> int:
        n = 0
        for _ in range(ticks):
            clock[0] += 60
            n += here.on_time("job", every, lambda: None)
        return n

    assert ran(300, 60) in (12, 13)
    assert ran(900, 60) in (3, 4, 5)  # less often
    assert ran(300, 60) in (12, 13)  # and more often again


def test_the_time_comes_from_the_database(pool, monkeypatch):
    here, right = Copy(finished_atlas(scripted()), pool), time.time()
    monkeypatch.setattr(time, "time", lambda: right + 3 * serve.DAY)
    assert abs(here.now() - right) < 60


def test_a_conversation_that_cant_be_read_is_told_to_a_person(pool, monkeypatch):
    sent: list[str] = []
    atlas = finished_atlas(scripted("Hello."))
    here = Copy(atlas, pool, sent.append)
    chat = here.message(None, ME, "Hello", TICKET)
    assert serve.finish(10) == []
    monkeypatch.setattr(reflect, "reflect", lambda *who: 1 / 0)
    for _ in range(5):
        # a dict of its own each time, as in another program
        read_quiet(atlas, timedelta(0), Tries(atlas.store))
    job = atlas.store.search(("customer", ME, "to_read"))[0]
    assert Tries(atlas.store)[job.value["id"]] == 3
    here.daily()
    assert f"Couldn't be read for notes: {chat}." in sent[0].splitlines()


def test_the_judge_runs_only_when_there_are_traces(pool, monkeypatch):
    asked: list[int] = []
    monkeypatch.setattr(serve, "run_quality_monitor", lambda: asked.append(1))
    monkeypatch.setattr(serve, "install_trace_client", lambda: asked.append(0))
    Copy(finished_atlas(scripted()), pool, str).tick()
    assert asked == []
    monkeypatch.setattr(ls.utils, "tracing_is_enabled", lambda: True)
    Copy(finished_atlas(scripted()), pool, str).tick()
    assert asked == [0, 1]  # the mask comes first


def test_stay_ticks_until_its_told_to_stop(pool, monkeypatch):
    here, stop = Copy(finished_atlas(scripted()), pool, str), threading.Event()
    ticks: list[int] = []
    monkeypatch.setattr(serve, "MINUTE", 0.01)
    monkeypatch.setattr(here, "tick", lambda: (ticks.append(1), stop.set()))
    assert here.stay(stop, 1) == []
    assert ticks == [1]
    assert here.leaving


def test_the_door_closes_while_the_clock_is_at_work(pool, monkeypatch):
    here, stop = Copy(finished_atlas(scripted("Hello.")), pool, str), threading.Event()
    busy, over = threading.Event(), threading.Event()
    monkeypatch.setattr(serve, "MINUTE", 0.01)
    monkeypatch.setattr(here, "pick_up", lambda: (busy.set(), over.wait(20)))
    read: list[int] = []
    monkeypatch.setattr(serve, "read_quiet", lambda atlas, tries: read.append(1))
    life = threading.Thread(target=here.stay, args=(stop, 10))
    life.start()
    assert busy.wait(10)
    stop.set()
    time.sleep(1.5)
    assert here.leaving
    with pytest.raises(NotHere):
        here.message(None, ME, "Hello", TICKET)
    over.set()
    life.join(10)
    assert not life.is_alive()
    assert read == []  # no new job begins once the door is closed


def test_open_copy_puts_the_finished_atlas_on_the_database(copy, monkeypatch):
    monkeypatch.setattr(serve, "build_prod_store", PostgresStore.from_conn_string)
    monkeypatch.delenv("ATLAS_LANGSMITH_KEY", raising=False)
    with open_copy(DSN, runs=2) as here:
        assert isinstance(here.atlas.checkpointer, PostgresSaver)
        assert isinstance(here.atlas.store, PostgresStore)
        with here.claim() as take:
            assert take("a")
            with here.claim() as another:
                assert not another("a")
        assert lost(here.atlas) == []
        assert here.claims.max_size + here.atlas.checkpointer.conn.max_size + 1 == 13


def test_the_tries_dont_need_an_embedding():
    tries = Tries(InMemoryStore())
    assert tries.get("x") == 0
    tries["x"] = tries.get("x") + 1
    assert tries["x"] == 1


