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
from pathlib import Path
from typing import Any

import langsmith as ls
import psycopg
import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore
from psycopg_pool import ConnectionPool
from typing_extensions import TypedDict

from atlas import serve
from atlas.live import NOT_DONE, WAITING, NotTheirs
from atlas.memory import load_wishes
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
def copy() -> Iterator[Callable[..., Program]]:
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

    def begin(**given: Any) -> Program:
        used.append(warm.pop(0) if warm else Program())
        while len(warm) + len(used) < 3:
            warm.append(Program())  # they start side by side
        assert used[-1].do("become", given) == "ready"
        return used[-1]

    yield begin
    for one in used:
        one.kill() if one.p.poll() is not None or one.killed else warm.append(one)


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
        next_one = copy(says=["DIE"])
        next_one.tell("pick_up")
        next_one.p.wait(30)
    time.sleep(0.5)
    last = copy(says=["DIE"])
    last.do("pick_up")
    assert "passing you to a person" in last.end(chat)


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


def test_a_pause_from_before_a_new_step_goes_through_it(copy):
    old, new = copy(), copy(change="one more step")
    chat, question = old.paused()
    assert new.do("answer", chat, question, YES) == "finished"
    assert new.end(chat) == PAID


def test_an_old_copy_drops_a_field_it_doesnt_know(copy):
    """Two small graphs, because Atlas has no new field to show it with."""

    class Old(TypedDict, total=False):
        text: str

    class New(Old, total=False):
        glass: str

    def version(shape: type, saver: PostgresSaver, does: dict) -> Any:
        b = StateGraph(shape)
        b.add_node("step", lambda state: does)
        b.add_edge(START, "step")
        b.add_edge("step", END)
        return b.compile(checkpointer=saver)

    with PostgresSaver.from_conn_string(DSN) as saver:
        new = version(New, saver, {"glass": "museum"})
        old = version(Old, saver, {"text": "from the old one"})
        new.invoke({"text": "hello"}, on("chat"))
        assert new.get_state(on("chat")).values["glass"] == "museum"
        old.invoke({"text": "hello again"}, on("chat"))
        assert "glass" not in new.get_state(on("chat")).values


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
    monkeypatch.setattr(serve, "read_quiet", lambda atlas: 1 / 0)
    here = Copy(finished_atlas(scripted()), pool, sent.append)
    here.tick()
    here.tick()
    assert len(sent) == 1
    assert "longest wait" not in sent[0]  # that number came in
    assert sent[0].count("No number came in") == 6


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


