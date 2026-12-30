"""Chapter 25: one job, with LangGraph and without, on the same bad days.

Each program is a process of its own (`tests/both_ways_program.py`), and "killed" means
that it ended without a chance to clean up. The tests need a Postgres database, whose
tables they clear."""

import os
import subprocess
import sys

import pytest

psycopg = pytest.importorskip("psycopg")

from langgraph.checkpoint.postgres import PostgresSaver

from atlas import job_graph, job_plain
from tests.both_ways_program import SERVICE

DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="needs ATLAS_POSTGRES_TEST_DSN")
KILLED = 9


@pytest.fixture
def db():
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS jobs, calls, paid")
        db.execute(job_plain.TABLE)
        db.execute(SERVICE)
        with PostgresSaver.from_conn_string(DSN) as saver:
            saver.setup()
        db.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
        yield db
        db.execute("DROP TABLE jobs, calls, paid")


def go(*args: str, program: str = "both_ways_program") -> subprocess.Popen:
    line = [sys.executable, "-m", f"tests.{program}", DSN, *args]
    return subprocess.Popen(line, stdout=subprocess.PIPE, text=True)


def run(*args: str) -> tuple[int, str]:
    program = go(*args)
    out = program.communicate(timeout=120)[0]
    return program.returncode, out.strip()


def calls(db, what: str) -> int:
    return db.execute("SELECT count(*) FROM calls WHERE what = %s", [what]).fetchone()[
        0
    ]


def paid(db) -> int:
    return db.execute("SELECT coalesce(sum(amount), 0) FROM paid").fetchone()[0]


def record(db, way: str, name: str) -> dict:
    if way == "plain":
        found = db.execute("SELECT record FROM jobs WHERE id = %s", [name])
        return found.fetchone()[0]
    with PostgresSaver.from_conn_string(DSN) as saver:
        graph = job_graph.build(lambda words: {}, lambda name, wants: "", saver)
        saved = graph.get_state(job_graph.on(name)).values
    return {**saved, **saved.get("said", {})}


both = pytest.mark.parametrize("way", ["plain", "graph"])


@both
def test_the_good_day(db, way):
    assert run(way, "start", "t1") == (0, "True")
    assert paid(db) == 0
    assert run(way, "yes", "t1") == (0, "True")  # another program, later
    assert (paid(db), calls(db, "read")) == (20, 1)
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


@both
def test_a_no_pays_nothing(db, way):
    run(way, "start", "t1")
    assert run(way, "no", "t1") == (0, "True")
    assert (paid(db), calls(db, "pay")) == (0, 0)
    assert record(db, way, "t1")["reply"] == "Not approved."


@both
def test_killed_while_the_model_reads(db, way):
    assert run(way, "start", "t1", "reading")[0] == KILLED
    run(way, "pick_up", "-")
    assert calls(db, "read") == 2  # that step is done again
    assert run(way, "yes", "t1") == (0, "True")
    assert paid(db) == 20


@both
def test_killed_after_the_payment(db, way):
    run(way, "start", "t1")
    assert run(way, "yes", "t1", "paid")[0] == KILLED
    run(way, "pick_up", "-")
    assert (calls(db, "pay"), paid(db)) == (2, 20)  # asked twice, paid once
    assert calls(db, "read") == 1
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


@both
def test_a_yes_and_a_no_at_once(db, way):
    run(way, "start", "t1")
    two = [go(way, said, "t1", "slow") for said in ("yes", "no")]
    said = [program.communicate(timeout=120)[0].strip() for program in two]
    assert sorted(said) == ["False", "True"]
    assert record(db, way, "t1")["by"] == ["yes", "no"][said.index("True")]
    assert paid(db) == (20 if said[0] == "True" else 0)


@both
def test_she_writes_again_while_it_waits(db, way):
    run(way, "start", "t1")
    assert run(way, "start", "t1") == (0, "False")
    assert run(way, "yes", "t1") == (0, "True")
    assert (paid(db), calls(db, "read")) == (20, 1)


@both
def test_two_programs_pick_up_at_once(db, way):
    run(way, "start", "t1")
    run(way, "yes", "t1", "paid")
    two = [go(way, "pick_up", "-", "slow") for _ in range(2)]
    assert [program.wait(timeout=120) for program in two] == [0, 0]
    assert paid(db) == 20
    assert calls(db, "pay") == 2  # one from the dead program, and one more


# --- LangGraph with nothing added ------------------------------------------------


def test_alone_it_takes_a_yes_and_a_no(db):
    """Both programs act on their answer: the money goes out, and one of them says that
    it wasn't approved. It's a race, so there are three tries. The first one did it each
    time that I ran this."""
    for name in ("t1", "t2", "t3"):
        db.execute("DELETE FROM calls WHERE what = 'ready'")
        run("bare", "start", name)
        two = [go("bare", said, name, "slow") for said in ("yes", "no")]
        said = [program.communicate(timeout=120)[0].strip() for program in two]
        assert "False" not in said  # nobody is refused
        if said == ["$20 is on its way.", "Not approved."]:
            return
    raise AssertionError(said)


def test_alone_a_second_message_starts_the_job_again(db):
    run("bare", "start", "t1")
    run("bare", "start", "t1")
    assert calls(db, "read") == 2


# --- Then the job grows ----------------------------------------------------------


@pytest.mark.parametrize("way, looked_up", [("plain", 6), ("graph", 4)])
def test_three_lookups_at_once(db, way, looked_up):
    """Killed during the third. LangGraph kept the two that were done."""
    program = "three_lookups_program"
    assert go(way, "die", program=program).wait(timeout=120) == KILLED
    assert go(way, program=program).wait(timeout=120) == 0
    assert db.execute("SELECT count(*) FROM calls").fetchone()[0] == looked_up


class Renamed(job_graph.StateGraph):
    """The next release calls the step "approve"."""

    def add_node(self, name, step):
        return super().add_node({"ask": "approve"}.get(name, name), step)

    def add_edge(self, a, b):
        new = {"ask": "approve"}
        return super().add_edge(new.get(a, a), new.get(b, b))


@both
def test_the_place_where_it_waits_gets_a_new_name(db, way, monkeypatch):
    """Neither version goes on with the job, and neither raises. The colleague is told
    that nothing is waiting, and the next look for dead jobs passes over it."""
    run(way, "start", "t1")
    if way == "plain":
        steps = job_plain.the_steps(lambda words: {}, lambda name, wants: "paid")
        db.execute("UPDATE jobs SET place = 'approve'")  # what the other release wrote
        assert not job_plain.answer(db, "t1", True, "Kim", steps)
        job_plain.pick_up(db, steps)
    else:
        monkeypatch.setattr(job_graph, "StateGraph", Renamed)
        with PostgresSaver.from_conn_string(DSN) as saver:
            graph = job_graph.build(lambda w: {}, lambda n, w: "paid", saver)
            assert not job_graph.answer(graph, db, "t1", True, "Kim")
            job_graph.pick_up(graph, db)
    assert "reply" not in record(db, way, "t1")
