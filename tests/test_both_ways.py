"""Chapter 25: one job, with LangGraph and without, on the same bad days.

Each program is a process of its own (`tests/both_ways_program.py`), and "killed" means
that it ended without a chance to clean up. The tests need a Postgres database, whose
tables they clear."""

import os
import subprocess
import sys
from functools import partial
from threading import Thread, Timer
from time import sleep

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
        db.execute("DROP TABLE IF EXISTS jobs, calls, paid, tries")
        db.execute(job_plain.TABLE)
        db.execute(job_graph.TRIES)
        db.execute(SERVICE)
        with PostgresSaver.from_conn_string(DSN) as saver:
            saver.setup()
        db.execute("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes")
        yield db
        db.execute("DROP TABLE jobs, calls, paid, tries")


def go(*args: str, program: str = "both_ways_program") -> subprocess.Popen:
    line = [sys.executable, "-m", f"tests.{program}", DSN, *args]
    return subprocess.Popen(line, stdout=subprocess.PIPE, text=True)


def run(*args: str) -> tuple[int, str]:
    program = go(*args)
    out = program.communicate(timeout=120)[0]
    return program.returncode, out.strip()


def later(db, minutes: float) -> None:
    """Time passes: everything that's saved gets older."""
    past = minutes * 60
    db.execute(
        """UPDATE jobs SET since = since - make_interval(secs => %s),
        tried = tried - make_interval(secs => %s)""",
        [past, past],
    )
    db.execute("UPDATE tries SET tried = tried - make_interval(secs => %s)", [past])
    db.execute(
        """UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', to_jsonb(
        (checkpoint->>'ts')::timestamptz - make_interval(secs => %s)))""",
        [past],
    )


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
    later(db, 7)
    run(way, "pick_up", "-")
    assert calls(db, "read") == 2  # that step is done again
    assert run(way, "yes", "t1") == (0, "True")
    assert paid(db) == 20


@both
def test_killed_after_the_payment(db, way):
    run(way, "start", "t1")
    assert run(way, "yes", "t1", "paid")[0] == KILLED
    later(db, 7)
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
    later(db, 7)
    two = [go(way, "pick_up", "-", "slow") for _ in range(2)]
    assert [program.wait(timeout=120) for program in two] == [0, 0]
    assert paid(db) == 20
    assert calls(db, "pay") == 2  # one from the dead program, and one more


class Way:
    """Both versions in this program, with the same names. `read` and `pay` can be
    replaced."""

    def __init__(self, way, db, saver, read=None, pay=None):
        self.db = db
        read = read or (lambda words: {"amount": 20})
        pay = pay or (lambda name, wants: "$20 is on its way.")
        if way == "plain":
            self.it, self.job = job_plain, ()
            self.steps = (job_plain.the_steps(read, pay),)
        else:
            self.it, self.steps = job_graph, ()
            self.job = (job_graph.build(read, pay, saver),)

    def start(self, name):
        return self.it.start(*self.job, self.db, name, "Hi", *self.steps)

    def answer(self, name, yes=True):
        return self.it.answer(*self.job, self.db, name, yes, "Kim", *self.steps)

    def pick_up(self, but=None):
        if self.steps:
            steps = {k: v for k, v in self.steps[0].items() if k != but}
            return self.it.pick_up(self.db, steps)
        steps = tuple(step for step in job_graph.STEPS if step != but)
        return self.it.pick_up(*self.job, self.db, steps)

    def standing_still(self):
        return self.it.standing_still(*self.job, self.db)


@pytest.fixture
def saver():
    with PostgresSaver.from_conn_string(DSN) as saver:
        yield saver


@both
def test_a_connection_that_could_lose_a_payment_is_refused(db, saver, way):
    with psycopg.connect(DSN) as careless:
        job = Way(way, careless, saver)
        for do in (job.start, job.answer):
            with pytest.raises(ValueError, match="autocommit"):
                do("t1")
        if way == "plain":
            with pytest.raises(ValueError, match="autocommit"):
                job_plain.work(careless, "t1", {})
    with db.transaction(), pytest.raises(ValueError, match="autocommit"):
        Way(way, db, saver).answer("t1")


@both
def test_an_answer_waits_while_somebody_looks_at_the_job(db, saver, way):
    """The colleague's yes isn't lost, and isn't left for the clock, because another
    program has the job in its hands for a moment."""
    job = Way(way, db, saver)
    job.start("t1")
    said = []
    with psycopg.connect(DSN, autocommit=True) as other:
        with other.transaction():
            other.execute("SELECT 1 FROM jobs WHERE id = 't1' FOR UPDATE")
            lock = "SELECT pg_advisory_xact_lock(hashtextextended('t1', 0))"
            other.execute(lock)
            colleague = Thread(target=lambda: said.append(job.answer("t1")))
            colleague.start()
            sleep(0.5)
            assert said == []
        colleague.join(20)
    assert said == [True]
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


def test_the_winner_waits_for_its_own_row(db, saver, caplog):
    """A loser's look can hold the row after the winner has written its yes. In
    `work`, "SKIP LOCKED" would pass the winner's own job by."""
    job = Way("plain", db, saver)
    db.execute("INSERT INTO jobs VALUES ('t1', 'pay', '{\"wants\": {}}')")
    with psycopg.connect(DSN, autocommit=True) as other:
        with other.transaction():
            other.execute("SELECT 1 FROM jobs WHERE id = 't1' FOR UPDATE")
            db.execute("SET lock_timeout = '5s'")
            job.pick_up()
            assert not caplog.records  # the clock passed by, and didn't wait
            db.execute("SET lock_timeout = 0")
            winner = Thread(target=job_plain.work, args=(db, "t1", *job.steps))
            winner.start()
            sleep(0.5)
        winner.join(20)
    assert record(db, "plain", "t1")["reply"] == "$20 is on its way."


def test_the_clock_does_what_it_has_counted(db, saver, monkeypatch):
    """Somebody else looks at the row between the count and the step. The try is
    counted, so the clock waits for a moment and does it."""
    job = Way("plain", db, saver)
    db.execute("INSERT INTO jobs VALUES ('t1', 'pay', '{\"wants\": {}}')")
    with psycopg.connect(DSN, autocommit=True) as other:
        other.execute("BEGIN")
        begins, looks = db.transaction, []

        def somebody_looks():
            if not looks:
                other.execute("SELECT 1 FROM jobs WHERE id = 't1' FOR UPDATE")
                looks.append(Timer(0.5, lambda: other.execute("COMMIT")))
                looks[0].start()
            return begins()

        monkeypatch.setattr(db, "transaction", somebody_looks)
        job.pick_up()
        looks[0].join(20)
    assert record(db, "plain", "t1")["reply"] == "$20 is on its way."


@both
@pytest.mark.parametrize("step", ["read", "pay"])
def test_a_step_that_always_fails_is_tried_three_times(db, saver, way, step):
    tried = []

    def fails(*args):
        tried.append(args)
        raise RuntimeError("no")

    job = Way(way, db, saver, **{step: fails})
    with pytest.raises(RuntimeError):
        job.start("t1")
        job.answer("t1")
    assert job.standing_still() == []
    for _ in range(5):
        later(db, 40)
        job.pick_up()
    assert len(tried) == 3
    assert job.standing_still() == ["t1"]


@both
def test_a_program_that_dies_each_time_is_counted_too(db, saver, way):
    assert run(way, "start", "t1", "reading")[0] == KILLED
    for _ in range(4):
        later(db, 40)
        run(way, "pick_up", "-", "reading")
    assert calls(db, "read") == 3
    assert Way(way, db, saver).standing_still() == ["t1"]


def test_an_answer_that_postgres_cant_store_counts_as_a_try(db, saver):
    tried = []

    def read(words):
        tried.append(words)
        return {"order": "A-17\x00"}

    job = Way("plain", db, saver, read=read)
    with pytest.raises(psycopg.Error):
        job.start("t1")
    for _ in range(5):
        later(db, 40)
        job.pick_up()
    assert len(tried) == 3
    assert job.standing_still() == ["t1"]


@both
def test_a_job_that_nobody_has_answered_is_named(db, saver, way):
    job = Way(way, db, saver)
    job.start("t1")
    job.start("t2")
    job.answer("t2", yes=False)
    assert job.standing_still() == []
    later(db, 13 * 60)
    assert job.standing_still() == ["t1"]


@both
def test_the_clock_can_leave_a_payment_alone(db, saver, way):
    """For a service that doesn't know names: a person looks before it's paid again."""
    asked = []

    def pay(name, wants):
        asked.append(name)
        raise ConnectionError("and nobody knows whether it's paid")

    job = Way(way, db, saver, pay=pay)
    job.start("t1")
    with pytest.raises(ConnectionError):
        job.answer("t1")
    for _ in range(3):
        later(db, 40)
        job.pick_up(but="pay")
    assert len(asked) == 1
    later(db, 12 * 60)
    assert job.standing_still() == ["t1"]


@both
def test_a_payment_isnt_repeated_when_its_name_may_be_forgotten(db, way, saver):
    """The program dies right after the payment, and nothing looks for two days. The
    service has forgotten the name, and would pay again."""
    run(way, "start", "t1")
    assert run(way, "yes", "t1", "paid")[0] == KILLED
    db.execute("DELETE FROM paid")
    later(db, 2 * 24 * 60)
    run(way, "pick_up", "-")
    assert (calls(db, "pay"), paid(db)) == (1, 0)
    assert Way(way, db, saver).standing_still() == ["t1"]


@both
@pytest.mark.parametrize("hours, tried, named", [(11.9, 2, []), (12.1, 1, ["t1"])])
def test_each_job_belongs_to_the_clock_or_to_a_person(
    db, saver, way, hours, tried, named
):
    asked = []

    def pay(name, wants):
        asked.append(name)
        if len(asked) == 1:
            raise ConnectionError
        return "$20 is on its way."

    job = Way(way, db, saver, pay=pay)
    job.start("t1")
    with pytest.raises(ConnectionError):
        job.answer("t1")
    later(db, hours * 60)
    assert job.standing_still() == named
    job.pick_up()
    assert len(asked) == tried


@both
def test_a_yes_after_four_days_still_pays(db, saver, way):
    job = Way(way, db, saver)
    job.start("t1")
    later(db, 4 * 24 * 60)
    assert job.standing_still() == ["t1"]
    assert job.answer("t1")
    assert record(db, way, "t1")["reply"] == "$20 is on its way."
    assert job.standing_still() == []


@both
@pytest.mark.parametrize("down, tries", [(5, [0, 6]), (30, [0, 6, 42])])
def test_an_outage_doesnt_use_up_all_tries(db, saver, way, down, tries):
    """The model is down for so many minutes. The clock looks every minute."""
    tried, minute = [], 0

    def read(words):
        tried.append(minute)
        if minute <= down:
            raise ConnectionError("the model is down")
        return {"amount": 20}

    job = Way(way, db, saver, read=read)
    with pytest.raises(ConnectionError):
        job.start("t1")
    for minute in range(1, 50):
        later(db, 1)
        job.pick_up()
    assert tried == tries  # minutes
    assert job.standing_still() == []
    assert job.answer("t1")


@both
def test_a_fresh_yes_goes_on_at_the_next_look(db, saver, way, monkeypatch):
    """The program dies when the message or the yes is saved, and nothing was tried."""

    def dies(*args):
        raise KeyboardInterrupt

    job = Way(way, db, saver)
    for act in (job.start, job.answer):
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(job.it, "work", dies)
            act("t1")
        job.pick_up()
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


def let_go_on(job: Way, db) -> None:
    if job.it is job_plain:
        db.execute("UPDATE jobs SET tries = 0, since = now() WHERE id = 't1'")
    else:
        job.job[0].invoke(None, job_graph.on("t1"), durability="sync")
        db.execute("DELETE FROM tries WHERE id = 't1'")


@pytest.mark.parametrize("act", ["start", "answer"])
def test_killed_at_any_of_the_librarys_saves(db, saver, monkeypatch, act):
    """After the first save, the job goes on at the clock's next look, and nobody has to
    write the message or the yes again. The program dies before its save number n."""
    paid_for, asked = [], []

    def pay(name, wants):
        asked.append(name)
        return "$20 is on its way."

    job = Way("graph", db, saver, pay=pay)
    real = {name: getattr(saver, name) for name in ("put", "put_writes")}
    died = True
    while died:
        name, left = f"t{len(paid_for) + 1}", [len(paid_for)]
        asked.clear()
        if act == "answer":
            job.start(name)

        def save(how, *args, left=left, **more):
            left[0] -= 1
            if left[0] < 0:  # and nothing gets saved after that
                raise KeyboardInterrupt
            return real[how](*args, **more)

        with monkeypatch.context() as patch:
            for how in real:
                patch.setattr(saver, how, partial(save, how))
            try:
                getattr(job, act)(name)
                died = False
            except KeyboardInterrupt:
                died = True
        later(db, 7)
        job.pick_up()
        saved = alone(saver, name)
        if not saved.created_at:  # nothing was saved yet, so she writes again
            assert job.start(name)
        if act == "start" or saved.interrupts:  # and so does the colleague
            assert job.answer(name), left
        assert record(db, "graph", name)["reply"] == "$20 is on its way."
        assert len(asked) <= 2
        paid_for.append(name)
    assert len(paid_for) > 5


@both
def test_a_person_lets_a_job_go_on(db, saver, way):
    """With the two lines at the top of each file."""
    down = [True]

    def pay(name, wants):
        if down:
            raise ConnectionError
        return "$20 is on its way."

    job = Way(way, db, saver, pay=pay)
    job.start("t1")
    with pytest.raises(ConnectionError):
        job.answer("t1")
    for _ in range(4):
        later(db, 5 * 60)
        job.pick_up()
    down.clear()
    job.pick_up()
    assert job.standing_still() == ["t1"]
    let_go_on(job, db)
    job.pick_up()
    assert job.standing_still() == []
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


@both
def test_a_person_lets_a_job_go_on_that_was_never_read(db, saver, way):
    down = [True]

    def read(words):
        if down:
            raise ConnectionError
        return {"amount": 20}

    job = Way(way, db, saver, read=read)
    with pytest.raises(ConnectionError):
        job.start("t1")
    for _ in range(4):
        later(db, 60)
        job.pick_up()
    assert job.standing_still() == ["t1"]
    down.clear()
    let_go_on(job, db)
    job.pick_up()
    assert job.answer("t1")
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


@both
def test_those_lines_do_a_waiting_job_no_harm(db, saver, way):
    job = Way(way, db, saver)
    job.start("t1")
    later(db, 13 * 60)
    let_go_on(job, db)
    assert job.answer("t1")
    assert record(db, way, "t1")["reply"] == "$20 is on its way."


@both
def test_a_person_ends_a_job_that_was_paid(db, saver, way):
    asked = []

    def pay(name, wants):
        asked.append(name)
        raise ConnectionError

    job = Way(way, db, saver, pay=pay)
    job.start("t1")
    with pytest.raises(ConnectionError):
        job.answer("t1")
    if way == "plain":
        ends = """UPDATE jobs SET place = 'done',
            record = record || '{"reply": "It is paid."}' WHERE id = 't1'"""
        db.execute(ends)
    else:
        paid = {"reply": "It is paid."}
        job.job[0].update_state(job_graph.on("t1"), paid, as_node="pay")
    later(db, 13 * 60)
    job.pick_up()
    assert (len(asked), job.standing_still()) == (1, [])


# --- LangGraph with nothing added ------------------------------------------------


def alone(saver, name: str):
    graph = job_graph.build(lambda words: {}, lambda name, wants: "", saver)
    return graph.get_state(job_graph.on(name))


@pytest.mark.parametrize("die, place", [("reading", "read"), ("paid", "pay")])
def test_alone_a_stopped_job_is_saved_and_stays_stopped(db, saver, die, place):
    """The library has no search for such a job. Another program can open the same
    graph on the same database, and nothing happens."""
    if die == "reading":
        assert run("bare", "start", "t1", die)[0] == KILLED
    else:
        run("bare", "start", "t1")
        assert run("bare", "yes", "t1", die)[0] == KILLED
    assert run("bare", "look", "-") == (0, "")
    assert alone(saver, "t1").next == (place,)
    assert calls(db, place) == 1
    assert paid(db) == (20 if die == "paid" else 0)
    assert "reply" not in alone(saver, "t1").values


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


def test_alone_a_second_message_starts_the_job_again(db, saver):
    """The colleague's question is dropped, and there's a new one."""
    run("bare", "start", "t1")
    before = alone(saver, "t1").interrupts[0].id
    run("bare", "start", "t1")
    assert calls(db, "read") == 2
    assert alone(saver, "t1").interrupts[0].id != before


def test_alone_a_renamed_step_takes_the_yes_and_pays_nothing(db, saver, monkeypatch):
    run("bare", "start", "t1")
    monkeypatch.setattr(job_graph, "StateGraph", Renamed)
    paid = []
    graph = job_graph.build(lambda w: {}, lambda n, w: paid.append(n), saver)
    left = job_graph.resume(graph, "t1", True, "Kim")  # it doesn't raise
    assert "reply" not in left
    assert graph.get_state(job_graph.on("t1")).next == ()  # like a finished one
    assert paid == []


# --- Then the job grows ----------------------------------------------------------


@pytest.mark.parametrize("way, looked_up", [("plain", 6), ("graph", 4)])
def test_three_lookups_at_once(db, way, looked_up):
    """Killed during the third. LangGraph kept the two that were done."""
    program = "three_lookups_program"
    assert go(way, "die", program=program).wait(timeout=120) == KILLED
    later(db, 7)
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
    """Neither version goes on with the job. The colleague is told that nothing is
    waiting, the clock passes over it, and it's named as standing still."""
    run(way, "start", "t1")
    if way == "plain":
        steps = job_plain.the_steps(lambda words: {}, lambda name, wants: "paid")
        db.execute("UPDATE jobs SET place = 'approve'")  # what the other release wrote
        assert not job_plain.answer(db, "t1", True, "Kim", steps)
        job_plain.pick_up(db, steps)
        later(db, 13 * 60)
        assert job_plain.standing_still(db) == ["t1"]
    else:
        monkeypatch.setattr(job_graph, "StateGraph", Renamed)
        with PostgresSaver.from_conn_string(DSN) as saver:
            graph = job_graph.build(lambda w: {}, lambda n, w: "paid", saver)
            assert not job_graph.answer(graph, db, "t1", True, "Kim")
            job_graph.pick_up(graph, db)
            later(db, 13 * 60)
            assert job_graph.standing_still(graph, db) == ["t1"]
    assert "reply" not in record(db, way, "t1")
