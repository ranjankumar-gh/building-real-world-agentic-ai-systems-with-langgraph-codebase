"""Chapter 27: SLA Watch, on a real Postgres, with a pretend desk and a pretend clock.

Each test of a guard was seen to fail with that guard taken out."""

import json
import os
import subprocess
import sys
from datetime import date
from threading import Barrier, Thread
from time import time

import pytest
from langgraph.store.postgres import PostgresStore

psycopg = pytest.importorskip("psycopg")

from psycopg.conninfo import make_conninfo

from atlas import ends, serve, sla_watch
from atlas.audit import lines
from atlas.desk import PretendDesk
from atlas.door import NotAllowed, signed
from atlas.live import Busy
from atlas.memory import ASK_FIRST, contact_wishes, profile_ns, save_wishes
from atlas.serve import MINUTE
from atlas.sla_watch import WatchDoor, open_watch, set_up
from scripts import setup_sla_watch
from tests.watch_program import MAILS, SEND
from tests.watch_world import DAY, HOUR, KEY, NOON, Clocked, ClockedWatch, empty, set_up_all
from tests.watch_world import ticket, token, world

DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")
pytestmark = pytest.mark.skipif(not DSN, reason="needs ATLAS_POSTGRES_TEST_DSN")
LEE = token()


@pytest.fixture(scope="module", autouse=True)
def tables():
    set_up_all(DSN)
    yield
    empty(DSN)


@pytest.fixture
def here():
    empty(DSN)
    Clocked.time = NOON
    with world(DSN, [ticket("T-1", "C-2", 30), ticket("T-2", "C-3", 10)]) as made:
        yield made


def later(seconds: float) -> None:
    Clocked.time += seconds


def the_only(door) -> int:
    [question] = door.questions(LEE)
    return question["id"]


# --- The good day, and a no ----------------------------------------------------------


def test_a_yes_sends_one_message(here):
    watch, door, desk, told = here
    watch.look()
    assert desk.sent == []  # nobody has said anything yet
    assert told == ["May I write to C-2? New questions: 1."]
    [question] = door.questions(LEE)
    assert question["tickets"][0]["id"] == "T-1"
    assert door.may_write(LEE, question["id"], True) == "sent"
    assert desk.sent == [("C-2", question["write"])]
    for _ in range(6 * 24):  # C-3 is late, too, after 14 hours
        later(HOUR)
        watch.look()
    assert [who for who, _ in desk.sent] == ["C-2"]


def test_a_no_sends_nothing_and_lasts_a_week(here):
    watch, door, desk, _ = here
    watch.look()
    assert door.may_write(LEE, the_only(door), False) == "no"
    desk.close("T-2")
    later(6 * DAY)
    watch.look()
    assert door.questions(LEE) == []
    later(2 * DAY)
    watch.look()
    assert len(door.questions(LEE)) == 1  # she's still waiting
    assert desk.sent == []


def test_five_late_tickets_are_one_message(here):
    watch, door, desk, _ = here
    for n in range(5):
        desk.tickets[f"T-5{n}"] = ticket(f"T-5{n}", "C-9", 40 + n)
    watch.look()
    [hers] = [q for q in door.questions(LEE) if q["customer"] == "C-9"]
    door.may_write(LEE, hers["id"], True)
    [(who, said)] = desk.sent
    assert who == "C-9" and all(f"T-5{n}" in said for n in range(5))


# --- Who may answer, and what an answer can be ----------------------------------------


@pytest.mark.parametrize(
    "who", ["", "a guess", token("C-2", "customer"), token("sam", "support_agent")]
)
def test_only_a_lead_answers(here, who):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    for call in (
        lambda: door.may_write(who, number, True),
        lambda: door.settle(who, number, True),
        lambda: door.questions(who),
    ):
        with pytest.raises(NotAllowed):
            call()
    assert desk.sent == [] and the_only(door) == number


@pytest.mark.parametrize("said", ["yes", 1, None, {"yes": True}])
def test_an_answer_that_isnt_one_leaves_the_question_open(here, said):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    assert door.may_write(LEE, number, said) == "unusable"
    assert desk.sent == []
    assert door.may_write(LEE, number, True) == "sent"


def test_a_second_answer_changes_nothing(here):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    assert door.may_write(LEE, number, False) == "no"
    assert door.may_write(LEE, number, True) == "not waiting"
    assert watch.answered(number, True, "lee") == "not waiting"
    assert door.may_write(LEE, 999, True) == "not waiting"
    assert desk.sent == []


# --- What may have changed between the question and the yes -------------------------


@pytest.mark.parametrize("change", ["close", "wrote_again"])
def test_a_ticket_that_changed_isnt_written_about(here, change):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    getattr(desk, change)("T-1")
    assert door.may_write(LEE, number, True) == "changed"
    assert desk.sent == []
    watch.look()  # if she still waits, there's a new question, with the new facts
    still = [q["tickets"][0]["version"] for q in door.questions(LEE)]
    assert still == ([2] if change == "wrote_again" else [])


def test_a_question_goes_when_its_ticket_is_closed(here):
    watch, door, desk, _ = here
    watch.look()
    desk.close("T-1")
    watch.look()
    assert door.questions(LEE) == []


@pytest.mark.parametrize("words", ["Don't email me.", "Please stop emailing me!"])
def test_a_customer_who_wants_no_email_gets_none(here, words):
    watch, door, desk, _ = here
    watch.look()
    save_wishes(watch.store, "C-2", contact_wishes(words), "T-1")
    assert door.may_write(LEE, the_only(door), True) == "doesn't want email"
    later(HOUR)
    watch.look()
    assert door.questions(LEE) == [] and desk.sent == []
    assert "C-2 is waiting, and I can't write: doesn't want email." in watch.on_my_list()


def test_a_softer_wish_counts_and_a_permission_does_too(here):
    watch, door, _, _ = here
    watch.store.put(profile_ns("C-2"), ASK_FIRST, {"value": "Ask me first."}, index=False)
    watch.look()
    assert door.questions(LEE) == []
    watch.store.delete(profile_ns("C-2"), ASK_FIRST)
    save_wishes(watch.store, "C-2", contact_wishes("You can email me."), "T-1")
    watch.look()
    assert len(door.questions(LEE)) == 1


@pytest.mark.parametrize(
    "words",
    [
        "No more emails please", "Please don't write to me", "Stop contacting me",
        "don't contact me", "unsubscribe", "Don't send me any more messages",
        "Leave me alone.", "Please only call me", "Do not send me emails",
        "I don\u2019t want any emails", "Take me off your list", "Never message us again",
    ],
)  # fmt: skip
def test_what_she_writes_to_atlas_counts_in_more_ways_here(here, words):
    watch, door, desk, _ = here
    watch.look()
    door.message(token("C-2", "customer"), f"Where's my lamp? {words}")
    assert door.may_write(LEE, the_only(door), True) == "doesn't want email"
    assert desk.sent == []
    door.message(token("C-2", "customer"), "You can email me again.")
    watch.look()
    assert len(door.questions(LEE)) == 1


@pytest.mark.parametrize(
    "words",
    [
        "I don't see your email", "You never answered my email", "Don't stop emailing me",
        "Why did you stop writing?", "The app doesn't send messages", "I can't write well",
    ],
)  # fmt: skip
def test_what_isnt_such_a_wish(words):
    assert not sla_watch.STOP_WRITING.search(words)


@pytest.mark.parametrize("whom", ["C-2", None])
def test_a_stop_beats_a_yes(here, whom):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    door.stop(token("sam", "support_agent"), whom)
    assert door.may_write(LEE, number, True) == "stopped"
    assert desk.sent == []
    door.go_on(LEE, whom)
    watch.look()
    assert the_only(door) != number  # a new question, so a new yes


def test_a_question_is_good_for_three_days(here):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    later(2 * DAY)
    watch.look()
    assert number in [q["id"] for q in door.questions(LEE)]
    later(DAY + 1)
    watch.look()
    asked = {q["id"]: q["customer"] for q in door.questions(LEE)}
    assert number not in asked and "C-2" in asked.values()
    assert door.may_write(LEE, number, True) == "not waiting" and desk.sent == []


def test_a_question_that_ran_out_isnt_accepted_while_the_clock_stands_still(here):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    later(3 * DAY + 1)
    assert door.may_write(LEE, number, True) == "no answer"
    assert desk.sent == [] and door.questions(LEE) == []


# --- When something can't be read, nothing goes out ----------------------------------


def broken(*_args, **_kwargs):
    raise ConnectionError("down")


@pytest.mark.parametrize("what", ["desk", "wishes"])
def test_what_cant_be_checked_isnt_sent_and_the_clock_tries_again(
    here, what, monkeypatch
):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    with monkeypatch.context() as down:
        if what == "desk":
            down.setattr(desk, "waiting", broken)
        else:
            down.setattr(sla_watch, "load_wishes", broken)
        assert "not done yet" in door.may_write(LEE, number, True)
        assert desk.sent == []
    watch.look()
    assert len(desk.sent) == 1


def test_a_no_takes_back_a_yes_that_waits(here, monkeypatch):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    with monkeypatch.context() as down:
        down.setattr(desk, "waiting", broken)
        assert "not done yet" in door.may_write(LEE, number, True)
        assert door.may_write(LEE, number, False) == "no"
    desk.close("T-2")
    for _ in range(30):
        later(HOUR)
        watch.look()
    assert desk.sent == [] and door.questions(LEE) == []


def test_the_report_comes_without_the_ticket_system(here, monkeypatch):
    watch, door, desk, told = here
    watch.look()
    number = the_only(door)
    with monkeypatch.context() as down:
        down.setattr(desk, "write", broken)
        door.may_write(LEE, number, True)
        down.setattr(desk, "waiting", broken)
        door.stop(LEE, "C-77")
        watch.daily()
    assert f"Nobody knows whether C-2 got check-in {number}." in told[-1]
    assert "Stopped: C-77." in told[-1] and "last look 0 hours ago" in told[-1]
    assert "The ticket system doesn't answer, so I can't say who's waiting." in told[-1]


def test_a_yes_doesnt_wait_for_longer_than_a_day(here, monkeypatch):
    watch, door, desk, _ = here
    watch.look()
    with monkeypatch.context() as down:
        down.setattr(desk, "waiting", broken)
        door.may_write(LEE, the_only(door), True)
    later(DAY + 1)
    watch.look()
    assert desk.sent == []
    assert "C-2" in [q["customer"] for q in door.questions(LEE)]


def test_a_yes_from_before_a_stop_doesnt_count(here, monkeypatch):
    watch, door, desk, _ = here
    Clocked.time = watch.sql("SELECT extract(epoch FROM now())::float8 AS t")[0]["t"]
    desk.close("T-2")
    watch.look()
    with monkeypatch.context() as down:
        down.setattr(desk, "waiting", broken)
        door.may_write(LEE, the_only(door), True)
    door.stop(LEE, "C-2")
    door.go_on(LEE, "C-2")
    watch.look()
    assert desk.sent == []


# --- A mail service that says nothing ------------------------------------------------


@pytest.mark.parametrize("sent", [True, False])
def test_nobody_knows_so_a_person_looks(here, sent, monkeypatch):
    watch, door, desk, _ = here
    desk.close("T-2")
    watch.look()
    number = the_only(door)
    with monkeypatch.context() as down:
        down.setattr(desk, "write", broken)
        assert "nobody knows" in door.may_write(LEE, number, True)
    for _ in range(48):
        later(HOUR)
        watch.look()
    assert desk.sent == [] and door.questions(LEE) == []  # not a second try by itself
    assert f"Nobody knows whether C-2 got check-in {number}." in watch.on_my_list()
    assert door.may_write(LEE, number, True) == "not waiting"
    assert door.settle(LEE, number, "yes") is False
    assert door.settle(LEE, number, sent) is True
    assert door.settle(LEE, number, not sent) is False
    watch.look()
    assert len(door.questions(LEE)) == (0 if sent else 1)


def test_a_no_cant_end_a_message_that_may_have_gone_out(here, monkeypatch):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    with monkeypatch.context() as down:
        down.setattr(desk, "write", broken)
        door.may_write(LEE, number, True)
    assert door.may_write(LEE, number, False) == "not waiting"
    assert watch.answered(number, False, "lee") == "not waiting"
    assert watch.row(number)["came_of"] is None


def test_what_nobody_knows_takes_no_place_among_the_twenty(here, monkeypatch):
    watch, door, desk, _ = here
    desk.tickets = {f"T-{n}": ticket(f"T-{n}", f"C-{n}", 30 + n) for n in range(25)}
    watch.look()
    with monkeypatch.context() as down:
        down.setattr(desk, "write", broken)
        for question in door.questions(LEE):
            door.may_write(LEE, question["id"], True)
    watch.look()
    assert {q["customer"] for q in door.questions(LEE)} == {f"C-{n}" for n in range(5)}


def test_settle_cant_end_an_open_question(here):
    watch, door, _, _ = here
    watch.look()
    assert door.settle(LEE, the_only(door), True) is False
    assert door.settle(LEE, 999, True) is False
    the_only(door)


# --- Killed, at each step ------------------------------------------------------------


def killed(act: str, place: str) -> None:
    line = [sys.executable, "-m", "tests.watch_program", DSN, act, place]
    assert subprocess.run(line, stdout=subprocess.DEVNULL, timeout=120).returncode == 9


@pytest.fixture
def mails(here):
    """A mail service that other programs can see, for a desk with one late ticket."""
    watch, door, desk, _ = here
    desk.close("T-2")
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS mails")
        db.execute(MAILS)
        desk.write = lambda name, who, text: db.execute(SEND, [name, who])
        yield watch, door, lambda: db.execute("SELECT name FROM mails").fetchall()
        db.execute("DROP TABLE mails")


@pytest.mark.parametrize("place", ["row", "asked"])
def test_killed_while_it_asks(mails, place):
    watch, door, sent = mails
    killed("look", place)
    watch.look()
    assert door.may_write(LEE, the_only(door), True) == "sent"
    assert sent() == [("check-in-1",)]


@pytest.mark.parametrize(("place", "then", "at_last"), [("yes", 0, 1), ("mark", 0, 0), ("mail", 1, 1)])
def test_killed_after_the_yes(mails, place, then, at_last):
    """Once it's marked as tried, nobody knows, so the clock leaves it to a person."""
    watch, _, sent = mails
    watch.look()
    killed("yes", place)
    assert len(sent()) == then
    for hours in (1, 1, 30):  # after a day the yes is too old, and it's still not known
        watch.look()
        later(hours * HOUR)
    watch.look()
    assert len(sent()) == at_last
    unknown = "Nobody knows whether C-2 got check-in 1." in watch.on_my_list()
    assert unknown == (place != "yes")


# --- Two at once -------------------------------------------------------------------


def at_once(*calls) -> list:
    """All of them start at the same moment. It returns what each said, or raised."""
    gate, said = Barrier(len(calls)), [None] * len(calls)

    def run(n: int) -> None:
        gate.wait()
        try:
            said[n] = calls[n]()
        except Exception as why:
            said[n] = type(why)

    threads = [Thread(target=run, args=(n,)) for n in range(len(calls))]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    return said


def test_two_yeses_at_once(here):
    watch, door, desk, _ = here
    for n in range(10):
        desk.tickets = {f"T-{n}": ticket(f"T-{n}", f"C-{n}0", 30)}
        watch.look()
        yes = lambda number=the_only(door): door.may_write(LEE, number, True)  # noqa: E731
        said = at_once(yes, yes)
        assert said.count("sent") == 1 and set(said) <= {"sent", "not waiting", Busy}
        assert len(desk.sent) == n + 1


def test_two_yeses_when_the_claim_is_lost(here, monkeypatch):
    """The claim belongs to a connection. If that breaks, both may think it's theirs, and
    the row still lets only one of them through."""
    watch, door, desk, _ = here
    monkeypatch.setattr(ClockedWatch, "only_one", lambda *_: ends_with(True))
    for n in range(10):
        desk.tickets = {f"T-{n}": ticket(f"T-{n}", f"C-{n}0", 30)}
        watch.look()
        number = the_only(door)
        at_once(*[lambda: watch.answered(number, True, "lee")] * 3)
        assert len(desk.sent) == n + 1


class ends_with:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self.value

    def __exit__(self, *_):
        return False


def test_two_clocks_ask_once(here, monkeypatch):
    watch, door, desk, _ = here
    for lost in (False, True):
        if lost:
            monkeypatch.setattr(ClockedWatch, "only_one", lambda *_: ends_with(True))
        for n in range(5):
            desk.tickets = {f"T-{n}": ticket(f"T-{n}", f"C-{n}{int(lost)}1", 30)}
            at_once(watch.look, watch.look, watch.look)
            watch.look()
            assert door.may_write(LEE, the_only(door), True) == "sent"
    assert len(desk.sent) == 10


# --- The clock -----------------------------------------------------------------------


def test_the_clock_looks_once_an_hour_and_catches_up(here, monkeypatch):
    watch, door, desk, _ = here
    looks = []
    look = watch.look
    monkeypatch.setattr(watch, "look", lambda: (looks.append(1), look()))
    for _ in range(120):
        watch.tick()
        later(MINUTE)
    assert len(looks) in (2, 3)
    later(DAY)  # nothing ran for a day
    watch.tick()
    assert len(looks) in (3, 4)
    assert {q["customer"] for q in door.questions(LEE)} == {"C-2", "C-3"}


def test_a_look_that_keeps_failing_is_told_to_a_person(here, monkeypatch):
    watch, _, desk, told = here
    monkeypatch.setattr(desk, "waiting", broken)
    for _ in range(5):
        watch.tick()
        later(MINUTE)
    assert "The clock's job 'check-ins' failed 3 times. It rests an hour." in told


def test_one_bad_row_doesnt_stop_the_others(here, monkeypatch):
    watch, door, desk, _ = here
    desk.tickets["T-7"] = ticket("T-7", "C-7", 50)
    put = watch.put
    monkeypatch.setattr(
        watch, "put", lambda who, what: broken() if who == "C-7" else put(who, what)
    )
    with pytest.raises(RuntimeError):
        watch.look()
    assert [q["customer"] for q in door.questions(LEE)] == ["C-2"]


def test_the_daily_report_says_what_waits_also_on_a_good_day(here):
    watch, door, desk, told = here
    watch.tick()
    later(DAY)
    desk.close("T-2")
    watch.daily()
    assert "Check-ins: last look 24 hours ago. Open questions: 1." in told[-1]
    assert "The oldest has waited 1 days for a lead." in told[-1]
    desk.close("T-1")
    watch.look()
    watch.daily()
    assert "Check-ins: last look 0 hours ago. Open questions: 0." in told[-1]


def test_no_more_than_twenty_questions_and_the_longest_waits_first(here):
    watch, door, desk, _ = here
    desk.tickets = {f"T-{n}": ticket(f"T-{n}", f"C-{n}", 30 + n) for n in range(30)}
    watch.look()
    asked = {q["customer"] for q in door.questions(LEE)}
    assert asked == {f"C-{n}" for n in range(10, 30)}
    assert "Not asked yet: 10." in watch.on_my_list()


def test_a_manager_who_never_answers_is_asked_about_everybody_in_turn(here):
    watch, door, desk, _ = here
    desk.tickets = {f"T-{n}": ticket(f"T-{n}", f"C-{n}", 30 + n) for n in range(30)}
    watch.look()
    later(3 * DAY + HOUR)
    watch.look()
    second = {q["customer"] for q in door.questions(LEE)}
    assert {f"C-{n}" for n in range(10)} <= second and len(second) == 20


@pytest.mark.parametrize("yes", [True, False])
def test_the_report_names_who_waits_in_her_quiet_week(here, yes):
    watch, door, desk, _ = here
    desk.close("T-2")
    watch.look()
    [question] = door.questions(LEE)
    who = question["customer"]
    door.may_write(LEE, question["id"], yes)
    for ticket_id in list(desk.tickets):
        desk.close(ticket_id)
    line = f"{who} is waiting, and I don't ask: her quiet week."
    assert line not in watch.on_my_list()
    desk.tickets["T-9"] = ticket("T-9", who, 30)
    watch.look()
    assert door.questions(LEE) == []
    assert line in watch.on_my_list()
    later(7 * DAY + HOUR)
    assert line not in watch.on_my_list()
    watch.look()
    assert [q["customer"] for q in door.questions(LEE)] == [who]


def test_a_clock_that_was_put_back(here):
    watch, _, _, _ = here
    later(9 * DAY)
    watch.look()
    later(-9 * DAY)
    [first, *_] = watch.on_my_list()
    assert "the clock was put back" in first and "-" not in first.removeprefix("Check-ins")


# --- What's kept, and for how long ----------------------------------------------------


def saved_threads(watch) -> set[str]:
    rows = watch.sql("SELECT DISTINCT thread_id FROM sla_watch.checkpoints")
    return {row["thread_id"] for row in rows}


def test_no_words_in_the_daybook(here):
    watch, door, desk, _ = here
    watch.look()
    door.may_write(LEE, the_only(door), True)
    said = lines(watch.store, "C-2")
    assert [line["event"] for line in said] == ["answered", "check-in came to"]
    assert [line["by"] for line in said] == ["lee", "lee"]
    assert "Hello" not in json.dumps(said) and "sorry" not in json.dumps(said)


def test_old_ones_go_once_a_lead_allows_it(here):
    watch, door, desk, _ = here
    desk.tickets["T-8"] = ticket("T-8", "C-8", 30)
    watch.look()
    for question in door.questions(LEE):
        door.may_write(LEE, question["id"], False)
    desk.tickets = {}
    later(91 * DAY)
    watch.tidy()
    assert len(saved_threads(watch)) == 2  # nobody has allowed it
    assert "Check-ins past their end, and not deleted: 2." in watch.on_my_list()
    ends.allow(watch.store)
    ends.hold(watch.store, "C-8", date(2027, 1, 1))
    watch.tidy()
    assert [row["customer"] for row in watch.sql("SELECT * FROM sla_watch.check_ins")] == [
        "C-8"
    ]
    assert len(saved_threads(watch)) == 1


def test_an_open_question_never_ends_by_age(here):
    watch, door, _, _ = here
    watch.look()
    ends.allow(watch.store)
    later(400 * DAY)
    watch.tidy()
    the_only(door)


def test_forgetting_her_takes_her_check_ins_along(here):
    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    ends.hold(watch.store, "C-2", date(2027, 1, 1))
    with pytest.raises(Exception, match="on hold"):
        door.forget(LEE, "C-2")
    assert the_only(door) == number
    ends.end_hold(watch.store, "C-2")
    watch.sql("INSERT INTO sla_watch.no_mail VALUES ('C-2'), ('C-3')")
    door.forget(LEE, "C-2")
    assert saved_threads(watch) == set() and watch.open() == []
    assert watch.sql("SELECT * FROM sla_watch.no_mail") == [{"customer": "C-3"}]
    assert door.may_write(LEE, number, True) == "not waiting"


def test_atlas_doesnt_see_these_conversations(here):
    """They'd be counted, and deleted on Atlas's own day, as if they were its own."""
    watch, _, _, _ = here
    watch.look()
    assert watch.chats() == [] and len(saved_threads(watch)) == 1


def test_a_renamed_step_doesnt_keep_her_waiting_for_good(here):
    watch, door, _, _ = here
    watch.look()
    number = the_only(door)
    watch.sql(
        """UPDATE sla_watch.checkpoints SET checkpoint = replace(checkpoint::text,
        'branch:to:ask', 'branch:to:old')::jsonb"""
    )
    watch.sql("DELETE FROM sla_watch.checkpoint_writes")
    watch.look()
    assert the_only(door) != number


def test_the_finished_atlas_with_sla_watch_on_its_clock(monkeypatch):
    """The real clock this time, and the real graph beside it."""
    # The real one asks for a key, for the search by meaning. This needs no search.
    monkeypatch.setattr(serve, "build_prod_store", PostgresStore.from_conn_string)
    monkeypatch.delenv("ATLAS_LANGSMITH_KEY", raising=False)
    empty(DSN)
    set_up_all(DSN)  # twice is harmless
    told, desk = [], PretendDesk([ticket("T-1", "C-2", 30, time())])
    with open_watch(DSN, desk, told.append) as watch:
        watch.tick()
        door = WatchDoor(watch, signed(KEY), lambda number: None)
        assert door.may_write(LEE, the_only(door), True) == "sent"
        assert len(desk.sent) == 1 and any("Open questions: 0" in line for line in told)


def test_a_message_is_marked_only_once_even_without_a_claim(here):
    """A claim can be lost while its holder still runs. The database has the last word."""
    watch, door, _, _ = here
    watch.look()
    number = the_only(door)
    assert [watch.only_try(number) for _ in "123"] == [True, False, False]


def test_a_message_that_may_have_gone_out_isnt_ended_by_a_change(here):
    """The program dies right after the mark, and then the ticket is closed. That
    doesn't tell us what she got."""

    class Killed(BaseException):
        pass

    def dies(*_):
        raise Killed

    watch, door, desk, _ = here
    watch.look()
    number = the_only(door)
    desk.write = dies
    with pytest.raises(Killed):
        door.may_write(LEE, number, True)
    desk.close("T-1")
    later(HOUR)
    watch.look()
    assert watch.row(number)["came_of"] is None
    assert f"Nobody knows whether C-2 got check-in {number}." in watch.on_my_list()


def test_it_works_as_a_user_who_owns_nothing():
    """The user of scripts/lock_daybook.sql, with the rights that `set_up` gives it."""
    app = f"watch_test_{os.getpid()}"  # roles belong to the whole server
    empty(DSN)
    Clocked.time = NOON
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute(f"CREATE ROLE {app} LOGIN PASSWORD 'made-up'")
        try:
            db.execute(
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {app}"
            )
            set_up(DSN, app)
            as_app = make_conninfo(DSN, user=app, password="made-up")
            with world(as_app, [ticket("T-1", "C-2", 30)]) as (watch, door, desk, _):
                watch.look()
                assert door.may_write(LEE, the_only(door), True) == "sent"
                assert len(desk.sent) == 1
                watch.drop(1)
        finally:
            db.execute(f"DROP OWNED BY {app}")
            db.execute(f"DROP ROLE {app}")


@pytest.mark.parametrize("works", [True, False])
def test_the_setup_script(monkeypatch, capsys, works):
    nowhere = "postgresql://x:secret@127.0.0.1:9/x"
    monkeypatch.setenv("ATLAS_POSTGRES_DSN", DSN if works else nowhere)
    assert setup_sla_watch.main() == (0 if works else 1)
    assert "secret" not in "".join(capsys.readouterr())
