"""Chapter 20, "Which Step Went Wrong?" - atlas/alerts.py.

The numbers are compared, and nothing here collects or sends them. `waiting` is tested
on the finished Atlas, with every way in which it can leave a customer to a person."""

import os
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from atlas.alerts import (
    SIGNALS,
    breaches,
    longest_wait,
    reply,
    report,
    unmeasured,
    waiting,
)
from atlas.graph_approved import decide, hear
from atlas.live import LIVE, Busy, finish, start, watch
from tests.test_resolve_mounted import (
    PENDING,
    RESOLVED,
    TICKET,
    WHO,
    finished_atlas,
    goes_down,
    on,
    real_model,  # noqa: F401
    scripted,
    seeds,  # noqa: F401
)

FINE = {s.name: s.limit for s in SIGNALS}  # exactly at the limit is still fine
WAIT = "longest wait for a person, in hours"
DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")


@pytest.fixture(autouse=True)
def nothing_going():
    LIVE.clear()
    yield
    LIVE.clear()


# --- The numbers ---------------------------------------------------------------


def test_every_limit_can_be_passed_and_says_who_does_what():
    assert breaches(FINE) == []
    for signal in SIGNALS:
        past = signal.limit * (2 if signal.bad == "above" else 0.5)
        found = breaches({**FINE, signal.name: past})
        assert [b.signal for b in found] == [signal]
        assert signal.who in str(found[0]) and signal.does in str(found[0])
        assert signal.source


def test_the_report_says_something_every_day():
    assert report(FINE) == f"All {len(SIGNALS)} numbers came in, and none is past its limit."
    late = report({**FINE, WAIT: 30})
    assert late == (
        "longest wait for a person, in hours is 30, above its limit of 24. "
        "The support manager: answer that customer today, and then the next on the list."
    )


def test_a_number_that_did_not_come_in_is_not_a_good_number():
    assert breaches({}) == []
    assert unmeasured({}) == [s.name for s in SIGNALS]
    lost = {k: v for k, v in FINE.items() if k != WAIT}
    assert report(lost) == f"No number came in for: {WAIT}."
    assert breaches({**FINE, WAIT: 0.0}) == [] and unmeasured({**FINE, WAIT: 0.0}) == []


def test_a_decimal_from_a_database_is_a_number():
    share = "share resolved without a person"
    assert share not in unmeasured({share: Decimal("0.7")})
    assert [str(b.signal.name) for b in breaches({share: Decimal("0.7")})] == [share]
    assert "is 0.7, below" in report({share: Decimal("0.7")})
    assert share in unmeasured({share: Decimal("NaN")})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "0.5", None, [1]])
def test_what_is_not_a_number_is_reported_as_missing(value):
    assert report({**FINE, WAIT: value}) == f"No number came in for: {WAIT}."


# --- Who's waiting ---------------------------------------------------------------


def talk(atlas, thread: str, text: str) -> str:
    out = hear(atlas, on(thread), text, TICKET, context=WHO)
    return out["messages"][-1].text


def why(atlas) -> dict[str, str]:
    return {name: reason for _, name, reason in waiting(atlas)}


def test_an_answered_customer_is_not_waiting():
    atlas = finished_atlas(scripted("Hello."))
    talk(atlas, "t", "Hi")
    assert waiting(atlas) == []
    assert longest_wait(atlas) == 0.0


def test_an_open_question_counts_from_her_message_until_somebody_decides():
    atlas = finished_atlas(scripted("Hello.", RESOLVED, RESOLVED, "It's closed."))
    talk(atlas, "t", "Hi")
    before = datetime.now(UTC)
    talk(atlas, "t", "Close my ticket")
    [(since, name, reason)] = waiting(atlas)
    assert (name, reason) == ("t", "paused")
    assert since >= before  # and not since "Hi", which was answered
    talk(atlas, "t", "Please hurry")
    assert waiting(atlas) == [(since, "t", "paused")]
    asked = atlas.get_state(on("t")).interrupts[0]
    decide(atlas, on("t"), asked.id, {"decisions": [{"type": "approve"}]}, context=WHO)
    assert waiting(atlas) == []


def test_a_promise_holds_when_she_writes_again_until_a_colleague_answers():
    atlas = finished_atlas(goes_down(PENDING))
    assert "a person" in talk(atlas, "t", "Hold my ticket")
    [(since, _, reason)] = waiting(atlas)
    assert reason == "promised a person"
    atlas.update_state(on("t"), {"messages": [("user", "Hello?")]}, as_node="remember")
    atlas.update_state(
        on("t"), {"messages": [AIMessage("Hi, how can I help?")]}, as_node="remember"
    )
    assert waiting(atlas) == [(since, "t", "promised a person")]
    day = longest_wait(atlas, since + timedelta(hours=25))
    assert day == pytest.approx(25)
    reply(atlas, on("t"), "I've checked it, and it's on hold. Sam")
    assert waiting(atlas) == []


def test_after_a_colleagues_reply_the_conversation_goes_on():
    atlas = finished_atlas(scripted("You're welcome."))
    atlas.update_state(
        on("t"), {"messages": [AIMessage("So a person will check.")]}, as_node="remember"
    )
    reply(atlas, on("t"), "Checked. Sam")
    assert talk(atlas, "t", "Thanks") == "You're welcome."
    assert waiting(atlas) == []


def test_a_run_that_stopped_is_on_the_list_and_cannot_be_replied_past():
    def stops(state, runtime):
        raise SystemExit  # what a kill leaves behind: a step that never finished

    atlas = finished_atlas(None, node=stops)
    with pytest.raises(SystemExit):
        talk(atlas, "t", "Hold my ticket")
    assert why(atlas) == {"t": "unfinished"}
    with pytest.raises(ValueError, match="unfinished"):
        reply(atlas, on("t"), "Sorry")


@pytest.mark.parametrize("error", [RuntimeError, AttributeError, GraphRecursionError])
def test_a_message_that_never_got_an_answer_is_on_the_list(error):
    """These errors aren't caught, and the record then has nothing left to do in it."""
    broken = []

    def answers_once(state, runtime):
        broken.append(1)
        if len(broken) == 2:
            raise error("stop")
        return {"messages": [AIMessage("Hello.")]}

    atlas = finished_atlas(None, node=answers_once)
    talk(atlas, "t", "Hi")
    before = datetime.now(UTC)
    with pytest.raises(error):
        talk(atlas, "t", "Hold my ticket")
    [(since, _, reason)] = waiting(atlas)
    assert reason == "never answered" and since >= before
    assert talk(atlas, "t", "Hello?") == "Hello."
    assert waiting(atlas) == []


def test_the_real_step_limit_and_a_missing_context_leave_her_on_the_list():
    atlas = finished_atlas(scripted(PENDING, "It's on hold."))
    said = {"messages": [("user", "Hold my ticket")], "ticket": TICKET}
    with pytest.raises(GraphRecursionError):
        atlas.invoke(said, {**on("steps"), "recursion_limit": 3}, context=WHO)
    with pytest.raises(AttributeError):
        atlas.invoke(said, on("context"))
    assert set(why(atlas).values()) <= {"never answered", "unfinished"}
    assert set(why(atlas)) == {"steps", "context"}


def test_an_empty_answer_is_no_answer():
    atlas = finished_atlas(scripted(""))
    talk(atlas, "t", "Hi")
    assert why(atlas) == {"t": "never answered"}


def test_a_run_that_is_still_going_is_unfinished_and_not_never_answered():
    reached, go = Event(), Event()

    def slow(state, runtime):
        reached.set()
        assert go.wait(10)
        return {"messages": [AIMessage("Hello.")]}

    atlas = finished_atlas(None, node=slow)
    chat = start(atlas, None, "C-7", lambda n: talk(atlas, n, "Hi"))
    assert reached.wait(10)
    during = why(atlas)
    go.set()
    assert finish(10) == []
    assert during == {chat: "unfinished"}
    assert waiting(atlas) == []


def test_through_start_the_second_colleague_is_told_and_no_reply_is_lost():
    atlas = finished_atlas(goes_down(PENDING))
    chat = start(atlas, None, "C-7", lambda n: talk(atlas, n, "Hold my ticket"))
    assert finish(10) == []
    reached, go = Event(), Event()

    def first(name: str) -> None:
        reached.set()
        assert go.wait(10)
        reply(atlas, on(name), "It's on hold. Sam")

    start(atlas, chat, "C-7", first)
    assert reached.wait(10)
    with pytest.raises(Busy):
        start(atlas, chat, "C-7", lambda n: reply(atlas, on(n), "Done. Kim"))
    go.set()
    assert finish(10) == []
    assert list(watch(atlas, chat, "C-7"))[-1] == "It's on hold. Sam"
    assert waiting(atlas) == []


@pytest.mark.parametrize("words", ["A person will call you.", "so a person will check"])
def test_a_promise_counts_with_and_without_a_capital(words):
    atlas = finished_atlas(scripted(words))
    talk(atlas, "t", "Hi")
    assert why(atlas) == {"t": "promised a person"}


def test_the_longest_wait_comes_first_and_each_conversation_once():
    atlas = finished_atlas(scripted(RESOLVED, RESOLVED))
    talk(atlas, "z-first", "Close it")
    talk(atlas, "a-second", "Close it")
    assert [name for _, name, _ in waiting(atlas)] == ["z-first", "a-second"]


def test_every_sentence_that_promises_a_person_says_it_the_same_way():
    """`why_waiting` looks for "a person", so a new sentence has to have it."""
    promises = []
    for path in Path("atlas").glob("*.py"):
        source = re.sub(r'"\s*\n\s*"', "", path.read_text(encoding="utf-8"))
        promises += re.findall(r'"([^"\n]*(?:passing you|will check|will help)[^"\n]*)"', source)
    assert len(promises) >= 8
    assert [p for p in promises if "a person" not in p] == []


@pytest.mark.skipif(not DSN, reason="needs a live Postgres")
def test_the_list_is_read_back_from_postgres_by_another_connection():
    from langgraph.checkpoint.postgres import PostgresSaver

    name = f"wait-{uuid4().hex}"
    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        talk(finished_atlas(scripted(RESOLVED), saver), name, "Close it")
    with PostgresSaver.from_conn_string(DSN) as saver:
        atlas = finished_atlas(scripted("It's closed."), saver)
        assert why(atlas)[name] == "paused"
        saver.delete_thread(name)
        assert name not in why(atlas)


def test_the_two_savers_agree_on_an_empty_record():
    assert waiting(finished_atlas(scripted(), InMemorySaver())) == []
