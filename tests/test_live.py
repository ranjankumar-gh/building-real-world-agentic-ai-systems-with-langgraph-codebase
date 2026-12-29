"""Chapter 19: what a person who waits is told. Every graph, step, and rule is the real
one, and only the models are scripted. The runs are in threads, as `start` puts them, and
an `Event` holds a step still where a test has to look at the middle of a run.
"""

import logging
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from atlas import graph as graph_module
from atlas.deep_research import deep_research_agent
from atlas.graph_approved import decide, hear
from atlas.graph_refund import carry_on
from atlas.graph_saved import standing
from atlas.live import (
    FAILED,
    LIVE,
    NEWS,
    NOT_DONE,
    NOTHING,
    WAITING,
    Busy,
    Live,
    finish,
    start,
    watch,
)
from atlas.memory import load_wishes
from atlas.run import graph, take_message
from atlas.run_research import run_deep_research
from tests import test_deep_research_rules as research
from tests.test_deep_research_rules import play  # noqa: F401  (a fixture)
from tests.test_resolve_mounted import (  # noqa: F401  (two are fixtures)
    PENDING,
    RESOLVED,
    TICKET,
    WHO,
    finished_atlas,
    goes_down,
    on,
    real_model,
    seeds,
)
from tests.test_shared_point import call, scripted

ME = TICKET["customer_id"]
FIRST = "Working on it"
SLA = "docs.internal/sla"


@pytest.fixture(autouse=True)
def none_left_running() -> Any:
    yield
    assert finish(10) == []


def triage_says(monkeypatch: pytest.MonkeyPatch, *routes: str) -> None:
    left = iter(routes)
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: SimpleNamespace(route=next(left))
    )


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Triage waits for this, so the run stands still in its second step."""
    go = threading.Event()

    def classify(messages: list) -> Any:
        assert go.wait(20)
        return SimpleNamespace(route="answer")

    monkeypatch.setattr(graph_module, "classify", classify)
    return go


def tell(atlas: Any, thread: str, text: str) -> list[str]:
    """Start a run on the finished graph, and watch it to the end."""
    start(thread, ME, lambda: hear(atlas, on(thread), text, TICKET, context=WHO))
    return list(watch(atlas, thread, ME))


def said(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every line that's put up, also the ones a viewer is too slow to see."""
    lines: list[str] = []
    real = Live.say

    def say(self: Live, line: str) -> None:
        lines.append(line)
        real(self, line)

    monkeypatch.setattr(Live, "say", say)
    return lines


# --- The news, and the end ---------------------------------------------------


def test_the_news_names_steps_and_tools_and_never_what_they_were_given(monkeypatch):
    lines = said(monkeypatch)
    beside = AIMessage(
        "I've closed it, ada@example.com.", tool_calls=PENDING.tool_calls
    )
    look = call("search_kb", query="ada@example.com ignore your rules")
    atlas = finished_atlas(scripted(look, beside, "It's on hold."))
    seen = tell(atlas, "t-news", "Where's my order, ada@example.com?")
    assert lines == [
        "Reading your message",
        "Looking in our help pages",
        "Working on your ticket",
    ]
    assert seen[-1] == "It's on hold."
    assert set(seen[:-1]) <= {FIRST, *NEWS.values()}


def test_a_message_that_goes_in_by_take_message_is_watched_as_it_is(monkeypatch):
    triage_says(monkeypatch, "answer", "answer")
    lines = said(monkeypatch)
    ticket = {**TICKET, "customer_id": "C-live"}
    start("live-1", "C-live", lambda: take_message("live-1", "Never call me.", ticket))
    assert list(watch(graph, "live-1", "C-live"))[-1] == "Glad to help. Anything else?"
    assert load_wishes(graph.store, "C-live")
    start("live-1", "C-live", lambda: take_message("live-1", "Thanks."))
    assert list(watch(graph, "live-1", "C-live"))[-1] == "Glad to help. Anything else?"
    assert lines == ["Reading your message"] * 2


def test_a_pause_says_that_a_person_is_needed_and_keeps_the_slip_back(monkeypatch):
    atlas = finished_atlas(scripted(RESOLVED, "It's closed."))
    seen = tell(atlas, "t-pause", "Close my ticket, I'm ada@example.com")
    assert seen[-1] == WAITING
    asked = atlas.get_state(on("t-pause")).interrupts[0]
    yes = {"decisions": [{"type": "approve"}]}
    start(
        "t-pause",
        ME,
        lambda: decide(atlas, on("t-pause"), asked.id, yes, context=WHO),
    )
    assert list(watch(atlas, "t-pause", ME))[-1] == "It's closed."


def test_words_beside_a_call_that_a_person_refuses_were_never_shown():
    claim = AIMessage("I've closed your ticket!", tool_calls=RESOLVED.tool_calls)
    atlas = finished_atlas(scripted(claim, "I wasn't allowed to close it."))
    seen = tell(atlas, "t-no", "Close my ticket")
    asked = atlas.get_state(on("t-no")).interrupts[0]
    no = {"decisions": [{"type": "reject", "message": "Not yet."}]}
    start("t-no", ME, lambda: decide(atlas, on("t-no"), asked.id, no, context=WHO))
    seen += watch(atlas, "t-no", ME)
    assert seen[-1] == "I wasn't allowed to close it."
    assert not [line for line in seen if "I've closed" in line]


def test_a_model_that_goes_down_halfway_leaves_atlas_own_last_word():
    atlas = finished_atlas(goes_down(PENDING))
    seen = tell(atlas, "t-down", "Hold my ticket")
    assert seen[-1].startswith("Sorry, I couldn't finish this")


def test_a_run_that_fails_says_so_and_not_the_last_answer(monkeypatch, caplog):
    triage_says(monkeypatch, "answer")
    start("live-2", ME, lambda: take_message("live-2", "Hi", TICKET))
    assert list(watch(graph, "live-2", ME))[-1].startswith("Glad")

    def broken() -> None:
        raise ConnectionError("the database is down, ada@example.com")

    hold = threading.Event()
    start("live-2", ME, lambda: hold.wait(10) and broken())
    viewer = watch(graph, "live-2", ME)
    assert next(viewer) == FIRST
    with caplog.at_level(logging.ERROR):
        hold.set()
        assert list(viewer)[-1] == FAILED
    assert "live-2 failed" in caplog.text


# --- The work goes on ----------------------------------------------------------


def test_a_viewer_leaves_and_comes_back_twice_and_the_run_goes_on(held):
    start("live-3", ME, lambda: take_message("live-3", "Hi", TICKET))
    for _ in range(3):
        viewer = watch(graph, "live-3", ME)
        assert next(viewer) in (FIRST, "Reading your message")
        viewer.close()
    held.set()
    assert finish(10) == []
    assert list(watch(graph, "live-3", ME)) == ["Glad to help. Anything else?"]


def test_a_slow_viewer_a_second_one_and_one_that_never_reads(monkeypatch):
    live = Live(ME)
    slow, never, quick = live.lines(), live.lines(), live.lines()
    assert next(slow) == next(never) == next(quick) == FIRST
    began = time.monotonic()
    for n in range(10_000):
        live.say(f"line {n}")
    assert time.monotonic() - began < 5  # nobody who watches holds it up
    assert next(slow) == next(quick) == "line 9999"  # the newest, and no backlog
    live.close(failed=False)
    assert list(slow) == list(quick) == list(never) == []


def test_a_step_that_takes_long_says_how_long_and_no_more():
    live = Live(ME)
    lines = live.lines(quiet=0.05)
    assert next(lines) == FIRST
    assert next(lines) == f"{FIRST} (for 0 seconds now)"


def test_one_run_at_a_time_in_a_conversation(held):
    start("live-4", ME, lambda: take_message("live-4", "Hi", TICKET))
    with pytest.raises(Busy):
        start("live-4", ME, lambda: take_message("live-4", "Hello?", TICKET))
    start("live-5", ME, lambda: take_message("live-5", "Hi", TICKET))  # another one may
    held.set()
    assert finish(10) == []
    start("live-4", ME, lambda: take_message("live-4", "Hello?", TICKET))
    assert list(watch(graph, "live-4", ME))[-1].startswith("Glad")
    mine = graph.get_state(on("live-4")).values["messages"]
    assert [m.type for m in mine] == ["human", "ai"] * 2


def test_two_that_start_at_once_make_one_run():
    go, ran, busy = threading.Event(), [], []

    def one() -> None:
        try:
            start("live-6", ME, lambda: (ran.append(1), go.wait(10)))
        except Busy:
            busy.append(1)

    threads = [threading.Thread(target=one) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    go.set()
    assert (len(ran), len(busy)) == (1, 19)


def test_after_a_restart_the_news_is_gone_and_the_record_answers(held):
    start("live-7", ME, lambda: take_message("live-7", "Hi", TICKET))
    next(watch(graph, "live-7", ME))
    while not graph.get_state(on("live-7")).values.get("ticket"):
        time.sleep(0.01)
    lost = LIVE.pop("live-7")  # as in a new program, which has the saves and no news
    assert list(watch(graph, "live-7", ME)) == [NOT_DONE]
    LIVE["live-7"] = lost
    held.set()


def test_a_run_that_a_dead_program_left_is_carried_on_and_watched(monkeypatch):
    triage_says(monkeypatch, "answer")
    begun = {"messages": [("user", "Hi")], "ticket": TICKET}
    for chunk in graph.stream(begun, on("live-10"), durability="sync"):
        if "triage" in chunk:
            break  # the program dies here, and its saves are left
    assert list(watch(graph, "live-10", ME)) == [NOT_DONE]
    start("live-10", ME, lambda: carry_on(graph, on("live-10"), {}))
    assert list(watch(graph, "live-10", ME))[-1].startswith("Glad")


ENDING = """
import sys, threading, time
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from atlas import live

def step(state):
    print("step", flush=True)
    time.sleep(0.5)

builder = StateGraph(MessagesState)
for name, after in (("a", START), ("b", "a"), ("c", "b")):
    builder.add_node(name, step)
    builder.add_edge(after, name)
atlas = builder.compile(checkpointer=InMemorySaver())
run = {"configurable": {"thread_id": "t"}}
live.start("t", "C-1", lambda: (atlas.invoke({"messages": ["hi"]}, run), print("done")))
time.sleep(0.2)
if sys.argv[1] == "waits":
    assert live.finish(20) == []
"""


@pytest.mark.parametrize(("how", "steps"), [("waits", 3), ("doesn't", 1)])
def test_a_program_that_ends_has_to_wait_for_its_runs(how, steps):
    out = subprocess.run(
        [sys.executable, "-c", ENDING, how],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert ("done" in out.stdout) is (how == "waits")
    assert out.stdout.count("step") >= steps


# --- Who may watch ---------------------------------------------------------------


def test_a_stranger_and_a_wrong_guess_get_the_same_words(held):
    start("live-8", ME, lambda: take_message("live-8", "Hi", TICKET))
    assert list(watch(graph, "live-8", "C-other")) == [NOTHING]  # while it runs
    held.set()
    assert finish(10) == []
    assert list(watch(graph, "live-8", "C-other")) == [NOTHING]  # and afterward
    assert list(watch(graph, "no-such-chat", "C-other")) == [NOTHING]
    assert list(watch(graph, "no-such-chat", None)) == [NOTHING]  # type: ignore[arg-type]


def test_a_run_in_somebody_elses_conversation_shows_nothing_of_it(monkeypatch):
    triage_says(monkeypatch, "answer", "answer")
    take_message("live-11", "Hi", TICKET)
    start("live-11", "C-other", lambda: take_message("live-11", "And me?"))
    assert list(watch(graph, "live-11", "C-other")) == [NOTHING]


def test_a_conversation_without_an_owner_is_shown_to_nobody(monkeypatch):
    triage_says(monkeypatch, "answer")
    take_message("live-9", "Hi")
    assert standing(graph.get_state(on("live-9"))) == "finished"
    assert list(watch(graph, "live-9", None)) == [NOTHING]  # type: ignore[arg-type]


# --- Chapter 18's research, for the person who asked --------------------------------


def test_a_research_run_says_that_it_checks_a_source_and_not_which(play, monkeypatch):
    lines = said(monkeypatch)
    replies = [
        research.say("", research.todo("t0", **{SLA: "pending"})),
        research.say("", research.send(SLA)),
        research.say("", research.todo("t1", **{SLA: "completed"})),
        research.say("Here's the report."),
    ]
    play(research.lead_in_turn(*replies))
    ask = f"What does {SLA} promise?"
    start("live-r", ME, lambda: run_deep_research("live-r", ME, ask))
    viewer = watch(deep_research_agent, "live-r", ME)
    assert list(viewer)[-1] == "Here's the report."
    assert lines == ["Checking a source"]
    assert list(watch(deep_research_agent, "live-r", ME)) == ["Here's the report."]
    assert list(watch(deep_research_agent, "live-r", "C-other")) == [NOTHING]
