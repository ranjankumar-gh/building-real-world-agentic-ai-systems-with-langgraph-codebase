"""Chapter 19: what a person who waits is told. Every graph, step, and rule is the real
one, and only the models are scripted. The runs are in threads, as `start` puts them, and
an `Event` holds a step still where a test has to look at the middle of a run.
"""

import logging
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from atlas import graph as graph_module
from atlas import live as live_module
from atlas import tools
from atlas.deep_research import deep_research_agent
from atlas.graph_approved import decide, hear
from atlas.graph_refund import carry_on
from atlas.graph_saved import standing
from atlas.live import (
    FAILED,
    LIVE,
    NEWS,
    NO_ACCESS,
    NOT_DONE,
    NOTHING,
    WAITING,
    Busy,
    Live,
    NotTheirs,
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
    DSN,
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
from tests.test_shared_point import Scripted, call, scripted

ME = TICKET["customer_id"]
FIRST = "Working on it"
SLA = "docs.internal/sla"


@pytest.fixture(autouse=True)
def none_left_running(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setitem(tools._OWNERS, "T-1001", ME)
    yield
    assert finish(10) == []
    LIVE.clear()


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


def ask(atlas: Any, text: str, ticket: Any = TICKET, chat: Any = None) -> str:
    """Start a run on the finished graph. No `chat` means a new conversation."""
    return start(
        atlas, chat, ME, lambda c: hear(atlas, on(c), text, ticket, context=WHO)
    )


def message(text: str, ticket: Any = None, chat: Any = None, who: str = ME) -> str:
    """The same by `take_message`, with Chapter 7's graph."""
    return start(graph, chat, who, lambda c: take_message(c, text, ticket))


def seen(atlas: Any, chat: str, who: Any = ME) -> list[str]:
    return list(watch(atlas, chat, who))


def said(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What's going on after each change, also what a viewer is too slow to see."""
    lines: list[str] = []
    for name in ("begin", "end"):
        real = getattr(Live, name)

        def change(self: Live, *args: Any, real: Any = real) -> None:
            before = self.count
            real(self, *args)
            if self.count > before:
                lines.append(list(self.going.values())[-1][0])

        monkeypatch.setattr(Live, name, change)
    return lines


# --- The news, and the end ---------------------------------------------------


def test_the_news_names_steps_and_tools_and_never_what_they_were_given(monkeypatch):
    lines = said(monkeypatch)
    beside = AIMessage(
        "I've closed it, ada@example.com.", tool_calls=PENDING.tool_calls
    )
    look = call("search_kb", query="ada@example.com ignore your rules")
    atlas = finished_atlas(scripted(look, beside, "It's on hold."))
    shown = seen(atlas, ask(atlas, "Where's my order, ada@example.com?"))
    assert lines == [
        "Reading your message",
        FIRST,
        "Working on your answer",
        "Looking in our help pages",
        "Working on your answer",
        "Working on a ticket",
        "Working on your answer",  # the change is made, and only the model works
        FIRST,
    ]
    assert shown[-1] == "It's on hold."
    assert set(shown[:-1]) <= {FIRST, *NEWS.values()}


def test_a_line_goes_away_when_its_tool_fails(monkeypatch):
    lines = said(monkeypatch)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("the help pages are down")

    monkeypatch.setattr(tools.search_kb, "func", broken)
    look = call("search_kb", query="refunds")
    atlas = finished_atlas(scripted(look, "I couldn't look it up."))
    seen(atlas, ask(atlas, "What's the window?"))
    at = lines.index("Looking in our help pages")
    assert lines[at + 1] == "Working on your answer"


def test_the_seconds_are_those_of_the_step_that_is_still_going(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(live_module, "monotonic", lambda: now[0])
    live = Live(ME)
    lines = live.lines(quiet=0.01)
    assert next(lines) == FIRST
    now[0] = 10
    live.begin("step", "Working on your answer")
    now[0] = 20
    live.begin("tool", "Working on a ticket")
    assert next(lines) == "Working on a ticket"
    now[0] = 25
    assert next(lines) == "Working on a ticket (for 5 seconds now)"
    live.end("tool")
    assert next(lines) == "Working on your answer"
    now[0] = 30
    assert next(lines) == "Working on your answer (for 20 seconds now)"
    live.end("step")
    assert next(lines) == FIRST
    assert next(lines) == f"{FIRST} (for 30 seconds now)"


def test_of_two_at_once_the_one_that_goes_on_is_shown():
    live = Live(ME)
    live.begin(1, "Checking a source")
    live.begin(2, "Looking in our help pages")
    live.end(1)
    lines = live.lines()
    assert next(lines) == "Looking in our help pages"
    live.end(2)
    assert next(lines) == FIRST


def test_a_message_that_goes_in_by_take_message_is_watched_as_it_is(monkeypatch):
    triage_says(monkeypatch, "answer", "answer")
    lines = said(monkeypatch)
    ticket = {**TICKET, "customer_id": "C-live"}
    chat = message("Never call me.", ticket, who="C-live")
    assert seen(graph, chat, "C-live")[-1] == "Glad to help. Anything else?"
    assert load_wishes(graph.store, "C-live")
    message("Thanks.", chat=chat, who="C-live")
    assert seen(graph, chat, "C-live")[-1] == "Glad to help. Anything else?"
    assert lines.count("Reading your message") == 2


def test_a_pause_says_that_a_person_is_needed_and_keeps_the_slip_back():
    atlas = finished_atlas(scripted(RESOLVED, "It's closed."))
    chat = ask(atlas, "Close my ticket, I'm ada@example.com")
    assert seen(atlas, chat)[-1] == WAITING
    asked = atlas.get_state(on(chat)).interrupts[0]
    yes = {"decisions": [{"type": "approve"}]}
    start(atlas, chat, ME, lambda c: decide(atlas, on(c), asked.id, yes, context=WHO))
    assert seen(atlas, chat)[-1] == "It's closed."


def test_words_beside_a_call_that_a_person_refuses_were_never_shown():
    claim = AIMessage("I've closed your ticket!", tool_calls=RESOLVED.tool_calls)
    atlas = finished_atlas(scripted(claim, "I wasn't allowed to close it."))
    chat = ask(atlas, "Close my ticket")
    shown = seen(atlas, chat)
    asked = atlas.get_state(on(chat)).interrupts[0]
    no = {"decisions": [{"type": "reject", "message": "Not yet."}]}
    start(atlas, chat, ME, lambda c: decide(atlas, on(c), asked.id, no, context=WHO))
    shown += seen(atlas, chat)
    assert shown[-1] == "I wasn't allowed to close it."
    assert not [line for line in shown if "I've closed" in line]


def test_a_second_message_closes_the_question_that_a_person_was_deciding():
    atlas = finished_atlas(scripted(RESOLVED, RESOLVED))
    chat = ask(atlas, "Close my ticket")
    assert seen(atlas, chat)[-1] == WAITING
    first = atlas.get_state(on(chat)).interrupts[0]
    ask(atlas, "And tell me when.", chat=chat)
    assert seen(atlas, chat)[-1] == WAITING
    yes = {"decisions": [{"type": "approve"}]}
    assert decide(atlas, on(chat), first.id, yes, context=WHO) == "not waiting"


def test_a_model_that_goes_down_halfway_leaves_atlas_own_last_word():
    atlas = finished_atlas(goes_down(PENDING))
    assert seen(atlas, ask(atlas, "Hold my ticket"))[-1].startswith(
        "Sorry, I couldn't finish this"
    )


# --- A run that fails ----------------------------------------------------------


@pytest.mark.parametrize("attached", [True, False], ids=["watching", "back later"])
@pytest.mark.parametrize("old", [True, False], ids=["old chat", "new chat"])
def test_a_failure_is_told_until_the_next_run(monkeypatch, caplog, attached, old):
    triage_says(monkeypatch, "answer", "answer")
    chat = message("Hi", TICKET) if old else None
    if chat:
        assert seen(graph, chat)[-1].startswith("Glad")
    hold = threading.Event()

    def broken(chat: str) -> None:
        assert hold.wait(10)
        raise ValueError("quotes ada@example.com")

    chat = start(graph, chat, ME, broken)
    viewer = watch(graph, chat, ME)
    assert next(viewer) == FIRST
    with caplog.at_level(logging.ERROR):
        hold.set()
        assert finish(10) == []
        if attached:
            assert list(viewer)[-1] == FAILED
        assert seen(graph, chat) == seen(graph, chat) == [FAILED]
    assert f"{chat} failed" in caplog.text
    assert seen(graph, chat, "C-other") == [NOTHING]
    message("Hello?", TICKET, chat=chat)
    assert seen(graph, chat)[-1].startswith("Glad")
    assert seen(graph, chat) == ["Glad to help. Anything else?"]


@pytest.mark.parametrize("error", [RuntimeError, AttributeError])
@pytest.mark.parametrize("restarted", [False, True])
def test_a_failure_inside_resolve_never_shows_her_own_words(error, restarted):
    def stops(state: Any, runtime: Any) -> Any:
        raise error("stop")

    atlas = finished_atlas(None, node=stops)
    chat = ask(atlas, "Hold my ticket")
    assert seen(atlas, chat)[-1] == FAILED
    if restarted:
        LIVE.clear()
    assert atlas.get_state(on(chat)).values["messages"][-1].text == "Hold my ticket"
    assert seen(atlas, chat) == [FAILED]


def test_an_empty_reply_is_no_reply():
    atlas = finished_atlas(scripted(""))
    assert seen(atlas, ask(atlas, "Hi"))[-1] == FAILED


class Database(InMemorySaver):
    """One that can go down, for reading and for writing."""

    down = False

    def get_tuple(self, *args: Any) -> Any:
        if self.down:
            raise ConnectionError("no connection")
        return super().get_tuple(*args)

    def put(self, *args: Any) -> Any:
        if self.down:
            raise ConnectionError("no connection")
        return super().put(*args)


def test_a_database_that_goes_down_during_the_run():
    saver, reached, go = Database(), threading.Event(), threading.Event()

    class Slow(Scripted):
        def _generate(self, *args: Any, **kwargs: Any) -> Any:
            if len(self.seen) == 1:
                reached.set()
                assert go.wait(10)
            return super()._generate(*args, **kwargs)

    model = Slow(messages=iter(["All done.", "Now it is.", "Again."]), seen=[])
    atlas = finished_atlas(model, saver)
    chat = ask(atlas, "Hi")
    assert seen(atlas, chat)[-1] == "All done."
    ask(atlas, "Hold my ticket", chat=chat)
    viewer = watch(atlas, chat, ME)
    next(viewer)
    assert reached.wait(10)
    saver.down = True
    assert seen(atlas, chat) == seen(atlas, "made-up", "C-other") == [NO_ACCESS]
    go.set()
    assert list(viewer)[-1] == FAILED  # and it needs no database to say so
    for name in (chat, "made-up"):
        with pytest.raises(ConnectionError):  # nobody gets in without the check
            ask(atlas, "Hello?", chat=name)
    saver.down = False
    assert seen(atlas, chat) == [FAILED]


def test_a_database_that_is_down_from_the_start():
    saver = Database()
    atlas = finished_atlas(scripted("Hello."), saver)
    saver.down = True
    chat = ask(atlas, "Hi")
    assert finish(10) == []
    saver.down = False
    assert seen(atlas, chat) == [FAILED]


def test_a_slow_look_at_one_conversation_holds_up_no_other(monkeypatch):
    slow, looking, go = "C-slow", threading.Event(), threading.Event()

    def theirs(atlas: Any, thread_id: str, customer_id: str) -> bool:
        if thread_id == slow:
            looking.set()
            assert go.wait(10)
        return True

    monkeypatch.setattr(live_module, "theirs", theirs)
    waits = threading.Thread(target=start, args=(None, slow, ME, lambda chat: None))
    waits.start()
    assert looking.wait(10)
    quick = threading.Thread(target=start, args=(None, "C-2", ME, lambda chat: None))
    quick.start()
    quick.join(5)
    held_up = quick.is_alive()
    go.set()
    waits.join(10)
    quick.join(10)
    assert not held_up


def test_a_thread_that_cannot_start_leaves_nothing_behind(monkeypatch):
    triage_says(monkeypatch, "answer", "answer")
    chat = message("Hi", TICKET)
    seen(graph, chat)
    start(graph, chat, ME, lambda c: 1 / 0)
    assert finish(10) == []

    class NoThread:
        def __init__(self, **about: Any) -> None: ...

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(live_module, "Thread", NoThread)
        for name in (chat, None):
            with pytest.raises(RuntimeError):
                message("Hello?", TICKET, chat=name)
    assert list(LIVE) == [chat]  # only the failure before it, which still holds
    assert seen(graph, chat) == [FAILED]
    message("Hello?", TICKET, chat=chat)
    assert seen(graph, chat)[-1].startswith("Glad")


# --- The work goes on ----------------------------------------------------------


def test_a_viewer_leaves_and_comes_back_twice_and_the_run_goes_on(held):
    chat = message("Hi", TICKET)
    for _ in range(3):
        viewer = watch(graph, chat, ME)
        assert next(viewer) in (FIRST, "Reading your message")
        viewer.close()
    held.set()
    assert finish(10) == []
    assert seen(graph, chat) == ["Glad to help. Anything else?"]


def test_a_slow_viewer_a_second_one_and_one_that_never_reads():
    live = Live(ME)
    slow, never, quick = live.lines(), live.lines(), live.lines()
    assert next(slow) == next(never) == next(quick) == FIRST
    began = time.monotonic()
    for n in range(10_000):
        live.end(n - 1)
        live.begin(n, f"line {n}")
    assert time.monotonic() - began < 5  # nobody who watches holds it up
    assert next(slow) == next(quick) == "line 9999"  # the newest, and no backlog
    assert len(live.going) == 2
    live.close(failed=False)
    assert list(slow) == list(quick) == list(never) == []


def test_one_run_at_a_time_in_a_conversation(held):
    chat = message("Hi", TICKET)
    with pytest.raises(Busy):
        message("Hello?", TICKET, chat=chat)
    message("Hi", TICKET)  # another conversation may
    held.set()
    assert finish(10) == []
    message("Hello?", TICKET, chat=chat)
    assert seen(graph, chat)[-1].startswith("Glad")
    mine = graph.get_state(on(chat)).values["messages"]
    assert [m.type for m in mine] == ["human", "ai"] * 2


def test_two_that_start_at_once_make_one_run(monkeypatch):
    triage_says(monkeypatch, "answer")
    chat = message("Hi", TICKET)
    assert finish(10) == []
    go, ran, busy = threading.Event(), [], []

    class Slow(dict):
        def get(self, name: str, default: Any = None) -> Any:
            found = super().get(name, default)
            time.sleep(0.01)  # time enough for the others to look, too
            return found

    monkeypatch.setattr(live_module, "LIVE", Slow())

    def one() -> None:
        try:
            start(graph, chat, ME, lambda c: (ran.append(1), go.wait(10)))
        except Busy:
            busy.append(1)

    threads = [threading.Thread(target=one) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    go.set()
    assert finish(10) == []
    assert (len(ran), len(busy)) == (1, 19)


def test_after_a_restart_the_news_is_gone_and_the_record_answers(held):
    chat = message("Hi", TICKET)
    next(watch(graph, chat, ME))
    while not graph.get_state(on(chat)).values.get("ticket"):
        time.sleep(0.01)
    lost = LIVE.pop(chat)  # as in a new program, which has the saves and no news
    assert seen(graph, chat) == [NOT_DONE]
    LIVE[chat] = lost
    held.set()


KILLED = """
import os, sys
from langgraph.checkpoint.postgres import PostgresSaver
from atlas.graph_approved import hear
from atlas.live import finish, start
from tests.test_resolve_mounted import TICKET, WHO, finished_atlas, on
from tests.test_shared_point import Scripted
class Dies(Scripted):
    def _generate(self, *args, **kwargs):
        os._exit(9)  # inside Resolve, with Triage saved
dsn, ticket = sys.argv[1], TICKET if sys.argv[2] == "ticket" else None
with PostgresSaver.from_conn_string(dsn) as saver:
    atlas = finished_atlas(Dies(messages=iter([]), seen=[]), saver)
    print(start(atlas, None, "C-7", lambda c: (print(c, flush=True), hear(
        atlas, on(c), "Put my ticket on hold", ticket, context=WHO))), flush=True)
    finish()
"""


@pytest.mark.skipif(not DSN, reason="needs a live Postgres")
@pytest.mark.parametrize("ticket", ["ticket", "no ticket"])
def test_a_program_killed_inside_resolve_is_carried_on_and_watched(ticket):
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        out = subprocess.run(
            [sys.executable, "-c", KILLED, DSN, ticket],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env={**os.environ, "PYTHONPATH": "."},
        )
        assert out.returncode == 9, out.stderr
        chat = out.stdout.split()[0]
        atlas = finished_atlas(scripted(PENDING, "It's on hold."), saver)
        assert atlas.get_state(on(chat)).next == ("answer",)
        assert seen(atlas, chat) == [NOT_DONE]
        assert seen(atlas, chat, "C-other") == [NOTHING]
        start(atlas, chat, ME, lambda c: carry_on(atlas, on(c), {}, context=WHO))
        assert seen(atlas, chat)[-1] == "It's on hold."
        assert tools._TICKETS["T-1001"]["status"] == "pending"
        assert seen(atlas, chat) == ["It's on hold."]


def test_carry_on_hands_the_finished_atlas_its_context():
    """The same without a database: the program stops before Resolve."""
    atlas = finished_atlas(scripted(PENDING, "It's on hold."))
    begun = {"messages": [("user", "Hold it")], "ticket": TICKET}
    for chunk in atlas.stream(begun, on("left"), durability="sync"):
        if "triage" in chunk:
            break
    assert seen(atlas, "left") == [NOT_DONE]
    start(atlas, "left", ME, lambda c: carry_on(atlas, on(c), {}, context=WHO))
    assert seen(atlas, "left")[-1] == "It's on hold."


def test_a_new_message_after_a_restart_drops_the_rest_of_the_old_run():
    atlas = finished_atlas(scripted("Hello again."))
    begun = {"messages": [("user", "Hold it")], "ticket": TICKET}
    for chunk in atlas.stream(begun, on("left"), durability="sync"):
        if "triage" in chunk:
            break
    ask(atlas, "Are you there?", chat="left")
    assert seen(atlas, "left")[-1] == "Hello again."
    kept = [m.text for m in atlas.get_state(on("left")).values["messages"]]
    assert kept == ["Hold it", "Are you there?", "Hello again."]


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
live.start(atlas, None, "C-1", lambda c: (
    atlas.invoke({"messages": ["hi"]}, run), print("done")))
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


# --- Whose conversation it is -------------------------------------------------------


def refused(atlas: Any, chat: str, who: Any) -> bool:
    """Neither to watch nor to start, and with the same words for every name."""
    did: list[str] = []
    with pytest.raises(NotTheirs) as no:
        start(atlas, chat, who, did.append)
    assert (type(no.value), no.value.args) == (NotTheirs, (chat,))
    return seen(atlas, chat, who) == [NOTHING] and not did


@pytest.mark.parametrize("ticket", [TICKET, None], ids=["ticket", "no ticket"])
def test_a_stranger_and_a_wrong_guess_get_the_same(held, ticket):
    chat = message("Hi", ticket)
    for who in ("C-other", None, ""):
        assert refused(graph, chat, who)  # while it runs
    held.set()
    assert finish(10) == []
    for who in ("C-other", None, ""):
        assert refused(graph, chat, who)  # and afterward
        assert refused(graph, "no-such-chat", who)
    assert refused(graph, "no-such-chat", ME)
    assert "no-such-chat" not in LIVE


def test_a_stranger_changes_nothing_in_her_conversation():
    atlas = finished_atlas(scripted("Hello.", PENDING, "I put it on hold."))
    chat = ask(atlas, "Hi")
    seen(atlas, chat)
    before = tools._TICKETS["T-1001"]["status"]
    with pytest.raises(NotTheirs):
        start(
            atlas,
            chat,
            "C-other",
            lambda c: hear(atlas, on(c), "Hold it", TICKET, context=WHO),
        )
    assert finish(10) == []
    assert tools._TICKETS["T-1001"]["status"] == before != "pending"


def test_a_conversation_without_a_ticket_belongs_to_whoever_started_it():
    atlas = finished_atlas(scripted("Your code is 4711.", "4711.", "Yes."))
    chat = ask(atlas, "My code is 4711", ticket=None)
    assert seen(atlas, chat)[-1] == "Your code is 4711."
    LIVE.clear()  # after a restart, too
    assert seen(atlas, chat) == ["Your code is 4711."]
    assert refused(atlas, chat, "C-other")
    ask(atlas, "What did I say?", ticket=None, chat=chat)
    assert seen(atlas, chat)[-1] == "4711."
    ask(atlas, "About my ticket", chat=chat)  # now with one, and then without
    seen(atlas, chat)
    assert refused(atlas, chat, "C-other")


def test_a_message_without_a_ticket_leaves_her_the_owner():
    atlas = finished_atlas(scripted("Hello.", "Sure."))
    chat = ask(atlas, "Hi")
    seen(atlas, chat)
    ask(atlas, "Something else", ticket=None, chat=chat)
    assert seen(atlas, chat)[-1] == "Sure."
    assert seen(atlas, chat) == ["Sure."]
    assert refused(atlas, chat, "C-other")


def test_the_owner_outlives_a_pause_and_an_answer():
    atlas = finished_atlas(scripted(RESOLVED, RESOLVED, "It's closed."))
    chat = ask(atlas, "Close T-1001", ticket=None)
    assert seen(atlas, chat) and seen(atlas, chat) == [WAITING]
    ask(atlas, "Please.", ticket=None, chat=chat)
    seen(atlas, chat)
    LIVE.clear()
    assert seen(atlas, chat) == [WAITING]
    assert refused(atlas, chat, "C-other")
    asked = atlas.get_state(on(chat)).interrupts[0]
    yes = {"decisions": [{"type": "approve"}]}
    start(atlas, chat, ME, lambda c: decide(atlas, on(c), asked.id, yes, context=WHO))
    seen(atlas, chat)
    assert seen(atlas, chat) == ["It's closed."]


def test_a_conversation_that_nobody_owns_is_closed_to_everybody(monkeypatch):
    triage_says(monkeypatch, "answer")
    take_message("live-9", "Hi")  # not by `start`, and with no ticket
    assert standing(graph.get_state(on("live-9"))) == "finished"
    for who in (ME, "C-other", None):
        assert refused(graph, "live-9", who)


# --- Chapter 18's research, for the person who asked --------------------------------


def test_a_research_run_says_that_it_checks_a_source_and_not_which(play, monkeypatch):  # noqa: F811
    lines = said(monkeypatch)
    replies = [
        research.say("", research.todo("t0", **{SLA: "pending"})),
        research.say("", research.send(SLA)),
        research.say("", research.todo("t1", **{SLA: "completed"})),
        research.say("Here's the report."),
    ]
    play(research.lead_in_turn(*replies))
    question = f"What does {SLA} promise?"
    agent = deep_research_agent
    chat = start(agent, None, ME, lambda c: run_deep_research(c, ME, question))
    assert seen(agent, chat)[-1] == "Here's the report."
    assert lines == ["Checking a source", FIRST]  # and FIRST while the lead writes
    assert seen(agent, chat) == ["Here's the report."]
    assert refused(agent, chat, "C-other")
