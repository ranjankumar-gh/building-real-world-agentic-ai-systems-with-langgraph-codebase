"""Chapter 19, "Streaming" - what a person who waits is told, and when.

`start` runs a piece of work in a thread of its own, one run for each conversation.
`watch` tells one viewer how that run is doing, and then how the conversation stands.
The two halves come from different places:

- the news, while the run goes on. `Teller` hears each step and each tool call start and
  end, and puts up a fixed sentence from `NEWS` in between. It never passes on an
  argument, a result, or a word that a model wrote, and a name that isn't in `NEWS` says
  nothing;
- the end, from the saved conversation. `how_it_stands` reads it after the run is over,
  so a reply is shown only when every step that could replace it has finished.

`Live` keeps what's going on now and no queue. A viewer who is slow, or who comes late,
misses lines and gets the newest one, and nobody who watches can hold up the run.

A run that failed stays in `LIVE` until the next one starts, because the record may end
with the answer to an older question.

`theirs` is the one check, for a viewer and for somebody who starts a run. The owner is
saved with each run that `start` makes, so a conversation without a ticket has one, too.
A name that doesn't exist is refused like somebody else's. `start` makes up the name of
a new conversation itself, so nobody can find out which names are taken by trying them.

`Teller` is a LangChain callback handler. `watching` puts it on every graph that the
work starts, however deep, so `take_message`, `hear`, `decide`, and `run_deep_research`
are watched as they are. If you call a graph yourself, `stream(...,
stream_mode=["tasks", "tools"], subgraphs=True, version="v2")` reports the same.

What this doesn't do: `LIVE` is in this program's memory, so a restart loses the news and
the failures, a second server process doesn't see them, and "one run at a time" holds
only here (Chapter 22). `customer_id` has to come from your login, and never from the
request (Chapter 23).
"""

import logging
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from threading import Condition, Lock, Thread
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import set_config_context
from langchain_core.tracers.context import register_configure_hook
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from atlas.graph_saved import standing

log = logging.getLogger(__name__)

FAILED = (
    "Something went wrong, and I couldn't finish this. Some of it may be done already."
)
NOT_DONE = "This isn't finished yet."
WAITING = "A person has to look at this before I can go on."
NOTHING = "There's nothing to show here."
NO_ACCESS = "I can't look that up right now. Please try again in a few minutes."


class Live:
    """What one run is doing now. It keeps no line that's over, and never a queue."""

    def __init__(self, customer_id: str) -> None:
        self.customer_id = customer_id
        self.going: dict[UUID | None, tuple[str, float]] = {
            None: ("Working on it", monotonic())
        }
        self.count = 1
        self.over = self.failed = False
        self.moved = Condition()

    def begin(self, key: UUID, line: str) -> None:
        with self.moved:
            self.going[key] = line, monotonic()
            self.count += 1
            self.moved.notify_all()

    def end(self, key: UUID) -> None:
        with self.moved:
            if self.going.pop(key, None):  # the newest one that's still going is next
                self.count += 1
                self.moved.notify_all()

    def close(self, failed: bool) -> None:
        with self.moved:
            self.over, self.failed = True, failed
            self.moved.notify_all()

    def lines(self, quiet: float = 15.0) -> Iterator[str]:
        seen = 0
        while True:
            with self.moved:
                self.moved.wait_for(
                    lambda last=seen: self.over or self.count > last, quiet
                )
                if self.over:
                    return
                line, since = list(self.going.values())[-1]
                news, seen = self.count > seen, self.count
                still = f"{line} (for {monotonic() - since:.0f} seconds now)"
            yield line if news else still  # outside the lock: slow holds up nobody


NEWS = {  # a step or a tool, and what we say while it runs
    "triage": "Reading your message",
    "retrieve": "Looking in our help pages",
    "answer": "Working on your answer",
    "search_kb": "Looking in our help pages",
    "lookup_ticket": "Looking up a ticket",
    "set_ticket_status": "Working on a ticket",
    "refund": "Working on your refund",
    "source_lookup": "Checking a source",
}


class Teller(BaseCallbackHandler):
    """Hears each step and each tool start and end. NEWS has what we say in between."""

    def __init__(self, live: Live) -> None:
        self.live = live

    def begins(self, run_id: UUID, name: str | None) -> None:
        if name in NEWS:  # a new step or tool says nothing until you add it
            self.live.begin(run_id, NEWS[name])

    def on_chain_start(self, serialized, inputs, *, run_id, **about) -> None:
        self.begins(run_id, about.get("name"))

    def on_tool_start(self, serialized, input_str, *, run_id, **about) -> None:
        self.begins(run_id, serialized["name"])  # and never input_str

    def ends(self, result, *, run_id, **about) -> None:
        self.live.end(run_id)  # and never the result

    on_chain_end = on_chain_error = on_tool_end = on_tool_error = ends


watching: ContextVar[Teller | None] = ContextVar("watching", default=None)
register_configure_hook(watching, inheritable=True)

LIVE: dict[str, Live] = {}  # runs that are going, and those that failed last
DOOR = Lock()


class Busy(Exception):
    """This conversation has a run already. Send the message when that one is over."""


class NotTheirs(Exception):
    """Somebody else's conversation, or none at all. Say NOTHING for both."""


def owner(saved: StateSnapshot) -> str | None:
    """Whose conversation it is: the ticket says, or else whoever started the run."""
    ticket = saved.values.get("ticket") or {}
    return ticket.get("customer_id") or (saved.metadata or {}).get("customer_id")


def theirs(atlas: CompiledStateGraph, thread_id: str, customer_id: str) -> bool:
    """The same check for everybody who watches a conversation or starts a run in it."""
    live = LIVE.get(thread_id)  # before the record, which has it once the run is over
    saved = atlas.get_state({"configurable": {"thread_id": thread_id}})
    owns = owner(saved) or (live and live.customer_id)
    return bool(owns) and owns == customer_id


def run(name: str, live: Live, work: Callable[[str], Any]) -> None:
    """One run, in a thread of its own. It never asks whether anybody's watching."""
    watching.set(Teller(live))
    failed, owned = True, {"metadata": {"customer_id": live.customer_id}}
    try:
        with set_config_context(owned) as context:  # so each save has the owner
            context.run(work, name)
        failed = False
    except Exception:
        log.exception("the run in conversation %s failed", name)
    finally:
        if not failed:  # a failure stays, for whoever comes back later
            del LIVE[name]
        live.close(failed)


def start(
    atlas: CompiledStateGraph,
    thread_id: str | None,
    customer_id: str,
    work: Callable[[str], Any],
) -> str:
    """Do the work whether or not anybody watches. `work` is handed the conversation's
    name. For a new conversation, pass None, and the name is made up here."""
    name, live = thread_id or uuid4().hex, Live(customer_id)
    if thread_id and not theirs(atlas, thread_id, customer_id):  # may be slow
        raise NotTheirs(thread_id)
    with DOOR:  # one at a time, so that two messages at once can't both get in
        last = LIVE.get(name)
        if last and not last.over:
            raise Busy(name)
        LIVE[name] = live
        try:
            Thread(target=run, args=(name, live, work), name=f"run {name}").start()
        except Exception:  # no thread to be had, so nothing is going on
            LIVE.pop(name)
            if last:
                LIVE[name] = last
            raise
    return name


def finish(limit: float = 30.0) -> list[str]:
    """Call this before the program ends, once no more messages can come in. A run can't
    take its next step in a program that's ending, thread of its own or not. It returns
    the conversations that needed longer, for Chapter 10's `carry_on`."""
    end = monotonic() + limit
    runs = dict(LIVE)
    for live in runs.values():
        with live.moved:
            live.moved.wait_for(lambda one=live: one.over, max(0.0, end - monotonic()))
    return [name for name, live in runs.items() if not live.over]


def how_it_stands(saved: StateSnapshot) -> str:
    """The end of the story, from the record: the reply, or what it's waiting for."""
    stands = standing(saved)
    if stands != "finished":
        # not the slip, which is written for the reviewer
        return WAITING if stands == "paused" else NOT_DONE
    last = (saved.values.get("messages") or [None])[-1]
    if last is None or last.type != "ai" or not last.text.strip():
        return FAILED  # nobody answered, and her own words are no reply
    return last.text


def watch(atlas: CompiledStateGraph, thread_id: str, customer_id: str) -> Iterator[str]:
    """Tell one viewer how the run is doing, and then how the conversation stands."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        if not theirs(atlas, thread_id, customer_id):
            yield NOTHING  # the same words for a wrong guess and for somebody else's
            return
        live = LIVE.get(thread_id)
        if live:
            yield from live.lines()
        if live and live.failed:
            yield FAILED  # the record may end with the answer to an older question
        else:
            yield how_it_stands(atlas.get_state(config))
    except Exception:  # the database is down, say, and the run may well be going on
        log.exception("couldn't show conversation %s", thread_id)
        yield NO_ACCESS
