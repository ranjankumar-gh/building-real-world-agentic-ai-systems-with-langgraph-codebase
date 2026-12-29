"""Chapter 19, "Streaming" - what a person who waits is told, and when.

`start` runs a piece of work in a thread of its own, one run for each conversation.
`watch` tells one viewer how that run is doing, and then how the conversation stands.
The two halves come from different places:

- the news, while the run goes on. `Teller` hears of each step and each tool call as it
  starts, and passes on a fixed sentence from `NEWS`. It never passes on an argument, a
  result, or a word that a model wrote, and a name that isn't in `NEWS` says nothing;
- the end, from the saved conversation. `how_it_stands` reads it after the run is over,
  so a reply is shown only when every step that could replace it has finished.

`Live` keeps the latest line and no queue. A viewer who is slow, or who comes late,
misses lines and gets the newest one, and nobody who watches can hold up the run.

`Teller` is a LangChain callback handler. `watching` puts it on every graph that the
work starts, however deep, so `take_message`, `hear`, `decide`, and `run_deep_research`
are watched as they are. If you call a graph yourself, `stream(...,
stream_mode=["tasks", "tools"], subgraphs=True, version="v2")` reports the same starts.

What this doesn't do: `LIVE` is in this program's memory, so a restart loses the news, a
second server process doesn't see it, and "one run at a time" holds only here (Chapter
22). `customer_id` has to come from your login, and never from the request (Chapter 23).
"""

import logging
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from threading import Condition, Lock, Thread
from time import monotonic
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from atlas.graph_saved import standing

log = logging.getLogger(__name__)

FAILED = "Something went wrong, and I couldn't finish this."
NOT_DONE = "This isn't finished yet."
WAITING = "A person has to look at this before I can go on."
NOTHING = "There's nothing to show here."


class Live:
    """The latest news of one run. It keeps one line, and never a queue."""

    def __init__(self, customer_id: str) -> None:
        self.customer_id = customer_id
        self.line, self.count, self.at = "Working on it", 1, monotonic()
        self.over = self.failed = False
        self.moved = Condition()

    def say(self, line: str) -> None:
        with self.moved:
            self.line, self.count, self.at = line, self.count + 1, monotonic()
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
                line, news, seen = self.line, self.count > seen, self.count
                still = f"{line} (for {monotonic() - self.at:.0f} seconds now)"
            yield line if news else still  # outside the lock: slow holds up nobody


NEWS = {  # a step or a tool, and what we say when it starts
    "triage": "Reading your message",
    "retrieve": "Looking in our help pages",
    "search_kb": "Looking in our help pages",
    "lookup_ticket": "Looking at your ticket",
    "set_ticket_status": "Working on your ticket",
    "refund": "Working on your refund",
    "source_lookup": "Checking a source",
}


class Teller(BaseCallbackHandler):
    """Hears each step and each tool as it starts, and says what NEWS has for it."""

    def __init__(self, live: Live) -> None:
        self.live = live

    def tell(self, name: str | None) -> None:
        if name in NEWS:  # a new step or tool says nothing until you add it
            self.live.say(NEWS[name])

    def on_chain_start(self, serialized: Any, inputs: Any, **about: Any) -> None:
        self.tell(about.get("name"))

    def on_tool_start(self, serialized: Any, input_str: str, **about: Any) -> None:
        self.tell(serialized["name"])  # and never input_str


watching: ContextVar[Teller | None] = ContextVar("watching", default=None)
register_configure_hook(watching, inheritable=True)

LIVE: dict[str, Live] = {}
DOOR = Lock()


class Busy(Exception):
    """This conversation has a run already. Send the message when that one is over."""


def start(thread_id: str, customer_id: str, work: Callable[[], Any]) -> None:
    """Do the work whether or not anybody watches."""
    live = Live(customer_id)
    with DOOR:  # one at a time, so that two messages at once can't both get in
        if LIVE.setdefault(thread_id, live) is not live:
            raise Busy(thread_id)

    def run() -> None:
        watching.set(Teller(live))
        failed = True
        try:
            work()
            failed = False
        except Exception:
            log.exception("the run in conversation %s failed", thread_id)
        finally:
            del LIVE[thread_id]
            live.close(failed)

    Thread(target=run, name=f"run {thread_id}").start()


def finish(limit: float = 30.0) -> list[str]:
    """Call this before the program ends, once no more messages can come in. A run can't
    take its next step in a program that's ending, thread of its own or not. It returns
    the conversations that needed longer, for Chapter 10's `carry_on`."""
    end = monotonic() + limit
    for live in list(LIVE.values()):
        with live.moved:
            live.moved.wait_for(lambda one=live: one.over, max(0.0, end - monotonic()))
    return list(LIVE)


def how_it_stands(saved: StateSnapshot) -> str:
    """The end of the story, from the record: the reply, or what it's waiting for."""
    stands = standing(saved)
    if stands == "paused":
        return WAITING  # and not the slip, which is written for the reviewer
    return saved.values["messages"][-1].text if stands == "finished" else NOT_DONE


def owner(saved: StateSnapshot) -> str | None:
    """Whose conversation it is: the ticket says, or else the run's own settings."""
    ticket = saved.values.get("ticket") or {}
    return ticket.get("customer_id") or (saved.metadata or {}).get("customer_id")


def watch(atlas: CompiledStateGraph, thread_id: str, customer_id: str) -> Iterator[str]:
    """Tell one viewer how the run is doing, and then how the conversation stands."""
    config = {"configurable": {"thread_id": thread_id}}
    live = LIVE.get(thread_id)
    owns = owner(atlas.get_state(config)) or (live and live.customer_id)
    if not owns or owns != customer_id:
        yield NOTHING  # the same words for a wrong guess and for somebody else's
        return
    if live:
        yield from live.lines()
    failed = live and live.failed
    yield FAILED if failed else how_it_stands(atlas.get_state(config))
