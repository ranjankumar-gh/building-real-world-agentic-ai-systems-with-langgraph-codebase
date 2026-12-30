"""Chapter 20, "Which Step Went Wrong?" - finding out before a customer tells you.

`SIGNALS` are the few numbers that somebody acts on. Each has a limit, where the number
comes from, and who does what when it's past the limit. The limits are Atlas's own, and
all but the first are made up: set yours from what you've promised. `breaches` compares,
and collects nothing itself. `report` always says something, also on a good day, so
that a day without a report means that the alarm is broken.

`waiting` lists the customers who are waiting for a person, longest first: a question
that's open (Chapter 11), a run that stopped and that nobody has carried on (Chapter 10),
a message that never got an answer because its run failed (Chapter 19), and a
conversation in which Atlas promised a person. A colleague who answers with `reply` takes
a customer off the list. If she writes again before that, a question or a promise keeps
her on, but after a run that stopped or failed, any answer takes her off. Run `reply`
through Chapter 19's `start`: two colleagues who reply at once can lose one reply.

What this doesn't do. Nothing here runs by itself or sends anything: something has to
call it on a clock. `waiting` reads every save there is, which is fine for a small shop,
and a large one keeps a table. A run that's going right now is on the list too, for a
few seconds. A run that failed before its first save isn't on it, because the record
doesn't know about it (Chapter 19). A promise is known by the words "a person": "somebody
will call you" is missed, and a customer who's told that something takes a person five
minutes is listed. It reads only the conversations of the graph that it's handed.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite
from numbers import Real
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from atlas.graph_saved import standing


@dataclass(frozen=True)
class Signal:
    """One number that somebody acts on."""

    name: str
    limit: float
    bad: Literal["above", "below"]
    source: str
    who: str
    does: str


@dataclass(frozen=True)
class Breach:
    signal: Signal
    observed: float

    def __str__(self) -> str:
        s = self.signal
        told = f"{s.name} is {self.observed:g}, {s.bad} its limit of {s.limit:g}"
        return f"{told}. {s.who}: {s.does}."


SIGNALS: tuple[Signal, ...] = (
    Signal(
        name="share resolved without a person",
        limit=0.80,  # Chapter 1's promise
        bad="below",
        source="runs that ended in an answer, among the requests Atlas covers",
        who="Whoever owns Atlas",
        does="read ten conversations that a person took over",
    ),
    Signal(
        name="longest wait for a person, in hours",
        limit=24.0,
        bad="above",
        source="the first line of `waiting`",
        who="The support manager",
        does="answer that customer today, and then the next on the list",
    ),
    Signal(
        name="share of runs with a failed step",
        limit=0.02,
        bad="above",
        source="runs whose state has an `error`, that stopped, or that never answered",
        who="The engineer on call",
        does="open the newest one, and see which service failed",
    ),
    Signal(
        name="seconds to the first line of news, for 95 of 100",
        limit=2.0,
        bad="above",
        source="the page that shows it (Chapter 19): from her message to the first line",
        who="The engineer on call",
        does="see whether the servers are full",
    ),
    Signal(
        name="seconds to the reply, for 95 of 100",
        limit=60.0,
        bad="above",
        source="start and end of each trace that ended in a reply",
        who="The engineer on call",
        does="find the slowest step in the slowest trace",
    ),
    Signal(
        name="dollars for each resolved ticket",
        limit=0.05,
        bad="above",
        source="what the models cost (Chapter 23), divided by resolved tickets",
        who="Whoever owns Atlas",
        does="look for runs that called a model far more often than the rest",
    ),
    Signal(
        name="share of answers judged right",
        limit=0.85,
        bad="below",
        source="a sample, judged as in Chapter 21",
        who="Whoever owns Atlas",
        does="read the ones that were judged wrong",
    ),
)


def number(observed: dict[str, float], name: str) -> float | None:
    """The number, if it is one. An average over no runs is often NaN, and NaN is past no
    limit, so it counts as missing. So does a text. A database's average is often a
    `Decimal`, which is a number, though Python doesn't call it a `Real`."""
    value = observed.get(name)
    return value if isinstance(value, Real | Decimal) and isfinite(value) else None


def breaches(observed: dict[str, float]) -> list[Breach]:
    """Every number that's past its limit. One that didn't come in isn't one of them:
    `unmeasured` has those, because "not measured" isn't "fine"."""
    found = []
    for signal in SIGNALS:
        value = number(observed, signal.name)
        if value is None:
            continue
        if value > signal.limit if signal.bad == "above" else value < signal.limit:
            found.append(Breach(signal, value))
    return found


def unmeasured(observed: dict[str, float]) -> list[str]:
    return [s.name for s in SIGNALS if number(observed, s.name) is None]


def report(observed: dict[str, float]) -> str:
    """Send this every day, whatever it says, to a person who'd miss it."""
    late = [str(breach) for breach in breaches(observed)]
    lost = [f"No number came in for: {name}." for name in unmeasured(observed)]
    good = f"All {len(SIGNALS)} numbers came in, and none is past its limit."
    return "\n".join(late + lost) or good


COLLEAGUE = "colleague"


def why_waiting(saved: StateSnapshot) -> str | None:
    """Why the customer needs a person, as of this save, or None if she doesn't."""
    stands = standing(saved)
    if stands != "finished":
        return stands  # "paused" for a question, or "unfinished"
    messages = saved.values.get("messages") or []
    if messages and (messages[-1].type != "ai" or not messages[-1].text.strip()):
        return "never answered"  # her own words are the last, or an empty reply
    for message in reversed(messages):
        if message.name == COLLEAGUE:
            return None
        if message.type == "ai" and "a person" in message.text.lower():
            return "promised a person"  # all of Atlas's own sentences say it like that
    return None


def waiting(
    atlas: CompiledStateGraph,
    names: Iterable[str] | None = None,
    unread: dict[str, Exception] | None = None,
) -> list[tuple[datetime, str, str]]:
    """Since when, which conversation, and why: the longest wait comes first. A saver
    can't list its conversations past one that it can't read. So pass the names, if you
    have them, and a dict that takes those that can't be read. Without one, it raises."""
    found = []
    if names is None:
        saves = atlas.checkpointer.list(None)
        names = {save.config["configurable"]["thread_id"] for save in saves}
    for name in names:
        since = reason = None
        try:
            for saved in atlas.get_state_history({"configurable": {"thread_id": name}}):
                why = why_waiting(saved)  # newest first, back to when she was fine
                if why is None:
                    break
                since, reason = saved.created_at, reason or why
        except Exception as exc:
            if unread is None:
                raise
            unread[name] = exc
        if since:  # also when only an older save can't be read
            found.append((datetime.fromisoformat(since), name, reason))
    return sorted(found)


def reply(atlas: CompiledStateGraph, config: dict, text: str) -> None:
    """A colleague's own words to the customer, in the record. If a question is open or
    a run has stopped, that comes first: `decide` (Chapter 11), `carry_on` (Chapter 10)."""
    if (stands := standing(atlas.get_state(config))) != "finished":
        raise ValueError(f"This conversation is {stands}, so a reply would skip a step.")
    said = {"messages": [AIMessage(text, name=COLLEAGUE)]}
    atlas.update_state(config, said, as_node="remember")


def longest_wait(
    atlas: CompiledStateGraph,
    now: datetime | None = None,
    names: Iterable[str] | None = None,
    unread: dict[str, Exception] | None = None,
) -> float:
    """In hours, for `SIGNALS`. Nobody waiting is a wait of 0, and that's a number."""
    if not (line := waiting(atlas, names, unread)):
        return 0.0
    return ((now or datetime.now(UTC)) - line[0][0]).total_seconds() / 3600
