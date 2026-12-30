"""Chapter 24, "Patterns from Production" - when does each thing end, and who takes it out?

Chapter 9 asks how long a conversation is kept, and Chapter 13 asks it about a note. The
answers were in the text, and nothing in Atlas deleted anything because it was old.
`ENDS` has an answer for each kind of thing that Atlas keeps: a number of days, or the
reason why there's none. `check` refuses anything else when this file is loaded.

- A row ends so many days after it was last written. A note about a customer has a day of
  its own (`still_good` in `atlas/memory.py`), and so far it was only hidden.
- A conversation ends so many days after its last save, and never while somebody waits for
  an answer: a question to a person, a run that stopped, or a promise (`why_waiting`).
  A refund that waits for a step with another name looks finished (Chapter 22), and it's
  kept all the same, because her own message is still the last one.
- The changes that Atlas made in a conversation go with it. If one is left over from a
  conversation that's gone, it goes when the conversation would have.
- What nobody has given an end is never deleted. It's named in the daily report.

Four things keep the cleaning away, and `take_out` asks about all of them again right
before it deletes:

- Nobody has allowed it yet. It's off until a lead says yes (`Door.allow_cleaning`), and
  the daily report counts what's past its end. `Door.past_its_end` gives a lead the list.
  The yes is for the days that were in the code then. Change one, and Atlas asks again.
- The customer is stopped, or everybody is (Chapter 23).
- The customer is on hold: a lead needs what Atlas has about her, for a dispute, say
  (`Door.hold`). A hold has a day to look again. It doesn't end by itself.
- One of her runs is going. `Copy.sweep` (`atlas/serve.py`) first takes all of her places,
  as an erasure does. If it can't, she's left for tomorrow.

Two lines go in the daybook for each customer: one before, with how many of each kind are
over, and one after, with how many were deleted. If the first can't be written, nothing is
deleted. A first line without a second means that it was cut off.

What this doesn't do:

- After you've put back a backup, the yes in it counts, and a hold that's younger than the
  backup is gone, and so is a request to be forgotten. Before you start any copy, call
  `Door.allow_cleaning(token, on=False)`. Find the holds and the open requests in the
  daily duplicate of the daybook. Call `Door.hold` for each hold first, and only then
  `Door.forget` for each request: the other way around, somebody on hold is erased for
  good. Then allow the cleaning again.
- A conversation that wasn't started through `atlas/live.py`, and that has no ticket, has
  nobody's name on it. So no hold protects it.
- There's one hold for each customer. A second one takes the place of the first.
- Backups and traces have to get ends of their own.
- A customer who writes in a conversation that has ended is refused, as if it had never
  existed, and has to start a new one.
- The age of a row is by the clock of the database. The age of a conversation is by the
  clock of the copy that saved it, so if that's a year behind, a new one looks old.
- It takes a while. On my computer, 1,000 old conversations of 48 saves took half a minute
  to delete, and the clock of that copy waits. When none was old, it took under a second.
- The days are guesses. Yours come from whoever answers for the data.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import date, datetime, timedelta

from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore, Item

from atlas.alerts import why_waiting
from atlas.audit import write_line
from atlas.containment import is_revoked
from atlas.erasure import _every, _own_items
from atlas.live import LIVE
from atlas.memory import ASK_FIRST, CHANNELS, KEEP_FOR, still_good

ENDS: dict[str, int | str] = {  # days since the last write, or why there's no such day
    "conversation": 90,
    "changes": "they go with their conversation",
    "profile": "each note has its own, in atlas/memory.py",
    "to_read": 90,  # what couldn't be read in three tries
    "research": 30,  # files of the deep research
    "langmem": 365,
    "tries": 90,
    "spend": 365,
    "budget": 365,
    "audit": "these lines are the proof (Chapter 23)",
    "containment": "only a person takes back a stop",
    "hold": "only a person ends it",
    "cleaning": "the yes to these days",
    "clock": "one row for each job, and it's written over",
    "sla_watch": "Chapter 27: a ticket that's gone from here is flagged again",
}
FOR_GOOD = {*CHANNELS, ASK_FIRST}  # her wishes: notes without an end, on purpose


NAMED_BY_A_MODEL = {"research", "langmem"}  # it could put her words in the name


def check(ends: dict[str, int | str]) -> None:
    """A 0 would delete what was written a second ago."""
    if "conversation" not in ends:
        raise ValueError("nobody has said how long to keep a conversation")
    for name, days in ends.items():
        if isinstance(days, str) and days.strip():
            continue
        if type(days) is not int or days < 1:
            raise ValueError(f"{name}: a number of days from 1 up, or a reason")


check(ENDS)


def kind(namespace: tuple[str, ...]) -> str:
    hers = namespace[0] == "customer" and len(namespace) > 2
    return namespace[2] if hers else namespace[0]


def whose(namespace: tuple[str, ...]) -> str:
    return namespace[1] if namespace[0] == "customer" and len(namespace) > 1 else ""


def on(chat: str) -> dict:
    return {"configurable": {"thread_id": chat}}


def past(name: str, last: datetime, now: datetime) -> bool:
    days = ENDS.get(name)
    return isinstance(days, int) and now - last > timedelta(days=days)


def is_over(atlas: CompiledStateGraph, what: Item, now: datetime) -> bool:
    name = kind(what.namespace)
    if name == "profile":
        return not still_good(what, now)
    if name == "changes":  # what's left of a conversation that's gone
        old = past("conversation", what.updated_at, now)
        return old and atlas.checkpointer.get_tuple(on(what.value["thread"])) is None
    return past(name, what.updated_at, now)


def has_ended(atlas: CompiledStateGraph, chat: str, now: datetime) -> bool:
    saved = atlas.get_state(on(chat))
    if not saved.created_at or why_waiting(saved):
        return False
    return past("conversation", datetime.fromisoformat(saved.created_at), now)


def name_on(atlas: CompiledStateGraph, chat: str) -> str:
    """The customer's number, from any of its saves: the last one may have none."""
    names = set()
    for save in atlas.checkpointer.list(on(chat)):
        ticket = save.checkpoint["channel_values"].get("ticket") or {}
        names |= {save.metadata.get("customer_id"), ticket.get("customer_id")}
    names -= {None, ""}
    if len(names) > 1:  # which of them may be on hold? A person has to look
        raise ValueError("two customers are named in this conversation")
    return names.pop() if names else ""


Things = dict[str, list[Item | str]]  # by customer: rows, and names of conversations
Wrong = dict[str, Exception]  # by name: what couldn't be read, or deleted


def old_things(
    atlas: CompiledStateGraph, now: datetime, chats: Iterable[str]
) -> tuple[Things, Wrong]:
    """What's past its end. It deletes nothing, and one bad thing doesn't hide the rest."""
    store, found, wrong = atlas.store, defaultdict(list), {}
    for ns in _every(lambda n: store.list_namespaces(limit=1000, offset=n)):
        if isinstance(ENDS.get(kind(ns)), int) or kind(ns) in ("profile", "changes"):
            for row in _own_items(store, ns):
                try:
                    if is_over(atlas, row, now):
                        found[whose(ns)].append(row)
                except Exception as exc:
                    wrong[called(row)] = exc
    for chat in chats:
        try:
            if has_ended(atlas, chat, now):
                found[name_on(atlas, chat)].append(chat)
        except Exception as exc:
            wrong[called(chat)] = exc
    return found, wrong


def called(thing: Item | str) -> str:
    if isinstance(thing, str):
        return f"conversation {thing}"
    key = "a name of its own" if kind(thing.namespace) in NAMED_BY_A_MODEL else thing.key
    return f"{'/'.join(thing.namespace)}: {key}"


def by_kind(things: Iterable[Item | str]) -> dict[str, int]:
    names = ["conversation" if isinstance(t, str) else kind(t.namespace) for t in things]
    return dict(sorted(Counter(names).items()))


def is_kept(store: BaseStore, customer_id: str) -> bool:
    return is_revoked(store, customer_id) or on_hold(store, customer_id)


def take_out(
    atlas: CompiledStateGraph, customer_id: str, things: list[Item | str], now: datetime
) -> Wrong:
    """Look at each once more, and delete it. The caller holds all of her places. One
    that can't be deleted doesn't keep the others."""
    store, gone, wrong = atlas.store, [], {}
    if not may_clean(store) or is_kept(store, customer_id):
        return {}
    line = store, customer_id or None
    try:
        write_line(*line, "wants to clean", "the clock", over=by_kind(things))
    except Exception as exc:  # no line, so nothing is deleted
        return {f"the daybook, for {customer_id or 'everybody'}": exc}
    for thing in things:
        try:
            if isinstance(thing, str):
                if has_ended(atlas, thing, now):
                    end_conversation(atlas, customer_id, thing)
                    gone.append(thing)
            else:
                row = store.get(thing.namespace, thing.key)
                if row and is_over(atlas, row, now):
                    store.delete(row.namespace, row.key)
                    gone.append(row)
        except Exception as exc:
            wrong[called(thing)] = exc
    try:
        write_line(*line, "cleaned", "the clock", deleted=by_kind(gone))
    except Exception as exc:
        wrong[f"the daybook, for {customer_id or 'everybody'}"] = exc
    return wrong


def end_conversation(atlas: CompiledStateGraph, customer_id: str, chat: str) -> None:
    """Its list of changes first: if this is cut off, the conversation brings us back."""
    for row in _own_items(atlas.store, ("customer", customer_id or "unknown", "changes")):
        if row.value.get("thread") == chat:
            atlas.store.delete(row.namespace, row.key)
    atlas.checkpointer.delete_thread(chat)
    LIVE.pop(chat, None)


def without_an_end(store: BaseStore) -> list[str]:
    """Kinds of things that are kept, and nobody has said for how long."""
    names = set()
    for ns in _every(lambda n: store.list_namespaces(limit=1000, offset=n)):
        if kind(ns) not in ENDS:
            names.add(kind(ns))
        elif kind(ns) == "profile":
            keys = {row.key for row in _own_items(store, ns)} - set(KEEP_FOR) - FOR_GOOD
            names |= {f"the note {key!r}" for key in keys}
    return sorted(names)


# --- May it clean? A lead's yes ------------------------------------------------------


def the_days() -> dict[str, int | str]:
    return ENDS | {f"profile/{key}": limit.days for key, limit in KEEP_FOR.items()}


def allow(store: BaseStore) -> None:
    store.put(("cleaning",), "allowed", {"days": the_days()}, index=False)


def disallow(store: BaseStore) -> None:
    store.delete(("cleaning",), "allowed")


def may_clean(store: BaseStore) -> bool:
    """A yes to 90 days isn't a yes to 9."""
    row = store.get(("cleaning",), "allowed")
    return row is not None and row.value["days"] == the_days()


# --- Not now: somebody needs this ----------------------------------------------------


def on_hold(store: BaseStore, customer_id: str) -> bool:
    return bool(customer_id) and store.get(("hold",), customer_id) is not None


def hold(store: BaseStore, customer_id: str, look_again: date) -> None:
    """Nothing of hers is deleted until a person ends it. The caller has all of her
    places, so no deletion is halfway through."""
    row = {"look_again": look_again.isoformat()}
    store.put(("hold",), customer_id, row, index=False)


def end_hold(store: BaseStore, customer_id: str) -> None:
    store.delete(("hold",), customer_id)


def holds(store: BaseStore) -> dict[str, date]:
    rows = _own_items(store, ("hold",))
    return {row.key: date.fromisoformat(row.value["look_again"]) for row in rows}
