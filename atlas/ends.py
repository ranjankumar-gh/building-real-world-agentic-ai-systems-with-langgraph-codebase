"""Chapter 24, "Patterns from Production" - when does each thing end, and who takes it out?

Chapter 9 asks how long a conversation is kept, and Chapter 13 asks it about a note. The
answers were in the text, and nothing in Atlas ever deleted anything because it was old.
`ENDS` has an answer for each kind of thing that Atlas keeps: a number of days, or the
reason why there's none. A kind that isn't in it gets a line in the daily report.

- A row ends so many days after it was last written. A note about a customer has a day of
  its own (`still_good` in `atlas/memory.py`), and so far it was only hidden.
- A conversation ends so many days after its last save, and never while somebody waits for
  an answer: a question to a person, a run that stopped, or a promise (`why_waiting`).
  A refund that waits for a step with another name looks finished (Chapter 22), and it's
  kept all the same, because her own message is still the last one.
- Nothing is taken out for a customer who's stopped, or while everybody is (Chapter 23), or
  whom a lead has set aside, for a dispute, say.

`Copy.sweep` (`atlas/serve.py`) does the work once a day. For each customer, it first takes
all of her places, as an erasure does. So none of her runs is going, and nothing is written
between the look and the deletion. If one is going, she's left for tomorrow.

Before you switch this on for a database that has been filling up, print what `old_rows` and
`old_chats` return, and read it. They delete nothing.

What this doesn't do. Backups and traces have ends of their own. A customer who writes in a
conversation that has ended is refused, as if it had never existed, and has to start a new
one. `old_chats` reads every save there is, as `waiting` does. The days are guesses: yours come
from whoever answers for the data.
"""

from collections import defaultdict
from datetime import datetime, timedelta

from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore, Item

from atlas.alerts import why_waiting
from atlas.containment import is_revoked
from atlas.erasure import _every, _own_items
from atlas.live import LIVE, owner
from atlas.memory import still_good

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
    "set_aside": "only a person takes it back",
    "clock": "one row for each job, and it's written over",
    "sla_watch": "Chapter 27: a ticket that's gone from here is flagged again",
}


def kind(namespace: tuple[str, ...]) -> str:
    return namespace[2] if namespace[0] == "customer" else namespace[0]


def whose(namespace: tuple[str, ...]) -> str:
    return namespace[1] if namespace[0] == "customer" else ""


def is_over(what: Item, now: datetime) -> bool:
    if kind(what.namespace) == "profile":
        return not still_good(what, now)
    days = ENDS.get(kind(what.namespace))
    return isinstance(days, int) and now - what.updated_at > timedelta(days=days)


def has_ended(atlas: CompiledStateGraph, chat: str, now: datetime) -> bool:
    saved = atlas.get_state({"configurable": {"thread_id": chat}})
    if not saved.created_at or why_waiting(saved):
        return False
    age = now - datetime.fromisoformat(saved.created_at)
    return age > timedelta(days=ENDS["conversation"])


Things = dict[str, list[Item | str]]  # by customer: rows, and names of conversations


def old_rows(atlas: CompiledStateGraph, now: datetime) -> Things:
    store, found = atlas.store, defaultdict(list)
    for ns in _every(lambda n: store.list_namespaces(limit=1000, offset=n)):
        if isinstance(ENDS.get(kind(ns)), int) or kind(ns) == "profile":
            for row in _own_items(store, ns):
                if is_over(row, now):
                    found[whose(ns)].append(row)
    return found


def old_chats(atlas: CompiledStateGraph, now: datetime) -> Things:
    """One save that can't be read ends this look, and `Copy.sweep` tells a person."""
    found = defaultdict(list)
    saves = atlas.checkpointer.list(None)
    for chat in {save.config["configurable"]["thread_id"] for save in saves}:
        if has_ended(atlas, chat, now):
            saved = atlas.get_state({"configurable": {"thread_id": chat}})
            found[owner(saved) or ""].append(chat)
    return found


def take_out(
    atlas: CompiledStateGraph, customer_id: str, things: list[Item | str], now: datetime
) -> list[Exception]:
    """Look at each once more, and delete it. The caller holds all of her places. One
    that can't be deleted doesn't keep the others."""
    store, errors = atlas.store, []
    if is_revoked(store, customer_id) or is_set_aside(store, customer_id):
        return []
    for thing in things:
        try:
            if isinstance(thing, str):
                if has_ended(atlas, thing, now):
                    end_conversation(atlas, customer_id, thing)
            else:
                row = store.get(thing.namespace, thing.key)
                if row and is_over(row, now):
                    store.delete(row.namespace, row.key)
        except Exception as exc:
            errors.append(exc)
    return errors


def end_conversation(atlas: CompiledStateGraph, customer_id: str, chat: str) -> None:
    """Its list of changes first: if this is cut off, the conversation brings us back."""
    for row in _own_items(atlas.store, ("customer", customer_id or "unknown", "changes")):
        if row.value["thread"] == chat:
            atlas.store.delete(row.namespace, row.key)
    atlas.checkpointer.delete_thread(chat)
    LIVE.pop(chat, None)


def without_an_end(store: BaseStore) -> list[str]:
    """Kinds of things that are kept, and nobody has said for how long."""
    kept = _every(lambda n: store.list_namespaces(max_depth=3, limit=1000, offset=n))
    return sorted({kind(ns) for ns in kept} - set(ENDS))


# --- Not now: somebody may need this ---------------------------------------------


def is_set_aside(store: BaseStore, customer_id: str) -> bool:
    return bool(customer_id) and store.get(("set_aside",), customer_id) is not None


def set_aside(store: BaseStore, customer_id: str) -> None:
    """Nothing of hers ends until somebody takes this back."""
    store.put(("set_aside",), customer_id, {}, index=False)


def take_back(store: BaseStore, customer_id: str) -> None:
    store.delete(("set_aside",), customer_id)
