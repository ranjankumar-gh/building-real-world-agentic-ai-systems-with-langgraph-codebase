"""Chapter 25, "Choosing Your Stack" - the job of `atlas/job_plain.py`, with LangGraph.

`build`, `begin`, and `resume` are what the library needs from you. They make a job that
waits for days and goes on in another program. The rest is what I had to add before it
stood the same bad days as the list: a claim, so that two answers can't both count
(Chapter 22), a refusal of a second message, which would drop the question (Chapter 11),
a search for the jobs that a dead program left (Chapter 10), a count of tries, and the
names of the jobs that stand still.

The limits in `atlas/job_plain.py` hold here, too, except that a step's result doesn't
have to be JSON, and that no transaction stays open while a step runs."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from psycopg import Connection


class Job(TypedDict, total=False):
    words: str
    wants: dict
    said: dict
    reply: str


def on(name: str) -> dict:
    return {"configurable": {"thread_id": name}}


def build(
    read: Callable[[str], dict],
    pay: Callable[[str, dict], str],
    saver: BaseCheckpointSaver,
) -> CompiledStateGraph:
    def read_it(job: Job) -> dict:
        return {"wants": read(job["words"])}

    def ask(job: Job) -> dict:
        return {"said": interrupt(job["wants"])}

    def pay_it(job: Job, config: RunnableConfig) -> dict:
        if not job["said"]["yes"]:
            return {"reply": "Not approved."}
        name = config["configurable"]["thread_id"]
        return {"reply": pay(f"refund:{name}", job["wants"])}

    graph = StateGraph(Job)
    graph.add_node("read", read_it)
    graph.add_node("ask", ask)
    graph.add_node("pay", pay_it)
    graph.add_edge(START, "read")
    graph.add_edge("read", "ask")
    graph.add_edge("ask", "pay")
    graph.add_edge("pay", END)
    return graph.compile(checkpointer=saver)


def begin(graph: CompiledStateGraph, name: str, words: str) -> dict:
    return graph.invoke({"words": words}, on(name), durability="sync")


def resume(graph: CompiledStateGraph, name: str, yes: bool, by: str) -> dict:
    said = Command(resume={"yes": yes, "by": by})
    return graph.invoke(said, on(name), durability="sync")


# --- What the library doesn't do by itself ---------------------------------------

log = logging.getLogger(__name__)
LIMIT = 3  # tries, and then a person has to look
TRIES = "CREATE TABLE IF NOT EXISTS tries (id text PRIMARY KEY, n int NOT NULL)"


@contextmanager
def claim(db: Connection, name: str, wait: bool = True) -> Iterator[bool]:
    """One program at a time. The claim ends with the connection. An answer waits for
    its turn, and the clock passes by."""
    if not db.autocommit or db.info.transaction_status:
        raise ValueError("open the connection with autocommit=True")
    lock = "pg_advisory_lock" if wait else "pg_try_advisory_lock"
    ask = f"SELECT {lock}(hashtextextended(%s, 0))"
    ours = db.execute(ask, [name]).fetchone()[0] is not False
    try:
        yield ours
    finally:
        if ours:
            db.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", [name])


def counted(db: Connection, name: str, go: Callable[[], dict]) -> None:
    """Count the try before it starts, so that a dead program's try counts, too."""
    count = """INSERT INTO tries VALUES (%s, 1) ON CONFLICT (id)
        DO UPDATE SET n = tries.n + 1 WHERE tries.n < %s"""
    if db.execute(count, [name, LIMIT]).rowcount:
        go()
        db.execute("DELETE FROM tries WHERE id = %s", [name])


def start(graph: CompiledStateGraph, db: Connection, name: str, words: str) -> bool:
    """False if there's a job of that name already."""
    with claim(db, name):
        if graph.get_state(on(name)).created_at:
            return False
        counted(db, name, lambda: begin(graph, name, words))
        return True


def answer(
    graph: CompiledStateGraph, db: Connection, name: str, yes: bool, by: str
) -> bool:
    """The first answer counts. False if nobody was waiting for this one."""
    with claim(db, name):
        if not graph.get_state(on(name)).interrupts:
            return False
        counted(db, name, lambda: resume(graph, name, yes, by))
        return True


def pick_up(
    graph: CompiledStateGraph, db: Connection, steps: tuple[str, ...] = ("read", "pay")
) -> None:
    """Have a clock call this every minute. It goes on with what a dead program left,
    and passes by what somebody is working on."""
    for (name,) in db.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall():
        try:
            with claim(db, name, wait=False) as ours:
                if ours and set(graph.get_state(on(name)).next) & set(steps):
                    go = partial(graph.invoke, None, on(name), durability="sync")
                    counted(db, name, go)
        except Exception:  # one bad job mustn't stop the others
            log.exception("%s stays where it was", name)


def standing_still(
    graph: CompiledStateGraph, db: Connection, days: float = 3
) -> list[str]:
    """Jobs for a person: failed three times, or not moved for days, whatever the
    reason. After a look, delete the row in `tries`, and a failed one goes on."""
    rows = """SELECT DISTINCT thread_id, coalesce(n, 0) FROM checkpoints
        LEFT JOIN tries ON id = thread_id"""
    found, old = [], datetime.now(UTC) - timedelta(days=days)
    for name, tries in db.execute(rows).fetchall():
        saved = graph.get_state(on(name))
        moved = datetime.fromisoformat(saved.created_at)
        if "reply" not in saved.values and (tries >= LIMIT or moved < old):
            found.append(name)
    return found
