"""Chapter 25, "Do You Need LangGraph for This?" - the job of `atlas/job_plain.py`,
with LangGraph.

`build`, `begin`, and `resume` are what the library needs from you. They make a job that
waits for days and goes on in another program. The rest is what I had to add before it
stood the same bad days as the plain version: a claim, so that two answers can't both
count (Chapter 22), a refusal of a second message, which would drop the question (Chapter
11), and a search for the jobs that a dead program left (Chapter 10)."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from psycopg import Connection

log = logging.getLogger(__name__)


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


def begin(graph: CompiledStateGraph, name: str, words: str) -> None:
    graph.invoke({"words": words}, on(name), durability="sync")


def resume(graph: CompiledStateGraph, name: str, yes: bool, by: str) -> str:
    said = Command(resume={"yes": yes, "by": by})
    return graph.invoke(said, on(name), durability="sync")["reply"]


# --- What the library doesn't do by itself ---------------------------------------


@contextmanager
def claim(db: Connection, name: str) -> Iterator[bool]:
    """One program at a time. The claim ends with the connection."""
    ask = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))"
    ours = db.execute(ask, [name]).fetchone()[0]
    try:
        yield ours
    finally:
        if ours:
            db.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", [name])


def start(graph: CompiledStateGraph, db: Connection, name: str, words: str) -> bool:
    """False if there's a job of that name already."""
    with claim(db, name) as ours:
        if not ours or graph.get_state(on(name)).created_at:
            return False
        begin(graph, name, words)
        return True


def answer(
    graph: CompiledStateGraph, db: Connection, name: str, yes: bool, by: str
) -> bool:
    """The first answer counts. False if nobody was waiting for this one."""
    with claim(db, name) as ours:
        if not ours or not graph.get_state(on(name)).interrupts:
            return False
        resume(graph, name, yes, by)
        return True


def pick_up(graph: CompiledStateGraph, db: Connection) -> None:
    """Have a clock call this every minute. It goes on with what a dead program left."""
    for (name,) in db.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall():
        try:
            with claim(db, name) as ours:
                saved = graph.get_state(on(name))
                if ours and saved.next and not saved.interrupts:
                    graph.invoke(None, on(name), durability="sync")
        except Exception:  # one bad job mustn't stop the others
            log.exception("%s stays where it was", name)
