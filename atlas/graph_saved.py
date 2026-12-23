"""Atlas as Chapter 9 runs it: Chapter 7's graph, with its state saved.

See Chapter 9, "Persistence and Checkpointing". The graph itself is unchanged; it is
compiled with somewhere to save. The finished agent, in atlas/graph.py, is saved the
same way, and its `run_durable` is that chapter's `ask_saved` for all the later steps.

Importing this module needs no API key and no database. Running it calls the model:
`python -m atlas.graph_saved`. The tests put a scripted choice in its place.
"""

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from atlas.graph_triage import AtlasState, builder


def saved_atlas(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    """Chapter 7's graph, saving to whatever it is given."""
    return builder.compile(checkpointer=checkpointer)


def conversation(customer_id: str, chat_id: str) -> dict:
    """Which saved conversation to open. `customer_id` is the account's internal ID,
    looked up from the login. It is never an email address."""
    if not customer_id or not chat_id or "/" in customer_id + chat_id:
        raise ValueError("a conversation needs two IDs, with no '/' in either")
    return {"configurable": {"thread_id": f"{customer_id}/{chat_id}"}}


def standing(snapshot: StateSnapshot) -> Literal["paused", "unfinished", "finished"]:
    """What a saved conversation is waiting for, if anything."""
    if snapshot.interrupts:
        return "paused"  # it asked a person something
    if snapshot.next or snapshot.tasks:
        return "unfinished"  # it died, or it is still running somewhere
    return "finished"


async def ask_saved(text: str, config: dict, db_uri: str) -> AtlasState:
    """One question, saved to Postgres. A server opens the connection once and
    keeps it, where this opens one for each question."""
    # Imported here, so that only a run that uses the database needs its driver.
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(db_uri) as saver:
        atlas = saved_atlas(saver)
        return await atlas.ainvoke({"messages": [("user", text)]}, config)


if __name__ == "__main__":
    atlas = saved_atlas(InMemorySaver())
    config = conversation("C-1", "chat-1")
    for question in ("I'd like a refund", "What's the window?"):
        print(question)
        reply = atlas.invoke({"messages": [("user", question)]}, config)
        print("  ", reply["messages"][-1].content)
    print(standing(atlas.get_state(config)))
