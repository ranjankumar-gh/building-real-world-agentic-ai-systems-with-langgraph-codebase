"""Chapter 27: a small world for SLA Watch, with a clock that we can move.

Atlas itself is only a graph with nothing in it here, because SLA Watch uses its store,
its clock, and its claims, and never asks it anything. Everything else is real: Postgres,
the saver, the claims, the login."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from atlas.desk import PretendDesk
from atlas.door import Pass, signed, token_for
from atlas.serve import DAY, HOUR, Copy
from atlas.sla_watch import Watch, WatchDoor, saves, set_up

KEY = b"only for tests"
NOON = 1_785_931_200.0  # August 5, 2026, 12:00 UTC


def token(name: str = "lee", role: str = "support_lead") -> str:
    return token_for(KEY, Pass(name, role), DAY)  # longer than any run of the tests


def ticket(number: str, customer: str, hours: float, now: float = NOON) -> dict:
    since = now - hours * HOUR
    return {"id": number, "customer": customer, "since": since, "version": 1}


class Clocked:
    """Mixed in, so that every part of `Copy` reads the same made-up time."""

    time = NOON

    def now(self) -> float:
        return Clocked.time


class ClockedWatch(Clocked, Watch):
    pass


def set_up_all(dsn: str) -> None:
    with PostgresSaver.from_conn_string(dsn) as saver:
        saver.setup()
    with PostgresStore.from_conn_string(dsn) as store:
        store.setup()
    set_up(dsn)


def empty(dsn: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute("TRUNCATE checkpoints, checkpoint_writes, checkpoint_blobs, store")
        db.execute("TRUNCATE sla_watch.checkpoints, sla_watch.checkpoint_writes")
        db.execute("TRUNCATE sla_watch.checkpoint_blobs")
        db.execute("TRUNCATE sla_watch.check_ins, sla_watch.no_mail RESTART IDENTITY")


@contextmanager
def world(
    dsn: str, tickets: list[dict], kind: type[Watch] = ClockedWatch
) -> Iterator[tuple[Watch, WatchDoor, PretendDesk, list[str]]]:
    """A watch, its door, the desk, and what a person has been told."""
    keep = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    desk, told = PretendDesk(tickets), []
    quiet = StateGraph(MessagesState)
    quiet.add_node("nothing", lambda state: {})
    quiet.add_edge(START, "nothing")
    with (
        ConnectionPool(dsn, kwargs=keep, max_size=10) as rows,
        ConnectionPool(dsn, min_size=1, max_size=12, timeout=5) as claims,
        saves(dsn) as saver,
    ):
        atlas = quiet.compile(checkpointer=PostgresSaver(rows), store=PostgresStore(rows))
        watch = kind(Copy(atlas, claims, told.append), desk, saver)
        yield watch, WatchDoor(watch, signed(KEY), lambda number: None), desk, told


__all__ = ["DAY", "HOUR", "NOON", "Clocked", "ClockedWatch", "empty", "set_up_all"]
__all__ += ["ticket", "token", "world"]
