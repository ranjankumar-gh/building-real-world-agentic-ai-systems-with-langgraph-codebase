"""One copy of Atlas as a program of its own, for tests/test_serve.py to run and kill.

It reads one command a line and prints one answer a line. The database is real, and so
are the graph, its rules, and `atlas/serve.py`. The models are scripted. The refund
service is a table in the same database, because a real service outlives this program,
and it pays each name once. Every call to it is counted.

    python -m tests.one_copy DSN
    ["become", {"says": ["Hello."], "change": "renamed"}]
    ["message", null, "C-7", "Hi", null]
"""

import json
import os
import sys
import time
from pathlib import Path

import tests.conftest  # noqa: F401  (blocks every connection off this machine)

import psycopg  # isort: skip
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from atlas import effects, middleware, tools
from atlas import graph as graph_module
from atlas.alerts import waiting
from atlas.live import watch
from atlas.serve import Copy, lost
from tests.test_resolve_mounted import PENDING, finished_atlas, on
from tests.test_shared_point import Scripted
from tests.versions import CHANGES

TABLES = (
    "CREATE TABLE IF NOT EXISTS paid (key text PRIMARY KEY, receipt text)",
    "CREATE TABLE IF NOT EXISTS asked (key text)",
)


def pay_in(dsn: str, dies: bool) -> None:
    """The refund service, with books of its own."""

    def charge(key: str, ticket_id: str, amount: float) -> str:
        receipt = effects.receipt_text(ticket_id, amount)
        with psycopg.connect(dsn, autocommit=True) as books:
            books.execute("INSERT INTO asked VALUES (%s)", [key])
            pay = "INSERT INTO paid VALUES (%s, %s) ON CONFLICT DO NOTHING"
            books.execute(pay, [key, receipt])
        if dies:
            os._exit(9)  # the money has gone, and nothing here has written that down
        return receipt

    def find(key: str) -> str | None:
        with psycopg.connect(dsn) as books:
            row = books.execute("SELECT receipt FROM paid WHERE key = %s", [key])
            return (row.fetchone() or [None])[0]

    from atlas import graph_refund

    for module in (graph_module, graph_refund):
        for name, stand_in in (("charge_refund", charge), ("find_refund", find)):
            if hasattr(module, name):
                setattr(module, name, stand_in)


class Speaks(Scripted):
    """Says its lines. "HOLD" waits for the file to go away, and "DIE" kills this."""

    def _generate(self, *args, **kwargs):
        reply = super()._generate(*args, **kwargs)
        said = reply.generations[0].message.text
        if said.startswith("HOLD "):
            _, file, text = said.split(" ", 2)
            Path(file + ".here").touch()
            while Path(file).exists():
                time.sleep(0.02)
            reply.generations[0].message.content = text
        if said == "DIE":
            os._exit(9)
        return reply


def become(dsn: str, given: dict, saves: ConnectionPool, open_pools: list) -> dict:
    """A fresh copy, and the commands it takes. The old one's claims are let go."""
    pay_in(dsn, given.get("dies_after_paying", False))
    lines = [PENDING if line == "PENDING" else line for line in given.get("says", [])]
    while open_pools:
        open_pools.pop().close()
    claims = ConnectionPool(
        dsn, min_size=1, max_size=given.get("claims", 5), timeout=2, open=True
    )
    open_pools.append(claims)
    atlas = finished_atlas(
        Speaks(messages=iter(lines), seen=[]), PostgresSaver(saves), PostgresStore(saves)
    )
    if change := given.get("change"):
        atlas = CHANGES[change](atlas)
    copy = Copy(atlas, claims, send=lambda text: say(["sent", text]))
    return {
        "message": copy.message,
        "answer": copy.answer,
        "pick_up": copy.pick_up,
        "tick": copy.tick,
        "leave": copy.leave,
        "stands": copy.stands,
        "lost": lambda: lost(atlas),
        "waiting": lambda: [[name, why] for _, name, why in waiting(atlas)],
        "watch": lambda *who: list(watch(atlas, *who)),
        "ask": lambda chat: atlas.get_state(on(chat)).interrupts[0].id,
        "on_time": lambda job, every, slow: copy.on_time(
            job, every, lambda: (say("struck"), time.sleep(slow))
        ),
        "deadly": lambda job, every: copy.on_time(job, every, lambda: os._exit(9)),
    }


def say(what: object) -> None:
    print(json.dumps(what), flush=True)


def main() -> None:
    dsn, pools, do = sys.argv[1], [], {}
    tools._OWNERS["T-1001"] = "C-7"
    middleware.summarizer._summary_model = Scripted(messages=iter([]), seen=[])
    keep = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    with ConnectionPool(dsn, kwargs=keep, max_size=10, open=True) as saves:
        say("warm")
        for line in sys.stdin:
            name, *args = json.loads(line)
            try:
                if name == "become":
                    do, out = become(dsn, args[0], saves, pools), "ready"
                else:
                    out = do[name](*args)
            except Exception as why:
                out = type(why).__name__
            say(out)
    os._exit(0)


if __name__ == "__main__":
    main()
