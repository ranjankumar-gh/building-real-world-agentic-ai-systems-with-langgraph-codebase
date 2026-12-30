"""Chapter 25, "Do You Need LangGraph for This?" - one small job without LangGraph.

A customer asks for a refund. A model reads what she wants, a colleague says yes or no,
perhaps on Monday, and then the money goes out. `atlas/job_graph.py` does the same job
with LangGraph, and `tests/test_both_ways.py` gives both the same bad days.

Every job is one row in a table: its place, and what's known so far. A step returns the
next place and what it found out. `work` holds the row while a step runs, so nobody else
can take that job, and it saves the result and the place together. If the program dies,
its connection ends, the database lets go of the row, and the job is where it was.

What it doesn't do, and the version with LangGraph doesn't either: count the tries of a
job that keeps failing, check who says yes, or delete old rows. Chapters 22 to 24 have
those for Atlas. A connection is busy, with an open transaction, for as long as a step
takes, so this is for tens of jobs at a time and not for thousands."""

import logging
from collections.abc import Callable

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger(__name__)
Step = Callable[[str, dict], tuple[str, dict]]  # name and record in, next place out

TABLE = """CREATE TABLE IF NOT EXISTS jobs (
    id text PRIMARY KEY, place text NOT NULL, record jsonb NOT NULL)"""


def the_steps(read: Callable[[str], dict], pay: Callable[[str, dict], str]) -> dict:
    """The job itself. `read` calls a model, and `pay` calls the payment service."""

    def read_it(name: str, record: dict) -> tuple[str, dict]:
        return "wait for a person", {"wants": read(record["words"])}

    def pay_it(name: str, record: dict) -> tuple[str, dict]:
        return "done", {"reply": pay(f"refund:{name}", record["wants"])}

    return {"read": read_it, "pay": pay_it}


def work(db: Connection, name: str, steps: dict[str, Step]) -> None:
    """Do this job's steps until it's done, or waits, or somebody else has it."""
    held = "SELECT place, record FROM jobs WHERE id = %s FOR UPDATE SKIP LOCKED"
    while True:
        with db.transaction(), db.cursor(row_factory=dict_row) as rows:
            job = rows.execute(held, [name]).fetchone()
            if job is None or job["place"] not in steps:
                return
            place, found = steps[job["place"]](name, job["record"])
            save = "UPDATE jobs SET place = %s, record = record || %s WHERE id = %s"
            rows.execute(save, [place, Jsonb(found), name])


def start(db: Connection, name: str, words: str, steps: dict[str, Step]) -> bool:
    """False if there's a job of that name already, so a second message changes nothing."""
    new = "INSERT INTO jobs VALUES (%s, 'read', %s) ON CONFLICT DO NOTHING"
    if not db.execute(new, [name, Jsonb({"words": words})]).rowcount:
        return False
    work(db, name, steps)
    return True


def answer(
    db: Connection, name: str, yes: bool, by: str, steps: dict[str, Step]
) -> bool:
    """The first answer counts. False if nobody was waiting for this one."""
    place, found = ("pay", {}) if yes else ("done", {"reply": "Not approved."})
    said = """UPDATE jobs SET place = %s, record = record || %s
        WHERE id = %s AND place = 'wait for a person'"""
    if not db.execute(said, [place, Jsonb({**found, "by": by}), name]).rowcount:
        return False
    work(db, name, steps)
    return True


def pick_up(db: Connection, steps: dict[str, Step]) -> None:
    """Have a clock call this every minute. It goes on with what a dead program left."""
    left = "SELECT id FROM jobs WHERE place = ANY(%s)"
    for (name,) in db.execute(left, [list(steps)]).fetchall():
        try:
            work(db, name, steps)
        except Exception:  # one bad job mustn't stop the others
            log.exception("%s stays where it was", name)
