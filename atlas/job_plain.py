"""Chapter 25, "Choosing Your Stack" - one small job, kept in a list.

A customer asks for a refund. A model reads what she wants, a colleague says yes or no,
perhaps on Monday, and then the money goes out. `atlas/job_graph.py` does the same job
with LangGraph, and `tests/test_both_ways.py` gives both the same bad days.

Every job is one row: its place, what's known so far, how often this place was tried and
when last, and since when the job has been there. A step returns the next place and what
it found out.
`work` holds the row while a step runs, so nobody else can take that job, and it saves
the result and the place together. If the program dies, its connection ends, the
database lets go of the row, and the job is where it was.

A clock tries a step again after 6 minutes, and then after 36 more, so an outage of half
an hour doesn't use up all three tries. A job that has been at one place for 12 hours is
left alone, because a payment service may forget a name, some after a day, and would
then pay again. `standing_still` names those jobs, those that failed three times, and
those that wait for a yes that long.

What to do with a job that `standing_still` names: if its place is "pay", ask the payment
service first whether the money has gone. If it has, this ends the job:

    UPDATE jobs SET place = 'done', record = record || '{"reply": "It is paid."}'
        WHERE id = 'the job'

If it hasn't, this lets the clock go on:

    UPDATE jobs SET tries = 0, since = now() WHERE id = 'the job'

A job that waits for a yes needs its colleague, and not these lines. A late yes counts.

What to know before you copy it:

- Each program needs a connection of its own, opened with `autocommit=True`. The
  functions refuse any other, because a stop could undo the record of a payment.
- When a connection has broken, open a new one before the next `pick_up`.
- A step may run again after a stop. If your payment service doesn't know names, call
  `pick_up` without the step "pay", and look at what `standing_still` names. If it
  forgets them in less than a day, make `OLD` shorter.
- A step that hangs holds its row and its connection, and `pick_up` hangs with it. Give
  every call a time limit. `standing_still` names the job, if another program calls it.
- A yes is for what the record says when it's paid, not for what the colleague saw. If
  the record can change during the wait, put a number on each question (Chapter 11).
- A result has to be JSON. If it isn't, the step has run, can't be saved, and runs again.
- A row is held in an open transaction for as long as its step takes, so this is for
  tens of jobs at a time and not for thousands.
- It doesn't check who says yes, and it never deletes a row (Chapters 23 and 24)."""

import logging
from collections.abc import Callable

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = logging.getLogger(__name__)
Step = Callable[[str, dict], tuple[str, dict]]  # name and record in, next place out
LIMIT = 3  # tries of one step, and then a person has to look
OLD = "since < now() - interval '12 hours'"  # the clock leaves these to a person

TABLE = """CREATE TABLE IF NOT EXISTS jobs (
    id text PRIMARY KEY, place text NOT NULL, record jsonb NOT NULL,
    tries int NOT NULL DEFAULT 0, tried timestamptz,
    since timestamptz NOT NULL DEFAULT now())"""


def the_steps(read: Callable[[str], dict], pay: Callable[[str, dict], str]) -> dict:
    """The job itself. `read` calls a model, and `pay` calls the payment service."""

    def read_it(name: str, record: dict) -> tuple[str, dict]:
        return "wait for a person", {"wants": read(record["words"])}

    def pay_it(name: str, record: dict) -> tuple[str, dict]:
        return "done", {"reply": pay(f"refund:{name}", record["wants"])}

    return {"read": read_it, "pay": pay_it}


def check(db: Connection) -> None:
    if not db.autocommit or db.info.transaction_status:
        raise ValueError("open the connection with autocommit=True")


def work(db: Connection, name: str, steps: dict[str, Step], busy: str = "") -> None:
    """Do this job's steps until it's done, or waits, or has failed three times."""
    check(db)
    count = f"""UPDATE jobs SET tries = tries + 1, tried = now() WHERE id = (
        SELECT id FROM jobs WHERE id = %s AND place = ANY(%s) AND tries < %s
        AND (tries = 0 OR tried < now() - 6 ^ tries * interval '1 minute')
        AND NOT {OLD} FOR UPDATE {busy})"""
    hold = "SELECT place, record FROM jobs WHERE id = %s FOR UPDATE"
    save = """UPDATE jobs SET place = %s, record = record || %s, tries = 0,
        since = now() WHERE id = %s"""
    while db.execute(count, [name, list(steps), LIMIT]).rowcount:
        with db.transaction(), db.cursor(row_factory=dict_row) as rows:
            job = rows.execute(hold, [name]).fetchone()
            if job is None or job["place"] not in steps:
                return
            place, found = steps[job["place"]](name, job["record"])
            rows.execute(save, [place, Jsonb(found), name])


def start(db: Connection, name: str, words: str, steps: dict[str, Step]) -> bool:
    """False if there's a job of that name already, so a second message changes nothing."""
    check(db)
    new = "INSERT INTO jobs VALUES (%s, 'read', %s) ON CONFLICT DO NOTHING"
    if not db.execute(new, [name, Jsonb({"words": words})]).rowcount:
        return False
    work(db, name, steps)
    return True


def answer(
    db: Connection, name: str, yes: bool, by: str, steps: dict[str, Step]
) -> bool:
    """The first answer counts. False if nobody was waiting for this one."""
    check(db)
    place, found = ("pay", {}) if yes else ("done", {"reply": "Not approved."})
    said = """UPDATE jobs SET place = %s, record = record || %s, since = now()
        WHERE id = %s AND place = 'wait for a person'"""
    if not db.execute(said, [place, Jsonb({**found, "by": by}), name]).rowcount:
        return False
    work(db, name, steps)
    return True


def pick_up(db: Connection, steps: dict[str, Step]) -> None:
    """Have a clock call this every minute. It goes on with what a dead program left,
    and passes by what somebody is working on."""
    left = "SELECT id FROM jobs WHERE place = ANY(%s)"
    for (name,) in db.execute(left, [list(steps)]).fetchall():
        try:
            work(db, name, steps, "SKIP LOCKED")
        except Exception:  # one bad job mustn't stop the others
            log.exception("%s stays where it was", name)


def standing_still(db: Connection) -> list[str]:
    """Jobs for a person: failed three times, or not moved for 12 hours, whatever the
    reason. The clock leaves alone the ones that are named here, and only those."""
    still = f"""SELECT id FROM jobs WHERE place <> 'done'
        AND (tries >= %s OR {OLD}) ORDER BY since"""
    return [name for (name,) in db.execute(still, [LIMIT])]
