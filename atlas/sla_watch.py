"""Chapter 27, "Capstone" - SLA Watch: a word to customers who have waited too long.

Once an hour, it looks for customers who have waited longer than a day, and asks a lead
for each of them: may I write to her? After a yes, one fixed message goes out. There's
no model in it, and nothing in it chooses its own next step, so it isn't an agent.

`Watch` is Atlas's own `Copy` (Chapter 22) with two more jobs on its clock, to look and
to clean, and `WatchDoor` is Atlas's `Door` (Chapter 23) with three more ways in. What's
reused: the claim, the clock and its three tries, the daily report, the login, the
daybook, the stop, her wishes (Chapter 13), `forget`, and the cleaning (Chapter 24).
What's new:

- a graph with two steps, `ask` and `write`. It keeps the question and the answer. Its
  saves are in a schema of their own, because Atlas's clock would take every conversation
  in its tables for one of Atlas's, count it, and delete it on its own day;
- the table `check_ins`, one row for each question. The database allows one open row for
  a customer, and `tried` can be set only once, right before the message goes out;
- the table `no_mail`, for customers who wrote to Atlas that they want no messages, in
  more ways than Chapter 13 looks for (`STOP_WRITING`).

So a message is tried once, whoever asks twice: two answers at the same moment, a clock
that carries on what a dead program left, or an old save that's run again. The price is
that a program that dies in the middle leaves a message about which nobody knows. The
daily report names it. Look in the mail service, and then call `settle`. Until you do,
she isn't written to again, and her row stays. If you say "not sent" and it was, she's
asked about again, and gets it twice after another yes.

Right before the message, `why_not` looks again: has somebody stopped Atlas for her, does
she want no email, has anything on the tickets changed since the lead saw them? If one of
these can't be read, nothing is sent, and the clock tries again until the yes is a day
old. A question goes when its facts change, or after three days, and the next look asks
anew if she's still waiting. An answer that isn't True or False leaves it open. A no
also takes back a yes, as long as the message hasn't been tried.

What this doesn't do:

- If you put back a backup, a message that went out after it can go out again. Its name
  starts over, too, so the mail service won't help. Before you start any copy, call
  `Door.stop`, and compare the open questions with what the mail service has sent.
- The mail service, or the mail itself, can deliver one message twice.
- It sets no time limit. If your mail service or ticket system hangs, so does this copy's
  clock, with the daily report. `atlas/desk.py` asks both for a limit.
- Some wishes will be missed. `STOP_WRITING` is a list of phrases, and it sees only what
  she writes through `WatchDoor.message`, from the day on which you start to use it.
- In the moment between the last look and the message, a ticket can still be closed.
- A day is 24 hours, on Sundays too, and all of this is in UTC. What "waits for us" means
  is up to your ticket system (`atlas/desk.py`).
- Customers whom it may not write to are in the daily report, and need a person. So are
  those who are waiting in the quiet week after a message or a no.
- `forget` also deletes when she was last written to, and that she wants no messages. If
  the ticket system still has her waiting, the next look asks about her, and after a yes
  she's written to, even if the last message was an hour ago.
- If the clock is put back, it looks again when it has caught up. The report says so.
- The clock and the daily report are Atlas's. If its last copy is down, nobody hears
  about it from here. A report that doesn't come is the sign.

Run `set_up` once for each release, like the other tables. If you change a step's name,
a question that waits for the old one is asked again.
"""

import logging
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypedDict

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from atlas import ends
from atlas.audit import EVERYBODY, write_line
from atlas.containment import is_revoked, revocation_ns
from atlas.desk import Desk, Waiting
from atlas.door import LEAD, Door
from atlas.erasure import ErasureReport
from atlas.live import Busy
from atlas.memory import AGREED, ASK_FIRST, NEVER
from atlas.memory import contact_wishes, load_wishes, profile_ns
from atlas.serve import DAY, HOUR, Copy, on, open_copy

log = logging.getLogger(__name__)

LATE = DAY  # ask about a customer who has waited longer than this
QUIET = 7 * DAY  # after a message or a no, leave her and the lead alone for so long
QUESTION, YES = 3 * DAY, DAY  # how long a question is good for, and a yes
AT_MOST = 20  # open questions, so that somebody reads them

# "No more emails please", "Don't contact me", "unsubscribe". Wider than `NEVER`, because
# here a mistake is cheap: she's in the daily report, and a person writes to her. Not
# "I don't see your email."
STOP_WRITING = re.compile(
    r"\bunsubscribe\b|\bleave (?:me|us) alone\b|\bopt(?:ing)? out\b"
    r"|\b(?:take|remove) (?:me|us) (?:off|from)\b"
    r"|\bonly (?:call|phone|text|ring) (?:me|us)\b|\b(?:call|phone|text) (?:me|us) only\b"
    r"|(?:(?<!\byou )\b(?:do not|don['\u2019]?t|never)|\bno (?:more|further)"
    r"|(?<!\bdid you )(?<!n['\u2019]t )(?<!\bdo not )\b(?:stop|quit))\s+"
    r"(?:(?!see|saw|get|got|have|recei|find|underst|know|open|answer|repl|stop)"
    r"[\w'\u2019]+\s+){0,4}(?:e-?mail|messag|contact|writ|letter|newsletter)",
    re.IGNORECASE,
)

SCHEMA = "sla_watch"
TABLE = """
CREATE TABLE IF NOT EXISTS sla_watch.check_ins (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer text NOT NULL,
    tickets jsonb NOT NULL,  -- as the lead sees them
    asked float8 NOT NULL,   -- all times are in seconds since 1970, by `Copy.now`
    tried float8,            -- set once, right before the message goes out
    came_of text, ended float8);
CREATE UNIQUE INDEX IF NOT EXISTS one_open
    ON sla_watch.check_ins (customer) WHERE came_of IS NULL"""
NO_MAIL = "CREATE TABLE IF NOT EXISTS sla_watch.no_mail (customer text PRIMARY KEY)"


class CheckIn(TypedDict, total=False):
    id: int
    customer: str
    tickets: list[Waiting]
    said: dict[str, Any]  # yes, by, at, and why if the clock said no


def text(tickets: list[Waiting]) -> str:
    """The whole message. It's true whenever it goes out, and it promises nothing."""
    which = ", ".join(ticket["id"] for ticket in tickets)
    sorry = "We're sorry that it's taking so long."
    return f"Hello. We still owe you an answer on {which}. {sorry}"


def named(number: int) -> str:
    return f"check-in-{number}"


class Watch(Copy):
    def __init__(
        self,
        copy: Copy,
        desk: Desk,
        saver: BaseCheckpointSaver,
        send: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(copy.atlas, copy.claims, send or copy.send)
        self.desk, self.store = desk, copy.atlas.store
        graph = StateGraph(CheckIn)
        graph.add_node("ask", self.ask)
        graph.add_node("write", self.write)
        graph.add_edge(START, "ask")
        graph.add_edge("ask", "write")
        self.graph = graph.compile(checkpointer=saver)

    def sql(self, ask: str, *values: Any) -> list[dict]:
        """One statement, saved before anything else happens."""
        with self.claims.connection() as db, db.cursor(row_factory=dict_row) as rows:
            rows.execute(ask, values)
            return rows.fetchall() if rows.description else []

    @contextmanager
    def only_one(self, customer: str) -> Iterator[bool]:
        """One program at a time for each customer."""
        with self.claim() as take:
            yield take(f"check-in:{customer}")

    # --- The two steps -----------------------------------------------------------

    def ask(self, job: CheckIn) -> dict:
        asked = {"write": text(job["tickets"]), "to": job["customer"]}
        return {"said": interrupt({**asked, "tickets": job["tickets"]})}

    def write(self, job: CheckIn) -> dict:
        number, said = job["id"], job["said"]
        if not said["yes"]:
            why = said.get("why", "no")
        elif self.too_old(job["customer"], said["at"]):
            why = "too late"
        else:
            why = self.why_not(job)
        if why is None:
            if not self.only_try(number):  # it was tried before, or taken back
                return {}
            try:
                self.desk.write(named(number), job["customer"], text(job["tickets"]))
            except Exception:  # it may be on its way all the same
                log.exception("nobody knows whether %s went out", named(number))
                return {}
        self.end(number, why or "sent", said["by"])
        return {}

    def only_try(self, number: int) -> bool:
        mark = """UPDATE sla_watch.check_ins SET tried = %s
            WHERE id = %s AND tried IS NULL AND came_of IS NULL RETURNING id"""
        return bool(self.sql(mark, self.now(), number))

    def too_old(self, customer: str, yes: float) -> bool:
        """A day old, or from before somebody stopped Atlas and let it go on."""
        subjects = [revocation_ns(who) for who in (EVERYBODY, customer)]
        marks = [self.store.get(who, "allowed") for who in subjects]
        since = [mark.updated_at.timestamp() for mark in marks if mark]
        return self.now() - yes > YES or any(yes <= then for then in since)

    def why_not(self, job: CheckIn) -> str | None:
        """Why she may not be written to now, whatever the lead has said."""
        if why := self.keep_away(job["customer"]):
            return why
        now = {ticket["id"]: ticket for ticket in self.desk.waiting()}
        same = all(now.get(ticket["id"]) == ticket for ticket in job["tickets"])
        return None if same else "changed"

    def keep_away(self, customer: str) -> str | None:
        if is_revoked(self.store, customer):
            return "stopped"
        wish = load_wishes(self.store, customer).get("contact_email", "")
        wrote = "SELECT 1 FROM sla_watch.no_mail WHERE customer = %s"
        if NEVER.search(wish) or self.sql(wrote, customer):
            return "doesn't want email"
        soft = self.store.get(profile_ns(customer), ASK_FIRST)
        return "wants to be asked first" if soft else None

    def end(self, number: int, came_of: str, by: str) -> bool:
        """The first ending counts. Once it's tried, only "sent" or "not sent" can end it,
        because she may have got it. The daybook gets numbers, and no words."""
        done = """UPDATE sla_watch.check_ins SET came_of = %s, ended = %s
            WHERE id = %s AND came_of IS NULL AND (tried IS NOT NULL) = %s
            RETURNING customer"""
        tried = came_of in ("sent", "not sent")
        for row in (rows := self.sql(done, came_of, self.now(), number, tried)):
            line = {"check_in": number, "came_of": came_of}
            write_line(self.store, row["customer"], "check-in came to", by, **line)
        return bool(rows)

    # --- Once an hour ------------------------------------------------------------

    def tick(self) -> None:
        super().tick()
        for job in [("check-ins", HOUR, self.look), ("old check-ins", DAY, self.tidy)]:
            try:
                if not self.leaving:
                    self.on_time(*job)
            except Exception:
                log.exception("the clock's job %r failed", job[0])

    def look(self) -> None:
        """Twice is harmless. One bad row doesn't stop the others, and `on_time` tells a
        person if it fails three times. The open questions come first, so that those that
        run out make room. Then come new ones, for whoever was asked about longest ago."""
        late, asked, failed = self.late(), [], []
        last = "SELECT customer, max(asked) AS at FROM sla_watch.check_ins GROUP BY 1"
        before = {row["customer"]: row["at"] for row in self.sql(last)}
        in_turn = sorted(late, key=lambda customer: before.get(customer, 0))
        todo = [(row["customer"], False) for row in self.open()]
        for customer, ask in todo + [(customer, True) for customer in in_turn]:
            try:
                with self.only_one(customer) as ours:
                    if not ours:
                        continue  # somebody is answering, or another copy is here
                    if ask and self.may_ask(customer):
                        asked += self.put(customer, late[customer])
                    if not ask or customer in asked:
                        self.go_on(customer)
            except Exception as why:
                log.exception("%s's check-in", customer)
                failed.append(type(why).__name__)
        self.store.put(("clock",), "last look", {"at": self.now()}, index=False)
        if asked:
            self.send(f"May I write to {', '.join(asked)}? New questions: {len(asked)}.")
        if failed:
            raise RuntimeError(f"{len(failed)} check-ins failed: {failed}")

    def late(self) -> dict[str, list[Waiting]]:
        """By customer, all of her late tickets. The longest wait comes first."""
        since, found = self.now() - LATE, defaultdict(list)
        for ticket in sorted(self.desk.waiting(), key=lambda t: t["since"]):
            if ticket["since"] < since:
                found[ticket["customer"]].append(ticket)
        return found

    def may_ask(self, customer: str) -> bool:
        if self.open(customer) or self.is_quiet(customer):
            return False
        full = sum(not row["tried"] for row in self.open()) >= AT_MOST
        return not full and self.keep_away(customer) is None

    def is_quiet(self, customer: str) -> bool:
        """Was there a message, or a no, within the last week?"""
        lately = """SELECT 1 FROM sla_watch.check_ins WHERE customer = %s
            AND came_of IN ('sent', 'no') AND ended > %s"""
        return bool(self.sql(lately, customer, self.now() - QUIET))

    def put(self, customer: str, tickets: list[Waiting]) -> list[str]:
        """A new question, unless one is open. The database sees to that."""
        new = """INSERT INTO sla_watch.check_ins (customer, tickets, asked)
            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING customer"""
        rows = self.sql(new, customer, Jsonb(tickets), self.now())
        return [row["customer"] for row in rows]

    def go_on(self, customer: str) -> None:
        """Ask her open question, take it back, or finish what a dead program left."""
        for row in self.open(customer):
            job: CheckIn = {key: row[key] for key in ("id", "customer", "tickets")}
            config = on(named(row["id"]))
            saved = self.graph.get_state(config)
            if not saved.created_at:
                self.graph.invoke(job, config, durability="sync")
            elif saved.interrupts:
                old = self.now() - row["asked"] > QUESTION
                if why := "no answer" if old else self.why_not(job):
                    self.resume(row["id"], yes=False, by="the clock", why=why)
            elif saved.next or saved.tasks:
                self.graph.invoke(None, config, durability="sync")
            elif not row["tried"]:  # a release has renamed the step that it waited for
                self.end(row["id"], "lost", "the clock")

    def resume(self, number: int, **said: Any) -> None:
        said["at"] = self.now()
        config = on(named(number))
        self.graph.invoke(Command(resume=said), config, durability="sync")

    # --- What a lead says ----------------------------------------------------------

    def open(self, customer: str | None = None) -> list[dict]:
        rows = """SELECT * FROM sla_watch.check_ins WHERE came_of IS NULL
            AND (%s::text IS NULL OR customer = %s) ORDER BY asked, id"""
        return self.sql(rows, customer, customer)

    def row(self, number: int) -> dict:
        rows = self.sql("SELECT * FROM sla_watch.check_ins WHERE id = %s", number)
        return rows[0] if rows else {}

    def answered(self, number: int, yes: bool, by: str) -> str:
        """The first yes counts, and a no takes it back if nothing has been tried. It says
        what came of it."""
        with self.only_one(self.row(number).get("customer", "")) as ours:
            if not ours:
                raise Busy(named(number))  # try again in a moment
            if not self.graph.get_state(on(named(number))).interrupts:
                taken_back = not yes and self.end(number, "no", by)
                return "no" if taken_back else "not waiting"
            said: dict[str, Any] = {"yes": yes, "by": by}
            if yes and self.now() - self.row(number)["asked"] > QUESTION:
                said = {"yes": False, "by": "the clock", "why": "no answer"}
            try:
                self.resume(number, **said)
            except Exception:  # the yes is saved, and the clock goes on with it
                log.exception("%s stays where it was", named(number))
            return self.row(number).get("came_of") or "not done yet, or nobody knows"

    # --- What a person has to hear, and what has to go -----------------------------

    def not_served(self) -> list[str]:
        """More lines for Atlas's daily report, also on a good day."""
        return [*super().not_served(), *self.on_my_list()]

    def on_my_list(self) -> list[str]:
        """What needs the ticket system comes last, so that the rest is there without it."""
        rows, now = self.open(), self.now()
        open_ = [row for row in rows if not row["tried"]]
        lines = [f"Check-ins: last look {self.looked()}. Open questions: {len(open_)}."]
        if open_:
            days = (now - open_[0]["asked"]) / DAY
            lines.append(f"The oldest has waited {days:.0f} days for a lead.")
        lines += [
            f"Nobody knows whether {row['customer']} got check-in {row['id']}."
            for row in rows
            if row["tried"]
        ]
        if not ends.may_clean(self.store) and (old := self.old()):
            lines.append(f"Check-ins past their end, and not deleted: {len(old)}.")
        try:
            late = self.late()
        except Exception:
            log.exception("the ticket system")
            missing = "The ticket system doesn't answer, so I can't say who's waiting."
            return [*lines, missing]
        away = {who: why for who in late if (why := self.keep_away(who))}
        lines += [f"{who} is waiting, and I can't write: {away[who]}." for who in away]
        asked = {row["customer"] for row in rows}
        rest = [who for who in late if who not in asked and who not in away]
        quiet = [who for who in rest if self.is_quiet(who)]
        lines += [f"{who} is waiting, and I don't ask: her quiet week." for who in quiet]
        if len(open_) >= AT_MOST:
            lines.append(f"Not asked yet: {len(rest) - len(quiet)}.")
        return lines

    def looked(self) -> str:
        if not (last := self.store.get(("clock",), "last look")):
            return "never"
        ago = self.now() - last.value["at"]
        if ago < 0:
            return "in the future, so the clock was put back, and I wait until then"
        return f"{ago / HOUR:.0f} hours ago"

    def old(self) -> list[dict]:
        rows = "SELECT * FROM sla_watch.check_ins WHERE ended < %s"
        found = self.sql(rows, self.now() - ends.ENDS["sla_watch"] * DAY)
        return [row for row in found if not ends.is_kept(self.store, row["customer"])]

    def tidy(self) -> None:
        """Only once a lead has allowed the cleaning (Chapter 24)."""
        for row in self.old() if ends.may_clean(self.store) else []:
            with self.only_one(row["customer"]) as ours:
                if ours and not ends.is_kept(self.store, row["customer"]):
                    self.drop(row["id"])

    def drop(self, number: int) -> None:
        self.graph.checkpointer.delete_thread(named(number))
        self.sql("DELETE FROM sla_watch.check_ins WHERE id = %s", number)

    def forget(self, customer_id: str) -> ErasureReport:
        with self.only_one(customer_id) as ours:
            if not ours:
                raise Busy(customer_id)
            report = super().forget(customer_id)  # refuses if she's on hold
            hers = "SELECT id FROM sla_watch.check_ins WHERE customer = %s"
            for row in self.sql(hers, customer_id):
                self.drop(row["id"])
            self.sql("DELETE FROM sla_watch.no_mail WHERE customer = %s", customer_id)
            return report


class WatchDoor(Door):
    """Atlas's door, and three more ways in, for a lead."""

    copy: Watch

    def message(self, token: str, text: str, *more: Any, **about: Any) -> str:
        """As before. And if she wants no messages, remember that, until she says plainly
        that she may be emailed again."""
        who, wish = self.let_in(token, {"customer"}), contact_wishes(text)
        if STOP_WRITING.search(text):
            new = "INSERT INTO sla_watch.no_mail VALUES (%s) ON CONFLICT DO NOTHING"
            self.copy.sql(new, who.name)
        elif AGREED.fullmatch(wish.get("contact_email", "")):
            self.copy.sql("DELETE FROM sla_watch.no_mail WHERE customer = %s", who.name)
        return super().message(token, text, *more, **about)

    def questions(self, token: str) -> list[dict]:
        self.let_in(token, LEAD)
        rows = [row for row in self.copy.open() if not row["tried"]]
        return [{**row, "write": text(row["tickets"])} for row in rows]

    def may_write(self, token: str, number: int, yes: bool) -> str:
        who = self.let_in(token, LEAD)
        row = self.copy.row(number)
        if not row or row["came_of"] or row["tried"]:
            return "not waiting"
        if not isinstance(yes, bool):
            return "unusable"  # the question stays open
        self.write(row["customer"], "answered", who, check_in=number, yes=yes)
        return self.copy.answered(number, yes, who.name)

    def settle(self, token: str, number: int, sent: bool) -> bool:
        """For a message about which nobody knows, after a look in the mail service. If
        it wasn't sent, the next look asks again. `end` refuses if nobody has tried."""
        who, row = self.let_in(token, LEAD), self.copy.row(number)
        with self.copy.only_one(row.get("customer", "")) as ours:
            if not ours or not isinstance(sent, bool):
                return False
            return self.copy.end(number, "sent" if sent else "not sent", who.name)


def set_up(dsn: str, app: str = "atlas_app") -> None:
    """Once for each release, by the owner of the tables. `app` is the user as whom Atlas
    connects (`scripts/lock_daybook.sql`). If you make that one later, run this again."""
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
        db.execute(TABLE)
        db.execute(NO_MAIL)
        with saves(dsn) as saver:
            saver.setup()
        if db.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [app]).fetchone():
            db.execute(f"GRANT USAGE ON SCHEMA {SCHEMA} TO {app}")
            rights = "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA"
            db.execute(f"{rights} {SCHEMA} TO {app}")


@contextmanager
def saves(dsn: str) -> Iterator[PostgresSaver]:
    """A saver whose tables are in this schema, and not among Atlas's."""
    keep = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    keep["options"] = f"-c search_path={SCHEMA}"
    with ConnectionPool(dsn, kwargs=keep, max_size=10) as pool:
        yield PostgresSaver(pool)


@contextmanager
def open_watch(
    dsn: str, desk: Desk, send: Callable[[str], Any] = log.warning, runs: int = 20
) -> Iterator[Watch]:
    """In place of `open_copy`: the finished Atlas, with SLA Watch on its clock."""
    with open_copy(dsn, runs) as copy, saves(dsn) as saver:
        yield Watch(copy, desk, saver, send)
