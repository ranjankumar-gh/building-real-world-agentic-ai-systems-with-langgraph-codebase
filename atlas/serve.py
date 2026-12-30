"""Chapter 22, "Deployment and Scaling" - one copy of Atlas, with everything switched on.

Run several copies of the same program and a customer can reach any of them, so whatever
a run needs has to be where every copy can read it. `Copy` is the one place that puts the
earlier chapters together with that in mind. Your web server calls `message`, `answer`,
and `watch`, a loop calls `tick`, and whatever stops the program calls `leave`.

- `message` is the way in for a customer. It checks whose conversation it is (Chapter
  19), keeps her wish and a job for the notes (Chapter 14), and passes the message to
  Chapter 11's `hear`, saved step by step, with Resolve's `context`.
- `claim` lets one copy at a time into a conversation, or into a job on the clock. It's
  a lock in the database that belongs to a connection, so the database takes it back when
  the program that held it dies. That also answers a question that the record can't: an
  unfinished run that somebody holds is running, and one that nobody holds is dead.
- a message to a conversation with a dead run is refused with `Busy`, and the dead run is
  carried on first (Chapter 10). `hear` on its own would drop it.
- a run that's nearly as old as the payment service's memory isn't carried on. It goes to
  a person, because the name of its payment may protect nobody any more (Chapter 10).
- `on_time` does a job once for each stretch of time, however many copies ask, by the
  clock of the database. It's marked as done after the job, so a copy that dies in
  between leaves a job that's done twice. Each job of `tick` stands that. Before you add
  one that doesn't, mark it first. A job that fails three times in a row, or kills three
  copies, is told to a person and rests for an hour. The mark is the time at which the
  stretch began, so it stays true when a release changes how often the job runs.
- a run waits longer before each new try (Chapter 4), so one that kills its copy doesn't
  take the others down with it a minute later. Her messages don't hurry it: they're `Busy`.
- traces are always masked (Chapter 20), also when somebody turned them on by setting a
  variable. The judge of Chapter 21 runs only when there are traces, and its number stays
  out of the report until a person has checked it.
- `stay` closes the door as soon as it's told to stop, also while the clock is at work.
- `leave` takes nothing new, asks each run to stop at its next save, and waits. What it
  returns wasn't finished in time. The next `pick_up`, on any copy, finds all of them.
- a customer can have three runs at a time, over all copies. Each run is `guarded`
  (Chapter 23): it stops at a person's word, and at a limit on her bill for the day.
- `forget` erases one customer. It takes all three of her places first, so nothing of
  hers can be running while it deletes, or start before it's done. Reading for notes
  takes one of them, too.
- `sweep` deletes what's past its end, once a day, as soon as a lead has allowed it
  (Chapter 24, `atlas/ends.py`). `hold` keeps everything of one customer.
- `lost` is for before a release: which conversations can the new version not read?

What this doesn't do. It isn't a web server, and it believes any `customer_id` and any
name in an answer: let people in through `atlas/door.py` (Chapter 23). A run is on
record from its first save, so a program that's killed in the moment before that loses
the message. A claim is lost if its connection breaks while the program lives on, and
then two copies can work on one conversation. The names of Chapter 10 are what stops a second payment. Each claim holds a
connection of its own, and fails silently through a pooler that lends one connection to
several programs, such as PgBouncer in transaction mode.
"""

import logging
import os
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime, timedelta
from random import Random
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

import langsmith as ls
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.errors import GraphDrained
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import RunControl
from langgraph.store.base import BaseStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from atlas import ends
from atlas.alerts import longest_wait, report, waiting
from atlas.audit import open_requests
from atlas.containment import is_revoked, stopped
from atlas.erasure import ErasureReport, erase_customer
from atlas.graph import attempt
from atlas.graph_approved import decide, hear
from atlas.graph_refund import carry_on, give_up
from atlas.graph_saved import standing
from atlas.guard import Stopped, guarded
from atlas.live import LIVE, Busy, NotTheirs, finish, owner, start, theirs
from atlas.memory import build_prod_store, contact_wishes, save_wishes
from atlas.monitor import run_quality_monitor
from atlas.reflect import add_job, given_up, read_quiet
from atlas.resolve import build_resolved_graph
from atlas.security import AtlasContext
from atlas.tracing import configure_tracing, install_trace_client

log = logging.getLogger(__name__)

MINUTE, HOUR, DAY = 60, 60 * 60, 24 * 60 * 60
REMEMBERED = DAY  # how long the payment service knows a name: ask yours
TOO_OLD = REMEMBERED - HOUR  # time enough for the last try to end
WAIT = "longest wait for a person, in hours"  # the one number that's collected here


AT_ONCE = 3  # runs for one customer, over all copies
OPEN = ("paused", "unfinished")


class NotSettled(Exception):
    """She has conversations that wait for a person, or that stopped halfway. Finish
    those first: one may be about her money. Or a lead has put a hold on her data."""


class NotHere(Exception):
    """This copy is leaving, or it's full. Send the message to another one."""


class Tries:
    """How often each stopped run was carried on, where every copy can count."""

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    def get(self, save: str, default: int = 0) -> int:
        row = self.store.get(("tries",), save)
        return row.value["n"] if row else default

    __getitem__ = get

    def __setitem__(self, save: str, n: int) -> None:
        self.store.put(("tries",), save, {"n": n}, index=False)

    def too_soon(self, save: str, now: float) -> bool:
        """At least 5 minutes after the first try, and 25 after the second, and up to
        twice as long, so that runs that died together don't come back together. The
        third is the last, so after that there's nothing to wait for."""
        row = self.store.get(("tries",), save)
        if not row or row.value["n"] > 2:
            return False
        wait = MINUTE * 5 ** row.value["n"] * Random(save).uniform(1, 2)
        return now < row.updated_at.timestamp() + wait


class Copy:
    """One copy of Atlas. `atlas` is compiled with a saver and a store in Postgres, and
    `claims` is a pool of connections to the same database, one for each run at a time."""

    def __init__(
        self,
        atlas: CompiledStateGraph,
        claims: ConnectionPool,
        send: Callable[[str], Any] = log.warning,
    ) -> None:
        self.atlas, self.claims, self.send = atlas, claims, send
        self.door, self.leaving = Lock(), False
        self.controls: dict[int, RunControl] = {}
        if ls.utils.tracing_is_enabled():  # by a variable, say: never without the mask
            install_trace_client()

    # --- One at a time, across every copy ---------------------------------------

    @contextmanager
    def claim(self) -> Iterator[Callable[[str], bool]]:
        """Hands you `take`. What it takes, nobody else can, until this block is over
        or its connection ends, as it does when the program dies."""
        with self.claims.connection() as held:  # none left means that we're full

            def take(name: str) -> bool:
                ask = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))"
                ours = held.execute(ask, [name]).fetchone()[0]
                held.commit()  # the claim stays, and the transaction doesn't
                return ours

            try:
                yield take
            finally:
                if not held.closed:
                    attempt(held.execute, "SELECT pg_advisory_unlock_all()")

    def now(self) -> float:
        """By the database's clock, because a machine's own can be wrong."""
        with self.claims.connection() as db:
            return float(db.execute("SELECT extract(epoch FROM now())").fetchone()[0])

    def begin(self, chat: str | None, customer_id: str, work: Callable | None) -> str:
        """Start `work`, or first carry on what a dead copy left in this conversation."""
        if chat and not theirs(self.atlas, chat, customer_id):
            raise NotTheirs(chat)  # before the claim, so that nobody learns a name
        if is_revoked(self.atlas.store, customer_id):
            raise Stopped(customer_id)  # and a yes doesn't pay, either (Chapter 23)
        held, control = ExitStack(), RunControl()
        try:
            now = self.now()
            take = held.enter_context(self.claim())
            if chat and not take(chat):
                raise Busy(chat)
            if not any(take(place) for place in places(customer_id)):
                raise Busy(chat)  # `forget` holds all of them
            # Nobody else has the claim, so an unfinished run is a dead one.
            dead = bool(chat) and self.stands(chat) == "unfinished"
            if dead and work:  # her message doesn't hurry the next try
                save = self.atlas.get_state(on(chat)).config["configurable"]
                if Tries(self.atlas.store).too_soon(save["checkpoint_id"], now):
                    raise Busy(chat)
            if not (dead or work):
                held.close()
                return chat

            def do(name: str) -> None:
                with held, guarded(self.atlas.store, customer_id, name):
                    if not chat:  # it got its name a moment ago
                        take(name)
                    who = AtlasContext(role="support_agent", customer_id=customer_id)
                    options = {"context": who, "control": control}
                    try:
                        if dead and self.age(name, now) > TOO_OLD:
                            left = self.atlas.get_state(on(name)).tasks[0].name
                            give_up(self.atlas, on(name), left)
                        elif dead:
                            tries = Tries(self.atlas.store)
                            carry_on(self.atlas, on(name), tries, **options)
                        else:
                            work(on(name), options)
                    except GraphDrained:
                        log.info("left %s at a save, for another copy", name)
                    finally:
                        self.controls.pop(id(control), None)

            with self.door:  # `leave` sees every run that got in, and no later one
                if self.leaving:
                    raise NotHere(chat)
                self.controls[id(control)] = control
            name = start(self.atlas, chat, customer_id, do)
        except BaseException as why:
            self.controls.pop(id(control), None)
            held.close()
            if isinstance(why, PoolTimeout):  # as many runs as this copy can take
                raise NotHere(chat) from why
            raise
        if dead and work:
            raise Busy(chat)  # this one wasn't taken, and she can send it again
        return name

    def age(self, chat: str, now: float) -> float:
        """Of the last save, in seconds: what it left undone began right after it."""
        saved_at = self.atlas.get_state(on(chat)).created_at
        return now - datetime.fromisoformat(saved_at).timestamp()

    def stands(self, chat: str) -> str:
        return standing(self.atlas.get_state(on(chat)))

    # --- The two ways in --------------------------------------------------------

    def message(
        self, chat: str | None, customer_id: str, text: str, ticket: dict | None = None
    ) -> str:
        """From the customer. Pass None for a new conversation, and keep the name."""
        if ticket and ticket.get("customer_id") != customer_id:
            raise NotTheirs(chat)  # a ticket that belongs to somebody else

        def work(config: dict, options: dict) -> None:
            store, before = self.atlas.store, self.atlas.get_state(config).values
            about = ticket or before.get("ticket")
            name, number = config["configurable"]["thread_id"], (about or {}).get("id")
            seen = len(before.get("messages", []))
            attempt(save_wishes, store, customer_id, contact_wishes(text), number)
            attempt(add_job, store, customer_id, name, number, seen)
            hear(self.atlas, config, text, about, **options)

        return self.begin(chat, customer_id, work)

    def answer(self, chat: str, question_id: str, said: dict) -> str:
        """From the colleague who was asked. It waits, and returns what `decide` does."""
        done: Future[str] = Future()

        def work(config: dict, options: dict) -> None:
            try:
                done.set_result(
                    decide(self.atlas, config, question_id, said, **options)
                )
            except GraphDrained:
                done.set_result(self.stands(chat))  # "paused": please answer it again
                raise
            except BaseException as why:
                done.set_exception(why)
                raise

        self.begin(chat, owner(self.atlas.get_state(on(chat))) or "", work)
        return done.result()

    def forget(self, customer_id: str) -> ErasureReport:
        """Delete what Atlas has about one customer, and keep the lines in `audit.py`.
        If it's cut off, call it again. It does nothing while one of her runs is going,
        on any copy, or while something of hers is open: a refund may be on its way."""
        with self.claim() as take:
            if not all(take(place) for place in places(customer_id)):
                raise Busy(customer_id)
            if ends.on_hold(self.atlas.store, customer_id):  # nobody can put one on now
                raise NotSettled("on hold")
            chats, unread = conversations(self.atlas, customer_id)
            if still := [chat for chat in chats if self.stands(chat) in OPEN]:
                raise NotSettled(still)
            store, saver = self.atlas.store, self.atlas.checkpointer
            report = erase_customer(store, customer_id, chats, saver)
            for chat in chats:
                LIVE.pop(chat, None)
            if unread:  # hers are gone, and a person has to look at that save
                raise unread
            return report

    def hold(self, customer_id: str, look_again: date) -> None:
        """Delete nothing of hers, and look again on that day. It takes all three of her
        places for a moment, so no deletion is halfway through. `Busy` means that nothing
        was put on hold: call it again."""
        with self.claim() as take:
            if not all(take(place) for place in places(customer_id)):
                raise Busy(customer_id)
            ends.hold(self.atlas.store, customer_id, look_again)

    # --- What nobody has to ask for ---------------------------------------------

    def pick_up(self) -> None:
        """Carry on every run that stopped and that no copy is working on."""
        tries, now = Tries(self.atlas.store), self.now()
        for _, chat, why in waiting(self.atlas, self.chats(), {}):  # `daily` names the rest
            if why == "unfinished":
                stopped = self.atlas.get_state(on(chat))
                if tries.too_soon(stopped.config["configurable"]["checkpoint_id"], now):
                    continue
                whose = owner(stopped)
                try:
                    self.begin(chat, whose or "", None)
                except (Busy, NotTheirs, Stopped):
                    continue  # somebody has it, or it wasn't started through `start`
                except NotHere:
                    return  # leaving, or full: it's still there in a minute

    def on_time(self, job: str, every: int, do: Callable[[], Any]) -> bool:
        """Do this job once in each stretch of `every` seconds, whoever asks."""
        store, now = self.atlas.store, self.now()
        begun = now - now % every  # still true when a release changes `every`
        with self.claim() as take:
            if not take(f"clock:{job}"):
                return False
            row = store.get(("clock",), job)
            old = row.value if row else {"done": -1, "tries": 0, "rest": 0}
            if old["done"] >= begun or now < old["rest"]:
                return False
            if old["tries"] == 3:  # three in a row: tell a person, and try later
                rests = {**old, "tries": 2, "rest": now + HOUR}
                store.put(("clock",), job, rests, index=False)
                self.send(f"The clock's job {job!r} failed 3 times. It rests an hour.")
                return False
            tried = {**old, "tries": old["tries"] + 1}  # before, so that a kill counts
            store.put(("clock",), job, tried, index=False)
            do()
            done = {"done": begun, "tries": 0, "rest": 0}
            store.put(("clock",), job, done, index=False)
            return True

    def daily(self) -> None:
        """The report of Chapter 20, and what waits for a person. If one part of it can't
        be worked out, it says so, and the others are sent."""
        lines = []
        for part in (self.numbers, self.not_read, self.not_served, self.not_deleted):
            try:
                lines += part()
            except Exception:
                log.exception("a part of the daily report failed: %s", part.__name__)
                lines.append(f"This part of the report failed: {part.__name__}.")
        self.send("\n".join(lines))

    def numbers(self) -> list[str]:
        unread: dict[str, Exception] = {}
        lines = [report({WAIT: longest_wait(self.atlas, None, self.chats(), unread)})]
        if unread:
            lines.append(f"These conversations can't be read: {', '.join(sorted(unread))}.")
        return lines

    def not_read(self) -> list[str]:
        stuck = given_up(self.atlas.store, Tries(self.atlas.store))
        return [f"Couldn't be read for notes: {', '.join(stuck)}."] if stuck else []

    def not_served(self) -> list[str]:
        """Each of them is owed a person (Chapter 23)."""
        store, lines = self.atlas.store, []
        if who := stopped(store):
            lines.append(f"Stopped: {', '.join(who)}.")
        if asked := open_requests(store):
            who = [f"{name} (since {day})" for name, day in asked.items()]
            lines.append(f"Asked to be forgotten, and still here: {', '.join(who)}.")
        return lines

    def not_deleted(self) -> list[str]:
        """What's on hold, what has no end, and what waits for a lead's yes."""
        store, lines = self.atlas.store, []
        now = datetime.fromtimestamp(self.now(), UTC)
        held = ends.holds(store)
        if held:
            lines.append(f"On hold, so nothing is deleted: {', '.join(sorted(held))}.")
        if due := sorted(who for who, day in held.items() if day <= now.date()):
            lines.append(f"Is the hold still needed? Look again at: {', '.join(due)}.")
        if kinds := ends.without_an_end(store):
            lines.append(f"Nobody has said how long to keep: {', '.join(kinds)}.")
        if not ends.may_clean(store):
            found = self.over(now)
            old = ends.by_kind(thing for things in found.values() for thing in things)
            counts = [f"{name} {n}" for name, n in old.items()]
            lines.append(
                "The cleaning is off until a lead allows it. "
                f"Past its end: {', '.join(counts) or 'nothing'}."
            )
        return lines

    @contextmanager
    def place(self, customer_id: str) -> Iterator[bool]:
        """One of her three, for work that can wait. False if none is free, or if this
        copy has no connection left."""
        with ExitStack() as held:
            try:
                take = held.enter_context(self.claim())
            except PoolTimeout:
                yield False
                return
            yield any(take(place) for place in places(customer_id))

    def read(self, tries: Tries) -> None:
        """For notes, one conversation at a time over all copies, so she always has two
        places left for herself, and `forget` waits until the reading is over."""
        read_quiet(self.atlas, tries=tries, place=self.place)

    def over(self, now: datetime) -> ends.Things:
        """What the cleaning would delete, by customer."""
        found, _ = ends.old_things(self.atlas, now, self.quiet_chats(now))
        store = self.atlas.store
        return {who: what for who, what in found.items() if not ends.is_kept(store, who)}

    def chats(self) -> list[str]:
        """The number of every conversation, whether or not it can be read."""
        with self.claims.connection() as db:
            names = db.execute("SELECT DISTINCT thread_id FROM checkpoints")
            return [row[0] for row in names]

    def quiet_chats(self, now: datetime) -> list[str]:
        """Conversations whose last save is past the end. The database looks only at the
        dates, so a save that can't be read doesn't hide the others."""
        days = ends.ENDS["conversation"]
        if isinstance(days, str):  # there's a reason to keep them all
            return []
        ask = """SELECT thread_id FROM checkpoints GROUP BY thread_id
            HAVING max((checkpoint->>'ts')::timestamptz) < %s ORDER BY thread_id"""
        with self.claims.connection() as db:
            return [row[0] for row in db.execute(ask, [now - timedelta(days=days)])]

    def sweep(self) -> None:
        """Delete what's past its end (`atlas/ends.py`), one customer at a time. Twice is
        harmless: the second time, there's nothing left."""
        now = datetime.fromtimestamp(self.now(), UTC)
        found, wrong = ends.old_things(self.atlas, now, self.quiet_chats(now))
        for customer_id, things in found.items():
            with self.claim() as take:
                if all(take(place) for place in places(customer_id)):  # else tomorrow
                    wrong |= ends.take_out(self.atlas, customer_id, things, now)
        if wrong:
            what = [f"{name} ({type(exc).__name__})" for name, exc in wrong.items()]
            self.send(f"Couldn't be read or deleted: {', '.join(what)}.")

    def judge(self) -> None:
        with guarded(self.atlas.store, None):  # nobody's bill, and everybody's stop
            run_quality_monitor()

    def tick(self) -> None:
        """Call this every minute, on every copy. One failure doesn't stop the rest."""
        tries = Tries(self.atlas.store)
        jobs = [
            ("pick up", MINUTE, self.pick_up),
            ("read", 5 * MINUTE, lambda: self.read(tries)),
            ("report", DAY, self.daily),
            ("sweep", DAY, self.sweep),
        ]
        if ls.utils.tracing_is_enabled():  # it reads traces, and it's paid by the call
            jobs.append(("judge", 15 * MINUTE, self.judge))
        for job in jobs:
            if self.leaving:
                return
            try:
                self.on_time(*job)
            except Exception:
                log.exception("the clock's job %r failed", job[0])

    def leave(self, limit: float = 150.0) -> list[str]:
        """Take nothing new, stop each run at its next save, and wait for them."""
        with self.door:
            self.leaving = True
            going = list(self.controls.values())
        for control in going:
            control.request_drain("this copy is leaving")
        return finish(limit)

    def stay(self, stop: Event, limit: float = 150.0) -> list[str]:
        """The life of one copy: the clock, until somebody sets `stop`. The door closes
        then, whatever the clock is doing. Its job gets the rest of the limit, too."""

        def clock() -> None:
            while not stop.wait(MINUTE):
                self.tick()

        ticking = Thread(target=clock, daemon=True, name="the clock")
        ticking.start()
        while not stop.wait(1):  # in short waits, so that a signal gets through
            pass
        end = monotonic() + limit
        late = self.leave(limit)
        ticking.join(max(0.0, end - monotonic()))
        return late


@contextmanager
def open_copy(dsn: str, runs: int = 20) -> Iterator[Copy]:
    """The finished Atlas on one database, for the life of one program. It makes no
    tables: `scripts/setup_checkpointer.py` and `scripts/setup_store.py` do, once, when
    you deploy. Each copy can use `runs` + 11 connections."""
    if "ATLAS_LANGSMITH_KEY" in os.environ:
        configure_tracing("prod")
    keep = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    # So that the database notices a machine that vanished, in minutes and not hours.
    alive = {"options": "-c tcp_keepalives_idle=30 -c tcp_keepalives_interval=10"}
    with (
        ConnectionPool(dsn, kwargs=keep, max_size=10) as saves,
        ConnectionPool(dsn, kwargs=alive, min_size=1, max_size=runs, timeout=2) as claims,
        build_prod_store(dsn) as store,
    ):
        kept = {"checkpointer": PostgresSaver(saves), "store": store}
        yield Copy(build_resolved_graph().copy(update=kept), claims)


def lost(atlas: CompiledStateGraph) -> list[tuple[str, str]]:
    """Conversations that wait for a step this version doesn't have, and the step. To
    this version, such a run looks finished. Not seen: the steps inside Resolve."""
    known = {*atlas.nodes, *(c for c in atlas.channels if c.startswith("join:"))}
    found, seen = [], set()
    for save in atlas.checkpointer.list(None):  # the newest save comes first
        about, saved = save.config["configurable"], save.checkpoint["channel_values"]
        if about["checkpoint_ns"] or about["thread_id"] in seen:
            continue
        seen.add(about["thread_id"])
        half_done = [(name, value) for _, name, value in save.pending_writes or []]
        steps = []
        for name, value in [*saved.items(), *half_done]:
            if name == "__pregel_tasks":
                sent = value if isinstance(value, list) else [value]
                steps += [send.node for send in sent]
            elif name.startswith("branch:to:") or (name.startswith("join:") and value):
                steps.append(name.removeprefix("branch:to:"))
        found += [(about["thread_id"], step) for step in steps if step not in known]
    return found


def places(customer_id: str) -> list[str]:
    """As many of her runs can go at a time, over all copies."""
    return [f"customer:{customer_id}:{n}" for n in range(AT_ONCE)]


def conversations(
    atlas: CompiledStateGraph, customer_id: str
) -> tuple[list[str], Exception | None]:
    """Hers, by who started a run, and by the ticket for a run that nobody's name is on.
    The second look opens everybody's saves. If one can't be read, it ends there, and
    the error comes back with what the first look found."""
    saver, unread = atlas.checkpointer, None
    by_name = saver.list(None, filter={"customer_id": customer_id})
    found = {save.config["configurable"]["thread_id"]: None for save in by_name}
    try:
        for save in saver.list(None):
            ticket = save.checkpoint["channel_values"].get("ticket") or {}
            if ticket.get("customer_id") == customer_id:
                found[save.config["configurable"]["thread_id"]] = None
    except Exception as exc:
        unread = exc
    return list(found), unread


def on(chat: str) -> dict:
    return {"configurable": {"thread_id": chat}}
