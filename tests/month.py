"""Chapter 27: a made-up month for SLA Watch, and what customers got.

    uv run python -m tests.month DSN [WITHOUT]

The database, the login, the claims, and the saves are real. The tickets, the mail
service, the clock, and the people are pretended, and the same in every run. WITHOUT
takes out one part that the page of questions asked for: "yes", "look again", "once",
"who", "wishes", "a week", or "told". "Once" is two locks, and "the claim" and "the mark"
take out one of them. Then the same month happens again.

What goes wrong in it, on purpose: the program breaks off six times around a message,
three of them after it went out. Two more times, the mail service sends a message and
then says nothing. Every fifth yes comes twice at the same moment. Somebody who isn't a
lead says yes on up to ten days. The clock stands still for a day. The lead is away for
four days, and says no to one customer in eight, whom they have called already."""

import json
import sys
from collections import Counter
from random import Random
from threading import Barrier, BrokenBarrierError, Thread

import tests.conftest  # noqa: F401  (blocks every connection off this machine)

from atlas.door import NotAllowed
from atlas.live import Busy
from atlas.memory import contact_wishes, save_wishes
from atlas.serve import HOUR, MINUTE
from atlas.sla_watch import QUIET
from tests.watch_world import ClockedWatch, Clocked, empty, set_up_all, token, world

START = 1_780_272_000.0  # Monday, June 1, 2026, 00:00 UTC
DAYS, CUSTOMERS, TICKETS = 30, 80, 300
NO_EMAIL = {f"C-{n}" for n in range(5, 80, 16)}
CALLED = {f"C-{n}" for n in range(3, 80, 8)}
NOBODY_THERE, NO_CLOCK = range(15, 19), 11
DIES = {4: "before", 9: "after", 14: "before", 19: "after", 24: "before", 29: "after"}
DIES |= {7: "silent", 22: "silent"}


class Killed(BaseException):
    """What a dead program does next: nothing."""


def the_tickets(luck: Random) -> list[dict]:
    """When each customer starts to wait, writes again, and gets her answer."""
    found = []
    for n in range(TICKETS):
        begins = START + luck.uniform(-2, DAYS - 1) * 24 * HOUR
        long = luck.random() < 0.3
        waits = luck.uniform(20, 130) if long else luck.uniform(1, 20)
        again = begins + luck.uniform(0.2, 0.9) * waits * HOUR
        ticket = {"id": f"T-{n}", "customer": f"C-{luck.randrange(CUSTOMERS)}"}
        ticket |= {"begins": begins, "ends": begins + waits * HOUR}
        found.append({**ticket, "again": again if luck.random() < 0.3 else None})
    return found


def taken_out(part: str) -> type[ClockedWatch]:
    """SLA Watch without one of its parts."""

    class Without(ClockedWatch):
        together: Barrier | None = None

        def resume(self, number, **said):
            if self.together:  # both answers are here before either is saved
                try:
                    self.together.wait(timeout=0.3)
                except BrokenBarrierError:
                    pass
            super().resume(number, **said)

    def is_free(self, customer):
        return super(Without, self).only_one(f"{customer}:{Random().random()}")

    def try_again(self, number):  # it marks the row, and never refuses
        mark = "UPDATE sla_watch.check_ins SET tried = %s WHERE id = %s"
        self.sql(mark, self.now(), number)
        return True

    if part == "look again":
        Without.why_not = lambda self, job: self.keep_away(job["customer"])
    if part in ("once", "the claim"):
        Without.only_one = is_free
    if part in ("once", "the mark"):
        Without.only_try = try_again
    if part == "wishes":
        Without.keep_away = lambda self, customer: None
    if part == "a week":
        Without.may_ask = lambda self, customer: self.keep_away(customer) is None
    if part == "told":
        Without.on_my_list = lambda self: []
    return Without


def month(dsn: str, part: str = "") -> dict:
    luck = Random(27)
    tickets, count = the_tickets(luck), Counter()
    sent: list[tuple[float, str, str]] = []

    def true_now() -> dict[str, dict]:
        now, found = Clocked.time, {}
        for t in tickets:
            if t["begins"] <= now < t["ends"]:
                version = 1 + bool(t["again"] and t["again"] <= now)
                row = {"id": t["id"], "customer": t["customer"]}
                found[t["id"]] = {**row, "since": t["begins"], "version": version}
        return found

    with world(dsn, [], taken_out(part)) as (watch, door, desk, told):
        desk.waiting = lambda: list(true_now().values())

        def write(name: str, customer: str, words: str) -> None:
            count["tries"] += 1
            fault = DIES.get(count["tries"])
            if fault == "before":
                raise Killed
            sent.append((Clocked.time, customer, words))
            if fault == "after":
                raise Killed
            if fault == "silent":
                raise TimeoutError

        def alive(do, *given) -> str:
            try:
                return do(*given)
            except Killed:
                return "killed"
            except (Busy, NotAllowed) as why:
                return type(why).__name__

        desk.write = write
        for customer in NO_EMAIL:
            save_wishes(watch.store, customer, contact_wishes("Don't email me."), "T-0")
        for hour in range(DAYS * 24):
            day, clock = hour // 24, hour % 24
            Clocked.time = START + hour * HOUR
            if day != NO_CLOCK:
                alive(watch.on_time, "check-ins", HOUR, watch.look)
            questions = door.questions(token())
            if part == "yes":
                here = questions  # nobody is asked, so nobody waits
            else:
                here = questions if clock in (9, 14) and day % 7 < 5 else []
                here = [] if day in NOBODY_THERE else here
            if clock == 9 and day % 3 == 0 and questions:
                count["strangers tried"] += 1
                for who in ("", token("sam", "support_agent")):
                    if part == "who":
                        who = token()  # nobody looks at the pass
                    number = questions[-1]["id"]
                    count["strangers"] += alive(door.may_write, who, number, True) == "sent"
            for n, q in enumerate(here):  # it takes the lead a while to get through them
                Clocked.time = START + hour * HOUR + (5 + 2 * n) * MINUTE
                yes = part == "yes" or q["customer"] not in CALLED
                count["yes" if yes else "no"] += 1
                if yes and count["yes"] % 5 == 0:
                    watch.together = Barrier(2)
                    given = (door.may_write, token(), q["id"], True)
                    calls = [Thread(target=alive, args=given) for _ in "12"]
                    [c.start() for c in calls]
                    [c.join() for c in calls]
                    watch.together = None
                else:
                    alive(door.may_write, token(), q["id"], yes)
        unknown = [row for row in watch.open() if row["tried"]]
        lines = "\n".join(watch.on_my_list())
        ends = watch.sql(
            "SELECT came_of, count(*)::int AS n FROM sla_watch.check_ins GROUP BY 1"
        )
    return summary(tickets, sent, count, unknown, lines, ends)


def summary(tickets, sent, count, unknown, lines, ends) -> dict:
    wrong, last = Counter(), {}
    for at, customer, words in sent:
        numbers = words.replace(".", "").replace(",", "").split()
        about = [t for t in tickets if t["id"] in numbers]
        wrong["about something already answered"] += any(t["ends"] <= at for t in about)
        wrong["to somebody who said not to"] += customer in NO_EMAIL
        wrong["to somebody whom the lead had called"] += customer in CALLED
        if (customer, words) in last and at - last[customer, words] < QUIET:
            wrong["the same message again"] += 1
        elif any(who == customer and at - then < QUIET for (who, _), then in last.items()):
            wrong["a second message within a week"] += 1
        last[customer, words] = at
    late = {t["customer"] for t in tickets if t["ends"] - t["begins"] > 25 * HOUR}
    return {
        "customers who waited more than a day": len(late),
        "questions": sum(row["n"] for row in ends),
        "messages": len(sent),
        "tries by a stranger": count["strangers tried"],
        "wrong": {k: v for k, v in wrong.items() if v},
        "sent on a stranger's yes": count["strangers"],
        "nobody knows": len(unknown),
        "of those, nobody is told": sum(f"check-in {r['id']}." not in lines for r in unknown),
        "came of": {str(row["came_of"]): row["n"] for row in ends},
    }


if __name__ == "__main__":
    set_up_all(sys.argv[1])
    empty(sys.argv[1])
    print(json.dumps(month(*sys.argv[1:]), indent=1))
