"""One program that runs SLA Watch once, and can be killed.

    python -m tests.watch_program DSN ACT [DIE]

ACT is "look" or "yes". DIE is where the program ends at once, as if somebody had pulled
the plug: after the "row" is in the table, after the question is "asked", when the "yes"
is saved, after the "mark" that says it was tried, or after the "mail" has gone. The mail
service is a table, so other programs see what was sent."""

import os
import sys

import tests.conftest  # noqa: F401  (blocks every connection off this machine)

import psycopg  # isort: skip

from tests.watch_world import ClockedWatch, ticket, token, world

MAILS = "CREATE TABLE mails (name text, customer text)"
SEND = "INSERT INTO mails VALUES (%s, %s)"


def main(dsn: str, act: str, die: str = "") -> None:
    def dies(place: str) -> None:
        if die == place:
            os._exit(9)

    class Dying(ClockedWatch):
        def put(self, *given):
            asked = super().put(*given)
            dies("row")
            return asked

        def write(self, job):
            dies("yes")
            return super().write(job)

        def only_try(self, number):
            first = super().only_try(number)
            dies("mark")
            return first

    with world(dsn, [ticket("T-1", "C-2", 30)], Dying) as (watch, door, desk, _):
        outside = psycopg.connect(dsn, autocommit=True)

        def write(name: str, customer: str, text: str) -> None:
            outside.execute(SEND, [name, customer])
            dies("mail")

        desk.write = write
        if act == "look":
            watch.look()
            dies("asked")
        else:
            [question] = door.questions(token())
            print(door.may_write(token(), question["id"], True))


if __name__ == "__main__":
    main(*sys.argv[1:])
