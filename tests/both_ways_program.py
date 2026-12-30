"""One program that does the job of Chapter 25, either way, and can be killed.

    python -m tests.both_ways_program DSN WAY ACT NAME [DIE]

WAY is "plain", "graph", or "bare" (LangGraph with nothing added). DIE is the place at
which the program ends at once, as if somebody had pulled the plug. With "slow", two
programs wait for each other before they act, and a payment takes two seconds. Reading
and paying are stand-ins that write down each call. The payment service pays each name
once."""

import os
import sys
from time import sleep

import tests.conftest  # noqa: F401  (blocks every connection off this machine)

import psycopg  # isort: skip

from atlas import job_plain

SERVICE = """CREATE TABLE IF NOT EXISTS calls (what text);
CREATE TABLE IF NOT EXISTS paid (name text PRIMARY KEY, amount int)"""
WORDS = "The lamp from order A-17 came broken. Can I have my $20 back?"


def main(dsn: str, way: str, act: str, name: str, die: str = "") -> None:
    db = psycopg.connect(dsn, autocommit=True)
    outside = psycopg.connect(dsn, autocommit=True)  # what others remember

    def read(words: str) -> dict:
        outside.execute("INSERT INTO calls VALUES ('read')")
        if die == "reading":
            os._exit(9)
        return {"order": "A-17", "amount": 20}

    def pay(refund: str, wants: dict) -> str:
        outside.execute("INSERT INTO calls VALUES ('pay')")
        if die == "slow":
            sleep(2)
        new = "INSERT INTO paid VALUES (%s, %s) ON CONFLICT DO NOTHING"
        outside.execute(new, [refund, wants["amount"]])
        if die == "paid":
            os._exit(9)
        return f"${wants['amount']} is on its way."

    def together() -> None:
        if die != "slow":
            return
        outside.execute("INSERT INTO calls VALUES ('ready')")
        ready = "SELECT count(*) FROM calls WHERE what = 'ready'"
        while outside.execute(ready).fetchone()[0] < 2:
            sleep(0.01)

    yes = act == "yes"
    if way == "plain":
        steps = job_plain.the_steps(read, pay)
        together()
        if act == "start":
            print(job_plain.start(db, name, WORDS, steps))
        elif act == "pick_up":
            job_plain.pick_up(db, steps)
        else:
            print(job_plain.answer(db, name, yes, act, steps))
        return
    from langgraph.checkpoint.postgres import PostgresSaver  # slow to load

    from atlas import job_graph

    with PostgresSaver.from_conn_string(dsn) as saver:
        graph = job_graph.build(read, pay, saver)
        together()
        if way == "bare":
            if act == "start":
                job_graph.begin(graph, name, WORDS)
            elif act != "look":  # it only opens the shop, and nothing happens
                print(job_graph.resume(graph, name, yes, act).get("reply"))
        elif act == "start":
            print(job_graph.start(graph, db, name, WORDS))
        elif act == "pick_up":
            job_graph.pick_up(graph, db)
        else:
            print(job_graph.answer(graph, db, name, yes, act))


if __name__ == "__main__":
    main(*sys.argv[1:])
