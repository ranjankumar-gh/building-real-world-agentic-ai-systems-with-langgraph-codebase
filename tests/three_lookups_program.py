"""Chapter 25: three lookups at once, and the program dies during the third.

    python -m tests.three_lookups_program DSN WAY [DIE]

WAY is "plain" or "graph". Run it once with DIE and once without, and count the calls."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from operator import or_
from time import sleep
from typing import Annotated, TypedDict

import tests.conftest  # noqa: F401  (blocks every connection off this machine)

import psycopg  # isort: skip
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph

from atlas import job_plain
from atlas.job_graph import on

PAGES = ("orders", "policy", "tickets")


class Found(TypedDict, total=False):
    pages: Annotated[dict, or_]


def main(dsn: str, way: str, die: str = "") -> None:
    def look(page: str) -> dict:
        with psycopg.connect(dsn, autocommit=True) as outside:
            outside.execute("INSERT INTO calls VALUES (%s)", [page])
        if page == "tickets":
            sleep(2)  # by now, the other two are back
            if die:
                os._exit(9)
        return {page: "found"}

    if way == "plain":

        def look_up(name: str, record: dict) -> tuple[str, dict]:
            with ThreadPoolExecutor() as hands:
                found = hands.map(look, PAGES)
            return "done", {"pages": {k: v for one in found for k, v in one.items()}}

        with psycopg.connect(dsn, autocommit=True) as db:
            if not job_plain.start(db, "t1", "", {"read": look_up}):
                job_plain.pick_up(db, {"read": look_up})
        return
    graph = StateGraph(Found)
    for page in PAGES:
        graph.add_node(page, lambda state, page=page: {"pages": look(page)})
        graph.add_edge(START, page)
        graph.add_edge(page, END)
    with PostgresSaver.from_conn_string(dsn) as saver:
        atlas = graph.compile(checkpointer=saver)
        begun = atlas.get_state(on("t1")).created_at
        atlas.invoke(None if begun else {"pages": {}}, on("t1"), durability="sync")


if __name__ == "__main__":
    main(*sys.argv[1:])
