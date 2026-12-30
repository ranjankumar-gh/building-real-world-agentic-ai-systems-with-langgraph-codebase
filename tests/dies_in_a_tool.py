"""A copy whose program dies inside a tool, for tests/test_door.py."""

import os
import sys

import tests.conftest  # noqa: F401  (blocks every connection off this machine)

from langgraph.checkpoint.memory import InMemorySaver  # isort: skip
from langgraph.store.postgres import PostgresStore

from atlas import tools
from atlas.security import AtlasContext
from tests.test_resolve_mounted import PENDING, finished_atlas, on
from tests.test_shared_point import scripted


class Shop(dict):
    def __getitem__(self, number: str) -> dict:
        os._exit(9)


if __name__ == "__main__":
    tools._OWNERS["T-1001"] = "C-7"
    tools._TICKETS = Shop(tools._TICKETS)
    with PostgresStore.from_conn_string(sys.argv[1]) as store:
        atlas = finished_atlas(scripted(PENDING, "Done."), InMemorySaver(), store)
        ticket = {"id": "T-1001", "amount": 49.0, "customer_id": "C-7"}
        who = AtlasContext(role="support_agent", customer_id="C-7")
        said = {"messages": [("user", "Hi")], "ticket": ticket}
        atlas.invoke(said, on("t"), context=who)
