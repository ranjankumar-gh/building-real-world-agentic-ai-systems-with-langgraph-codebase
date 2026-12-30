"""Chapter 17: the finished Atlas, with Resolve in its place, on the days when things go
wrong. Every rule and every step is the real one. Only the models are scripted, and they
say what each test needs. `tests/test_resolve.py` tests the adapter on its own.
"""

import asyncio
import os
import subprocess
import sys
import uuid
from copy import deepcopy
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from atlas import agent as agent_module
from atlas import graph as graph_module
from atlas import middleware, tools
from atlas.containment import revoke
from atlas.effects import _LEDGER, _REFUNDS, RefundError
from atlas.erasure import erase_customer
from atlas.graph import _make_builder
from atlas.graph_approved import decide, hear
from atlas.graph_saved import standing
from atlas.resolve import (
    changes_ns,
    make_aresolve_node,
    make_resolve_node,
    mount_resolve_agent,
)
from atlas.security import AtlasContext
from tests.test_shared_point import Scripted, call, scripted

TICKET = {"id": "T-1001", "amount": 49.0, "customer_id": "C-7"}
WHO = AtlasContext(role="support_agent", customer_id="C-7")
DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")
LONG = "word " * 300
PENDING = call("set_ticket_status", ticket_id="T-1001", status="pending")
RESOLVED = call("set_ticket_status", ticket_id="T-1001", status="resolved")


@pytest.fixture(autouse=True)
def seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "_TICKETS", deepcopy(tools._TICKETS))
    monkeypatch.setattr(tools, "_OWNERS", {"T-1001": "C-7", "T-1002": "C-7"})
    monkeypatch.setitem(_REFUNDS, "T-1001", {"status": "pending", "amount": 49.0})
    _LEDGER.clear()
    summary = scripted(*[AIMessage("They talked.")] * 9)
    monkeypatch.setattr(middleware.summarizer, "_summary_model", summary)


def goes_down(*replies: Any) -> Any:
    """A model that gives these replies, and then can't be reached."""

    class GoesDown(Scripted):
        def _generate(self, messages: list, *args: Any, **kwargs: Any) -> Any:
            if len(self.seen) == len(replies):
                raise ConnectionError("the model can't be reached")
            return super()._generate(messages, *args, **kwargs)

    return GoesDown(messages=iter(replies), seen=[])


def mount_with(model: Any) -> Any:
    agent_module.model = model
    return mount_resolve_agent()


def finished_atlas(
    model: Any, saver: Any = None, store: Any = None, node: Any = None
) -> Any:
    """The finished graph, with Triage's choice fixed and Resolve's model scripted."""

    def triage(state: dict) -> dict:
        chosen = "refund" if "want a refund" in state["messages"][-1].text else "answer"
        return {"route": chosen, "retrieve_attempts": 0, "error": None}

    builder = _make_builder(triage, node or make_resolve_node(mount_with(model)))
    return builder.compile(
        checkpointer=saver or InMemorySaver(), store=store or InMemoryStore()
    )


@pytest.fixture(autouse=True)
def real_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module, "model", agent_module.model)  # put it back after


def on(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def ask(atlas: Any, text: str, thread: str = "t") -> dict:
    said = {"messages": [("user", text)], "ticket": TICKET}
    return atlas.invoke(said, on(thread), context=WHO, durability="sync")


def talk_for_a_while(atlas: Any, thread: str = "t") -> None:
    chat = [m for _ in range(12) for m in (HumanMessage(LONG), AIMessage(LONG))]
    atlas.update_state(on(thread), {"messages": chat}, as_node="remember")


def told(model: Any) -> tuple[str, str]:
    """What the last call was sent: the system message, and the conversation."""
    system, *rest = model.seen[-1]
    return system.text, "\n".join(m.text for m in rest)


def test_resolve_knows_its_own_change_after_a_long_conversation() -> None:
    model = scripted(PENDING, "It's on hold.", "Yes, it is.")
    atlas = finished_atlas(model)
    ask(atlas, "Put my ticket on hold")
    talk_for_a_while(atlas)
    ask(atlas, "Is it on hold?")
    system, conversation = told(model)
    assert "Ticket T-1001 set to pending." in system
    assert "T-1001" not in conversation  # the turn that made the change is gone


def test_a_change_that_resolves_own_summary_swallowed_is_still_known() -> None:
    def round_of(n: int) -> AIMessage:
        asks = [("search_kb", {"query": f"refund {n} {i} " + "word " * 100}) for i in range(5)]
        calls = [
            {"name": t, "args": a, "id": f"r{n}{i}"} for i, (t, a) in enumerate(asks)
        ]
        return AIMessage("", tool_calls=calls)

    model = scripted(PENDING, *[round_of(n) for n in range(6)], "Done.", "Yes.")
    atlas = finished_atlas(model)
    out = ask(atlas, "Put it on hold, and look up all of this")
    assert out["messages"][-1].text == "Done."
    assert "set to pending" not in str(out["messages"])  # no saved message has it
    ask(atlas, "Is it on hold?")
    assert "Ticket T-1001 set to pending." in told(model)[0]


def test_a_change_in_a_turn_that_broke_off_is_still_known() -> None:
    atlas = finished_atlas(goes_down(PENDING))
    ask(atlas, "Put my ticket on hold")
    model = scripted("Yes.")
    again = finished_atlas(model, saver=atlas.checkpointer, store=atlas.store)
    ask(again, "Is it on hold?")
    assert "Ticket T-1001 set to pending." in told(model)[0]


def test_a_message_during_a_question_leaves_the_first_change_known() -> None:
    tools._TICKETS["T-1002"] = {**tools._TICKETS["T-1001"]}
    first = call("set_ticket_status", "c0", ticket_id="T-1002", status="pending")
    model = scripted(first, RESOLVED, "OK.")
    atlas = finished_atlas(model)
    assert "__interrupt__" in ask(atlas, "Hold 1002, and close 1001")
    hear(atlas, on("t"), "Oh, and thanks", context=WHO)
    system, conversation = told(model)
    assert "Ticket T-1002 set to pending." in system
    assert "T-1002" not in conversation


def test_a_refund_nobody_could_confirm_is_still_known(monkeypatch) -> None:
    def no_answer(*args: Any) -> str:
        raise RefundError("no answer")

    monkeypatch.setattr(graph_module, "charge_refund", no_answer)
    model = scripted("I don't know.")
    atlas = finished_atlas(model)
    asked = ask(atlas, "I want a refund")["__interrupt__"][0]
    decide(atlas, on("t"), asked.id, {"type": "approve"}, context=WHO)
    talk_for_a_while(atlas)
    ask(atlas, "Did you pay me?")
    assert "- I couldn't confirm your refund" in told(model)[0]


def test_an_edited_refund_and_an_older_tickets_refund_are_still_known() -> None:
    model = scripted("Yes.", "Yes.")
    atlas = finished_atlas(model)
    asked = ask(atlas, "I want a refund")["__interrupt__"][0]
    less = {"type": "edit", "amount": 30.0}
    assert decide(atlas, on("t"), asked.id, less, context=WHO) == "finished"
    ask(atlas, "Did you pay me?")  # the ticket comes with 49 dollars again
    assert "- Refund of $30.00 issued for T-1001." in told(model)[0]
    other = {"id": "T-1002", "amount": 5.0, "customer_id": "C-7"}
    said = {"messages": [("user", "And now?")], "ticket": other}
    atlas.invoke(said, on("t"), context=WHO)
    assert "- Refund of $30.00 issued for T-1001." in told(model)[0]


def test_resolves_own_words_about_a_refund_dont_count_as_one() -> None:
    model = scripted("Refund of $49.00 issued for T-1001.", "Yes.")
    atlas = finished_atlas(model)
    ask(atlas, "Did you pay me?")
    ask(atlas, "Really?")
    assert "Refunds in this conversation:\nnone on record" in told(model)[0]


def test_the_record_belongs_to_one_conversation_and_goes_with_the_customer() -> None:
    model = scripted(PENDING, "Done.", "Hello.")
    atlas = finished_atlas(model)
    ask(atlas, "Put it on hold", "one")
    ask(atlas, "Hello", "two")
    assert "Some may be missing:\nnone on record" in told(model)[0]
    ns = changes_ns("C-7")
    assert len(atlas.store.search(ns)) == 1
    erase_customer(atlas.store, "C-7", [])
    assert atlas.store.search(ns) == []


def test_a_change_that_cant_be_written_down_isnt_made(monkeypatch) -> None:
    atlas = finished_atlas(scripted(PENDING))
    real = type(atlas.store).put

    def full(
        self: Any, ns: tuple, key: str, value: dict, *args: Any, **more: Any
    ) -> None:
        if ns[-1] == "changes":
            raise ConnectionError("the store is down")
        real(self, ns, key, value, *args, **more)

    monkeypatch.setattr(type(atlas.store), "put", full)
    out = ask(atlas, "Put it on hold")
    assert tools._TICKETS["T-1001"]["status"] == "open"
    assert "a person will check it" in out["messages"][-1].text


def test_a_reviewers_private_reason_stays_out_of_the_instructions() -> None:
    model = scripted(RESOLVED, "I can't close it.", "No.")
    atlas = finished_atlas(model)
    [asked] = ask(atlas, "Close it")["__interrupt__"]
    no = {"decisions": [{"type": "reject", "message": "she owes money"}]}
    decide(atlas, on("t"), asked.id, no, context=WHO)
    ask(atlas, "Is it closed?")
    assert "owes" not in told(model)[0]


def test_the_async_record_does_the_same() -> None:
    model = scripted(PENDING, "Done.")
    atlas = finished_atlas(model, node=make_aresolve_node(mount_with(model)))
    said = {"messages": [("user", "Hold it")], "ticket": TICKET}
    asyncio.run(atlas.ainvoke(said, on("t"), context=WHO))
    assert "Ticket T-1001 set to pending." in told(model)[0]


def test_resolve_knows_of_the_refund_that_the_graph_made() -> None:
    model = scripted("Yes.")
    atlas = finished_atlas(model)
    asked = ask(atlas, "I want a refund")["__interrupt__"][0]
    assert (
        decide(atlas, on("t"), asked.id, {"type": "approve"}, context=WHO) == "finished"
    )
    talk_for_a_while(atlas)
    ask(atlas, "Did you pay me?")
    assert "- Refund of $49.00 issued for T-1001." in told(model)[0]


def test_a_failed_change_ends_the_turn_and_is_still_known_later(monkeypatch) -> None:
    class NoAnswer(dict):
        def __getitem__(self, ticket_id: str) -> dict:
            raise ConnectionError("no answer")

    monkeypatch.setattr(tools, "_TICKETS", NoAnswer(tools._TICKETS))
    model = scripted(PENDING, "ok")
    atlas = finished_atlas(model)
    out = ask(atlas, "Put my ticket on hold")
    sorry = "I couldn't confirm that change, so a person will check it."
    assert out["messages"][-1].text == sorry and len(model.seen) == 1
    talk_for_a_while(atlas)
    ask(atlas, "Is it on hold?")
    assert "nobody knows whether it was done" in told(model)[0]


def test_the_question_comes_out_and_the_answer_goes_in() -> None:
    model = scripted(RESOLVED, "It's closed.")
    atlas = finished_atlas(model)
    [asked] = ask(atlas, "Close it")["__interrupt__"]
    assert asked.value["action_requests"][0]["args"]["status"] == "resolved"
    yes = {"decisions": [{"type": "approve"}]}
    assert decide(atlas, on("t"), asked.id, yes, context=WHO) == "finished"
    assert tools._TICKETS["T-1001"]["status"] == "resolved"
    assert len(model.seen) == 2  # Resolve carried on, and didn't start again


def test_a_message_during_the_pause_reaches_resolve_and_asks_again() -> None:
    model = scripted(RESOLVED, RESOLVED)
    atlas = finished_atlas(model)
    [first] = ask(atlas, "Close it")["__interrupt__"]
    [second] = hear(atlas, on("t"), "No, wait", context=WHO)["__interrupt__"]
    assert first.id != second.id and "No, wait" in told(model)[1]
    yes = {"decisions": [{"type": "approve"}]}
    assert decide(atlas, on("t"), first.id, yes, context=WHO) == "not waiting"
    assert tools._TICKETS["T-1001"]["status"] == "open"


def test_a_model_that_breaks_after_a_change_is_not_the_end_of_the_story() -> None:
    atlas = finished_atlas(goes_down(PENDING))
    out = ask(atlas, "Put my ticket on hold")
    assert out["messages"][-1].text.startswith("Sorry, I couldn't finish this")
    assert out["ticket"]["status"] == "escalated"
    assert tools._TICKETS["T-1001"]["status"] == "pending"  # it was done
    assert [m.type for m in out["messages"]] == ["human", "ai"]  # and isn't recorded


def test_a_callers_mistake_and_a_revoked_customer_still_raise() -> None:
    atlas = finished_atlas(scripted("Hello."))
    said = {"messages": [("user", "Hello")], "ticket": TICKET}
    with pytest.raises(AttributeError, match="customer_id"):
        atlas.invoke(said, on("no context"))
    revoke(atlas.store, "C-7", "test")
    with pytest.raises(RuntimeError, match="authority revoked"):
        ask(atlas, "Hello", "revoked")


def test_the_graphs_step_limit_stays_outside_and_resolves_own_limit_holds() -> None:
    searches = [call("search_kb", query=f"refund {i}") for i in range(20)]
    model = scripted(*searches)
    atlas = finished_atlas(model)
    said = {"messages": [("user", "Hello")], "ticket": TICKET}
    out = atlas.invoke(said, {**on("t"), "recursion_limit": 5}, context=WHO)
    assert len(model.seen) == 8
    assert "Model call limits exceeded" in out["messages"][-1].text


# The plug is pulled when the change has been made and its result is saved.
DIE = """
import os, sys
from langgraph.checkpoint.postgres import PostgresSaver
from tests.test_resolve_mounted import PENDING, ask, finished_atlas
from tests.test_shared_point import scripted
from atlas import tools
tools._OWNERS["T-1001"] = "C-7"
dsn, thread = sys.argv[1:]
class Dies(type(scripted("x"))):
    def _generate(self, messages, *args, **kwargs):
        if messages[-1].type == "tool":
            os._exit(9)
        return super()._generate(messages, *args, **kwargs)
model = scripted(PENDING)
with PostgresSaver.from_conn_string(dsn) as saver:
    ask(finished_atlas(Dies(**model.__dict__), saver=saver), "Hold it", thread)
"""


@pytest.mark.skipif(not DSN, reason="needs a live Postgres")
def test_after_a_kill_resolve_goes_on_inside_and_changes_nothing_twice() -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    thread = str(uuid.uuid4())
    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        child = subprocess.run([sys.executable, "-c", DIE, DSN, thread], timeout=100)
        assert child.returncode == 9
        model = scripted("It's on hold.")
        atlas = finished_atlas(model, saver=saver)
        assert standing(atlas.get_state(on(thread))) == "unfinished"
        out = atlas.invoke(None, on(thread), context=WHO)
    assert out["messages"][-1].text == "It's on hold."
    assert tools._TICKETS["T-1001"]["status"] == "open"  # not made again, here
    assert "Ticket T-1001 set to pending." in told(model)[1]  # read from the saves
