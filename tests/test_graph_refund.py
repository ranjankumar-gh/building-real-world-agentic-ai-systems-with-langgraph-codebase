"""Chapter 10: a refund that's safe to repeat, and what LangGraph does with steps that
fail, hang, or are asked to stop.

Triage's choice is scripted, and so are the model's replies, so these tests say what
the code does and nothing about a real model. The refund service is the stand-in in
atlas/effects.py. Tests that need a database run only when ATLAS_POSTGRES_TEST_DSN
names one."""

import asyncio
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from operator import add
from typing import Annotated, Any, TypedDict

import anthropic
import httpx
import openai
import pytest
import requests
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphDrained, GraphRecursionError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import RunControl
from langgraph.types import Command, RetryPolicy, TimeoutPolicy
from pydantic import BaseModel, ValidationError

from atlas import effects, graph_refund, tools
from atlas.effects import RefundError, RefundRefused, charge_refund, idempotency_key
from atlas.graph_refund import carry_on, question, refunding_atlas
from atlas.graph_saved import standing
from atlas.resolve_guarded import RULES, guarded_resolve
from atlas.tools import KnowledgeBaseUnavailable
from atlas.triage import TriageResult
from tests.test_shared_point import call, scripted, unanswered

DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")
requires_postgres = pytest.mark.skipif(not DSN, reason="needs a live Postgres")
TICKET = {"id": "T-1001", "amount": 20.0}  # $20 of the $49 the customer paid


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The waits between tries aren't what these tests are about."""
    quick = {"initial_interval": 0.01, "jitter": False}
    for name in ("triage", "retrieve", "refund"):
        spec = graph_refund.builder.nodes[name]
        monkeypatch.setattr(spec, "retry_policy", spec.retry_policy._replace(**quick))


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    chosen = {"route": "refund"}
    monkeypatch.setattr(
        graph_refund, "classify", lambda messages: TriageResult(reason="r", **chosen)
    )
    return chosen


def on(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def paid() -> float:
    return effects._REFUNDS["T-1001"].get("refunded", 0.0)


def said(result: dict) -> str:
    return result["messages"][-1].text


class Service:
    """The refund service behind a bad line. `script` says what happens to each try:
    "ok", "lost" (paid, and the reply never came), "down" (never arrived), or "die"
    (paid, and then our program was killed)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *script: str) -> None:
        self.script = list(script)
        self.keys: list[str] = []
        monkeypatch.setattr(graph_refund, "charge_refund", self.charge)

    def charge(self, key: str, ticket_id: str, amount: float) -> str:
        self.keys.append(key)
        now = self.script.pop(0) if self.script else "ok"
        if now == "down":
            raise RefundError("no answer")
        receipt = charge_refund(key, ticket_id, amount)
        if now == "lost":
            raise RefundError("no answer")
        if now == "die":
            raise Killed
        return receipt


class Killed(BaseException):
    """Stands in for a killed program: no policy and no handler sees it."""


# --- The name ------------------------------------------------------------------


def test_two_conversations_about_one_ticket_pay_once(route) -> None:
    atlas = refunding_atlas(InMemorySaver())
    first = atlas.invoke(question("Refund me", TICKET), on("monday"))
    second = atlas.invoke(question("Refund me", TICKET), on("tuesday"))
    assert said(first) == said(second) == "Refund of $20.00 issued for T-1001."
    assert paid() == 20.0


def test_a_name_with_the_conversation_in_it_pays_twice() -> None:
    """The recipe the book used until v1.3."""
    for thread in ("monday", "tuesday"):
        charge_refund(f"refund:{thread}:T-1001", "T-1001", 20.0)
    assert paid() == 40.0


def test_a_recipe_that_changes_between_two_tries_pays_twice(
    route, monkeypatch
) -> None:
    monkeypatch.setattr(graph_refund, "idempotency_key", lambda t: f"refund:t:{t}")
    Service(monkeypatch, "die")
    atlas = refunding_atlas(InMemorySaver())
    with pytest.raises(Killed):
        atlas.invoke(question("Refund me", TICKET), on("t"), durability="sync")
    monkeypatch.setattr(graph_refund, "idempotency_key", idempotency_key)  # new version
    atlas.invoke(None, on("t"))
    assert paid() == 40.0


def test_a_service_that_has_forgotten_the_name_pays_again(route, monkeypatch) -> None:
    Service(monkeypatch, "die")
    atlas = refunding_atlas(InMemorySaver())
    with pytest.raises(Killed):
        atlas.invoke(question("Refund me", TICKET), on("t"), durability="sync")
    effects._LEDGER.clear()  # a weekend later
    atlas.invoke(None, on("t"))
    assert paid() == 40.0


def test_a_known_name_that_asks_for_something_else_is_refused(route) -> None:
    atlas = refunding_atlas(InMemorySaver())
    atlas.invoke(question("Refund me", TICKET), on("t"))
    result = atlas.invoke(question("Refund $5 more", {**TICKET, "amount": 5.0}), on("t"))
    assert "can't make that refund" in said(result) and paid() == 20.0
    assert result["error"] == "refund:T-1001 was refused"


# --- Tries, and the way out ----------------------------------------------------


@pytest.mark.parametrize(
    ("script", "tries", "receipt", "money"),
    [
        (["lost"], 2, True, 20.0),  # the repeat gets the first receipt
        (["down", "down"], 3, True, 20.0),
        (["lost", "lost", "lost"], 3, True, 20.0),  # the handler looks it up
        (["down", "down", "down"], 3, False, 0.0),
        (["lost", "die"], 2, None, 20.0),
    ],
)
def test_whatever_the_line_does_the_customer_is_paid_at_most_once(
    route, monkeypatch, script, tries, receipt, money
) -> None:
    service = Service(monkeypatch, *script)
    atlas = refunding_atlas(InMemorySaver())
    if receipt is None:
        with pytest.raises(Killed):
            atlas.invoke(question("Refund me", TICKET), on("t"))
    else:
        result = atlas.invoke(question("Refund me", TICKET), on("t"))
        assert result["refund_done"] is receipt
        expected = "issued" if receipt else "couldn't confirm"
        assert expected in said(result)
    assert (len(service.keys), set(service.keys)) == (tries, {"refund:T-1001"})
    assert paid() == money


def test_an_unconfirmed_refund_leaves_a_person_what_they_need(
    route, monkeypatch
) -> None:
    Service(monkeypatch, "down", "down", "down")
    result = refunding_atlas(InMemorySaver()).invoke(
        question("Refund me", TICKET), on("t")
    )
    assert result["error"] == "refund:T-1001 may or may not have been paid"
    assert result["ticket"] == {**TICKET, "status": "escalated"}


def test_a_refusal_gets_one_try(route, monkeypatch) -> None:
    service = Service(monkeypatch)
    result = refunding_atlas(InMemorySaver()).invoke(
        question("Refund me", {"id": "T-1001", "amount": 500.0}), on("t")
    )
    assert len(service.keys) == 1 and paid() == 0.0
    assert result["error"] == "refund:T-1001 was refused"


def test_when_the_lookup_is_down_too_a_person_still_gets_it(route, monkeypatch) -> None:
    def down(key: str) -> None:
        raise RefundError("no answer")

    Service(monkeypatch, "lost", "lost", "lost")
    monkeypatch.setattr(graph_refund, "find_refund", down)
    result = refunding_atlas(InMemorySaver()).invoke(
        question("Refund me", TICKET), on("t")
    )
    assert "couldn't confirm" in said(result) and paid() == 20.0


@pytest.mark.parametrize("broken", ["classify", "search_kb"])
def test_a_model_or_a_search_that_stays_busy_ends_with_a_person(
    route, monkeypatch, broken
) -> None:
    route["route"] = "retrieve"
    tries = []

    def busy(messages: list) -> None:
        tries.append(1)
        raise KnowledgeBaseUnavailable("https://kb.internal said 529")

    monkeypatch.setattr(graph_refund, broken, busy)
    saver = InMemorySaver()
    atlas = refunding_atlas(saver)
    result = atlas.invoke(question("What's the refund window?"), on("t"))
    assert len(tries) == 3
    assert "passing you to a person" in said(result)
    assert standing(atlas.get_state(on("t"))) == "finished"
    assert result["ticket"] == {"status": "escalated"}
    # A handled error's text is still written to storage, as Chapter 9 warns.
    assert "kb.internal" in str([dict(v) for v in saver.writes.values()])


def test_a_refund_with_no_ticket_goes_to_a_person_without_a_try(
    route, monkeypatch
) -> None:
    service = Service(monkeypatch)
    result = refunding_atlas(InMemorySaver()).invoke(question("Refund me"), on("t"))
    assert result["ticket"] == {"status": "escalated"} and not service.keys
    assert said(result) == "I'm passing you to a person."


def test_a_customer_who_is_handed_over_by_triage_is_told(route) -> None:
    route["route"] = "escalate"
    atlas = refunding_atlas(InMemorySaver())
    result = atlas.invoke(question("Give me a person", TICKET), on("t"))
    assert said(result) == "I'm passing you to a person."
    assert result["ticket"] == {**TICKET, "status": "escalated"}


def test_an_unknown_ticket_is_refused_after_one_try(route, monkeypatch) -> None:
    service = Service(monkeypatch)
    result = refunding_atlas(InMemorySaver()).invoke(
        question("Refund me", {"id": "T-9999", "amount": 20.0}), on("t")
    )
    assert "can't make that refund" in said(result) and len(service.keys) == 1
    assert result["error"] == "refund:T-9999 was refused"


def test_a_name_forgotten_before_the_customer_asks_again_pays_twice(route) -> None:
    """No crash at all: two chats, and a service that forgot in between."""
    atlas = refunding_atlas(InMemorySaver())
    atlas.invoke(question("Refund me", TICKET), on("monday"))
    effects._LEDGER.clear()
    atlas.invoke(question("Refund me", TICKET), on("thursday"))
    assert paid() == 40.0


def test_a_ticket_left_out_is_the_last_question_s_ticket(route, monkeypatch) -> None:
    """With a stand-in name, so that the second payment can be seen."""
    service = Service(monkeypatch)
    atlas = refunding_atlas(InMemorySaver())
    atlas.invoke(question("Refund me", TICKET), on("t"))
    left_out = {"messages": [("user", "And refund my other order")]}
    assert said(atlas.invoke(left_out, on("t"))) == "Refund of $20.00 issued for T-1001."
    assert len(service.keys) == 2  # it asked about the wrong ticket

    atlas.invoke(question("And refund my other order"), on("t"))
    assert len(service.keys) == 2


# --- What LangGraph's own parts do with a step that acts -----------------------


class Log(TypedDict):
    log: Annotated[list, add]


def one_step(step: Any, saver: Any = None, **policy: Any) -> Any:
    builder = StateGraph(Log)
    builder.add_node("pay", step, **policy)
    builder.add_edge(START, "pay")
    builder.add_edge("pay", END)
    return builder.compile(checkpointer=saver)


FAST = RetryPolicy(max_attempts=3, initial_interval=0.01, jitter=False)


@pytest.mark.parametrize(
    ("error", "payments"),
    [
        (httpx.ReadTimeout("no reply"), 3),
        (anthropic.APITimeoutError(httpx.Request("POST", "http://localhost")), 3),
        (openai.APITimeoutError(httpx.Request("POST", "http://localhost")), 3),
        (requests.ReadTimeout("no reply"), 1),
        (TimeoutError(), 1),
    ],
)
def test_the_default_policy_repeats_a_payment_whose_reply_was_lost(
    error, payments
) -> None:
    made = []

    def pay(state: Log) -> dict:
        made.append(1)
        raise error

    with pytest.raises(type(error)):
        one_step(pay, retry_policy=FAST).invoke({"log": []})
    assert len(made) == payments


def test_without_a_policy_nothing_is_repeated() -> None:
    made = []

    def pay(state: Log) -> dict:
        made.append(1)
        raise httpx.ReadTimeout("no reply")

    with pytest.raises(httpx.ReadTimeout):
        one_step(pay).invoke({"log": []})
    assert len(made) == 1


def test_a_time_limit_with_tries_pays_three_times() -> None:
    made = []

    async def pay(state: Log) -> dict:
        made.append(1)
        await asyncio.sleep(5)  # paid, and the reply is slow
        return {"log": ["paid"]}

    graph = one_step(pay, timeout=TimeoutPolicy(run_timeout=0.05), retry_policy=FAST)
    with pytest.raises(NodeTimeoutError):
        asyncio.run(graph.ainvoke({"log": []}))
    assert len(made) == 3


def test_a_time_limit_stops_the_waiting_and_not_the_worker() -> None:
    made = []

    def slow_payment() -> None:
        time.sleep(0.3)
        made.append(time.monotonic())

    async def pay(state: Log) -> dict:
        await asyncio.to_thread(slow_payment)
        return {"log": ["paid"]}

    async def run() -> float:
        graph = one_step(pay, timeout=TimeoutPolicy(run_timeout=0.05))
        with pytest.raises(NodeTimeoutError):
            await graph.ainvoke({"log": []})
        gave_up = time.monotonic()
        assert not made
        await asyncio.sleep(0.5)
        return gave_up

    gave_up = asyncio.run(run())
    assert len(made) == 1 and made[0] > gave_up  # paid after we'd given up


def test_an_ordinary_step_can_t_have_a_time_limit() -> None:
    with pytest.raises(ValueError, match="only supported for async nodes"):
        one_step(lambda state: {"log": []}, timeout=1.0)

    async def pay(state: Log) -> dict:
        return {"log": ["paid"]}

    with pytest.raises((TypeError, ValueError)):
        one_step(pay, timeout=1.0).invoke({"log": []})


def test_the_older_step_timeout_is_deprecated_and_waits_for_the_step() -> None:
    graph = one_step(lambda state: time.sleep(0.4) or {"log": ["paid"]})
    graph.step_timeout = 0.05
    began = time.monotonic()
    with pytest.warns(DeprecationWarning), pytest.raises(TimeoutError):
        graph.invoke({"log": []})
    assert time.monotonic() - began > 0.35


def test_a_handler_that_fails_ends_the_run_and_is_what_runs_next_time() -> None:
    ran, broken = [], [True]

    def pay(state: Log) -> dict:
        ran.append("pay")
        raise ConnectionError("down")

    def handler(state: Log) -> dict:
        ran.append("handler")
        if broken[0]:
            raise ValueError("a bug in the handler")
        return {"log": ["handed over"]}

    graph = one_step(pay, InMemorySaver(), error_handler=handler)
    with pytest.raises(ValueError, match="a bug in the handler"):
        graph.invoke({"log": []}, on("t"))
    broken[0] = False
    assert graph.invoke(None, on("t"))["log"] == ["handed over"]
    assert ran == ["pay", "handler", "handler"]  # the step wasn't repeated


def test_one_handler_for_every_step_can_go_round_and_round() -> None:
    """`set_node_defaults` covers the step that the handler hands over to."""
    ran = []

    def escalate(state: Log) -> dict:
        ran.append(1)
        raise ConnectionError("the ticket system is down")

    builder = StateGraph(Log)
    builder.set_node_defaults(error_handler=lambda state: Command(goto="escalate"))
    builder.add_node("escalate", escalate)
    builder.add_edge(START, "escalate")
    builder.add_edge("escalate", END)
    with pytest.raises(GraphRecursionError):
        builder.compile().invoke({"log": []}, {"recursion_limit": 10})
    assert len(ran) == 10


# --- Asking a run to stop ------------------------------------------------------


class Line:
    """first, second, third. `second` waits until it's told to finish."""

    def __init__(self, slow: str = "second") -> None:
        self.did: list[str] = []
        self.slow, self.inside, self.go = slow, threading.Event(), threading.Event()
        self.control = RunControl()
        builder = StateGraph(Log)
        for name in ("first", "second", "third"):
            builder.add_node(name, lambda state, name=name: self.step(name))
        builder.add_edge(START, "first")
        builder.add_edge("first", "second")
        builder.add_edge("second", "third")
        builder.add_edge("third", END)
        self.graph = builder.compile(checkpointer=InMemorySaver())

    def step(self, name: str) -> dict:
        self.did.append(name)
        if name == self.slow and not self.go.is_set():
            self.inside.set()
            assert self.go.wait(10)
        return {"log": [name]}

    def ask_to_stop_midway(self) -> Any:
        """The outcome of a run that's asked to stop while the slow step works."""
        out: list[Any] = []

        def run() -> None:
            try:
                out.append(
                    self.graph.invoke({"log": []}, on("t"), control=self.control)
                )
            except GraphDrained as exc:
                out.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        assert self.inside.wait(10)
        self.control.request_drain()
        self.go.set()
        worker.join(10)
        return out[0]


def test_a_drained_run_finishes_its_step_and_can_be_carried_on() -> None:
    line = Line()
    assert isinstance(line.ask_to_stop_midway(), GraphDrained)
    stopped = line.graph.get_state(on("t"))
    assert (stopped.values["log"], stopped.next) == (["first", "second"], ("third",))
    assert standing(stopped) == "unfinished"
    assert line.graph.invoke(None, on("t"))["log"] == ["first", "second", "third"]
    assert line.did == ["first", "second", "third"]  # nothing twice


def test_a_run_asked_to_stop_in_its_last_step_just_finishes() -> None:
    line = Line(slow="third")
    assert line.ask_to_stop_midway()["log"] == ["first", "second", "third"]


def test_a_new_question_after_a_drain_drops_the_rest() -> None:
    line = Line()
    line.ask_to_stop_midway()
    line.graph.invoke({"log": ["new"]}, on("t"))
    assert line.did == ["first", "second", "first", "second", "third"]


def test_a_question_that_arrives_before_a_drained_refund_drops_it(
    route, monkeypatch
) -> None:
    control = RunControl()

    def classify_and_ask(messages: list) -> TriageResult:
        control.request_drain()
        return TriageResult(reason="r", **route)

    monkeypatch.setattr(graph_refund, "classify", classify_and_ask)
    atlas = refunding_atlas(InMemorySaver())
    with pytest.raises(GraphDrained):
        atlas.invoke(question("Refund me", TICKET), on("t"), control=control)
    assert atlas.get_state(on("t")).next == ("refund",)
    route["route"] = "escalate"
    atlas.invoke(question("Are you there?"), on("t"))
    assert paid() == 0.0


def test_a_drained_control_stays_drained() -> None:
    line = Line()
    line.ask_to_stop_midway()
    with pytest.raises(GraphDrained):
        line.graph.invoke(None, on("t"), control=line.control)
    assert line.did == ["first", "second"]


def test_a_drain_waits_for_every_try_of_the_step(route, monkeypatch) -> None:
    control = RunControl()
    service = Service(monkeypatch, "down", "down")
    charge = service.charge

    def charge_and_ask(*args: Any) -> str:
        control.request_drain()
        return charge(*args)

    monkeypatch.setattr(graph_refund, "charge_refund", charge_and_ask)
    result = refunding_atlas(InMemorySaver()).invoke(
        question("Refund me", TICKET), on("t"), control=control
    )
    assert len(service.keys) == 3 and "issued" in said(result)


# --- Carrying on, but not for ever ---------------------------------------------


def test_a_run_that_kills_its_program_is_carried_on_three_times(
    route, monkeypatch
) -> None:
    service = Service(monkeypatch, *["die"] * 9)
    atlas, tries = refunding_atlas(InMemorySaver()), {}
    with pytest.raises(Killed):
        atlas.invoke(question("Refund me", TICKET), on("t"), durability="sync")
    for _ in range(3):
        with pytest.raises(Killed):
            carry_on(atlas, on("t"), tries)
    assert carry_on(atlas, on("t"), tries) == "stuck"
    assert len(service.keys) == 4 and paid() == 20.0

    left = atlas.get_state(on("t"))
    assert standing(left) == "finished"
    assert said(left.values) == "Refund of $20.00 issued for T-1001."  # looked up
    assert left.values["refund_done"] is True
    assert carry_on(atlas, on("t"), tries) == "finished"


def test_a_stuck_refund_that_cannot_be_found_may_have_been_made(
    route, monkeypatch
) -> None:
    def dies(*args: Any) -> str:
        raise Killed

    monkeypatch.setattr(graph_refund, "charge_refund", dies)
    atlas, tries = refunding_atlas(InMemorySaver()), {}
    with pytest.raises(Killed):
        atlas.invoke(question("Refund me", TICKET), on("t"), durability="sync")
    for _ in range(3):
        with pytest.raises(Killed):
            carry_on(atlas, on("t"), tries)
    assert carry_on(atlas, on("t"), tries) == "stuck"
    left = atlas.get_state(on("t"))
    assert standing(left) == "finished" and "It may have been made" in said(left.values)
    assert left.values["error"] == "stuck in refund, which may have acted"
    assert left.values["ticket"] == {**TICKET, "status": "escalated"}


def test_silence_about_a_second_amount_does_not_bring_back_the_first_receipt(
    route, monkeypatch
) -> None:
    """The look finds a refund under this name, but not the one that was asked for."""
    atlas = refunding_atlas(InMemorySaver())
    atlas.invoke(question("Refund me", TICKET), on("t"))
    Service(monkeypatch, "down", "down", "down")
    more = {**TICKET, "amount": 5.0}
    result = atlas.invoke(question("Refund $5 more", more), on("t"))
    assert "couldn't confirm" in said(result) and paid() == 20.0
    assert not result["refund_done"]


def test_giving_up_on_a_second_amount_does_not_bring_back_the_first_receipt(
    route, monkeypatch
) -> None:
    def dies(*args: Any) -> str:
        raise Killed

    atlas = refunding_atlas(InMemorySaver())
    atlas.invoke(question("Refund me", TICKET), on("t"))
    monkeypatch.setattr(graph_refund, "charge_refund", dies)
    more = {**TICKET, "amount": 5.0}
    with pytest.raises(Killed):
        atlas.invoke(question("Refund $5 more", more), on("t"), durability="sync")
    assert carry_on(atlas, on("t"), {}, limit=0) == "stuck"
    left = atlas.get_state(on("t")).values
    assert "It may have been made" in said(left) and not left["refund_done"]


def test_a_stuck_step_that_only_reads_says_nothing_about_a_refund(monkeypatch) -> None:
    def dies(messages: list) -> None:
        raise Killed

    monkeypatch.setattr(graph_refund, "classify", dies)
    atlas, tries = refunding_atlas(InMemorySaver()), {}
    with pytest.raises(Killed):
        atlas.invoke(question("Hello"), on("t"), durability="sync")
    for _ in range(3):
        with pytest.raises(Killed):
            carry_on(atlas, on("t"), tries)
    assert carry_on(atlas, on("t"), tries) == "stuck"
    left = atlas.get_state(on("t"))
    assert standing(left) == "finished"
    assert said(left.values).endswith("passing you to a person.")


def pay_first() -> None:
    charge_refund(idempotency_key("T-1001"), "T-1001", 20.0)


def nothing() -> None:
    """Nobody has paid."""


def unreachable(error: Exception) -> Any:
    def look(key: str) -> str:
        raise error

    return look


PASSED_ON = "Sorry, I couldn't finish this, so I'm passing you to a person."
RECEIPT = "Refund of $20.00 issued for T-1001."
OLD = "Can you reopen this ticket?"


@pytest.mark.parametrize(
    ("asked", "ticket", "before", "fails", "hears"),
    [
        ("Refund me", TICKET, pay_first, None, f"{RECEIPT} {PASSED_ON}"),
        (OLD, TICKET, pay_first, None, f"{RECEIPT} {PASSED_ON}"),
        (OLD, TICKET, nothing, None, PASSED_ON),
        (OLD, None, nothing, None, PASSED_ON),
        ("Refund me", TICKET, pay_first, RefundError("x"), graph_refund.MAYBE),
        ("Refund me", TICKET, pay_first, TimeoutError("x"), graph_refund.MAYBE),
        (OLD, {"id": "T-1001"}, pay_first, None, PASSED_ON),
        (OLD, {"id": "T-1001"}, pay_first, TimeoutError("x"), PASSED_ON),
        (OLD, {"status": "open"}, nothing, None, PASSED_ON),
        (OLD, {**TICKET, "amount": 10.0}, pay_first, None, PASSED_ON),
        (OLD, {**TICKET, "amount": None}, nothing, None, graph_refund.MAYBE),
    ],
    ids=[
        "paid, and the save was lost",
        "refunded last week, and a new question",
        "not paid",
        "no ticket",
        "the service is down",
        "the look fails in another way",
        "no amount",
        "no amount, and the service is down",
        "no id",
        "an earlier refund of another amount",
        "an amount that can't be read",
    ],
)
def test_giving_up_at_triage_says_what_is_known_and_calls_a_person(
    monkeypatch, asked, ticket, before, fails, hears
) -> None:
    def dies(messages: list) -> None:
        raise Killed

    before()
    monkeypatch.setattr(graph_refund, "classify", dies)
    if fails:
        monkeypatch.setattr(graph_refund, "find_refund", unreachable(fails))
    atlas = refunding_atlas(InMemorySaver())
    with pytest.raises(Killed):
        atlas.invoke(question(asked, ticket), on("t"), durability="sync")
    assert carry_on(atlas, on("t"), {}, limit=0) == "stuck"
    left = atlas.get_state(on("t"))
    assert standing(left) == "finished" and said(left.values) == hears
    assert left.values["ticket"]["status"] == "escalated"
    assert not left.values.get("refund_done")


@pytest.mark.parametrize("error", [RefundError("x"), TimeoutError("x")])
def test_a_look_that_fails_never_stops_the_refund_steps_handover(
    route, monkeypatch, error
) -> None:
    """Both ways out: the tries ran out, and the program kept dying."""
    monkeypatch.setattr(graph_refund, "find_refund", unreachable(error))
    Service(monkeypatch, "lost", "lost", "lost", "die")
    atlas = refunding_atlas(InMemorySaver())
    result = atlas.invoke(question("Refund me", TICKET), on("handler"))
    assert said(result) == graph_refund.UNSURE and paid() == 20.0
    assert result["ticket"]["status"] == "escalated"

    with pytest.raises(Killed):
        atlas.invoke(question("Refund me", TICKET), on("t"), durability="sync")
    assert carry_on(atlas, on("t"), {}, limit=0) == "stuck"
    left = atlas.get_state(on("t"))
    assert standing(left) == "finished" and said(left.values) == graph_refund.UNSURE


class DiesBeforeSave(InMemorySaver):
    """One step's result is stored, and the program dies before the next save."""

    def __init__(self, step: str) -> None:
        super().__init__()
        self.step, self.armed = step, True

    def put(self, config, checkpoint, metadata, new_versions):
        if self.armed and self.step in checkpoint["versions_seen"]:
            raise Killed
        return super().put(config, checkpoint, metadata, new_versions)


@pytest.mark.parametrize(
    ("step", "limit", "ends"),
    [("triage", 3, "finished"), ("refund", 3, "finished"), ("refund", 0, "stuck")],
)
def test_a_stored_result_whose_save_never_landed_is_carried_on(
    route, monkeypatch, step, limit, ends
) -> None:
    service, saver = Service(monkeypatch), DiesBeforeSave(step)
    atlas = refunding_atlas(saver)
    with pytest.raises(Killed):
        atlas.invoke(question("Refund me", TICKET), on("t"), durability="sync")
    stopped = atlas.get_state(on("t"))
    assert stopped.next == () and standing(stopped) == "unfinished"
    assert len(service.keys) == (step == "refund")  # nothing says it waits to pay

    saver.armed = False
    assert carry_on(atlas, on("t"), {}, limit) == ends
    left = atlas.get_state(on("t"))
    assert standing(left) == "finished" and "issued" in said(left.values)
    assert len(service.keys) == 1 and paid() == 20.0


def test_a_run_that_gets_further_starts_a_new_count(monkeypatch) -> None:
    line = Line(slow="none")
    die_in = ["first", "first", "second", "second"]
    step = line.step

    def dies(name: str) -> dict:
        if die_in and die_in[0] == name:
            die_in.pop(0)
            raise Killed
        return step(name)

    line.step = dies
    tries: dict = {}
    with pytest.raises(Killed):
        line.graph.invoke({"log": []}, on("t"), durability="sync")
    for _ in range(3):
        with pytest.raises(Killed):
            carry_on(line.graph, on("t"), tries, limit=2)
    assert carry_on(line.graph, on("t"), tries, limit=2) == "finished"
    assert sorted(tries.values()) == [2, 2]


def test_a_paused_run_is_left_alone() -> None:
    model = scripted(
        call("set_ticket_status", ticket_id="T-1001", status="resolved"), "ok"
    )
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    agent.invoke({"messages": [("user", "Close it")]}, on("t"))
    assert carry_on(agent, on("t"), {}) == "paused"


# --- Resolve's failed change gets a truthful answer ----------------------------


@pytest.mark.parametrize("careful", [True, False])
def test_a_failed_change_is_answered_and_ends_with_a_person(careful) -> None:
    ran = []

    @tool
    def set_ticket_status(ticket_id: str, status: str) -> str:
        """Change a ticket's status."""
        ran.append(status)
        raise ConnectionError("no reply")

    model = scripted(
        call("set_ticket_status", ticket_id="T-1001", status="resolved"), "Hello again."
    )
    rules = {} if careful else {"rules": RULES}
    agent = guarded_resolve(model, [set_ticket_status], InMemorySaver(), **rules)
    agent.invoke({"messages": [("user", "Close it")]}, on("t"))
    yes = Command(resume={"decisions": [{"type": "approve"}]})
    if not careful:
        with pytest.raises(ConnectionError):
            agent.invoke(yes, on("t"))
        return
    messages = agent.invoke(yes, on("t"))["messages"]
    assert [m.text for m in messages[-2:]] == [
        "Nobody knows whether this was done.",
        "I couldn't confirm that change, so a person will check it.",
    ]
    assert len(model.seen) == 1  # the model wasn't asked what to do
    agent.invoke({"messages": [("user", "Another question")]}, on("t"))
    assert unanswered(model.seen[-1]) == set() and ran == ["resolved"]


# --- Changing the record while runs are waiting --------------------------------


def record_change(schema: type, read: Any) -> Any:
    """Save a run under the old record, then finish it under a new one."""

    class Old(TypedDict):
        amount: int
        note: str

    saver = InMemorySaver()

    def compiled(schema: type, read: Any) -> Any:
        builder = StateGraph(schema)
        builder.add_node("save", lambda state: {})
        builder.add_node("read", read)
        builder.add_edge(START, "save")
        builder.add_edge("save", "read")
        builder.add_edge("read", END)
        return builder.compile(checkpointer=saver)

    def dies(state: Any) -> dict:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        compiled(Old, dies).invoke({"amount": 20, "note": "n"}, on("t"))
    seen: list[Any] = []

    def reads(state: Any) -> dict:
        seen.append(read(state))
        return {}

    compiled(schema, reads).invoke(None, on("t"))
    return seen[0]


class Added(TypedDict):
    amount: int
    note: str
    done: bool


class Removed(TypedDict):
    amount: int


class Renamed(TypedDict):
    total: int
    note: str


class Retyped(TypedDict):
    amount: str
    note: str


class Checked(BaseModel):
    amount: str
    note: str


def test_an_added_field_needs_a_default() -> None:
    assert record_change(Added, lambda s: s.get("done", False)) is False
    with pytest.raises(KeyError):
        record_change(Added, lambda s: s["done"])


def test_a_removed_field_is_ignored_and_a_renamed_one_is_lost() -> None:
    assert record_change(Removed, dict) == {"amount": 20}
    assert record_change(Renamed, dict) == {"note": "n"}


def test_a_changed_type_is_silent_unless_the_record_checks_itself() -> None:
    assert record_change(Retyped, lambda s: s["amount"]) == 20  # still a number
    with pytest.raises(ValidationError):
        record_change(Checked, lambda s: s.amount)


# --- A killed program, on a real database --------------------------------------

DIE = """
import os, sys, time
from langgraph.checkpoint.postgres import PostgresSaver
from atlas import graph_refund
from atlas.triage import TriageResult
dsn, thread, mode, wait, book = sys.argv[1:]
def triage(messages):
    return TriageResult(reason="r", route="refund")
def pay_and_die(key, ticket_id, amount):
    with open(book, "a") as f:  # the refund service's own book
        f.write(key + "\\n")
    time.sleep(float(wait))
    os._exit(9)
graph_refund.classify, graph_refund.charge_refund = triage, pay_and_die
with PostgresSaver.from_conn_string(dsn) as saver:
    graph_refund.refunding_atlas(saver).invoke(
        graph_refund.question("Refund me", {"id": "T-1001", "amount": 20.0}),
        {"configurable": {"thread_id": thread}}, durability=mode)
"""


@pytest.fixture
def postgres() -> Iterator[Any]:
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        yield saver


@requires_postgres
@pytest.mark.parametrize(
    ("mode", "wait", "asked_again"),
    [
        ("sync", 0, True),  # the save before the refund had landed
        ("async", 0.5, True),  # the default, with time for the saves to land
        ("async", 0, None),  # the default, killed at once: a race
        ("exit", 0.5, False),  # nothing was saved, so nobody can carry on
    ],
)
def test_a_program_killed_after_paying(
    postgres, route, monkeypatch, tmp_path, mode, wait, asked_again
) -> None:
    thread, book = str(uuid.uuid4()), tmp_path / "book.txt"
    args = [DSN, thread, mode, str(wait), str(book)]
    assert subprocess.run([sys.executable, "-c", DIE, *args]).returncode == 9
    assert book.read_text() == "refund:T-1001\n"  # the customer was paid

    route["route"] = "answer"  # asked again, the model would decide differently
    service = Service(monkeypatch)
    atlas = refunding_atlas(postgres)
    if mode == "exit":
        assert atlas.get_state(on(thread)).values == {}
        return
    result = atlas.invoke(None, on(thread))
    if asked_again:
        assert service.keys == ["refund:T-1001"]
        assert result["refund_done"] is True


SLOW = """
import threading
class Slow(PostgresSaver):  # Triage's result is still on its way when the program dies
    def put(self, config, checkpoint, metadata, versions):
        if metadata["step"] > 0:
            time.sleep(60)
        saved = super().put(config, checkpoint, metadata, versions)
        if metadata["step"] == 0:
            question_saved.set()
        return saved
    def put_writes(self, *args):
        time.sleep(60)
def pay_and_die_once_saved(*args):  # or it could die before the question was saved
    assert question_saved.wait(30)
    pay_and_die(*args)
question_saved = threading.Event()
graph_refund.charge_refund = pay_and_die_once_saved
with Slow"""


@requires_postgres
def test_a_save_that_was_still_on_its_way_lets_triage_choose_again(
    postgres, route, monkeypatch, tmp_path
) -> None:
    thread, book = str(uuid.uuid4()), tmp_path / "book.txt"
    die = DIE.replace("\nwith PostgresSaver", SLOW)
    args = [DSN, thread, "async", "0", str(book)]
    assert subprocess.run([sys.executable, "-c", die, *args]).returncode == 9
    assert book.read_text() == "refund:T-1001\n"  # the customer was paid

    route["route"] = "escalate"  # asked again, the model decides differently
    service = Service(monkeypatch)
    atlas = refunding_atlas(postgres)
    assert atlas.get_state(on(thread)).next == ("triage",)
    result = atlas.invoke(None, on(thread))
    assert not service.keys and result["refund_done"] is False  # and nobody says so


APPROVE = """
import os, sys
from langchain_core.tools import tool
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from atlas.resolve_guarded import guarded_resolve
from tests.test_shared_point import scripted
dsn, thread, book, mode = sys.argv[1:]
@tool
def set_ticket_status(ticket_id: str, status: str) -> str:
    "Change a ticket's status."
    with open(book, "a") as f:
        f.write(status + "\\n")
    os._exit(9)
with PostgresSaver.from_conn_string(dsn) as saver:
    agent = guarded_resolve(scripted("ok"), [set_ticket_status], saver)
    yes = Command(resume={"decisions": [{"type": "approve"}]})
    config = {"configurable": {"thread_id": thread}}
    agent.invoke(yes, config, durability=mode)
"""


@requires_postgres
@pytest.mark.parametrize(("mode", "reads"), [("exit", "paused"), ("sync", "unfinished")])
def test_what_is_left_when_an_approved_change_kills_its_program(
    postgres, tmp_path, monkeypatch, mode, reads
) -> None:
    monkeypatch.setitem(tools._TICKETS["T-1001"], "status", "open")  # put back after
    thread, book = str(uuid.uuid4()), tmp_path / "book.txt"
    wants = call("set_ticket_status", ticket_id="T-1001", status="resolved")
    agent = guarded_resolve(scripted(wants, "ok"), checkpointer=postgres)
    agent.invoke({"messages": [("user", "Close it")]}, on(thread))
    args = [DSN, thread, str(book), mode]
    assert subprocess.run([sys.executable, "-c", APPROVE, *args]).returncode == 9
    assert book.read_text() == "resolved\n"  # the change was made
    left = agent.get_state(on(thread))
    assert standing(left) == reads  # saved at the end, it asks for approval again
    if mode == "sync":
        assert left.next == ("tools",)  # approved, so carrying on makes it again
        done = agent.invoke(None, on(thread))  # with a tool that doesn't kill anything
        answers = [m for m in done["messages"] if m.type == "tool"]
        assert len(answers) == 1 and answers[0].status == "success"
        assert standing(agent.get_state(on(thread))) == "finished"  # nobody was asked


def test_the_policy_names_the_one_error_that_a_repeat_can_help() -> None:
    policy = graph_refund.builder.nodes["refund"].retry_policy
    assert policy.retry_on is RefundError
    assert not issubclass(RefundRefused, RefundError)
