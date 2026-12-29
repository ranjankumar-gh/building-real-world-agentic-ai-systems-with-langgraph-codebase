"""Chapter 11: a person in front of the refund, and what LangGraph and LangChain do with
an answer that's wrong, late, repeated, or meant for another question.

Triage's choice and the model's replies are scripted, and so are the people, so these
tests say what the code does and nothing about how often a real person would answer
that way. The refund service is the stand-in in atlas/effects.py."""

import threading
import time
from datetime import timedelta
from operator import add
from typing import Annotated, Any, Literal

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from atlas import effects, graph_approved, graph_refund
from atlas.effects import RefundRefused, charge_refund, idempotency_key
from atlas.graph_approved import (
    NOT_APPROVED,
    TOO_LATE,
    approving_atlas,
    decide,
    hear,
)
from atlas.graph_refund import carry_on, question
from atlas.graph_saved import standing
from atlas.resolve_guarded import guarded_resolve
from atlas.tools import _TICKETS
from atlas.triage import TriageResult
from tests.test_shared_point import call, results, scripted

TICKET = {"id": "T-1001", "amount": 20.0, "customer_id": "C-1"}  # of the $49 paid
YES = {"type": "approve", "by": "lead"}
NO = {"type": "reject", "reason": "used for a year", "by": "lead"}
# Below zero: with a limit of zero, two clock reads can give the same time.
ALREADY_OVER = timedelta(seconds=-1)


def on(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


T = on("t")


def open_question(graph: Any, config: dict = T) -> Any:
    [asked] = graph.get_state(config).interrupts
    return asked


# --- LangGraph's pause, on a graph of three small steps ----------------------------


class Job(TypedDict):
    job: str
    log: Annotated[list, add]


class Answer(TypedDict):
    type: Literal["yes", "no"]


class Asks:
    """`ask` counts, pauses, and routes. `act` acts."""

    def __init__(self, schema: Any = None, breaks: int = 0, saver: Any = None) -> None:
        self.did: list[str] = []
        self.schema, self.breaks = schema, breaks
        builder = StateGraph(Job)
        builder.add_node("ask", self.ask, destinations=("act", "stop"))
        builder.add_node("act", self.act)
        builder.add_node("stop", lambda state: {"log": ["stopped"]})
        builder.add_edge(START, "ask")
        builder.add_edge("act", END)
        builder.add_edge("stop", END)
        self.graph = builder.compile(checkpointer=saver)

    def ask(self, state: Job) -> Command:
        self.did.append("looked up")
        said = interrupt(state["job"], response_schema=self.schema)
        if self.breaks:
            self.breaks -= 1
            raise RuntimeError("the step failed after the answer")
        if said["type"] not in ("yes", "no"):
            raise ValueError("neither yes nor no")
        return Command(goto="act" if said["type"] == "yes" else "stop")

    def act(self, state: Job) -> dict:
        self.did.append(f"acted on {state['job']}")
        return {"log": ["acted"]}

    def start(self, job: str = "one") -> Any:
        self.graph.invoke({"job": job, "log": []}, T)
        return open_question(self.graph)


def yes() -> Command:
    return Command(resume={"type": "yes"})


def test_the_step_that_asked_runs_again_from_its_top() -> None:
    asks = Asks(saver=InMemorySaver())
    asks.start()
    asks.graph.invoke(yes(), T)
    assert asks.did == ["looked up", "looked up", "acted on one"]


def test_without_anywhere_to_save_the_run_stops_and_cannot_go_on() -> None:
    asks = Asks()
    assert "__interrupt__" in asks.graph.invoke({"job": "one", "log": []})
    with pytest.raises(RuntimeError, match="checkpointer"):
        asks.graph.invoke(yes())


def test_a_wrong_answer_is_kept_and_the_right_one_after_it_is_ignored() -> None:
    asks = Asks(saver=InMemorySaver())
    asks.start()
    with pytest.raises(ValueError):
        asks.graph.invoke(Command(resume={"type": "maybe"}), T)
    with pytest.raises(ValueError):  # the same error, for a good answer
        asks.graph.invoke(yes(), T)
    assert standing(asks.graph.get_state(T)) == "paused"
    assert "acted on one" not in asks.did


def test_with_a_schema_the_wrong_answer_is_not_kept() -> None:
    asks = Asks(schema=Answer, saver=InMemorySaver())
    asks.start()
    with pytest.raises(ValueError):
        asks.graph.invoke(Command(resume={"type": "maybe"}), T)
    asks.graph.invoke(yes(), T)
    assert asks.did[-1] == "acted on one"


def test_a_stuck_run_asks_again_when_it_is_run_from_the_save_it_waits_at() -> None:
    asks = Asks(saver=InMemorySaver())
    old = asks.start()
    with pytest.raises(ValueError):
        asks.graph.invoke(Command(resume={"type": "maybe"}), T)
    asks.graph.invoke(None, asks.graph.get_state(T).config)  # the save's own ID
    assert open_question(asks.graph).id != old.id
    asks.graph.invoke(yes(), T)
    assert asks.did[-1] == "acted on one"


def test_a_yes_that_was_taken_wins_over_the_no_that_comes_next() -> None:
    """The step took the yes and then failed. It still reads as paused."""
    asks = Asks(breaks=1, saver=InMemorySaver())
    asks.start()
    with pytest.raises(RuntimeError):
        asks.graph.invoke(yes(), T)
    assert standing(asks.graph.get_state(T)) == "paused"
    asks.graph.invoke(Command(resume={"type": "no"}), T)
    assert asks.did[-1] == "acted on one"


def test_a_late_yes_goes_to_whatever_question_is_open() -> None:
    asks = Asks(saver=InMemorySaver())
    asks.start("one")
    asks.start("two")
    asks.graph.invoke(yes(), T)  # meant for "one"
    assert asks.did[-1] == "acted on two"


def test_a_late_yes_that_names_its_question_changes_nothing() -> None:
    asks = Asks(saver=InMemorySaver())
    one, two = asks.start("one"), asks.start("two")
    assert one.id != two.id
    asks.graph.invoke(Command(resume={one.id: {"type": "yes"}}), T)
    assert open_question(asks.graph).id == two.id
    assert not [did for did in asks.did if did.startswith("acted")]


def test_a_yes_covers_facts_that_changed_after_it_was_asked_for() -> None:
    asks = Asks(saver=InMemorySaver())
    asked = asks.start("20 dollars")
    asks.graph.update_state(T, {"job": "2000 dollars"})
    # Named, the old question is gone, and the run asks again.
    asks.graph.invoke(Command(resume={asked.id: {"type": "yes"}}), T)
    assert open_question(asks.graph).value == "2000 dollars"
    # Not named, the yes is good for whatever is there now.
    asks.graph.update_state(T, {"job": "9000 dollars"})
    asks.graph.invoke(yes(), T)
    assert asks.did[-1] == "acted on 9000 dollars"


def test_an_answer_to_a_finished_run_does_nothing() -> None:
    asks = Asks(saver=InMemorySaver())
    asks.start()
    asks.graph.invoke(yes(), T)
    asks.graph.invoke(yes(), T)
    assert asks.did.count("acted on one") == 1


# --- LangChain's ready-made rule ---------------------------------------------------


class Desk:
    """An agent that asks before `pay`. `wipe` and `mail` are its other tools."""

    def __init__(self, *calls: AIMessage | str, **options: Any) -> None:
        self.did: list[tuple] = []

        @tool
        def pay(ticket: str, amount: float) -> str:
            """Pay."""
            self.did.append(("pay", ticket, amount))
            return "Paid."

        @tool
        def wipe(ticket: str) -> str:
            """Delete a ticket."""
            self.did.append(("wipe", ticket))
            return "Gone."

        @tool
        def mail(to: str) -> str:
            """Send an email."""
            self.did.append(("mail", to))
            return "Sent."

        options.setdefault("interrupt_on", {"pay": True})
        self.model = scripted(*calls, "Done.")
        self.agent = create_agent(
            self.model,
            [pay, wipe, mail],
            middleware=[HumanInTheLoopMiddleware(**options)],
            checkpointer=InMemorySaver(),
        )
        self.agent.invoke({"messages": [("user", "go")]}, T)

    def say(self, *decisions: dict) -> list:
        said = Command(resume={"decisions": list(decisions)})
        return self.agent.invoke(said, T)["messages"]


def calls(*wanted: tuple[str, dict]) -> AIMessage:
    listed = [{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(wanted)]
    return AIMessage("", tool_calls=listed)


def edit(name: str, **args: object) -> dict:
    return {"type": "edit", "edited_action": {"name": name, "args": args}}


PAY = ("pay", {"ticket": "T-1", "amount": 20.0})
BIG = ("pay", {"ticket": "T-2", "amount": 900.0})
APPROVE, REJECT = {"type": "approve"}, {"type": "reject", "message": "no"}


def test_two_calls_are_one_question_and_the_answers_go_by_position() -> None:
    desk = Desk(calls(PAY, BIG))
    asked = open_question(desk.agent)
    assert len(asked.value["action_requests"]) == 2
    desk.say(REJECT, APPROVE)  # the other way round from what was meant
    assert desk.did == [("pay", "T-2", 900.0)]


@pytest.mark.parametrize("wrong", [[APPROVE], [APPROVE, {"type": "ok"}]])
def test_a_wrong_answer_to_the_ready_made_rule_jams_it(wrong) -> None:
    desk = Desk(calls(PAY, BIG))
    for answers in (wrong, [APPROVE, REJECT]):
        with pytest.raises(ValueError):
            desk.say(*answers)
    assert desk.did == [] and standing(desk.agent.get_state(T)) == "paused"


def test_the_ready_made_rule_is_freed_in_the_same_way() -> None:
    desk = Desk(calls(PAY, BIG))
    with pytest.raises(ValueError):
        desk.say(APPROVE)
    desk.agent.invoke(None, desk.agent.get_state(T).config)
    desk.say(APPROVE, REJECT)
    assert desk.did == [("pay", "T-1", 20.0)]


def test_an_edit_can_run_another_tool_even_one_that_needs_a_yes() -> None:
    desk = Desk(calls(PAY), interrupt_on={"pay": True, "wipe": True})
    desk.say(edit("wipe", ticket="T-1"))
    assert desk.did == [("wipe", "T-1")]


def test_an_edit_can_name_another_ticket_and_any_amount() -> None:
    desk = Desk(calls(PAY))
    desk.say(edit("pay", ticket="T-9", amount=2000.0))
    assert desk.did == [("pay", "T-9", 2000.0)]


def test_an_answer_in_place_of_the_tool_reads_like_a_success() -> None:
    desk = Desk(calls(PAY))
    [result] = results(desk.say({"type": "respond", "message": "Paid."}))
    assert desk.did == [] and (result.status, result.content) == ("success", "Paid.")


def test_only_a_no_without_a_reason_tells_the_model_not_to_ask_again() -> None:
    [bare] = results(Desk(calls(PAY)).say({"type": "reject"}))
    [reasoned] = results(Desk(calls(PAY)).say(REJECT))
    assert "Do not retry" in bare.content
    assert reasoned.content == "User rejected the tool call for `pay` with reason: no"


def test_a_model_that_asks_again_after_a_no_gets_another_question() -> None:
    desk = Desk(calls(PAY), call("pay", "again", **PAY[1]))
    desk.say(REJECT)
    assert standing(desk.agent.get_state(T)) == "paused"
    desk.say(APPROVE)
    assert desk.did == [("pay", "T-1", 20.0)]


@pytest.mark.parametrize("mode, sent", [("batched", 0), ("per_call", 1)])
def test_what_a_call_beside_it_does_while_a_person_decides(mode, sent) -> None:
    desk = Desk(calls(PAY, ("mail", {"to": "Ann"})), interrupt_mode=mode)
    assert len(desk.did) == sent


def test_one_question_for_each_call_refuses_an_edit_to_another_tool() -> None:
    desk = Desk(calls(PAY), interrupt_mode="per_call")
    asked = open_question(desk.agent)
    with pytest.raises(ValueError):
        said = {asked.id: edit("wipe", ticket="T-1")}
        desk.agent.invoke(Command(resume=said), T)
    desk.agent.invoke(Command(resume={asked.id: APPROVE}), T)
    assert desk.did == [("pay", "T-1", 20.0)]


def test_a_condition_that_changes_its_mind_skips_the_reviewers_no() -> None:
    """`when` runs again as the run resumes, so it has to give the same answer."""
    minds = [True, False]
    rule = {"allowed_decisions": ["approve", "reject"], "when": lambda _: minds.pop(0)}
    desk = Desk(calls(PAY), interrupt_on={"pay": rule})
    desk.say(REJECT)
    assert desk.did == [("pay", "T-1", 20.0)]


# --- Atlas's refund ----------------------------------------------------------------


@pytest.fixture
def atlas(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        graph_refund, "classify", lambda m: TriageResult(reason="r", route="refund")
    )
    return approving_atlas(InMemorySaver())


def paid() -> float:
    return effects._REFUNDS["T-1001"].get("refunded", 0.0)


def said(graph: Any, config: dict = T) -> str:
    return graph.get_state(config).values["messages"][-1].text


def test_the_refund_waits_and_the_slip_has_the_facts_and_the_customers_words(atlas):
    hear(atlas, T, "I want my money back", TICKET)
    assert open_question(atlas).value == {
        "action": "issue_refund",
        "ticket_id": "T-1001",
        "customer_id": "C-1",
        "amount": 20.0,
        "customer_wrote": ["I want my money back"],
    }
    assert paid() == 0


def test_yes_pays_and_is_recorded(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    assert decide(atlas, T, open_question(atlas).id, YES) == "finished"
    record = atlas.get_state(T).values["approval"]
    assert (record["decision"], record["by"]) == ("approve", "lead")
    assert paid() == 20.0 and said(atlas) == "Refund of $20.00 issued for T-1001."


def test_no_pays_nothing_and_the_customer_hears_of_a_person(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    decide(atlas, T, open_question(atlas).id, NO)
    state = atlas.get_state(T).values
    assert paid() == 0 and state["error"] == "refund rejected: used for a year"
    assert state["ticket"] == {**TICKET, "status": "escalated"}
    assert said(atlas) == NOT_APPROVED


@pytest.mark.parametrize("amount", [2000.0, 0.0, -5.0, float("nan")])
def test_an_amount_that_is_not_allowed_leaves_the_question_open(atlas, amount) -> None:
    """A slip of the finger gets another try."""
    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)
    assert decide(atlas, T, asked.id, {"type": "edit", "amount": amount}) == "unusable"
    assert open_question(atlas).id == asked.id and paid() == 0
    assert decide(atlas, T, asked.id, {"type": "edit", "amount": 5.0}) == "finished"
    assert paid() == 5.0 and atlas.get_state(T).values["ticket"]["amount"] == 5.0


def test_the_gate_refuses_that_amount_when_the_graph_is_answered_directly(atlas):
    hear(atlas, T, "Refund me", TICKET)
    atlas.invoke(Command(resume={"type": "edit", "amount": 2000.0}), T)
    assert "out of policy" in atlas.get_state(T).values["error"]
    assert paid() == 0 and said(atlas) == NOT_APPROVED


def test_an_edit_after_a_refund_on_that_ticket_is_refused(atlas) -> None:
    """One ticket, one name, one refund: another amount can't use the name again."""
    hear(atlas, on("monday"), "Refund me", TICKET)
    decide(atlas, on("monday"), open_question(atlas, on("monday")).id, YES)
    hear(atlas, on("tuesday"), "And again", TICKET)
    asked = open_question(atlas, on("tuesday"))
    decide(atlas, on("tuesday"), asked.id, {"type": "edit", "amount": 5.0})
    assert paid() == 20.0
    assert said(atlas, on("tuesday")).startswith("I can't make that refund")


def test_an_edited_amount_is_not_given_the_receipt_of_an_earlier_refund(
    atlas, monkeypatch
) -> None:
    hear(atlas, on("monday"), "Refund me", TICKET)
    decide(atlas, on("monday"), open_question(atlas, on("monday")).id, YES)

    def silent(*args: Any) -> str:
        raise effects.RefundError("no reply")

    monkeypatch.setattr(graph_refund, "charge_refund", silent)
    hear(atlas, on("tuesday"), "And again", TICKET)
    asked = open_question(atlas, on("tuesday"))
    decide(atlas, on("tuesday"), asked.id, {"type": "edit", "amount": 5.0})
    assert "couldn't confirm" in said(atlas, on("tuesday"))
    assert not atlas.get_state(on("tuesday")).values["refund_done"]


def test_a_wrong_answer_can_be_followed_by_a_right_one(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)
    amounts = ({}, {"amount": "all"}, {"amount": "5"}, {"amount": True})
    edits = [{"type": "edit", **amount} for amount in amounts]
    for wrong in ({"type": "ok"}, "yes", None, *edits):
        assert decide(atlas, T, asked.id, wrong) == "unusable"
    with pytest.raises(ValueError):  # sent to the graph itself
        atlas.invoke(Command(resume={asked.id: {"type": "ok"}}), T)
    assert decide(atlas, T, asked.id, YES) == "finished" and paid() == 20.0


def test_the_second_of_two_answers_changes_nothing(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)
    decide(atlas, T, asked.id, YES)
    before = atlas.get_state(T)
    assert decide(atlas, T, asked.id, NO) == "not waiting"
    assert atlas.get_state(T) == before and paid() == 20.0


@pytest.mark.parametrize("last", ["approve", "reject"])
def test_a_yes_and_a_no_at_the_same_moment_pay_and_one_record_is_lost(
    atlas, monkeypatch, last
) -> None:
    """Both see an open question. Nothing locks the conversation, so both runs go on."""
    both = threading.Barrier(2)

    def together(value: dict, response_schema: Any) -> dict:
        answer = interrupt(value, response_schema=response_schema)
        both.wait(20)
        if answer["type"] == last:
            time.sleep(1.5)
        return answer

    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)
    monkeypatch.setattr(graph_approved, "interrupt", together)
    people = [
        threading.Thread(target=decide, args=(atlas, T, asked.id, answer))
        for answer in (YES, NO)
    ]
    for person in people:
        person.start()
    for person in people:
        person.join()
    assert paid() == 20.0
    assert atlas.get_state(T).values["approval"]["decision"] == last
    records = [s.values.get("approval") or {} for s in atlas.get_state_history(T)]
    assert {"approve", "reject"} <= {r.get("decision") for r in records}


def test_an_answer_after_two_days_counts_as_a_no(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)
    assert decide(atlas, T, asked.id, YES, limit=ALREADY_OVER) == "expired"
    assert paid() == 0
    assert atlas.get_state(T).values["approval"]["by"] == TOO_LATE["by"]
    assert said(atlas) == NOT_APPROVED


def test_a_late_answer_is_a_no_even_if_it_is_unusable(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)
    assert decide(atlas, T, asked.id, {"type": "ok"}, limit=ALREADY_OVER) == "expired"


def test_a_message_while_a_person_decides_reaches_them_and_asks_again(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    first = open_question(atlas)
    hear(atlas, T, "Stop, it works after all")
    second = open_question(atlas)
    assert second.value["customer_wrote"] == ["Refund me", "Stop, it works after all"]
    assert second.value["amount"] == 20.0  # still the same ticket
    assert decide(atlas, T, first.id, YES) == "not waiting" and paid() == 0
    assert decide(atlas, T, second.id, NO) == "finished"


def test_sent_straight_to_the_graph_that_message_drops_the_question(atlas) -> None:
    hear(atlas, T, "Refund me", TICKET)
    first = open_question(atlas)
    atlas.invoke(question("Another thing", None), T)
    assert standing(atlas.get_state(T)) == "finished"
    assert decide(atlas, T, first.id, YES) == "not waiting" and paid() == 0


def test_the_next_question_starts_with_no_approval(atlas, monkeypatch) -> None:
    hear(atlas, T, "Refund me", TICKET)
    decide(atlas, T, open_question(atlas).id, YES)
    monkeypatch.setattr(
        graph_refund, "classify", lambda m: TriageResult(reason="r", route="answer")
    )
    hear(atlas, T, "Thanks, that's all")
    assert atlas.get_state(T).values["approval"] is None


class Killed(BaseException):
    """Stands in for a killed program: no policy and no handler sees it."""


class Dies(InMemorySaver):
    """Saves nothing more once the program is dead."""

    dead = False

    def put(self, config: Any, *rest: Any) -> Any:
        return config if self.dead else super().put(config, *rest)

    def put_writes(self, *args: Any) -> None:
        if not self.dead:
            super().put_writes(*args)


@pytest.mark.parametrize(
    "durability, left", [("sync", "unfinished"), ("exit", "paused")]
)
def test_a_program_killed_after_it_paid(atlas, monkeypatch, durability, left) -> None:
    """With each save waited for, nobody is asked twice. With saves at the end, the
    yes is forgotten. The refund's name keeps the second yes from paying again."""
    saver = Dies()
    atlas = approving_atlas(saver)
    hear(atlas, T, "Refund me", TICKET)
    asked = open_question(atlas)

    def dies(*args: Any) -> str:
        charge_refund(*args)
        saver.dead = True
        raise Killed

    monkeypatch.setattr(graph_refund, "charge_refund", dies)
    with pytest.raises(Killed):
        atlas.invoke(Command(resume={asked.id: YES}), T, durability=durability)
    saver.dead = False
    monkeypatch.setattr(graph_refund, "charge_refund", charge_refund)
    assert standing(atlas.get_state(T)) == left and paid() == 20.0

    if left == "unfinished":
        assert carry_on(atlas, T, {}) == "finished"
    else:
        assert decide(atlas, T, asked.id, YES) == "finished"
    assert paid() == 20.0 and said(atlas).startswith("Refund of $20.00")


def test_facts_that_change_elsewhere_are_caught_by_the_service(atlas) -> None:
    """The slip says $20, and meanwhile somebody refunds $40 of the $49 by hand."""
    hear(atlas, T, "Refund me", TICKET)
    charge_refund("by hand", "T-1001", 40.0)
    decide(atlas, T, open_question(atlas).id, YES)
    assert paid() == 40.0 and said(atlas).startswith("I can't make that refund")
    with pytest.raises(RefundRefused):
        charge_refund(idempotency_key("T-1001"), "T-1001", 20.0)


def test_a_smaller_refund_by_hand_is_not_caught(atlas) -> None:
    """The service knows the total and not the reason: 20 and 20 is under 49."""
    hear(atlas, T, "Refund me", TICKET)
    charge_refund("by hand", "T-1001", 20.0)
    decide(atlas, T, open_question(atlas).id, YES)
    assert paid() == 40.0


# --- Resolve asks only before a ticket is closed ------------------------------------


@pytest.fixture(autouse=True)
def tickets(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("T-1001", "T-2002"):
        fresh = {"status": "open", "priority": "normal", "notes": []}
        monkeypatch.setitem(_TICKETS, name, fresh)


def resolve(*replies: AIMessage | str) -> Any:
    agent = guarded_resolve(scripted(*replies, "Done."), checkpointer=InMemorySaver())
    agent.invoke({"messages": [("user", "It works now.")]}, T)
    return agent


def status(status: str, ticket: str = "T-1001", call_id: str = "c1") -> AIMessage:
    return call("set_ticket_status", call_id, ticket_id=ticket, status=status)


@pytest.mark.parametrize("new", ["open", "pending", "escalated"])
def test_a_status_that_leaves_the_ticket_open_asks_nobody(new) -> None:
    agent = resolve(status(new))
    assert standing(agent.get_state(T)) == "finished"
    assert _TICKETS["T-1001"]["status"] == new


def test_closing_a_ticket_asks_and_decide_passes_the_answer_on() -> None:
    agent = resolve(status("resolved"))
    asked = open_question(agent)
    assert _TICKETS["T-1001"]["status"] == "open"
    assert decide(agent, T, asked.id, {"decisions": [APPROVE]}) == "finished"
    assert _TICKETS["T-1001"]["status"] == "resolved"


def test_decide_keeps_an_answer_that_would_jam_resolve_away_from_it() -> None:
    agent = resolve(status("resolved"))
    asked = open_question(agent)
    respond = {"type": "respond", "message": "Closed."}
    whole = {"name": "set_ticket_status", "args": {"ticket_id": "T-1001"}}
    broken = [{}, {"edited_action": None}, {"edited_action": {"name": whole["name"]}}]
    broken += [{"edited_action": {"args": whole["args"]}}]
    broken += [{"edited_action": {**whole, "args": "resolved"}}]
    edits = [{"decisions": [{"type": "edit", **parts}]} for parts in broken]
    shapes = ({"decisions": []}, {"decisions": [respond]}, YES, {"decisions": ["yes"]})
    for wrong in (*shapes, {"decisions": "yes"}, None, *edits):
        assert decide(agent, T, asked.id, wrong) == "unusable"
    assert decide(agent, T, asked.id, {"decisions": [REJECT]}) == "finished"
    assert _TICKETS["T-1001"]["status"] == "open"


def test_an_expired_question_is_a_no_for_resolve_too() -> None:
    agent = resolve(status("resolved"))
    late = {"decisions": [APPROVE]}
    asked = open_question(agent)
    assert decide(agent, T, asked.id, late, limit=ALREADY_OVER) == "expired"
    assert _TICKETS["T-1001"]["status"] == "open"


@pytest.mark.parametrize(
    "change",
    [
        edit("set_ticket_status", ticket_id="T-2002", status="resolved"),
        edit("lookup_ticket", ticket_id="T-1001"),
    ],
)
def test_an_edit_to_another_ticket_or_tool_does_nothing(change) -> None:
    agent = resolve(status("resolved"))
    asked = open_question(agent)
    assert decide(agent, T, asked.id, {"decisions": [change]}) == "unusable"
    agent.invoke(Command(resume={"decisions": [change]}), T)  # past `decide`
    [result] = results(agent.get_state(T).values["messages"])
    assert result.content.startswith("Not done") and result.status == "error"
    assert {t["status"] for t in _TICKETS.values() if "notes" in t} >= {"open"}
    assert _TICKETS["T-2002"]["status"] == _TICKETS["T-1001"]["status"] == "open"
    assert agent.get_state(T).values["approved_calls"] == []


def test_another_call_after_an_edit_works() -> None:
    """Until Chapter 11 the run ended here with a KeyError."""
    agent = resolve(
        status("resolved"), call("lookup_ticket", "c2", ticket_id="T-1001")
    )
    change = edit("set_ticket_status", ticket_id="T-1001", status="pending")
    asked = open_question(agent)
    assert decide(agent, T, asked.id, {"decisions": [change]}) == "finished"
    assert _TICKETS["T-1001"]["status"] == "pending"
    assert "pending" in results(agent.get_state(T).values["messages"])[-1].content
