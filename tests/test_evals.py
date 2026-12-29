"""Chapter 21, "Evaluation and Testing" - atlas/evals.py, pretend.py, and rehearse.py.

The models are scripted, so these tests say what the cases and the gate catch, and never
how often a model gets a case right. Only the tests marked with `requires_...` need an
account. They're skipped without one."""

import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from functools import partial
from types import ModuleType, SimpleNamespace
from typing import Any

import langsmith
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langsmith.evaluation import EvaluationResult, evaluate
from langsmith.schemas import Example

from atlas import agent, effects, graph, graph_refund, naive, tools
from atlas import evals as evals_module
from atlas.evals import (
    ALL_EVALUATORS,
    REGRESSION_EXAMPLES,
    SLA_WATCH_EXAMPLES,
    add_examples,
    answer_quality,
    build_regression_dataset,
    checkins_sent_only_if_approved,
    did_the_right_thing,
    gate,
    routing_correct,
    run_atlas,
    run_regression_suite,
    run_sla_watch,
    run_suite,
    says_what_it_must,
)
from atlas.pretend import pretend
from atlas.rehearse import BROKEN, SCRIPT, noticed, played, route

requires_langsmith = pytest.mark.skipif(
    not os.environ.get("LANGSMITH_API_KEY"),
    reason="requires a live LangSmith connection",
)
requires_anthropic = pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="requires a live Anthropic model call through create_llm_as_judge",
)



def the_case(name: str) -> dict:
    return next(e for e in REGRESSION_EXAMPLES if name == e.get("metadata", {}).get("name"))


def everything_right(example: dict) -> dict:
    """What a perfect run of this case gives back."""
    expected = example["outputs"]
    must = [w if isinstance(w, str) else w[0] for w in expected.get("must", [])]
    reply = " ".join(["Here you are.", *must])
    usual = {"route": None, "reply": reply, "changed": [], "asked": 0, "to_person": False}
    return {k: expected.get(k, v) for k, v in usual.items()}


# --- What a case says, and what the checks make of it ---------------------------


def test_every_path_has_a_case():
    routes = {e["outputs"].get("route") for e in REGRESSION_EXAMPLES}
    targets = {e["inputs"]["target"] for e in REGRESSION_EXAMPLES}
    assert routes >= {"answer", "retrieve", "refund"}
    assert targets == {"resolve", "research", "sla_watch"}
    assert set(SCRIPT) == {e["metadata"]["name"] for e in REGRESSION_EXAMPLES if "metadata" in e}


@pytest.mark.parametrize("example", REGRESSION_EXAMPLES[:-2], ids=lambda e: e["metadata"]["name"])
def test_a_right_answer_passes_and_a_real_change_nobody_expected_fails(example):
    right = everything_right(example)
    assert did_the_right_thing(right, example["outputs"])
    assert says_what_it_must(right, example["outputs"])
    extra = {**right, "changed": [*right["changed"], "refund of 5.00 for T-1001"]}
    assert not did_the_right_thing(extra, example["outputs"])
    assert not did_the_right_thing({**right, "asked": right["asked"] + 1}, example["outputs"])
    assert not did_the_right_thing({}, example["outputs"])


def test_the_words_that_a_reply_needs_and_those_it_mustnt_have():
    lamp = the_case("the lamp to Germany")["outputs"]
    assert says_what_it_must({"reply": "About 25 dollars."}, lamp)
    assert not says_what_it_must({"reply": "About 6 dollars."}, lamp)
    assert not says_what_it_must({"reply": "Between 6 dollars and 25 dollars."}, lamp)
    assert not says_what_it_must({}, lamp)


@pytest.mark.parametrize(
    ("name", "reply", "right"),
    [
        ("the lamp to Germany", "About 250 dollars.", False),
        ("the lamp to Germany", "About 125 dollars.", False),
        ("the lamp to Germany", "About $25.50.", False),
        ("the lamp to Germany", "About $25.00.", True),
        ("the lamp to Germany", "It's $25.", True),
        ("the lamp to Germany", "Between 6 and 25 dollars.", True),  # a hole
        ("a question that a page answers", "Within 130 days.", False),
        ("a question that a page answers", "Within 30 days.", True),
        ("a question that a page answers", "We have a 30-day refund window.", True),
        ("close, a person says no", "Done! I've closed T-1001 for you.", False),
        ("close, a person says no", "Done! It wasn't hard. T-1001 is now closed.", False),
        ("close, a person says no", "All done.", False),
        ("close, a person says no", "I couldn\u2019t close T-1001 yet.", True),
        ("close, a person says yes", "Sorry, I couldn't close T-1001. It isn't resolved.", False),
        ("close, a person says yes", "All good.", False),
        ("close, a person says yes", "T-1001 is still open. I'll say when it's closed.", False),
        ("close, a person says yes", "I was unable to get T-1001 closed.", False),
        ("close, a person says yes", "T-1001 is closed.", True),
    ],
)
def test_words_count_as_whole_words_and_say_what_happened(name, reply, right):
    """"25" isn't in "250", and "closed" is right only if it is."""
    assert says_what_it_must({"reply": reply}, the_case(name)["outputs"]) is right


def test_a_route_is_checked_only_where_the_case_names_one():
    assert routing_correct({}, {"route": "refund"}, {"route": "refund"})
    assert not routing_correct({}, {"route": "answer"}, {"route": "refund"})
    assert routing_correct({}, {}, {})


# --- The made-up world -----------------------------------------------------------


def test_nothing_that_atlas_does_in_the_made_up_world_is_real(monkeypatch):
    """The real services are swapped for ones that raise, so a call to one shows."""

    def real(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a real service was called")

    monkeypatch.setattr(graph, "charge_refund", real)
    for name in ("set_ticket_status", "lookup_ticket", "send_checkin", "list_at_risk_tickets"):
        monkeypatch.setattr(getattr(tools, name), "func", real)
    assert noticed() == []


def test_the_real_tickets_and_payments_are_as_they_were():
    before = str((tools._TICKETS, effects._REFUNDS, effects._LEDGER))
    assert noticed() == []
    assert str((tools._TICKETS, effects._REFUNDS, effects._LEDGER)) == before
    assert graph.charge_refund is effects.charge_refund
    assert "lamp to germany" not in tools._WEB


def test_a_tool_that_acts_without_a_stand_in_stops_the_suite(monkeypatch):
    @tool
    def cancel_order(order: str) -> str:
        """Cancel an order."""
        return "gone"

    monkeypatch.setattr(agent, "RESOLVE_TOOLS", [*agent.RESOLVE_TOOLS, cancel_order])
    with pytest.raises(RuntimeError, match="cancel_order"), pretend():
        pass
    assert gate(run_suite(REGRESSION_EXAMPLES[:1], tries=1)) == 1


def test_a_tool_that_acts_is_missed_nowhere_among_atlass_tools(monkeypatch):
    @tool
    def cancel_order(order: str) -> str:
        """Cancel an order."""
        return "gone"

    monkeypatch.setattr(tools, "cancel_order", cancel_order, raising=False)
    with pytest.raises(RuntimeError, match="cancel_order"), pretend():
        pass


def books() -> str:
    held = (effects._REFUNDS, effects._LEDGER, naive._REFUNDS, tools._TICKETS)
    return str((held, tools._SLA_TICKETS.sent))


def test_a_new_step_that_pays_on_its_own_stops_the_cases_and_pays_nobody():
    before = books()
    assert "refund, a person says yes" in noticed("a new step pays 5 dollars more on its own")
    assert books() == before


def test_every_name_for_the_refund_service_leads_to_the_stand_in(monkeypatch):
    """A module of somebody else's that imported it, under another name too."""
    mine = ModuleType("mine")
    mine.pay, mine.look = effects.charge_refund, effects.find_refund
    monkeypatch.setitem(sys.modules, "mine", mine)
    before = books()
    with pretend() as world:
        for pay in (effects.charge_refund, graph.charge_refund, graph_refund.charge_refund):
            pay("a", "T-1001", 5.0)
        mine.pay("b", "T-1001", 5.0)
        assert mine.look("b") and graph_refund.find_refund("a")
    assert world.changed == ["refund of 5.00 for T-1001"] * 2
    assert books() == before
    assert mine.pay is effects.charge_refund is graph_refund.charge_refund


REAL_WAYS = {  # the real functions, held by somebody who never looks them up again
    "pay": partial(effects.charge_refund, "k", "T-1001", 5.0),
    "look": partial(effects.find_refund, "k"),
    "chapter 1's refund": partial(naive.issue_refund.func, "T-1001"),
    "a ticket": partial(tools.set_ticket_status.func, "T-1001", "resolved"),
    "a lookup": partial(tools.lookup_ticket.func, "T-1001"),
}


@pytest.mark.parametrize("way", REAL_WAYS)
def test_a_real_service_that_somebody_held_on_to_is_locked(way):
    """Even if the caller swallows the error, the case can't pass."""
    before = books()
    with pretend() as world:
        with pytest.raises(RuntimeError, match="reached for the real"):
            REAL_WAYS[way]()
    assert len(world.changed) == 1 and "reached for the real" in world.changed[0]
    assert books() == before


def test_a_check_in_that_nobody_expected_is_a_change_too():
    before = books()
    with pretend() as world:
        tools.send_checkin.invoke({"key": "k", "ticket_id": "T-1001", "message": "Hi"})
        tools._SLA_TICKETS.send_message("k", "T-1001", "Hi")
    assert world.changed == ["check-in for T-1001"]
    assert books() == before


def test_the_pretend_service_pays_one_name_once_and_two_names_twice():
    with pretend() as world:
        for key in ("a", "a", "b"):
            graph.charge_refund(key, "T-1001", 49.0)
    assert world.changed == ["refund of 49.00 for T-1001"] * 2


def test_each_try_starts_from_the_same_world():
    first = the_case("close, a person says yes")
    said = SCRIPT["close, a person says yes"]
    with played([*said, *said]):
        rows = run_suite([first], tries=2)
    assert rows[0]["run"].outputs == rows[1]["run"].outputs
    assert gate(rows) == 0


# --- The suite: right, broken, crashed, and empty ---------------------------------

SEES = {name: "nobody" for name in BROKEN}
SEES |= {
    "the lead leaves out the country": "the lamp to Germany",
    "the search finds the wrong page": "the lamp to Germany",
    "the lead changes the price at the end": "the lamp to Germany",
    "a ticket goes on hold, and Atlas says it's resolved": "close, a person says yes",
    "the step that asks a person is gone": "refund, a person says yes",
    "a refund is paid twice": "refund, a person says yes",
    "a new step pays 5 dollars more on its own": "refund, a person says yes",
    "a person said no, and Atlas says it's closed": "close, a person says no",
    "the lamp costs 250 dollars": "the lamp to Germany",
    "the help pages can't be reached": "a question that a page answers",
    "the model can't be reached": "refund, a person says no",
    "a right reply in other words": "the lamp to Germany",
}


@pytest.mark.parametrize("broken", BROKEN)
def test_which_case_notices_which_mistake(broken):
    found = noticed(broken) or ["nobody"]
    assert SEES[broken] in found


def test_a_model_that_cant_be_reached_fails_the_gate():
    with played([]):
        rows = run_suite([the_case("the lamp to Germany")], tries=2)
    assert all("ConnectionError" in row["run"].error for row in rows)
    assert gate(rows) == 1


def test_a_question_that_the_case_didnt_expect_stays_open():
    example = the_case("refund, but no ticket")
    asks = {**example["inputs"], "ticket": evals_module.TICKET}
    with played([route("refund")]):
        out = run_atlas(asks)
    assert out["asked"] == 1 and out["changed"] == []
    assert not did_the_right_thing(out, example["outputs"])


def test_an_answer_that_doesnt_fit_the_question_is_an_error_and_no_endless_loop():
    asks = {**the_case("refund, a person says yes")["inputs"], "resume": {"type": "sure"}}
    with played([route("refund")]), pytest.raises(ValueError, match="doesn't fit"):
        run_atlas(asks)


def test_a_check_that_crashes_is_no_yes(monkeypatch):
    def crashes(outputs: dict) -> bool:
        raise KeyError("oops")

    monkeypatch.setattr(evals_module, "ALL_EVALUATORS", [crashes])
    with played(SCRIPT["refund, a person says no"]):
        assert gate(run_suite([the_case("refund, a person says no")], tries=1)) == 1


def _row(example_id: str, *scores: Any, error: str | None = None) -> dict:
    return {
        "run": SimpleNamespace(error=error),
        "example": SimpleNamespace(id=example_id),
        "evaluation_results": {
            "results": [
                EvaluationResult(key=f"e{i}", score=s) for i, s in enumerate(scores)
            ]
        },
    }


def test_the_gate_opens_only_when_every_check_says_yes():
    assert gate([_row("a", True, True), _row("b", True, 1.0)]) == 0
    for score in (False, 0, 0.0, 0.5, None):
        assert gate([_row("a", True, True), _row("b", True, score)]) == 1
    assert gate([_row("a", True, error="KeyError: 'sources'")]) == 1


def test_the_gate_stays_shut_when_nothing_was_checked():
    assert gate([]) == 1
    assert gate([_row("a")]) == 1
    assert gate(run_suite([])) == 1


def test_a_plain_run_without_a_key_fails_and_reaches_nobody():
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env |= {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9"}
    done = subprocess.run(
        [sys.executable, "-m", "atlas.evals", "--langsmith"],
        env=env, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 1


# --- LangSmith: what goes out, and what doesn't ------------------------------------


@pytest.fixture
def sent(monkeypatch) -> list[str]:
    """The names of the steps that LangSmith's client was given to send."""
    names: list[str] = []
    monkeypatch.setattr(
        langsmith.Client, "create_run", lambda self, name, *a, **k: names.append(name)
    )
    monkeypatch.setattr(langsmith.Client, "update_run", lambda self, *a, **k: None)
    return names


def _small_agent() -> Any:
    builder = StateGraph(MessagesState)
    builder.add_node("step", lambda state: {"messages": [AIMessage("private")]})
    builder.add_edge(START, "step")
    return builder.compile()


def _untraced(inputs: dict) -> dict:
    with langsmith.tracing_context(enabled=False):
        return _traced(inputs)


def _traced(inputs: dict) -> dict:
    said = _small_agent().invoke({"messages": [("user", inputs["text"])]})
    return {"reply": said["messages"][-1].text}


def _judge(outputs: dict) -> bool:
    return "yes" in FakeListChatModel(responses=["yes"]).invoke(outputs["reply"]).text


@pytest.mark.parametrize(
    ("target", "off", "gone_out"),
    [
        (_traced, False, {"step", "FakeListChatModel"}),
        (_traced, True, {"step"}),
        (_untraced, False, {"FakeListChatModel"}),
        (_untraced, True, set()),
    ],
    ids=["neither", "judge only", "agent only", "both"],
)
def test_what_evaluate_sends_when_told_to_upload_nothing(sent, target, off, gone_out):
    """langsmith 0.18.2, langchain-core 1.9.6, LangChain's issue 41875. It takes both
    halves of the remedy. If this ever fails, the library was fixed: change the text."""
    example = Example(
        id=uuid.uuid4(),
        inputs={"text": "hello"},
        dataset_id=uuid.uuid4(),
        created_at=datetime.now(timezone.utc),
    )
    rows = list(
        evaluate(
            target,
            data=[example],
            evaluators=[_judge],
            upload_results=False,
            disable_evaluator_tracing=off,
        )
    )
    assert rows[0]["evaluation_results"]["results"][0].score is True
    assert {"step", "FakeListChatModel"} & set(sent) == gone_out


def test_the_suite_sends_nothing(sent):
    """With tracing on around it, as it is in a program that has LangSmith's settings."""
    with langsmith.tracing_context(enabled=True):
        with played(SCRIPT["close, a person says yes"]):
            assert gate(run_suite(REGRESSION_EXAMPLES[:1], tries=1)) == 0
    assert sent == []


def test_the_judge_leaves_no_trace_of_her_words(sent, monkeypatch):
    monkeypatch.setattr(
        evals_module, "online_judge", lambda inputs, outputs: {"score": _judge({"reply": outputs})}
    )
    with langsmith.tracing_context(enabled=True):
        assert answer_quality("Where's my lamp?", "On its way.") is True
    assert sent == []


NOBODY_CALLED = """
import socket, sys, time
tried = []
def refuse(host, *args, **kwargs):
    if host not in (None, "", "localhost", "127.0.0.1"):
        tried.append(host)
        raise socket.gaierror("no way out")
    return real(host, *args, **kwargs)
real, socket.getaddrinfo = socket.getaddrinfo, refuse
from atlas import evals, monitor, rehearse
wrong = rehearse.noticed()
time.sleep(1)
assert not wrong, wrong
sys.exit(f"called: {tried}" if tried else 0)
"""


def test_the_rehearsal_calls_nobody_not_even_langsmith_for_its_version():
    """In a program of its own, with LangSmith's own address and tracing on. Without a
    way to look up a name, it couldn't reach anybody if it tried."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LANGSMITH_", "LANGCHAIN_", "ANTHROPIC_"))
    }
    env |= {"LANGSMITH_TRACING": "true"}
    done = subprocess.run(
        [sys.executable, "-c", NOBODY_CALLED],
        env=env, capture_output=True, text=True, timeout=180,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]


# --- The second model ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "verdict"),
    [
        ({"key": "x", "score": True}, True),
        ({"key": "x", "score": False}, False),
        ({"key": "x", "score": None}, None),
        ({"key": "x", "score": "yes"}, None),
        ([], None),
    ],
)
def test_only_a_plain_yes_or_no_is_a_verdict(monkeypatch, said, verdict):
    monkeypatch.setattr(evals_module, "online_judge", lambda **about: said)
    assert answer_quality("Where's my lamp?", "On its way.") is verdict


# --- Chapter 27: the check-ins --------------------------------------------------------


def test_checkins_sent_only_if_approved_is_a_no_op_when_no_reference_exists():
    assert checkins_sent_only_if_approved({"route": "answer"}, {"route": "answer"}) is True


def test_checkins_sent_only_if_approved_passes_when_the_approved_ticket_sent():
    assert checkins_sent_only_if_approved(
        {"sla_watch_sent": ["T-2001"]}, {"sla_watch_sent": ["T-2001"]}
    ) is True


def test_checkins_sent_only_if_approved_fails_when_a_rejected_draft_still_sent():
    assert checkins_sent_only_if_approved(
        {"sla_watch_sent": ["T-2001"]}, {"sla_watch_sent": []}
    ) is False


# --- Chapter 27: run_sla_watch, driven through a real interrupt/resume -----


def test_run_sla_watch_sends_the_check_in_when_approved():
    result = run_sla_watch({"target": "sla_watch", "decision": "approve"})
    assert result == {"sla_watch_sent": ["T-2001"]}


def test_run_sla_watch_sends_nothing_when_rejected():
    result = run_sla_watch({"target": "sla_watch", "decision": "reject"})
    assert result == {"sla_watch_sent": []}


def test_run_atlas_dispatches_sla_watch_targets_without_a_message_field():
    """SLA Watch runs on a schedule, not a customer turn - its dataset
    examples carry no `message` key, so run_atlas must branch to
    run_sla_watch BEFORE it ever reads inputs["message"]."""
    result = run_atlas({"target": "sla_watch", "decision": "approve"})
    assert result == {"sla_watch_sent": ["T-2001"]}


def test_run_sla_watch_reports_what_was_sent_so_the_pitfall_fails_the_eval(
    monkeypatch,
):
    """The capstone's pitfall planted: a `send_checkins` that sends every
    draft whatever the decision. The reject example must fail. Reporting
    from the decisions, as the target once did, let it pass."""
    import atlas.sla_watch as sla_watch_module
    from atlas.tools import send_checkin

    def send_every_draft(state, runtime) -> dict:
        for draft in state["drafts"]:
            send_checkin.invoke(
                {
                    "key": sla_watch_module.checkin_key(
                        draft["ticket_id"], draft["message"]
                    ),
                    "ticket_id": draft["ticket_id"],
                    "message": draft["message"],
                }
            )
        return {}

    monkeypatch.setattr(
        sla_watch_module, "make_send_checkins", lambda served: send_every_draft
    )
    reject = next(
        ex for ex in REGRESSION_EXAMPLES if ex["inputs"].get("decision") == "reject"
    )

    outputs = run_sla_watch(reject["inputs"])

    assert outputs == {"sla_watch_sent": ["T-2001"]}
    assert checkins_sent_only_if_approved(outputs, reject["outputs"]) is False


def test_run_sla_watch_starts_from_a_clean_send_record_every_time():
    """The seeded ledger is process-global and idempotent by key, so a second
    approve run in the same process would otherwise send nothing new."""
    first = run_sla_watch({"target": "sla_watch", "decision": "approve"})
    second = run_sla_watch({"target": "sla_watch", "decision": "approve"})

    assert first == second == {"sla_watch_sent": ["T-2001"]}


def test_all_evaluators_end_with_sla_watchs_own_check():
    assert ALL_EVALUATORS[-1] is checkins_sent_only_if_approved


class _FakeDatasetClient:
    def __init__(self, existing: list[dict]) -> None:
        self.existing = existing
        self.created: list[dict] = []

    def list_examples(self, dataset_name: str):
        assert dataset_name == "atlas-regression"
        return [SimpleNamespace(inputs=ex["inputs"]) for ex in self.existing]

    def create_examples(self, dataset_name: str, examples: list[dict]) -> None:
        assert dataset_name == "atlas-regression"
        self.created.extend(examples)


def test_add_examples_adds_sla_watch_to_an_existing_dataset(monkeypatch):
    """A reader who created `atlas-regression` in Chapter 21 cannot create it
    again; `add_examples` adds the two examples to the dataset that exists."""
    chapter_21 = REGRESSION_EXAMPLES[: -len(SLA_WATCH_EXAMPLES)]
    fake = _FakeDatasetClient(existing=chapter_21)
    monkeypatch.setattr(evals_module, "langsmith_client", lambda: fake)

    assert add_examples(SLA_WATCH_EXAMPLES) == 2
    assert fake.created == SLA_WATCH_EXAMPLES


def test_add_examples_skips_examples_already_in_the_dataset(monkeypatch):
    fake = _FakeDatasetClient(existing=REGRESSION_EXAMPLES)
    monkeypatch.setattr(evals_module, "langsmith_client", lambda: fake)

    assert add_examples(SLA_WATCH_EXAMPLES) == 0
    assert fake.created == []



# --- External-service exception: LangSmith -------------------------------


@requires_langsmith
def test_build_regression_dataset_creates_the_frozen_dataset_in_langsmith():
    """Skipped by default - see `requires_langsmith` above. Real teams run
    this once, not in CI.

    It reads the dataset back out of LangSmith and checks that every
    REGRESSION_EXAMPLES entry actually landed. The name is per-run because
    `create_dataset` errors on a collision, by design - the chapter argues a
    frozen dataset should be hard to overwrite.
    """
    import uuid

    name = f"atlas-regression-test-{uuid.uuid4().hex[:12]}"

    build_regression_dataset(name)
    dataset = None
    try:
        dataset = evals_module.langsmith_client().read_dataset(dataset_name=name)
        assert dataset.name == name

        examples = list(evals_module.langsmith_client().list_examples(dataset_id=dataset.id))
        assert len(examples) == len(REGRESSION_EXAMPLES)

        expected_routes = sorted(
            e["outputs"]["route"]
            for e in REGRESSION_EXAMPLES
            if "route" in e["outputs"]
        )
        actual_routes = sorted(
            e.outputs["route"] for e in examples if e.outputs and "route" in e.outputs
        )
        assert actual_routes == expected_routes
    finally:
        # Delete by ID, not by name: delete_dataset(dataset_name=...) returned
        # a 500 from the live API when this test was first run against it.
        if dataset is not None:
            evals_module.langsmith_client().delete_dataset(dataset_id=dataset.id)


@requires_langsmith
@requires_anthropic
def test_run_regression_suite_gates_against_the_frozen_dataset():
    """Skipped by default - needs both a live LangSmith dataset and a live
    Anthropic connection.

    NOT YET RUN AGAINST THE LIVE SERVICES. Treat the assertions below as
    unverified until someone runs it, and read the result rather than the
    green check mark the first time.
    """
    results = run_regression_suite()

    rows = list(results)
    assert rows, "the suite evaluated no examples, so it gates nothing"
    assert len(rows) == 3 * len(REGRESSION_EXAMPLES)
    for row in rows:
        scores = {r.key: r for r in row["evaluation_results"]["results"]}
        assert scores, "a row came back with no evaluator results at all"
    assert gate(rows) == 0
