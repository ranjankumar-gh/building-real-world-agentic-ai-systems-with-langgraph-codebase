"""Chapter 21, "Evaluation and Testing" - atlas/evals.py, pretend.py, and rehearse.py.

The models are scripted, so these tests say what the cases and the gate catch, and never
how often a model gets a case right. Only the tests marked with `requires_...` need an
account. They're skipped without one."""

import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import langsmith
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langsmith.evaluation import EvaluationResult, evaluate
from langsmith.schemas import Example

from atlas import agent, effects, graph, tools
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
    reply = " ".join(["Here you are.", *expected.get("must", [])])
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


def test_evaluate_sends_a_graphs_steps_even_when_told_to_upload_nothing(sent):
    """langsmith 0.18.2. If this ever fails, the library was fixed: change the text."""
    builder = StateGraph(MessagesState)
    builder.add_node("step", lambda state: {"messages": [AIMessage("private")]})
    builder.add_edge(START, "step")
    small = builder.compile()
    example = Example(
        id=uuid.uuid4(),
        inputs={"text": "hello"},
        dataset_id=uuid.uuid4(),
        created_at=datetime.now(timezone.utc),
    )

    def target(inputs: dict) -> dict:
        return {"reply": small.invoke({"messages": [("user", inputs["text"])]})}

    list(evaluate(target, data=[example], evaluators=[], upload_results=False))
    assert "step" in sent


def test_the_suite_sends_nothing(sent):
    """With tracing on around it, as it is in a program that has LangSmith's settings."""
    with langsmith.tracing_context(enabled=True):
        with played(SCRIPT["close, a person says yes"]):
            assert gate(run_suite(REGRESSION_EXAMPLES[:1], tries=1)) == 0
    assert sent == []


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
    monkeypatch.setattr(evals_module, "client", fake)

    assert add_examples(SLA_WATCH_EXAMPLES) == 2
    assert fake.created == SLA_WATCH_EXAMPLES


def test_add_examples_skips_examples_already_in_the_dataset(monkeypatch):
    fake = _FakeDatasetClient(existing=REGRESSION_EXAMPLES)
    monkeypatch.setattr(evals_module, "client", fake)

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
        dataset = evals_module.client.read_dataset(dataset_name=name)
        assert dataset.name == name

        examples = list(evals_module.client.list_examples(dataset_id=dataset.id))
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
            evals_module.client.delete_dataset(dataset_id=dataset.id)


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
