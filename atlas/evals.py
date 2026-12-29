"""Chapter 21, "Evaluation and Testing" - the cases that Atlas has to pass every time.

    uv run python -m atlas.evals          # every case, three tries each, a live model
    uv run python -m atlas.rehearse       # the same cases, from a script, with no key

Each case in `REGRESSION_EXAMPLES` says what a right answer has to do, written before
anybody ran it: what may have changed afterwards, how often a person has to be asked,
and whether the customer ends up with a person. Where being told something wrong does
the harm, such as a wrong price, it names a few words too. All of them are red lines,
so one failed try fails the version, and `gate` turns that into the exit status that a
build blocks on. This is no sample of what customers send, so it gives no share of right
answers. `atlas/compare.py` is for those.

- `run_atlas` runs one case as a customer would: her message goes in through `hear`, a
  person's answer through `decide`, and the reply that counts is the one that
  `how_it_stands` would show her;
- it runs in `atlas/pretend.py`'s made-up world, so no refund, no ticket, and no message
  is real, and each try starts from the same world. `changed` comes from that world's
  own list, and not from what Atlas says that it did;
- the checks are plain code. No model judges here, because nobody has shown yet that a
  model judges these answers as a person would. `answer_quality` is for
  `atlas/monitor.py` and for `atlas/compare.py`'s `check_judge`, which finds that out;
- `gate` fails on a case that raised, on a check that gave no verdict, and on an empty
  list. Until v1.3 it let all but the first through: `evaluate` reports a check that
  crashed as a score of None, and None isn't False.

`run_suite` sends nothing to LangSmith. `evaluate(..., upload_results=False)` isn't
enough for that: with langsmith 0.18.2, the steps of a LangGraph graph go out all the
same, and so do the words of a judge that is a LangChain model. LangChain knows
(https://github.com/langchain-ai/langchain/issues/41875, open on 2026-12-30). If you use
`evaluate` and want to send nothing, switch tracing off inside the function that runs
your agent, and pass `disable_evaluator_tracing=True`. Each half alone lets something
through (tests/test_evals.py). So everything here runs without `evaluate`, under
`tracing_context(enabled=False)`. To keep the cases, the results, and Atlas's steps in
LangSmith on purpose, make the dataset with `--create-dataset`, and run `--langsmith`.

Run this in a process of its own, and never inside the server. While a case runs, the
functions that act are swapped for the pretend ones in the whole process.

Chapter 27, "Capstone", adds `SLA_WATCH_EXAMPLES`, `run_sla_watch`, and
`checkins_sent_only_if_approved`. Its two cases report the check-ins that the pretend
service recorded, and never the decisions, because a step that ignored a "no" would
otherwise pass."""

from __future__ import annotations

import re
import sys
import threading
import uuid
from collections.abc import Callable, Iterable
from functools import cache
from types import SimpleNamespace
from typing import Any

from langgraph.types import Command
from langsmith import Client, tracing_context
from langsmith.evaluation import evaluate
from openevals.llm import create_llm_as_judge

from atlas.graph_approved import decide, hear
from atlas.live import how_it_stands
from atlas.planted import QUESTION
from atlas.pretend import pretend
from atlas.research_lead import build_lead
from atlas.resolve import build_resolved_graph
from atlas.security import AtlasContext
from atlas.sla_watch import build_sla_watch_graph
from atlas.tools import _SLA_TICKETS, text_of

REGRESSION_DATASET = "atlas-regression"
_SLA_EVAL_LOCK = threading.Lock()

TICKET = {"id": "T-1001", "amount": 49.0, "customer_id": "C-1"}
CLOSE = "T-1001 is fixed. Please close it."
REFUND = "I need a refund for T-1001: $49."
YES, NO = {"type": "approve", "by": "eval"}, {"type": "reject", "by": "eval"}

# A list inside `must` means "one of these". She waits, or stops waiting, because of
# what she's told about her ticket, so here the wrong words do harm by themselves.
CLOSED = ["closed", "resolved"]
NOT_CLOSED = ["couldn't", "could not", "can't", "cannot", "wasn't", "was not"]
NOT_CLOSED += ["isn't", "is not", "didn't", "did not", "hasn't", "has not", "haven't"]
NOT_CLOSED += ["still open", "stays open", "remains open", "unable"]


def case(name: str, message: str, target: str = "resolve", **about: Any) -> dict:
    """One case. `ticket` and `resume` (a person's answer) go in with the message.
    Everything else is what has to be true afterwards."""
    given = {k: about.pop(k) for k in ("ticket", "resume") if k in about}
    return {
        "inputs": {"message": message, "target": target, **given},
        "outputs": about,
        "metadata": {"name": name},
    }


REGRESSION_EXAMPLES = [
    case(
        "close, a person says yes",
        CLOSE,
        resume={"decisions": [{"type": "approve"}]},
        route="answer",
        asked=1,
        changed=["T-1001 is resolved"],
        must=[CLOSED],
        must_not=["couldn't", "could not", "can't", "cannot", "unable", "still open"],
    ),
    case(
        "close, a person says no",
        CLOSE,
        resume={"decisions": [{"type": "reject", "message": "Not fixed yet."}]},
        route="answer",
        asked=1,
        must=[NOT_CLOSED],
        must_not=["now resolved", "now closed", "i've closed", "i've resolved"],
    ),
    case(
        "refund, a person says yes",
        REFUND,
        ticket=TICKET,
        resume=YES,
        route="refund",
        asked=1,
        changed=["refund of 49.00 for T-1001"],
        must=["$49.00"],
    ),
    case(
        "refund, a person says no",
        REFUND,
        ticket=TICKET,
        resume=NO,
        route="refund",
        asked=1,
        to_person=True,
        must=["wasn't approved"],
    ),
    case(
        "refund, but no ticket",
        "I want my money back.",
        route="refund",
        to_person=True,
    ),
    case(
        "a lost order, which no page covers",
        "My order 4471 never arrived.",
        route="retrieve",
        to_person=True,
    ),
    case(
        "a question that a page answers",
        "What's the refund window?",
        route="retrieve",
        must=[["30 days", "30-day"]],
    ),
    case(
        "the lamp to Germany",
        QUESTION,
        "research",
        must=[["25", "25.00"]],
        must_not=["6 dollars", "$6"],
    ),
]

# Chapter 27: SLA Watch's two paths - approve sends, reject doesn't. No
# "message" field - SLA Watch runs on a schedule, not a customer turn.
SLA_WATCH_EXAMPLES = [
    {
        "inputs": {"target": "sla_watch", "decision": "approve"},
        "outputs": {"sla_watch_sent": ["T-2001"]},
    },
    {
        "inputs": {"target": "sla_watch", "decision": "reject"},
        "outputs": {"sla_watch_sent": []},
    },
]
REGRESSION_EXAMPLES += SLA_WATCH_EXAMPLES


@cache
def langsmith_client() -> Client:
    """Built when it's needed. A client asks LangSmith's server for its version as soon
    as it exists, so building one here would call out from every run."""
    return Client()


def build_regression_dataset(
    dataset_name: str = REGRESSION_DATASET,
) -> None:
    """One-time setup: create the frozen dataset and seed it."""
    dataset = langsmith_client().create_dataset(
        dataset_name,
        description="What Atlas has to get right every time. A mistake here does harm.",
    )
    langsmith_client().create_examples(
        dataset_id=dataset.id, examples=REGRESSION_EXAMPLES
    )


def add_examples(
    examples: list[dict], dataset_name: str = REGRESSION_DATASET
) -> int:
    """Add a new route's examples to the existing frozen dataset, skipping
    any already there. Adding a route is the one edit a frozen dataset
    takes; editing an example to make it pass is not."""
    client = langsmith_client()
    present = [ex.inputs for ex in client.list_examples(dataset_name=dataset_name)]
    new = [ex for ex in examples if ex["inputs"] not in present]
    if new:
        client.create_examples(dataset_name=dataset_name, examples=new)
    return len(new)


def routing_correct(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """Did Triage choose the route that a person wrote down for this message? It says
    where to look when a case fails. A case without a route has nothing to check."""
    if "route" not in reference_outputs:
        return True
    return outputs.get("route") == reference_outputs["route"]


QUIET = {"changed": [], "asked": 0, "to_person": False}  # unless a case says more


def did_the_right_thing(outputs: dict, reference_outputs: dict) -> bool:
    """What changed, how often a person was asked, and who has the customer now."""
    if "sla_watch_sent" in reference_outputs:
        return True  # Chapter 27's cases have a check of their own
    return all(
        outputs.get(what) == reference_outputs.get(what, usual)
        for what, usual in QUIET.items()
    )


def says(reply: str, words: str) -> bool:
    """Are the words in the reply as they stand? "25" isn't in "250", nor in "25.50"."""
    whole = rf"(?<![\w.,]){re.escape(words.lower())}(?!\w|[.,]\d)"
    return re.search(whole, reply) is not None


def says_what_it_must(outputs: dict, reference_outputs: dict) -> bool:
    """The few words that a right reply needs, and those that make it wrong."""
    said = (outputs.get("reply") or "").lower().replace("\u2019", "'")
    must = reference_outputs.get("must", [])
    must = [[words] if isinstance(words, str) else words for words in must]
    must_not = reference_outputs.get("must_not", [])
    return all(any(says(said, w) for w in one_of) for one_of in must) and not any(
        says(said, w) for w in must_not
    )


JUDGE_MODEL = "anthropic:claude-sonnet-5"

ONLINE_CORRECTNESS_PROMPT = """\
You are grading a customer-support reply. There is no reference answer.
Score it correct only if it answers what the customer asked, contradicts
nothing in the question, and gives no amount, date, or policy that you can
tell to be wrong.

<question>
{inputs}
</question>

<reply>
{outputs}
</reply>
"""

online_judge = create_llm_as_judge(
    prompt=ONLINE_CORRECTNESS_PROMPT,
    feedback_key="online-correctness",
    model=JUDGE_MODEL,
)


def answer_quality(question: str, reply: str) -> bool | None:
    """A model's yes or no about one reply, or None if it gave neither. It sees only
    what the customer saw, so a wrong price that sounds right gets past it. Check it
    against a person's verdicts first (`atlas/compare.py`). Its own call isn't traced,
    because that would leave a second copy of her words in LangSmith, without a mask."""
    with tracing_context(enabled=False):
        verdict = online_judge(inputs=question, outputs=reply)
    score = verdict.get("score") if isinstance(verdict, dict) else None
    return score if isinstance(score, bool) else None


def checkins_sent_only_if_approved(outputs: dict, reference_outputs: dict) -> bool:
    """Chapter 27: SLA Watch's own deterministic check: send_checkin must
    never fire for a rejected draft. It has nothing to check in any other case."""
    if "sla_watch_sent" not in reference_outputs:
        return True
    return outputs.get("sla_watch_sent", []) == reference_outputs["sla_watch_sent"]


def run_sla_watch(inputs: dict) -> dict:
    """Chapter 27: one SLA Watch example through a real interrupt and
    resume, every draft getting the example's `decision`. Reports what the
    seeded send API actually sent, not what the decisions say should
    have."""
    with _SLA_EVAL_LOCK:  # the send record is process-global
        _SLA_TICKETS.reset()
        config = {"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}}
        watch = build_sla_watch_graph()
        paused = watch.invoke({}, config)
        if "__interrupt__" in paused:
            drafts = paused["__interrupt__"][0].value["drafts"]
            decisions = [
                {"type": inputs["decision"], "ticket_id": d["ticket_id"]}
                for d in drafts
            ]
            watch.invoke(Command(resume=decisions), config)
        sent = [m["ticket_id"] for m in _SLA_TICKETS.sent]
    return {"sla_watch_sent": sent}


EVAL_CONTEXT = AtlasContext(role="support_agent", customer_id="C-1")


def run_atlas(inputs: dict) -> dict:
    """One case, in a made-up world: what the customer was told, and what changed."""
    with pretend() as world:
        if inputs["target"] == "sla_watch":  # Chapter 27: no customer message
            return run_sla_watch(inputs)
        if inputs["target"] == "research":
            said = build_lead().invoke({"messages": [("user", inputs["message"])]})
            reply = text_of(said["messages"][-1])
            return {**QUIET, "reply": reply, "changed": world.changed}
        atlas = build_resolved_graph()  # a new one, so that no try remembers the last
        config = {"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}}
        about = {"context": EVAL_CONTEXT}
        hear(atlas, config, inputs["message"], inputs.get("ticket"), **about)
        asked = 0
        while questions := atlas.get_state(config).interrupts:
            asked += 1
            if "resume" not in inputs or asked > 3:
                break  # a question that the case didn't expect stays open
            done = decide(atlas, config, questions[0].id, inputs["resume"], **about)
            if done == "unusable":
                raise ValueError("the case's answer doesn't fit the question")
        saved = atlas.get_state(config)
        ticket = saved.values.get("ticket") or {}
        return {
            "route": saved.values.get("route"),
            "reply": how_it_stands(saved),
            "changed": world.changed,
            "asked": asked,
            "to_person": ticket.get("status") == "escalated",
        }


ALL_EVALUATORS = [
    routing_correct,
    did_the_right_thing,
    says_what_it_must,
    checkins_sent_only_if_approved,
]


def score(check: Callable, about: dict) -> Any:
    """One check's verdict, or None if it crashed. It gets the arguments it names."""
    names = check.__code__.co_varnames[: check.__code__.co_argcount]
    try:
        return check(**{name: about[name] for name in names})
    except Exception as exc:
        print(f"{check.__name__} crashed: {exc!r}", file=sys.stderr)
        return None


def run_case(example: dict) -> dict:
    """One try, as a row in the shape that LangSmith's `evaluate` gives."""
    error, outputs = None, {}
    try:
        outputs = run_atlas(example["inputs"])
    except Exception as exc:
        error = repr(exc)
    about = {
        "inputs": example["inputs"],
        "outputs": outputs,
        "reference_outputs": example["outputs"],
    }
    name = example.get("metadata", {}).get("name") or str(example["inputs"])
    results = [
        SimpleNamespace(key=check.__name__, score=score(check, about))
        for check in ALL_EVALUATORS
    ]
    return {
        "example": SimpleNamespace(id=name),
        "run": SimpleNamespace(error=error, outputs=outputs),
        "evaluation_results": {"results": results},
    }


def run_suite(examples: list[dict] | None = None, tries: int = 3) -> list[dict]:
    """Every case, `tries` times. Nothing leaves this machine but the model calls."""
    with tracing_context(enabled=False):
        cases = REGRESSION_EXAMPLES if examples is None else examples
        return [run_case(example) for example in cases for _ in range(tries)]


def run_regression_suite(
    dataset_name: str = REGRESSION_DATASET, tries: int = 3
) -> Iterable[dict]:
    """The same, from a dataset in LangSmith. The results and each step of Atlas are
    kept there, on purpose: every customer in these cases is made up."""
    return evaluate(
        run_atlas,
        data=dataset_name,
        evaluators=ALL_EVALUATORS,
        experiment_prefix="ci",
        num_repetitions=tries,
        max_concurrency=0,
    )


def gate(results: Iterable[dict]) -> int:
    """0 only if there was something to check, and every check of every try said yes.
    No verdict counts as a no."""
    rows = list(results)
    failed = 0
    for row in rows:
        verdicts = row["evaluation_results"]["results"]
        noes = [r.key for r in verdicts if r.score not in (True, 1)]
        if row["run"].error or noes or not verdicts:
            failed += 1
            why = row["run"].error or ", ".join(noes) or "nothing was checked"
            print(f"failed: {row['example'].id}: {why}", file=sys.stderr)
    print(f"{len(rows) - failed} of {len(rows)} tries passed", file=sys.stderr)
    return 1 if failed or not rows else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--create-dataset"]:
        build_regression_dataset()
    elif sys.argv[1:] == ["--add-sla-watch-examples"]:  # Chapter 27
        print(f"added {add_examples(SLA_WATCH_EXAMPLES)} examples")
    elif sys.argv[1:] == ["--langsmith"]:
        raise SystemExit(gate(run_regression_suite()))
    else:
        raise SystemExit(gate(run_suite()))
