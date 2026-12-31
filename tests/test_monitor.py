"""Chapter 21, "Evaluation and Testing" - atlas/monitor.py.

The runs are stand-ins, and the judge is a function that says what each test needs. No
live LangSmith project and no model: nothing here says how good a judge is."""

from datetime import datetime, timedelta, timezone
from inspect import signature
from types import SimpleNamespace

from langsmith import Client
from langsmith.resources.runs.runs import AsyncRunsResource

from atlas import monitor as monitor_module
from atlas.monitor import run_quality_monitor, what_she_saw


_SETTLED = object()
PROJECT = "the-id-of-atlas-prod"


ANSWERED = {
    "messages": [
        {"type": "human", "content": "Where's my lamp?"},
        {"type": "ai", "content": "On its way."},
    ],
    "customer_profile": {"last_issue": "a private note"},
}


def _run(run_id, outputs=_SETTLED):
    """What `closed_window` reads of a run. `outputs=None` is a run still going."""
    return SimpleNamespace(
        id=run_id,
        outputs=ANSWERED if outputs is _SETTLED else outputs,
        start_time=datetime.now(timezone.utc) - timedelta(minutes=20),
    )


class Smith:
    """A stand-in for LangSmith's client, with what the monitor calls and no more."""

    def __init__(self, runs=()):
        self.asked, self.written, self._runs = [], [], runs
        self.runs = SimpleNamespace(query=self._query)

    def read_project(self, *, project_name):
        assert project_name == "atlas-prod"
        return SimpleNamespace(id=PROJECT)

    async def _query(self, **asked):
        self.asked.append(asked)
        for run in self._runs:
            yield run

    def create_feedback(self, **about):
        self.written.append(about)


def _judged(monkeypatch, runs, judge, sample_rate=1.0) -> list:
    """What was written back after one round over these runs."""
    smith = Smith(runs)
    monkeypatch.setattr(monitor_module, "langsmith_client", lambda: smith)
    monkeypatch.setattr(monitor_module, "answer_quality", judge)
    run_quality_monitor(sample_rate=sample_rate)
    return [(about["run_id"], about["score"]) for about in smith.written]


def test_run_quality_monitor_scores_only_the_sampled_slice(monkeypatch):
    """hash(int) == int in CPython, so integer run ids make the sampling
    boundary deterministic to test: at sample_rate=0.05, only ids whose
    value mod 100 is under 5 pass the filter."""
    judged = _judged(
        monkeypatch, [_run(n) for n in range(10)], lambda *about: True, sample_rate=0.05
    )
    assert judged == [(n, True) for n in range(5)]


def test_the_judge_sees_what_the_customer_saw_and_no_more(monkeypatch):
    seen = []
    _judged(monkeypatch, [_run(0)], lambda *about: seen.append(about) or True)
    assert seen == [("Where's my lamp?", "On its way.")]


def test_a_run_that_waits_for_a_person_or_still_goes_has_no_reply_to_judge(monkeypatch):
    paused = {"messages": [{"type": "human", "content": "Refund, please."}]}
    odd = [None, {}, {"messages": []}, {"messages": "?"}, {"messages": [{"no": "type"}]}]
    runs = [_run(n, outputs=outputs) for n, outputs in enumerate([*odd, paused])]
    assert _judged(monkeypatch, runs, lambda *about: True) == []


def test_the_newest_question_goes_with_the_reply():
    two = {"messages": [*ANSWERED["messages"], ("user", "And the shade?"), ("ai", "Too.")]}
    assert what_she_saw(two) == ("And the shade?", "Too.")
    assert what_she_saw(None) is None


def test_a_judge_without_a_verdict_leaves_nothing_and_stops_nothing(monkeypatch):
    def judge(question, reply):
        said = next(verdicts)
        if said == "down":
            raise ConnectionError("the judge can't be reached")
        return said

    verdicts = iter(["down", None, True])
    assert _judged(monkeypatch, [_run(n) for n in range(3)], judge) == [(2, True)]


def test_the_verdict_goes_to_its_run_and_doesnt_keep_the_trace_longer(monkeypatch):
    """LangSmith needs the project's ID. Without the last argument, the client asks for
    the longer retention, and the customer's words stay for 180 days in place of 14."""
    run, smith = _run(0), Smith()
    smith._runs = [run]
    monkeypatch.setattr(monitor_module, "langsmith_client", lambda: smith)
    monkeypatch.setattr(monitor_module, "answer_quality", lambda *about: False)

    run_quality_monitor(sample_rate=1.0)

    assert smith.written == [{
        "run_id": 0,
        "key": "online-correctness",
        "score": False,
        "session_id": PROJECT,
        "start_time": run.start_time,
        "extend_trace_retention": False,
    }]


def test_it_reads_only_whole_runs_of_the_window_that_has_just_closed(monkeypatch):
    """Chapter 20's tags are inherited by every span, so without is_root=True the judge
    would grade tool and model spans as answers. A run in the open window belongs to the
    next round, so none is judged twice."""
    smith = Smith()
    monkeypatch.setattr(monitor_module, "langsmith_client", lambda: smith)
    before = datetime.now(timezone.utc)
    run_quality_monitor(window=timedelta(minutes=15))
    after = datetime.now(timezone.utc)

    (asked,) = smith.asked
    start, end = asked.pop("min_start_time"), asked.pop("max_start_time")
    assert before - timedelta(minutes=30) <= start <= after - timedelta(minutes=30)
    assert end - start == timedelta(minutes=15)
    assert asked == {
        "project_ids": [PROJECT],
        "filter": "tags:atlas",
        "is_root": True,
        "has_error": False,  # a run that raised has no answer
        "selects": ["ID", "START_TIME", "OUTPUTS"],  # only the ID comes by itself
    }


def test_the_pinned_client_takes_what_the_monitor_sends():
    """The stand-in above takes anything. The real one doesn't."""
    query = signature(AsyncRunsResource.query).parameters
    feedback = signature(Client.create_feedback).parameters
    assert {"project_ids", "filter", "is_root", "has_error", "min_start_time",
            "max_start_time", "selects"} <= set(query)
    assert {"session_id", "start_time", "extend_trace_retention"} <= set(feedback)
