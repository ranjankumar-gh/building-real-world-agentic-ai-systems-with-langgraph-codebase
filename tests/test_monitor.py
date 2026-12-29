"""Chapter 21, "Evaluation and Testing" - atlas/monitor.py.

The runs are stand-ins, and the judge is a function that says what each test needs. No
live LangSmith project and no model: nothing here says how good a judge is."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from atlas import monitor as monitor_module
from atlas.monitor import run_quality_monitor, what_she_saw


_SETTLED = object()


ANSWERED = {
    "messages": [
        {"type": "human", "content": "Where's my lamp?"},
        {"type": "ai", "content": "On its way."},
    ],
    "customer_profile": {"last_issue": "a private note"},
}


def _run(run_id, inputs=None, outputs=_SETTLED, age=timedelta(minutes=20)):
    """A stand-in for a LangSmith Run - just enough shape (.id, .inputs,
    .outputs, .start_time) for run_quality_monitor to read, without a live
    connection. The default age puts it in the window that has just closed
    (15-30 minutes ago); `outputs=None` is a run still in flight."""
    return SimpleNamespace(
        id=run_id,
        inputs=inputs or {},
        outputs=ANSWERED if outputs is _SETTLED else outputs,
        start_time=datetime.now(timezone.utc) - age,
    )


def test_run_quality_monitor_scores_only_the_sampled_slice(monkeypatch):
    """hash(int) == int in CPython, so integer run ids make the sampling
    boundary deterministic to test: at sample_rate=0.05, only ids whose
    value mod 100 is under 5 pass the filter."""
    runs = [_run(run_id=n) for n in range(10)]
    monkeypatch.setattr(monitor_module.Client, "list_runs", lambda self, **kw: runs)
    monkeypatch.setattr(
        monitor_module, "answer_quality", lambda question, reply: True
    )
    scored_ids = []
    monkeypatch.setattr(
        monitor_module.Client, "create_feedback",
        lambda self, run_id, key, score: scored_ids.append(run_id),
    )

    run_quality_monitor(sample_rate=0.05)

    assert scored_ids == [n for n in range(10) if hash(n) % 100 < 5]


def _judged(monkeypatch, runs, judge) -> list:
    """What was written back after one round over these runs."""
    written = []
    monkeypatch.setattr(monitor_module.Client, "list_runs", lambda self, **kw: runs)
    monkeypatch.setattr(monitor_module, "answer_quality", judge)
    monkeypatch.setattr(
        monitor_module.Client, "create_feedback",
        lambda self, run_id, key, score, **kw: written.append((run_id, score, kw)),
    )
    run_quality_monitor(sample_rate=1.0)
    return written


def test_the_judge_sees_what_the_customer_saw_and_no_more(monkeypatch):
    seen = []
    _judged(monkeypatch, [_run(0)], lambda *about: seen.append(about) or True)
    assert seen == [("Where's my lamp?", "On its way.")]


def test_a_run_that_waits_for_a_person_has_no_reply_to_judge(monkeypatch):
    paused = {"messages": [{"type": "human", "content": "Refund, please."}]}
    odd = [{}, {"messages": []}, {"messages": "?"}, {"messages": [{"no": "type"}]}, paused]
    runs = [_run(n, outputs=outputs) for n, outputs in enumerate(odd)]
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
    assert _judged(monkeypatch, [_run(n) for n in range(3)], judge) == [(2, True, {})]


def test_run_quality_monitor_writes_the_judges_score_back_as_online_feedback(
    monkeypatch,
):
    target_run = _run(run_id=0)
    monkeypatch.setattr(
        monitor_module.Client, "list_runs", lambda self, **kw: [target_run]
    )
    monkeypatch.setattr(
        monitor_module, "answer_quality", lambda question, reply: False
    )
    feedback_calls = []
    monkeypatch.setattr(
        monitor_module.Client, "create_feedback",
        lambda self, run_id, key, score: feedback_calls.append((run_id, key, score)),
    )

    run_quality_monitor(sample_rate=1.0)

    assert feedback_calls == [(0, "online-correctness", False)]


def test_run_quality_monitor_queries_the_tagged_atlas_prod_traces(monkeypatch):
    seen_kwargs = {}
    monkeypatch.setattr(
        monitor_module.Client, "list_runs",
        lambda self, **kw: seen_kwargs.update(kw) or [],
    )

    run_quality_monitor()

    assert seen_kwargs["project_name"] == "atlas-prod"
    assert seen_kwargs["filter"] == 'has(tags, "atlas")'


def test_run_quality_monitor_reads_only_root_runs_inside_its_window(monkeypatch):
    """Chapter 20's tags are inherited by every span, so without is_root=True
    the judge would grade tool and model spans as answers; the start_time
    window keeps each scheduled run from re-scoring runs it already scored."""
    seen_kwargs = {}
    monkeypatch.setattr(
        monitor_module.Client, "list_runs",
        lambda self, **kw: seen_kwargs.update(kw) or [],
    )
    before = datetime.now(timezone.utc)

    run_quality_monitor(window=timedelta(minutes=15))

    after = datetime.now(timezone.utc)
    assert seen_kwargs["is_root"] is True
    assert seen_kwargs["error"] is False  # a run that raised has no answer
    start = seen_kwargs["start_time"]
    # two windows back: the closed window is read, the open one is skipped
    assert before - timedelta(minutes=30) <= start <= after - timedelta(minutes=30)
    assert "limit" not in seen_kwargs  # the window bounds the read, not a count


def test_run_quality_monitor_skips_open_window_and_in_flight_runs(monkeypatch):
    """A run in flight has no outputs, and one in the window that's still open belongs to
    the next round. The settled run in the closed window is judged."""
    runs = [
        _run(run_id=0, outputs=None),  # closed window, still in flight
        _run(run_id=1, age=timedelta(minutes=5)),  # open window: next tick's
        _run(run_id=2),  # closed window, settled
    ]
    monkeypatch.setattr(monitor_module.Client, "list_runs", lambda self, **kw: runs)

    monkeypatch.setattr(monitor_module, "answer_quality", lambda question, reply: True)
    scored_ids = []
    monkeypatch.setattr(
        monitor_module.Client, "create_feedback",
        lambda self, run_id, key, score: scored_ids.append(run_id),
    )

    run_quality_monitor(sample_rate=1.0)

    assert scored_ids == [2]
