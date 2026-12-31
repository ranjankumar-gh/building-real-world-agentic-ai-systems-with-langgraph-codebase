"""Chapter 21, "Evaluation and Testing" - a second model reads some of what Atlas said.

`atlas/evals.py` asks whether a change broke one of the cases that matter most. It says
nothing about the questions that customers really send. `run_quality_monitor` picks some
finished runs out of the traces of Chapter 20, asks `answer_quality` for a yes or no on
each, and writes it next to the run in LangSmith as `online-correctness`.

It isn't a substitute for a person. The model sees the question and the reply, as the
customer did, and nobody has told it what's true, so a wrong price that sounds right
passes. Compare its verdicts with a person's first (`check_judge`, `atlas/compare.py`),
and don't put its number in the daily report before that.

- `what_she_saw` takes the newest question and the reply out of a run. Until v1.3 the
  judge got the whole saved state, notes and articles included. A run that paused for a
  person has no reply yet, and its last message is her own, so it's left out.
- `sample_rate` keeps the cost down, because each verdict is one more call to a model.
- `is_root=True`, because the tags of `trace_config` are on every step under the run,
  and a tool call is no answer. `has_error=False` leaves out runs that raised.
- each time, it reads the window that has just closed: from `now - 2 * window` to `now -
  window`. So a run has had time to finish, and none is judged twice.
- the judge's own call isn't traced. The runs it reads are masked by `atlas/tracing.py`,
  and a trace of the judge would keep the same words a second time.
- a judge that gives no verdict, or that can't be reached, leaves nothing behind but a
  line in the log.

A verdict makes LangSmith keep the whole trace for longer, unless you pass
`extend_trace_retention=False`, as this does (langsmith 0.18.2). LangSmith's own online
evaluators keep it for longer, too, unless you turn that off (its documentation, read
2026-12-29).

`runs.query` replaces `list_runs`, which LangSmith's cloud switches off on February 15,
2027. It takes a project's ID and not its name, gives back only the fields in `selects`,
and is async. A LangSmith of your own that still has the old search wants the older
filter, `has(tags, "atlas")`.

Nothing starts this by itself. Chapter 22 puts it on a schedule."""

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from langchain_core.messages import convert_to_messages
from langsmith.types import Run

from atlas.evals import answer_quality, langsmith_client
from atlas.tools import text_of

log = logging.getLogger(__name__)


def what_she_saw(outputs: dict | None) -> tuple[str, str] | None:
    """The newest question and the reply to it, or None if there's no reply."""
    try:
        messages = convert_to_messages((outputs or {}).get("messages") or [])
    except (NotImplementedError, TypeError, ValueError):
        return None  # another graph's run, or a shape that this doesn't know
    hers = [text_of(m) for m in messages if m.type == "human"]
    if not hers or messages[-1].type != "ai" or not text_of(messages[-1]).strip():
        return None
    return hers[-1], text_of(messages[-1])


async def closed_window(project: str, start: datetime, end: datetime) -> list[Run]:
    """Atlas's finished runs that began between the two."""
    found = langsmith_client().runs.query(
        project_ids=[project],
        filter="tags:atlas",
        is_root=True,
        has_error=False,
        min_start_time=start,
        max_start_time=end,
        selects=["ID", "START_TIME", "OUTPUTS"],
    )
    return [run async for run in found]


def run_quality_monitor(
    sample_rate: float = 0.05, window: timedelta = timedelta(minutes=15)
) -> None:
    """Judge some of the runs that finished in the last closed window. Call it from
    ordinary code or a thread, because it can't run inside an event loop."""
    now, client = datetime.now(timezone.utc), langsmith_client()
    project = str(client.read_project(project_name="atlas-prod").id)
    for run in asyncio.run(closed_window(project, now - 2 * window, now - window)):
        if hash(run.id) % 100 >= sample_rate * 100:
            continue
        if not (seen := what_she_saw(run.outputs)):
            continue
        try:
            right = answer_quality(*seen)
        except Exception:
            log.exception("no verdict on run %s", run.id)
            continue
        if right is None:
            log.warning("no verdict on run %s", run.id)
            continue
        client.create_feedback(
            run_id=run.id,
            key="online-correctness",
            score=right,
            session_id=project,
            start_time=run.start_time,
            extend_trace_retention=False,
        )
