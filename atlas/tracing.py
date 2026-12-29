"""Chapter 20, "Which Step Went Wrong?" - Atlas's traces.

`configure_tracing` sends traces to LangSmith. It installs `trace_client`, whose
`mask_email` takes email addresses out before anything leaves the program, and nothing
else: a name, a phone number, or a street address goes through as it is. Call it when
the program starts. If you only set `LANGSMITH_TRACING`, LangChain builds a client of its
own, which masks nothing.

What the mask doesn't reach (langsmith 0.18.2): a run's name and tags, a dictionary's
keys, and an attached file. It does reach inputs, outputs, errors, and metadata. The walk
stops ten levels down unless `max_depth` says otherwise, and a model's span spends eight
of those before it gets to a tool call's arguments. `EMAIL_PATTERN` and the token are
Chapter 8's, so the stored messages, `stream_atlas`, and the trace write the same thing.

`trace_config` names a run and tags it, so that you can find it again. `hear`, `decide`,
and `carry_on` take it as their config. A run that goes in by `take_message` (Chapter 14)
makes a config of its own, and is called LangGraph in the trace.

`sheet` prints one run's trace in your own terminal, with no account.

The tests need no account either. Building a `Client` starts a background thread that
reaches for its API, so they point it at a refused local port, at a server on this
machine, or at a session that keeps each request instead of sending it.
"""

import os
from collections.abc import Iterator
from typing import Literal

import langsmith as ls
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.schemas import Run
from langsmith import Client
from langsmith.anonymizer import create_anonymizer
from langsmith.client import TracingMode

from atlas.middleware import EMAIL_PATTERN

mask_email = create_anonymizer(
    [{"pattern": EMAIL_PATTERN, "replace": "[REDACTED_EMAIL]"}],
    max_depth=1000,  # the default, 10, sends deeper strings unmasked
)


def install_trace_client(mode: TracingMode | None = None) -> Client:
    """Build the client every traced run uses, and install it process-wide."""
    client = Client(anonymizer=mask_email, tracing_mode=mode)
    ls.configure(client=client)
    return client


def configure_tracing(env: str) -> Client:
    """Turn on LangSmith tracing, routed to a project by environment.

    Called once at process startup, before anything traces: the LangSmith
    SDK reads its environment variables once per process and caches them.
    `env` is 'dev' or 'prod' - never inferred from a default, because a wrong
    guess here means either no prod traces or dev noise landing in the
    project support engineers actually watch.
    """
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = os.environ["ATLAS_LANGSMITH_KEY"]  # <1>
    os.environ["LANGSMITH_PROJECT"] = f"atlas-{env}"
    return install_trace_client()


# 1. `LANGSMITH_API_KEY` is read from `ATLAS_LANGSMITH_KEY` rather than
#    assumed to already be set, so `configure_tracing` fails loudly (a
#    `KeyError`) on a missing key instead of silently tracing nothing - the
#    same "assert the requirement, don't degrade quietly" discipline Chapter
#    7 applied to `get_tools()` returning zero MCP tools.


def trace_config(
    kind: Literal["support", "research"], thread_id: str, customer_id: str
) -> RunnableConfig:
    """Name and tag a run once, at the entry point every run goes through."""
    return {
        "configurable": {"thread_id": thread_id, "customer_id": customer_id},
        "run_name": f"atlas-{kind}",
        "tags": ["atlas", kind],
        "metadata": {"thread_id": thread_id, "customer_id": customer_id},
    }


def configure_otel_export(endpoint: str) -> Client:
    """Route Atlas's traces through OpenTelemetry instead of LangSmith's own
    ingestion API. Requires `pip install "langsmith[otel]"`.
    """
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = endpoint
    return install_trace_client(mode="otel")  # <1>


# 1. `otel` sends traces only through the OTel exporter; `hybrid` sends them
#    to both LangSmith and the OTLP endpoint (a migration period, at double
#    ingestion cost); the default, `langsmith`, ignores the OTLP endpoint.
#    A deployment can set the same switch as LANGSMITH_TRACING_MODE, but only
#    before the process builds its first client - the SDK caches it. The
#    argument wins over the variable. Without the `otel` extra installed,
#    the client warns and falls back to `langsmith`.


def given(run: Run) -> str:
    """What came in: the last message of a run, or a tool's arguments."""
    if messages := (run.inputs or {}).get("messages"):
        last = messages[-1]
        return last[1] if isinstance(last, tuple) else getattr(last, "text", str(last))
    return str((run.inputs or {}).get("input", run.inputs))


def gave(run: Run) -> str:
    """What came out: the last message, a tool's result, or a model's text and calls."""
    if run.error:
        return f"failed: {run.error.splitlines()[0]}"
    out = run.outputs or {}
    if run.run_type == "llm":
        said = out["generations"][0][0]["message"]["kwargs"]
        calls = [f"{call['name']}({call['args']})" for call in said.get("tool_calls", [])]
        return " ".join([out["generations"][0][0]["text"], *calls]).strip()
    last = out["messages"][-1] if out.get("messages") else out.get("output")
    return getattr(last, "text", str(last))


def sheet(run: Run, depth: int = 0) -> Iterator[str]:
    """One run's trace: what each tool was given and gave back, and what each model
    said. Only email addresses are masked, so keep it as private as the conversation."""
    if depth == 0 or run.run_type in ("llm", "tool"):
        indent = "    " * depth
        if run.run_type != "llm":  # a model is given everything that came before
            yield mask_email(f"{indent}{run.name} was given: {given(run)}")
        name = "the model" if run.run_type == "llm" else run.name
        yield mask_email(f"{indent}{name} gave back: {gave(run)}")
        depth += 1
    for step in sorted(run.child_runs, key=lambda step: step.start_time):
        yield from sheet(step, depth)
