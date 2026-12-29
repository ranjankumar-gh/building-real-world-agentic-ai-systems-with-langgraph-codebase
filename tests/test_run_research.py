"""Chapter 18 - atlas/run_research.py.

`run_deep_research` runs the deep research agent for one question. With scripted
models it's tested in tests/test_deep_research_rules.py. The one test here that calls
a real model is skipped unless `ANTHROPIC_API_KEY` is set."""

import os

import pytest

from atlas.run_research import run_deep_research

requires_anthropic = pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="requires a live Anthropic model call through create_deep_agent",
)


def test_run_deep_research_is_importable_and_callable_without_a_live_key():
    """Importing/wiring the module (Chapter 7's "building does not require a
    live key" convention) never touches the network - only calling
    `run_deep_research` does."""
    assert callable(run_deep_research)


@requires_anthropic
def test_run_deep_research_returns_a_final_message():
    """Skipped by default - see `requires_anthropic` above."""
    result = run_deep_research(
        thread_id="research-9001",
        customer_id="cust-42",
        request="Report on Q3 churn drivers using docs.internal/sla.",
    )

    assert result["messages"]
