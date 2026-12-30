"""Chapter 20, "Which Step Went Wrong?" - atlas/planted.py and `sheet`.

Three runs of Chapter 16's agent with the same question and the same wrong answer. The
sheet alone has to tell them apart. No live model and no network."""

import pytest
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler
from langgraph.graph import START, MessagesState, StateGraph

from atlas import tools
from atlas.graph_approved import decide, hear
from atlas.planted import HOME_PAGE, PLANTED, QUESTION, WHERE, WRONG, play
from atlas.tracing import sheet, trace_config
from tests.test_resolve_mounted import (
    RESOLVED,
    TICKET,
    WHO,
    finished_atlas,
    real_model,  # noqa: F401
    scripted,
    seeds,  # noqa: F401
)


def line(page: str, start: str) -> str:
    return next(x.strip() for x in page.splitlines() if x.strip().startswith(start))


@pytest.mark.parametrize("number", PLANTED)
def test_every_run_ends_with_the_same_wrong_answer(number):
    page = play(number)
    assert line(page, "atlas-research was given").endswith(QUESTION)
    assert line(page, "atlas-research gave back").endswith(WRONG)
    assert number in WHERE


def test_one_the_lead_was_told_the_country_and_did_not_pass_it_on():
    page = play(1)
    assert "Germany" in line(page, "atlas-research was given")
    assert "Germany" not in line(page, "ask_web was given")


def test_two_the_search_was_asked_the_right_thing_and_found_the_wrong_page():
    page = play(2)
    assert "Germany" in line(page, "web_search_tool was given")
    assert line(page, "web_search_tool gave back").endswith(HOME_PAGE)


def test_three_the_report_was_right_and_the_last_reply_was_not():
    page = play(3)
    assert "25 dollars" in line(page, "ask_web gave back")
    assert page.splitlines()[-1].strip() == f"the model gave back: {WRONG}"


def test_a_helpers_steps_are_under_the_call_that_asked_for_them():
    rows = play(1).splitlines()
    depth = {r.strip().split(" was given")[0]: len(r) - len(r.lstrip()) for r in rows}
    assert depth["atlas-research"] < depth["ask_web"] < depth["web_search_tool"]


def test_the_sheet_of_the_finished_atlas_and_of_a_pause(monkeypatch):
    """A run that pauses and the one that goes on are two traces, with one name."""
    monkeypatch.setitem(tools._OWNERS, "T-1001", "C-7")
    kept = RunCollectorCallbackHandler()
    config = {**trace_config("support", "t", "C-7"), "callbacks": [kept]}
    atlas = finished_atlas(scripted(RESOLVED, "It's closed."))
    hear(atlas, config, "Close it, I'm ada@example.com", TICKET, context=WHO)
    asked = atlas.get_state(config).interrupts[0]
    yes = {"decisions": [{"type": "approve"}]}
    decide(atlas, config, asked.id, yes, context=WHO)

    first, second = kept.traced_runs
    assert {r.name for r in (first, second)} == {"atlas-support"}
    assert {r.metadata["thread_id"] for r in (first, second)} == {"t"}
    before, after = "\n".join(sheet(first)), "\n".join(sheet(second))
    assert "Close it, I'm [REDACTED_EMAIL]" in before
    assert "ada@example.com" not in before
    assert "set_ticket_status was given" not in before
    assert "set_ticket_status was given" in after
    assert "approve" in line(after, "atlas-support was given")


def test_a_failed_step_says_so():
    def broken(state: MessagesState) -> dict:
        raise ConnectionError("the help pages are down")

    builder = StateGraph(MessagesState)
    builder.add_node("look", broken)
    builder.add_edge(START, "look")
    kept = RunCollectorCallbackHandler()
    with pytest.raises(ConnectionError):
        builder.compile().invoke({"messages": [("user", "Hi")]}, {"callbacks": [kept]})
    page = "\n".join(sheet(kept.traced_runs[0]))
    assert "failed: ConnectionError('the help pages are down')" in page
