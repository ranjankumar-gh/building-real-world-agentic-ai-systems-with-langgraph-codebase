"""Chapter 21, "Evaluation and Testing" - run a saved conversation again from the middle.

A test of what Atlas does by rule (the routing, what's saved, what a repeated step does)
needs no model at all, so it can run on every change, for nothing. `replay_fixture` asks
for a refund, with Triage's choice played from a script, and checks the route. The run
stops at the approval step, before anything is paid. Then it finds the save from just
before Triage (Chapter 9) and runs on from there, and the route has to be the same.

`tests/test_replay.py` scripts a different second choice, and the check fails."""

from langchain_core.messages import AIMessage

from atlas.breaks import ScriptedModel
from atlas.graph import build_graph

config = {"configurable": {"thread_id": "regression-fixture-1"}}
TICKET = {"id": "T-1001", "amount": 49.0, "customer_id": "C-1"}


def replay_fixture(scripted_responses: list[AIMessage]) -> ScriptedModel:
    """Run a captured conversation shape against a scripted model, then
    replay it from its saved checkpoint - zero real model calls."""
    model = ScriptedModel(scripted_responses)
    fixture_graph = build_graph(model=model)
    fixture_graph.invoke(
        {
            "messages": [{"role": "user", "content": "I need a refund for T-1001."}],
            "ticket": TICKET,
        },
        config,
    )
    assert fixture_graph.get_state(config).values["route"] == "refund"

    before_triage = next(
        s for s in fixture_graph.get_state_history(config) if s.next == ("triage",)
    )
    fixture_graph.invoke(None, before_triage.config)
    assert fixture_graph.get_state(config).values["route"] == "refund"
    return model
