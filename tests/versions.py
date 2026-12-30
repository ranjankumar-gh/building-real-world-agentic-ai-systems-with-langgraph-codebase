"""Other versions of Atlas's graph, for tests/test_serve.py: what a rollout meets when
two of them work on the same saved conversations. Each takes the finished graph and
gives back a changed one on the same saver and store."""

import os
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.types import Command

GATE, NEW_GATE = "approval_gate", "ask_a_person"


def compiled(atlas: Any, builder: Any) -> Any:
    return builder.compile(checkpointer=atlas.checkpointer, store=atlas.store)


def renamed(atlas: Any, keep_old: bool = False) -> Any:
    """The step that asks a person has a new name."""
    b = atlas.builder
    b.nodes[NEW_GATE] = b.nodes[GATE] if keep_old else b.nodes.pop(GATE)
    for branch in b.branches["triage"].values():
        branch.ends["refund"] = NEW_GATE
    b.nodes["refund"].ends = ("escalate", NEW_GATE)  # it can send an old yes back there
    return compiled(atlas, b)


def one_more_step(atlas: Any, dies: bool = False) -> Any:
    """Between the yes and the payment, a new step checks something."""
    b = atlas.builder
    gate = b.nodes[GATE].runnable.func

    def ask(state: dict, config: RunnableConfig, runtime: Runtime) -> Command:
        said = gate(state, config, runtime)
        if said.goto != "refund":
            return said
        return Command(update=said.update, goto="check")

    b.nodes.pop(GATE)
    b.add_node(GATE, ask, destinations=("check", "escalate"))
    b.add_node("check", lambda state: os._exit(9) if dies else {"error": None})
    b.add_edge("check", "refund")
    return compiled(atlas, b)


CHANGES = {
    "renamed": renamed,
    "renamed, and the old name still works": lambda atlas: renamed(atlas, True),
    "one more step": one_more_step,
    "one more step, dies there": lambda atlas: one_more_step(atlas, True),
}
