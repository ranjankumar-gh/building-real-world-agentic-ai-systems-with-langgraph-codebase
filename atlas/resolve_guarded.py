"""Resolve as Chapter 8 runs it: Chapter 7's agent with its rules around the loop.

See Chapter 8, "The Middleware System". The rules are in atlas/middleware.py. The
finished agent, with the rules of later chapters, is `resolve_agent` in
atlas/agent.py. Chapter 12 gave that one `call_limit` and `failed_reads` too.

Importing this module needs no API key. Running it does, because Resolve calls the
model: `python -m atlas.resolve_guarded`. The tests put a scripted model in its place.
"""

from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from atlas.agent import RESOLVE_PROMPT, RESOLVE_TOOLS, model
from atlas.middleware import (
    AuthorityGate,
    StopWhenUnsure,
    approval,
    call_limit,
    failed_changes,
    failed_reads,
    pii,
    summarizer,
)

RULES = [
    call_limit,  # at most eight model calls in one run
    pii,  # ahead of whatever reads the conversation
    summarizer,
    approval,  # outside the gate, so the gate sees what will really run
    AuthorityGate(),
    failed_reads,  # next to the tools, so it answers only for their failures
]

# Chapter 10: a change that fails is answered, and the run ends with a person.
CAREFUL_RULES = [StopWhenUnsure(), *RULES, failed_changes]


def guarded_resolve(
    model: BaseChatModel = model,
    tools: Sequence[BaseTool] = RESOLVE_TOOLS,
    checkpointer: BaseCheckpointSaver | None = None,
    rules: Sequence[AgentMiddleware] = CAREFUL_RULES,
) -> CompiledStateGraph:
    """Resolve with its rules. The pause for approval needs a checkpointer to
    resume, which Chapter 9 introduces. Chapter 8 measured it with `RULES`."""
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=RESOLVE_PROMPT,
        middleware=rules,
        checkpointer=checkpointer,
    )


if __name__ == "__main__":
    question = "What's the refund window?"
    reply = guarded_resolve().invoke({"messages": [("user", question)]})
    print(reply["messages"][-1].text)
