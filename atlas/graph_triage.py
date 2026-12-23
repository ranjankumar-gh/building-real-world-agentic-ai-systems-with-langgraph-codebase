"""Atlas as Chapter 7 runs it: Chapter 6's graph, with a model in Triage.

See Chapter 7, "Tools, Models, MCP, and create_agent". Every other step comes from
atlas/graph_branching.py unchanged. The finished agent's Triage is in atlas/triage.py,
which adds Chapter 10's refund route.

Importing this module needs no API key. Running it does, because Triage calls the
model: `python -m atlas.graph_triage`. The tests put a scripted model in its place.
"""

import logging
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ProviderStrategy,
    StructuredOutputValidationError,
)
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, RetryPolicy
from pydantic import BaseModel, Field

from atlas.graph_branching import (
    ALLOWED_ROUTES,
    AtlasState,
    answer,
    escalate,
    retrieve,
    route_after_retrieve,
    route_from_triage,
)

log = logging.getLogger(__name__)


class TriageResult(BaseModel):
    """Where one customer message should go next."""

    reason: str = Field(description="One short sentence, before you choose.")
    route: Literal["answer", "retrieve", "escalate"]


TRIAGE_PROMPT = (
    "Decide what happens to the customer's newest message. "
    "Choose 'answer' only for thanks, a greeting, or a goodbye. "
    "Choose 'retrieve' for any question a help article could answer. "
    "Choose 'escalate' if they ask for a person, or if neither of those fits."
)

triage_model = init_chat_model("claude-sonnet-5", max_tokens=16_000, max_retries=0)
triage_agent = create_agent(
    model=triage_model,
    tools=[],
    response_format=ProviderStrategy(TriageResult),
    system_prompt=TRIAGE_PROMPT,
)


def classify(messages: list) -> TriageResult:
    try:
        result = triage_agent.invoke({"messages": messages})
    except StructuredOutputValidationError as exc:
        log.warning("Triage sent a form that can't be used: %s", exc)
        return TriageResult(reason="No usable form came back.", route="escalate")
    return result["structured_response"]


def triage(state: AtlasState) -> dict:
    proposed = classify(state["messages"]).route
    route = proposed if proposed in ALLOWED_ROUTES else "escalate"
    return {
        "route": route,
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),
    }


builder = StateGraph(AtlasState)
builder.add_node("triage", triage, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("retrieve", retrieve, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("answer", answer)
builder.add_node("escalate", escalate)

builder.add_edge(START, "triage")
builder.add_conditional_edges("triage", route_from_triage)
builder.add_conditional_edges("retrieve", route_after_retrieve)
builder.add_edge("answer", END)
builder.add_edge("escalate", END)

graph = builder.compile()


if __name__ == "__main__":
    for question in ("What's the refund window?", "Thanks, that's all"):
        print(question)
        for chunk in graph.stream(
            {"messages": [("user", question)]},
            {"recursion_limit": 7},
            stream_mode="updates",
        ):
            print("  ", chunk)
