"""Chapter 7, "Tools, Models, MCP, and create_agent" - structured triage.

See "Asking for a fixed form". The chapter's own version, before Chapter 10's
fourth route, is in atlas/graph_triage.py. This module replaces the `classify`
stub in `atlas.helpers` (a `Literal` string, parsed from prose) with a validated `TriageResult` produced via `create_agent`'s
`response_format`. Triage acts on nothing - it only decides - so
`triage_agent` carries no tools. It pins `ProviderStrategy`, which leaves
`tool_choice` alone, so it is clear of the `ToolStrategy` forced-tool-call
side effect: the hidden structured-output tool forces `tool_choice="any"` even
with `tools=[]`, and Claude Sonnet 5 then answers without thinking first.
Keeping triage and the tool-using `resolve_agent` (`atlas/agent.py`) as
separate agents means neither one ever meets it.

`atlas/graph.py`'s `triage` node imports `classify` from here now.

Chapter 10, "Durable Execution, Long-Running Workflows, and State Migration",
adds the fourth route: "refund" joins `TriageResult.route` and the prompt, so
the model can propose it, and `ALLOWED_ROUTES` in `atlas/graph.py`, so triage
accepts it. Either half alone leaves the refund node unreachable.

v1.3: the client doesn't retry, because the graph's Triage step does (Chapter 4:
one layer of retries). A form that can't be used becomes a handover, and is
logged. The reason comes before the route, so a model that writes its fields in
order gives the reason first.
"""

import logging
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ProviderStrategy,
    StructuredOutputValidationError,
)
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class TriageResult(BaseModel):
    """The triage decision for an incoming support message."""

    reason: str = Field(description="One short sentence justifying the route.")
    route: Literal["answer", "retrieve", "escalate", "refund"] = Field(
        description="Where the conversation should go next."
    )


TRIAGE_PROMPT = (
    "Decide what happens to the customer's newest message. "
    "Choose 'answer' only for thanks, a greeting, or a goodbye. "
    "Choose 'retrieve' for any question a help article could answer. "
    "Choose 'refund' only if they ask for their money back on a ticket. "
    "Choose 'escalate' if they ask for a person, or if none of those fits."
)

# The step tries three times, so the client under it doesn't. `max_tokens` covers
# the thinking as well as the form.
triage_model = init_chat_model("claude-sonnet-5", max_tokens=16_000, max_retries=0)

triage_agent = create_agent(
    model=triage_model,
    tools=[],  # triage decides; it does not act
    response_format=ProviderStrategy(TriageResult),
    system_prompt=TRIAGE_PROMPT,
)


def classify(messages: list[BaseMessage]) -> TriageResult:
    try:
        result = triage_agent.invoke({"messages": messages})
    except StructuredOutputValidationError as exc:
        log.warning("Triage sent a form that can't be used: %s", exc)
        return TriageResult(reason="No usable form came back.", route="escalate")
    return result["structured_response"]  # a validated TriageResult
