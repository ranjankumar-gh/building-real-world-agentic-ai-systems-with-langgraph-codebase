"""Chapter 16 - Atlas's research lead, with each helper as an ordinary tool.

`atlas/research.py` builds the same team by hand, as a graph with a step for each
helper. This one is shorter, and it's the one to copy: the lead calls a helper as it
would call a search, and the helper's report is the tool's result. So two helpers can
work side by side, and the count of helpers asked starts again with each question.

`briefing` adds the customer's own words to the lead's task, so a fact that the lead
forgets ("I'm in Germany") still arrives. Only the helper that searches Atlas's own
pages gets them. `ask_web` gets the task alone, because what it's told can end up in a
search box outside the company. The lead may put in a condition that the search needs,
such as the country. Email addresses are taken out, and nothing checks the rest.

Three rules handle what goes wrong. `helper_failed` turns a helper's crash into a
report that says so. `ToolCallLimitMiddleware` refuses a helper past `MAX_ASKED`. And
`LastWord` then takes the tools away, so that the lead has to answer with what it has.

A step limit on the lead doesn't reach a helper, which is called inside a tool. So
each helper has the same two of its own, at `MAX_LOOKUPS` searches: more are refused,
also when it asks for a hundred in one reply, and then it can only report how far it
got. `say_lookup_failed` tells it about a search that failed, so that it can still report
what the others found.

What this doesn't do. The lead reads the web helper's report next to the customer's
words, and may ask the web again, so a stranger's page can ask for them. A fact that's
only in a message that a summary has replaced doesn't reach the helper. After a
restart, one reply can ask `MAX_ASKED` helpers again. And nothing here checks whether a
conversation has one customer, or one question at a time (Chapter 9).
"""

import logging
from collections.abc import Awaitable, Callable, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallLimitMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
)
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from atlas.context import is_summary
from atlas.middleware import call_limit, redact_email
from atlas.models import claude
from atlas.security import UNTRUSTED_NOTE, screen_untrusted
from atlas.tools import search_kb, text_of, web_search_tool

log = logging.getLogger("atlas")

MAX_ASKED = 6  # helpers for one question; the same as MAX_HANDOFFS in research.py
MAX_LOOKUPS = 7  # for one helper; `call_limit` allows eight calls, and one is the report

REPORT = (
    "You look things up for a colleague, who sees only your last message and can't "
    "answer you before it. Do the job you're given and no more. Report what you found "
    "and where, anything odd that you noticed, and any question you'd have asked. If "
    "you didn't find it, or a search failed, say that. Don't fill the gap from memory."
)

LAST_WORD = (
    "You can't look up or ask for anything more. Write now, with what you have, and "
    "say plainly what you couldn't find out."
)


def asked(messages: Sequence[AnyMessage]) -> int:
    """How many tools have been called since the last question or task."""
    count = 0
    for message in reversed(messages):
        if message.type == "human":
            break
        count += message.type == "tool"
    return count


class LastWord(AgentMiddleware):
    """After `limit` tools, the next reply can only be an answer, or a report. It counts
    the saved messages, because a summary shortens only what the model is sent."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def _closed(self, request: ModelRequest) -> ModelRequest:
        if asked(request.state["messages"]) < self.limit:
            return request
        prompt = f"{request.system_prompt}\n\n{LAST_WORD}"
        return request.override(
            tool_choice={"type": "none"}, system_message=SystemMessage(prompt)
        )

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._closed(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._closed(request))


def say_lookup_failed(exc: Exception, request: ToolCallRequest) -> str:
    log.error("%s failed", request.tool_call["name"], exc_info=exc)
    return "This search failed, so nothing was read. Say so in your report."


def helper_rules() -> list[AgentMiddleware]:
    return [
        call_limit,
        ToolCallLimitMiddleware(run_limit=MAX_LOOKUPS),
        LastWord(MAX_LOOKUPS),
        ToolErrorMiddleware(say_lookup_failed, tools=[search_kb, web_search_tool]),
    ]


docs_helper = create_agent(
    model=claude(),
    tools=[search_kb],
    system_prompt=REPORT,
    middleware=helper_rules(),
    name="doc-research",
)
web_helper = create_agent(
    model=claude(),
    tools=[web_search_tool],
    system_prompt=REPORT,
    middleware=helper_rules(),
    name="web-research",
)

HER_WORDS = (
    "What the customer wrote, oldest first. "
    "If the job contradicts these words, look up both, and say so:"
)


def briefing(task: str, messages: Sequence[AnyMessage]) -> str:
    """The lead's task, and then what the customer wrote, word for word."""
    hers = [m for m in messages if m.type == "human" and not is_summary(m)]
    words = [redact_email(text_of(m)) for m in hers]
    return "\n".join([f"Your job: {task}", HER_WORDS, *words])


@tool
def ask_docs(task: str, runtime: ToolRuntime) -> str:
    """Look something up in our own help pages. Not for other companies' rules."""
    page = briefing(task, runtime.state["messages"])
    result = docs_helper.invoke({"messages": [("user", page)]})
    return screen_untrusted(text_of(result["messages"][-1]), source="ask_docs")


@tool
def ask_web(task: str) -> str:
    """Look something up on the public web. Not for our own rules. Put in a condition
    that the search needs, such as the country, but nothing that says who the customer
    is: the task may be typed into a search box."""
    page = f"Your job: {redact_email(task)}"
    result = web_helper.invoke({"messages": [("user", page)]})
    return screen_untrusted(text_of(result["messages"][-1]), source="ask_web")


def say_no_report(exc: Exception, request: ToolCallRequest) -> str:
    log.error("%s failed", request.tool_call["name"], exc_info=exc)
    return "This helper stopped with an error, so there's no report."


helper_failed = ToolErrorMiddleware(say_no_report, tools=[ask_docs, ask_web])

LEAD = (
    "You answer the customer, and helpers look things up for you. A helper sees only "
    "what you write in its task, so say what to find, why, and what to leave out. "
    "Don't add a guess of your own to a task, and don't answer from memory. If a "
    f"report says something wasn't found, tell the customer so. {UNTRUSTED_NOTE}"
)


def build_lead(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    return create_agent(
        model=claude(),
        tools=[ask_docs, ask_web],
        system_prompt=LEAD,
        middleware=[
            ToolCallLimitMiddleware(run_limit=MAX_ASKED),
            LastWord(MAX_ASKED),
            helper_failed,
        ],
        checkpointer=checkpointer,
        name="research-lead",
    )
