"""Chapter 2: what `create_agent` decides when you leave a setting alone.

Each test runs a real compiled agent on the pinned releases, with a scripted
model in place of a live one. No call leaves the machine."""

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from pydantic import Field


class Scripted(BaseChatModel):
    """Replies from a script, repeats the last reply, and keeps what it was sent."""

    replies: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.replies[min(len(self.seen), len(self.replies) - 1)]
        self.seen.append(list(messages))
        # A fresh message per call, as a provider sends: no id is reused.
        fresh = AIMessage(content=reply.content, tool_calls=reply.tool_calls)
        return ChatResult(generations=[ChatGeneration(message=fresh)])


def _ask(**args) -> AIMessage:
    call = {"name": "lookup", "args": args, "id": "c1", "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


def _user(text: str) -> dict:
    return {"messages": [HumanMessage(text)]}


@pytest.fixture
def lookups() -> list[str]:
    return []


@pytest.fixture
def lookup(lookups):
    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        lookups.append(query)
        return f"found {query}"

    return lookup


def test_a_missing_argument_goes_back_to_the_model_and_the_run_continues(
    lookup, lookups
):
    model = Scripted(replies=[_ask(), _ask(query="refunds"), AIMessage("Done.")])

    result = create_agent(model, tools=[lookup]).invoke(_user("hi"))

    told = model.seen[1][-1]
    assert isinstance(told, ToolMessage)
    assert told.status == "error"
    assert "query" in told.text  # it names the argument that is missing
    assert lookups == ["refunds"]  # the bad call never ran; the retry did
    assert result["messages"][-1].text == "Done."


def test_a_tool_that_raises_ends_the_run_with_its_own_error():
    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        raise ConnectionError("knowledge base is down")

    model = Scripted(replies=[_ask(query="refunds"), AIMessage("Done.")])

    with pytest.raises(ConnectionError, match="knowledge base is down"):
        create_agent(model, tools=[lookup]).invoke(_user("hi"))

    assert len(model.seen) == 1  # the model was never asked again


def test_the_default_step_limit_is_9999(lookup):
    agent = create_agent(Scripted(replies=[AIMessage("Done.")]), tools=[lookup])

    assert agent.config["recursion_limit"] == 9_999


def test_a_limit_of_100_ends_the_run_after_50_tool_calls(lookup, lookups):
    model = Scripted(replies=[_ask(query="again")])
    agent = create_agent(model, tools=[lookup])

    with pytest.raises(GraphRecursionError, match="100"):
        agent.invoke(_user("hi"), {"recursion_limit": 100})

    assert len(lookups) == 50
    assert len(model.seen) == 50


def test_a_second_invoke_remembers_nothing_of_the_first(lookup):
    model = Scripted(replies=[AIMessage("Which order?"), AIMessage("Which order?")])
    agent = create_agent(model, tools=[lookup])

    agent.invoke(_user("I'd like a refund."))
    agent.invoke(_user("It's T-1001."))

    assert [m.text for m in model.seen[1]] == ["It's T-1001."]
