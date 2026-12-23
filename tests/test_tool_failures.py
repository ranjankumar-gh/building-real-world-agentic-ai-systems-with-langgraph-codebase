"""Chapter 7: what reaches the model, and the next question, when a tool or a form
goes wrong. Scripted models only, so these tests say what LangChain does with a
reply, and nothing about how often a real model would send it.

The MCP cases start a small server program on this machine. No network, no key."""

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
import pytest
import requests
from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ProviderStrategy,
    StructuredOutputValidationError,
    ToolStrategy,
)
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel

from atlas.agent import agreed_tools
from atlas.tools import _TICKETS, lookup_ticket, set_ticket_status


class Scripted(GenericFakeChatModel):
    """Replies from a list, and keeps what it was sent and how it was bound."""

    seen: list = []
    bound: list = []

    def bind_tools(self, tools: list, **kwargs: object) -> "Scripted":
        self.bound.append(kwargs)
        return self

    def _generate(self, messages: list, *args: object, **kwargs: object):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _model(*replies: AIMessage) -> Scripted:
    return Scripted(messages=iter(replies), seen=[], bound=[])


def _call(name: str, **args: object) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "c1"}])


def _ask(agent, text: str = "go", config: dict | None = None) -> list:
    return agent.invoke({"messages": [("user", text)]}, config)["messages"]


DONE = AIMessage("All done!")


# --- Tools


@tool
def search_down(query: str) -> str:
    """Search."""
    raise ConnectionError("search is down")


@tool
def search_says_error(query: str) -> str:
    """Search."""
    return "Error: search is down"


@tool
def search_reports(query: str) -> str:
    """Search."""
    raise ToolException("The search is down. Say so, and don't answer from memory.")


search_reports.handle_tool_error = True


def test_a_tool_that_raises_ends_the_run() -> None:
    model = _model(_call("search_down", query="x"), DONE)
    with pytest.raises(ConnectionError):
        _ask(create_agent(model, [search_down]))
    assert len(model.seen) == 1  # the model never hears about it


def test_after_a_tool_raises_the_next_question_carries_an_unanswered_call() -> None:
    """The second question goes out with a tool call that has no result, which
    Anthropic's API refuses."""
    model = _model(_call("search_down", query="x"), DONE)
    agent = create_agent(model, [search_down], checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "one conversation"}}
    with pytest.raises(ConnectionError):
        _ask(agent, "first", thread)

    _ask(agent, "second", thread)
    sent = model.seen[-1]
    assert [m.type for m in sent] == ["human", "ai", "human"]
    assert sent[1].tool_calls


def test_a_reported_failure_leaves_the_conversation_whole() -> None:
    model = _model(_call("search_reports", query="x"), DONE, AIMessage("Hello again"))
    agent = create_agent(model, [search_reports], checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "one conversation"}}
    _ask(agent, "first", thread)
    _ask(agent, "second", thread)
    assert [m.type for m in model.seen[-1]] == ["human", "ai", "tool", "ai", "human"]


@pytest.mark.parametrize(
    ("which", "status"), [(search_says_error, "success"), (search_reports, "error")]
)
def test_only_a_reported_failure_is_marked_as_one(which, status: str) -> None:
    result = _ask(create_agent(_model(_call(which.name, query="x"), DONE), [which]))[2]
    assert result.status == status
    assert "search is down" in result.content.lower()


def test_the_mark_reaches_anthropics_api() -> None:
    from langchain_anthropic import ChatAnthropic

    model = ChatAnthropic(model="claude-sonnet-5", api_key="offline")

    def _sent(status: Literal["success", "error"]) -> dict:
        result = ToolMessage("x", tool_call_id="c1", status=status)
        messages = [HumanMessage("q"), _call("search", query="x"), result]
        return model._get_request_payload(messages)["messages"][-1]["content"][0]

    assert _sent("error")["is_error"] is True
    assert not _sent("success").get("is_error")


def _find_article(find: Callable[[str], str], caught: type[Exception]):
    """The tool that Chapter 7 prints, with the backend and the caught error open."""

    @tool
    def find_article(query: str) -> str:
        """Find a help article. Use it before you state a policy."""
        try:
            article = find(query)
        except caught as exc:
            raise ToolException(
                "The search is down, so nothing was looked up. "
                "Say so, and don't answer from memory."
            ) from exc
        if not article:
            raise ToolException("No article was found. Say so, and don't guess.")
        return article

    find_article.handle_tool_error = True
    return find_article


ERRORS = [
    TimeoutError("x"),
    httpx.ConnectError("x"),
    httpx.ReadTimeout("x"),
    requests.ConnectionError("x"),
]


@pytest.mark.parametrize("error", [ConnectionError("x"), *ERRORS], ids=repr)
def test_the_printed_tool_reports_every_error_and_the_next_question_works(
    error: Exception,
) -> None:
    def find(query: str) -> str:
        raise error

    model = _model(_call("find_article", query="x"), DONE, AIMessage("Hello again"))
    tools = [_find_article(find, Exception)]
    agent = create_agent(model, tools, checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "one conversation"}}
    assert _ask(agent, "first", thread)[2].status == "error"
    _ask(agent, "second", thread)
    assert [m.type for m in model.seen[-1]] == ["human", "ai", "tool", "ai", "human"]


@pytest.mark.parametrize("error", ERRORS, ids=repr)
def test_catching_only_pythons_connection_error_misses_the_others(error: Exception) -> None:
    def find(query: str) -> str:
        raise error

    model = _model(_call("find_article", query="x"), DONE)
    tools = [_find_article(find, ConnectionError)]
    agent = create_agent(model, tools, checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "one conversation"}}
    with pytest.raises(type(error)):
        _ask(agent, "first", thread)
    _ask(agent, "second", thread)
    assert [m.type for m in model.seen[-1]] == ["human", "ai", "human"]


def test_the_printed_tool_reports_a_blank_as_a_failure() -> None:
    tools = [_find_article(lambda query: "", Exception)]
    result = _ask(create_agent(_model(_call("find_article", query="x"), DONE), tools))[2]
    assert result.status == "error"
    assert "No article was found" in result.content


def test_a_value_off_the_list_never_reaches_the_ticket() -> None:
    before = dict(_TICKETS["T-1001"])
    call = _call("set_ticket_status", ticket_id="T-1001", status="clozed")
    result = _ask(create_agent(_model(call, DONE), [set_ticket_status]))[2]

    assert result.status == "error"
    assert "'open', 'pending', 'resolved' or 'escalated'" in result.content
    assert _TICKETS["T-1001"] == before


def test_a_value_on_the_list_that_is_wrong_goes_through() -> None:
    call = _call("set_ticket_status", ticket_id="T-1001", status="resolved")
    before = _TICKETS["T-1001"]["status"]
    try:
        result = _ask(create_agent(_model(call, DONE), [set_ticket_status]))[2]
        assert result.status == "success"
        assert _TICKETS["T-1001"]["status"] == "resolved"
    finally:
        _TICKETS["T-1001"]["status"] = before


def test_an_argument_the_tool_does_not_have_is_dropped_in_silence() -> None:
    call = _call("lookup_ticket", ticket_id="T-1001", customer="C-7")
    result = _ask(create_agent(_model(call, DONE), [lookup_ticket]))[2]
    assert result.status == "success"
    assert "C-7" not in result.content


def test_a_tool_that_does_not_exist_comes_back_with_the_ones_that_do() -> None:
    call = _call("issue_refund", ticket_id="T-1001")
    result = _ask(create_agent(_model(call, DONE), [lookup_ticket]))[2]
    assert result.status == "error"
    assert "issue_refund is not a valid tool" in result.content
    assert "lookup_ticket" in result.content


def test_a_model_that_repeats_a_refused_call_is_stopped_only_by_the_step_limit() -> None:
    args = {"ticket_id": "T-1001", "status": "clozed"}
    model = _model(*[_call("set_ticket_status", **args) for _ in range(20)])
    with pytest.raises(GraphRecursionError):
        _ask(create_agent(model, [set_ticket_status]), config={"recursion_limit": 10})
    assert len(model.seen) == 5


# --- Forms


class Form(BaseModel):
    reason: str
    route: Literal["answer", "retrieve", "escalate"]


def _form(**fields: object) -> str:
    return json.dumps(fields)


GOOD = _form(reason="A question.", route="retrieve")


@pytest.mark.parametrize(
    "text",
    [
        _form(reason="x", route="lookup_order"),
        _form(reason="x"),
        GOOD[:25],
        "Sure! I'd say retrieve.",
        "",
    ],
)
def test_a_form_that_breaks_the_rules_raises_at_once(text: str) -> None:
    model = _model(AIMessage(text), AIMessage(GOOD))
    with pytest.raises(StructuredOutputValidationError):
        _ask(create_agent(model, [], response_format=ProviderStrategy(Form)))
    assert len(model.seen) == 1


def test_a_form_that_is_valid_and_wrong_passes() -> None:
    wrong = _form(reason="They said thanks.", route="answer")
    agent = create_agent(_model(AIMessage(wrong)), [], response_format=ProviderStrategy(Form))
    question = {"messages": [("user", "I want to speak to somebody")]}
    assert agent.invoke(question)["structured_response"].route == "answer"


def test_the_tool_strategy_sends_the_fault_back_and_asks_again() -> None:
    model = _model(
        _call("Form", reason="x", route="lookup_order"),
        _call("Form", reason="x", route="retrieve"),
    )
    agent = create_agent(model, [], response_format=ToolStrategy(Form))
    result = agent.invoke({"messages": [("user", "go")]})
    assert result["structured_response"].route == "retrieve"
    assert len(model.seen) == 2
    assert model.bound[0]["tool_choice"] == "any"  # even with no tools of its own


def _bound(**settings: object) -> dict:
    """What Claude Sonnet 5 would be sent for a form, by the tool strategy."""
    from langchain_anthropic import ChatAnthropic

    model = ChatAnthropic(model="claude-sonnet-5", api_key="offline", **settings)
    return model.bind_tools([Form], tool_choice="any").kwargs


def test_asking_for_thinking_by_name_drops_the_forced_call() -> None:
    assert _bound()["tool_choice"] == {"type": "any"}
    with pytest.warns(UserWarning, match="Dropping tool_choice"):
        assert "tool_choice" not in _bound(thinking={"type": "adaptive"})


# --- A tool on another server

SERVER = '''
import os, sys
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("status")

def service_status(component: str) -> str:
    """Report a component's status."""
    if component == "fail":
        raise RuntimeError("status page is down")
    if component == "die":
        os._exit(1)
    return "operational"

if sys.argv[1] == "crash":
    sys.exit(3)
mcp.tool(name=sys.argv[1])(service_status)
mcp.run(transport="stdio")
'''


@pytest.fixture
def offered(tmp_path: Path) -> Callable:
    script = tmp_path / "status_server.py"
    script.write_text(SERVER, encoding="utf-8")

    def _offered(name: str) -> list:
        connection = {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(script), name],
        }
        client = MultiServerMCPClient({"status": connection})
        return asyncio.run(client.get_tools())

    _offered.script = script
    return _offered


def _call_remote(tools: list, component: str) -> ToolMessage:
    agent = create_agent(_model(_call("service_status", component=component), DONE), tools)
    question = {"messages": [("user", "go")]}
    return asyncio.run(agent.ainvoke(question))["messages"][2]


def test_a_server_that_does_not_start_is_loud(offered: Callable) -> None:
    with pytest.raises(BaseException) as caught:  # an ExceptionGroup, from anyio
        offered("crash")
    assert "Connection closed" in repr(caught.value)


def test_a_renamed_tool_is_silent_until_we_check_names(offered: Callable) -> None:
    tools = offered("component_health")
    assert [t.name for t in tools] == ["component_health"]  # and no complaint
    with pytest.raises(RuntimeError, match="service_status"):
        agreed_tools(tools)


def test_a_failure_the_server_reports_reaches_the_model(offered: Callable) -> None:
    tools = offered("service_status")
    assert _call_remote(tools, "kb").status == "success"
    failed = _call_remote(tools, "fail")
    assert failed.status == "error"
    assert "status page is down" in str(failed.content)


def test_a_server_that_goes_away_ends_the_run(offered: Callable) -> None:
    tools = offered("service_status")
    with pytest.raises(BaseException, match="Connection closed"):
        _call_remote(tools, "die")

    offered.script.unlink()
    with pytest.raises(BaseException) as caught:
        _call_remote(tools, "kb")
    assert "Connection closed" in repr(caught.value)
