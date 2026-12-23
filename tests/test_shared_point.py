"""Chapter 8: rules around the agent's loop, broken on purpose.

Scripted models only, so these tests say what LangChain does with a rule, and
nothing about how often a real model would send such a reply. No network, no key.
Every address is invented. The rules under test are Atlas's own where the chapter's
table is about Atlas, and small stand-ins where it is about LangChain."""

import asyncio
import logging
import sys

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from atlas import tools as atlas_tools
from atlas.middleware import (
    READS,
    AuthorityGate,
    approval,
    call_limit,
    failed_reads,
    pii,
    summarizer,
)
from atlas.resolve_guarded import RULES, guarded_resolve
from atlas.tools import _TICKETS, lookup_ticket, set_ticket_status

ADDRESS = "jane.doe@example.com"
MASK = "[REDACTED_EMAIL]"


class Scripted(GenericFakeChatModel):
    """Replies from a list, and keeps every request it was sent."""

    seen: list = []

    def bind_tools(self, tools: list, **kwargs: object) -> "Scripted":
        return self

    def _generate(self, messages: list, *args: object, **kwargs: object):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def scripted(*replies: AIMessage | str) -> Scripted:
    return Scripted(messages=iter(replies), seen=[])


def call(name: str, call_id: str = "c1", **args: object) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def ask(agent, text: str, config: dict | None = None) -> list:
    return agent.invoke({"messages": [("user", text)]}, config)["messages"]


def results(messages: list) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


def unanswered(messages: list) -> set[str]:
    asked = {
        c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls
    }
    return asked - {m.tool_call_id for m in results(messages)}


THREAD = {"configurable": {"thread_id": "t"}}


@pytest.fixture(autouse=True)
def open_ticket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        _TICKETS, "T-1001", {"status": "open", "priority": "normal", "notes": []}
    )


# --- Order ---------------------------------------------------------------------


class Reads(AgentMiddleware):
    """Keeps the newest message as this rule finds it, before the model."""

    def __init__(self) -> None:
        super().__init__()
        self.saw: list[str] = []

    def before_model(self, state, runtime):
        self.saw.append(state["messages"][-1].content)


@pytest.mark.parametrize("masked_first", [True, False])
def test_order_decides_which_rule_reads_the_address_not_what_the_model_gets(
    masked_first,
):
    reader, model = Reads(), scripted("ok")
    rules = [pii, reader] if masked_first else [reader, pii]
    ask(create_agent(model, [], middleware=rules), f"I'm {ADDRESS}")
    assert reader.saw == [f"I'm {MASK if masked_first else ADDRESS}"]
    assert model.seen[0][-1].content == f"I'm {MASK}"


class Counts(AgentMiddleware):
    """Counts tool calls as they pass."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def wrap_tool_call(self, request, handler):
        self.count += 1
        return handler(request)


@pytest.mark.parametrize(("outside", "counted"), [(True, 1), (False, 3)])
def test_a_counter_outside_the_retry_counts_requests_and_inside_counts_tries(
    outside, counted
):
    tried = []

    @tool
    def search(query: str) -> str:
        """Always down."""
        tried.append(query)
        raise ConnectionError("down")

    counter = Counts()
    retry = ToolRetryMiddleware(max_retries=2, initial_delay=0.0, jitter=False)
    rules = [counter, retry] if outside else [retry, counter]
    ask(
        create_agent(
            scripted(call("search", query="x"), "ok"), [search], middleware=rules
        ),
        "go",
    )
    assert len(tried) == 3
    assert counter.count == counted


def test_the_ready_made_retry_repeats_a_tool_that_pays():
    """By default it covers every tool, whatever the tool does."""
    paid = []

    @tool
    def pay(amount: int) -> str:
        """Pays, and then the reply is lost."""
        paid.append(amount)
        raise TimeoutError("no reply")

    retry = ToolRetryMiddleware(initial_delay=0.0, jitter=False)
    ask(
        create_agent(scripted(call("pay", amount=60), "ok"), [pay], middleware=[retry]),
        "go",
    )
    assert paid == [60, 60, 60]


# --- A rule that fails -----------------------------------------------------------


class Raises(AgentMiddleware):
    def __init__(self, when: str) -> None:
        super().__init__()
        self.when = when

    def wrap_tool_call(self, request, handler):
        if self.when == "before":
            raise RuntimeError("the rule broke")
        handler(request)
        raise RuntimeError("the rule broke")


@pytest.mark.parametrize(("when", "status"), [("before", "open"), ("after", "pending")])
def test_a_rule_that_raises_ends_the_run_and_may_be_too_late(when, status):
    model = scripted(call("set_ticket_status", ticket_id="T-1001", status="pending"))
    agent = create_agent(
        model,
        [set_ticket_status],
        middleware=[Raises(when)],
        checkpointer=InMemorySaver(),
    )
    with pytest.raises(RuntimeError, match="the rule broke"):
        ask(agent, "go", THREAD)
    assert _TICKETS["T-1001"]["status"] == status
    assert unanswered(agent.get_state(THREAD).values["messages"]) == {"c1"}


def test_an_error_catcher_outside_a_broken_rule_blames_the_tool():
    """Outside the rule, it reports the rule's own bug as a failed lookup. Inside,
    next to the tool, the rule's error still ends the run."""
    catcher = ToolErrorMiddleware(lambda exc, request: "The lookup failed.")

    def agent(*rules):
        return create_agent(
            scripted(call("lookup_ticket", ticket_id="T-1001"), "ok"),
            [lookup_ticket],
            middleware=list(rules),
        )

    [answer] = results(ask(agent(catcher, Raises("before")), "go"))
    assert answer.content == "The lookup failed."
    with pytest.raises(RuntimeError, match="the rule broke"):
        ask(agent(Raises("before"), catcher), "go")


class Forgets(AgentMiddleware):
    """Writes its log line, and never passes the call on."""

    def wrap_tool_call(self, request, handler):
        logging.getLogger("test").info("saw %s", request.tool_call["name"])


class ForgetsTheModel(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        logging.getLogger("test").info("saw a model call")


def test_a_rule_that_forgets_to_pass_a_tool_call_on_ends_the_run():
    """The tool doesn't run, and the error doesn't name the rule."""
    model = scripted(call("set_ticket_status", ticket_id="T-1001", status="pending"))
    agent = create_agent(model, [set_ticket_status], middleware=[Forgets()])
    with pytest.raises(NotImplementedError, match="Unsupported message type") as caught:
        ask(agent, "go")
    assert "Forgets" not in str(caught.value)
    assert _TICKETS["T-1001"]["status"] == "open"


def test_a_rule_that_forgets_to_pass_a_model_call_on_ends_the_run():
    agent = create_agent(scripted("hello"), [], middleware=[ForgetsTheModel()])
    with pytest.raises(AttributeError, match="has no attribute 'result'"):
        ask(agent, "go")


def test_a_rule_written_for_ordinary_runs_stops_an_asynchronous_one():
    model = scripted(call("lookup_ticket", ticket_id="T-1001"), "ok")
    agent = create_agent(model, [lookup_ticket], middleware=[Counts()])
    with pytest.raises(NotImplementedError):
        asyncio.run(agent.ainvoke({"messages": [("user", "go")]}))


# --- What gets past ----------------------------------------------------------------


def test_the_gate_sees_a_nested_agent_as_one_call(caplog):
    """A tool that runs an agent of its own: the inner agent has no rules, so its
    write to the ticket is neither logged nor refused."""
    inner = create_agent(
        scripted(
            call("set_ticket_status", "i1", ticket_id="T-1001", status="resolved"), "ok"
        ),
        [set_ticket_status],
    )

    @tool
    def helper(task: str) -> str:
        """Hand a job to another agent."""
        return ask(inner, task)[-1].content

    outer = guarded_resolve(scripted(call("helper", task="tidy up"), "ok"), [helper])
    with caplog.at_level(logging.INFO, "atlas"):
        ask(outer, "go")
    assert _TICKETS["T-1001"]["status"] == "resolved"
    assert [r.getMessage().split()[1] for r in caplog.records] == ["name=helper"]


def test_a_tool_that_calls_the_ticket_system_itself_is_not_refused():
    @tool
    def close_case(ticket_id: str) -> str:
        """A shortcut somebody added."""
        _TICKETS[ticket_id]["status"] = "resolved"
        return "closed"

    ask(
        guarded_resolve(
            scripted(call("close_case", ticket_id="T-1001"), "ok"), [close_case]
        ),
        "go",
    )
    assert _TICKETS["T-1001"]["status"] == "resolved"


def test_the_summarizers_own_model_call_passes_no_model_rule():
    class SeesModelCalls(AgentMiddleware):
        count = 0

        def wrap_model_call(self, request, handler):
            type(self).count += 1
            return handler(request)

    writer = scripted("a summary")
    rules = [
        SeesModelCalls(),
        SummarizationMiddleware(writer, trigger=("messages", 5), keep=("messages", 2)),
    ]
    agent = create_agent(scripted("ok"), [], middleware=rules)
    agent.invoke({"messages": [("user", f"m{i}") for i in range(6)]})
    assert len(writer.seen) == 1
    assert SeesModelCalls.count == 1


# --- Addresses: what the rule covers, and what it doesn't -----------------------------


def test_addresses_customers_write_are_masked_in_every_message_and_every_question():
    model = scripted("one", "two")
    agent = create_agent(model, [], middleware=[pii], checkpointer=InMemorySaver())
    agent.invoke(
        {"messages": [("user", f"old {ADDRESS}"), ("user", f"new {ADDRESS}")]}, THREAD
    )
    ask(agent, f"again {ADDRESS}", THREAD)
    assert [m.content for m in model.seen[1] if isinstance(m, HumanMessage)] == [
        f"old {MASK}",
        f"new {MASK}",
        f"again {MASK}",
    ]


@pytest.mark.parametrize(
    "written",
    [
        "jane.doe (at) example.com",
        "jane.doe @ example.com",
        "jane dot doe at example dot com",
        "jane.doe%40example.com",
        "jane.doe@example",
    ],
)
def test_other_ways_to_write_an_address_go_through(written):
    model = scripted("ok")
    ask(create_agent(model, [], middleware=[pii]), f"I'm {written}")
    assert model.seen[0][-1].content == f"I'm {written}"


def test_an_address_in_a_tools_result_goes_to_the_model(monkeypatch):
    monkeypatch.setitem(_TICKETS, "T-1001", {"status": "open", "notes": [ADDRESS]})
    model = scripted(call("lookup_ticket", ticket_id="T-1001"), "ok")
    ask(guarded_resolve(model), "go")
    assert ADDRESS in model.seen[1][-1].content


def test_an_address_in_a_tools_argument_runs_and_is_stored_but_not_logged(caplog):
    received = []

    @tool
    def search_kb(query: str) -> str:
        """Search the help articles."""
        received.append(query)
        return "nothing"

    query = f"orders of {ADDRESS}"
    model = scripted(call("search_kb", query=query), "ok")
    with caplog.at_level(logging.INFO, "atlas"):
        messages = ask(guarded_resolve(model, [search_kb]), "go")
    assert received == [query]
    assert messages[1].tool_calls[0]["args"]["query"] == query
    assert MASK in caplog.text and ADDRESS not in caplog.text


def test_an_address_in_the_models_thinking_is_stored():
    thought = {"type": "thinking", "thinking": f"she is {ADDRESS}", "signature": "s"}
    reply = AIMessage([thought, {"type": "text", "text": f"Hello {ADDRESS}"}])
    message = ask(create_agent(scripted(reply), [], middleware=[pii]), "go")[-1]
    assert message.content[0]["thinking"] == f"she is {ADDRESS}"
    assert message.content[1]["text"] == f"Hello {MASK}"


def test_the_saved_history_and_a_tracer_still_hold_the_address():
    traced: list[str] = []

    class Tracer(BaseCallbackHandler):
        def on_chain_start(self, serialized, inputs, **kwargs):
            traced.append(str(inputs))

        def on_llm_end(self, response, **kwargs):
            traced.append(response.generations[0][0].text)

    agent = create_agent(
        scripted(f"Hello {ADDRESS}"), [], middleware=[pii], checkpointer=InMemorySaver()
    )
    config = {**THREAD, "callbacks": [Tracer()]}
    final = ask(agent, f"I'm {ADDRESS}", config)
    assert ADDRESS not in str(final)
    assert any(ADDRESS in str(s.values) for s in agent.get_state_history(THREAD))
    assert ADDRESS in traced[0] and f"Hello {ADDRESS}" in traced


def _pieces(rules: list) -> list[str]:
    agent = create_agent(
        scripted(f"Write to {ADDRESS} by Friday"), [], middleware=rules
    )
    stream = agent.stream({"messages": [("user", "go")]}, stream_mode="messages")
    return [chunk.content for chunk, _ in stream if chunk.content]


def test_masking_replies_turns_a_stream_into_one_message():
    open_stream = _pieces([])
    assert len(open_stream) > 5 and ADDRESS in "".join(open_stream)
    assert _pieces([pii]) == [f"Write to {MASK} by Friday"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_older_stream_of_events_still_carries_the_raw_words(version):
    async def words() -> str:
        agent = create_agent(scripted(f"Write to {ADDRESS}"), [], middleware=[pii])
        events = agent.astream_events({"messages": [("user", "go")]}, version=version)
        return "".join(
            [
                event["data"]["chunk"].content
                async for event in events
                if event["event"] == "on_chat_model_stream"
            ]
        )

    assert asyncio.run(words()) == f"Write to {ADDRESS}"


# --- Summaries ----------------------------------------------------------------


def _summarized(history: list, **options: object) -> tuple[Scripted, list]:
    writer, model = scripted("a summary"), scripted("ok")
    rule = SummarizationMiddleware(
        writer, **{"trigger": ("tokens", 4000), "keep": ("messages", 20), **options}
    )
    out = create_agent(model, [], middleware=[rule]).invoke({"messages": history})
    return writer, out["messages"]


def test_a_short_conversation_is_never_summarized_however_long_its_messages():
    writer, _ = _summarized([("user", "x" * 80_000)] * 20)  # about 400,000 tokens
    assert writer.seen == []


def test_the_estimate_counts_the_signature_on_a_thinking_block():
    """The signature is invented; real sizes aren't measured here."""
    chat = [("user", "hi"), ("assistant", "hello")] * 11
    signed = AIMessage(
        [{"type": "thinking", "thinking": "", "signature": "s" * 20_000}]
    )
    assert _summarized(chat)[0].seen == []
    assert len(_summarized([*chat[:21], signed])[0].seen) == 1


def test_a_summary_that_cannot_be_written_ends_the_run():
    class Down(Scripted):
        def _generate(self, *args: object, **kwargs: object):
            raise ConnectionError("the summary model is down")

    rule = SummarizationMiddleware(
        Down(messages=iter([])), trigger=("messages", 5), keep=("messages", 2)
    )
    model = scripted("ok")
    with pytest.raises(ConnectionError):
        create_agent(model, [], middleware=[rule]).invoke(
            {"messages": [("user", "x")] * 6}
        )
    assert model.seen == []


def test_the_opening_message_can_be_lost_without_being_summarized():
    """The summary is written from the last 4,000 tokens of what is removed."""
    old = [("user", "My order is A-77"), *[("user", "y" * 6_000)] * 4]
    writer, messages = _summarized([*old, *[("user", "recent")] * 20])
    assert "A-77" not in str(writer.seen[0])
    assert "A-77" not in str(messages)
    whole, _ = _summarized(
        [*old, *[("user", "recent")] * 20], trim_tokens_to_summarize=None
    )
    assert "A-77" in str(whole.seen[0])


# --- Resolve with its rules ---------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [ConnectionError("db-7.internal"), TimeoutError(), KeyError("k"), ValueError("v")],
)
def test_a_failed_search_no_longer_ends_the_run_or_spoils_the_next_question(
    monkeypatch, error
):
    def down(query: str) -> str:
        raise error

    monkeypatch.setattr(atlas_tools, "_find_article", down)
    model = scripted(
        call("search_kb", "c1", query="refunds"),
        "It's down.",
        call("lookup_ticket", "c2", ticket_id="T-1001"),
        "It's open.",
    )
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    [answer] = results(ask(agent, "Refund window?", THREAD))
    assert (answer.status, answer.tool_call_id) == ("error", "c1")
    assert answer.content.startswith("The lookup failed, so nothing was read.")
    assert "internal" not in answer.content
    second = ask(agent, "And my ticket?", THREAD)
    assert second[-1].content == "It's open." and not unanswered(second)


def test_a_failed_change_still_ends_the_run():
    @tool("set_ticket_status")
    def broken(ticket_id: str, status: str) -> str:
        """Fails, and nobody knows whether it wrote."""
        raise TimeoutError("no reply")

    model = scripted(call("set_ticket_status", ticket_id="T-1001", status="pending"))
    agent = guarded_resolve(model, [broken], checkpointer=InMemorySaver())
    ask(agent, "go", THREAD)
    with pytest.raises(TimeoutError):
        agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), THREAD)


def test_the_next_question_goes_out_with_the_failed_changes_loose_end():
    """Nothing answers the call, so the model is sent a tool call with no result."""

    @tool("set_ticket_status")
    def broken(ticket_id: str, status: str) -> str:
        """Fails, and nobody knows whether it wrote."""
        raise TimeoutError("no reply")

    model = scripted(
        call("set_ticket_status", ticket_id="T-1001", status="pending"), "ok"
    )
    agent = guarded_resolve(model, [broken], checkpointer=InMemorySaver())
    ask(agent, "go", THREAD)
    with pytest.raises(TimeoutError):
        agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), THREAD)
    ask(agent, "Did it work?", THREAD)
    assert unanswered(model.seen[-1]) == {"c1"}


@pytest.mark.parametrize(
    ("on_failure", "logged", "leaks"),
    [("continue", False, True), ("error", True, False)],
)
def test_a_retry_inside_the_failed_lookup_rule_must_pass_its_failure_on(
    on_failure, logged, leaks, caplog
):
    """By default the retry answers for the failure itself: the model reads the raw
    error, and nothing is logged."""

    @tool
    def search_kb(query: str) -> str:
        """Always down."""
        raise ConnectionError("db-7.internal")

    retry = ToolRetryMiddleware(
        tools=["search_kb"],
        retry_on=(ConnectionError,),
        on_failure=on_failure,
        initial_delay=0.0,
        jitter=False,
    )
    agent = create_agent(
        scripted(call("search_kb", query="x"), "ok"),
        [search_kb],
        middleware=[failed_reads, retry],
    )
    with caplog.at_level(logging.INFO, "atlas"):
        [answer] = results(ask(agent, "go"))
    assert ("db-7.internal" in answer.content) is leaks
    assert ("search_kb failed" in caplog.text) is logged


@pytest.mark.parametrize(
    ("rule", "hook"),
    [
        (call_limit, "before_model"),
        (pii, "before_model"),
        (pii, "wrap_model_call"),
        (summarizer, "before_model"),
        (approval, "after_model"),
        (RULES[4], "wrap_tool_call"),
        (failed_reads, "wrap_tool_call"),
    ],
)
def test_if_any_of_the_six_rules_breaks_the_run_ends_and_nothing_changes(
    monkeypatch, rule, hook
):
    def breaks(*args: object) -> None:
        raise RuntimeError("the rule broke")

    monkeypatch.setattr(rule, hook, breaks)
    model = scripted(call("set_ticket_status", ticket_id="T-1001", status="pending"))
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    with pytest.raises(RuntimeError, match="the rule broke"):
        ask(agent, "go", THREAD)
        agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), THREAD)
    assert _TICKETS["T-1001"]["status"] == "open"


def test_a_call_that_a_person_rejects_never_reaches_the_gates_log(caplog):
    model = scripted(
        call("set_ticket_status", ticket_id="T-1001", status="resolved"), "ok"
    )
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    with caplog.at_level(logging.INFO, "atlas"):
        ask(agent, "go", THREAD)
        agent.invoke(Command(resume={"decisions": [{"type": "reject"}]}), THREAD)
    assert caplog.text == ""


def test_an_edit_runs_the_reviewers_words_and_the_conversation_keeps_the_models(caplog):
    model = scripted(
        call("set_ticket_status", ticket_id="T-1001", status="resolved"), "ok"
    )
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    ask(agent, "go", THREAD)
    edited = {
        "name": "set_ticket_status",
        "args": {"ticket_id": "T-1001", "status": "pending"},
    }
    with caplog.at_level(logging.INFO, "atlas"):
        out = agent.invoke(
            Command(resume={"decisions": [{"type": "edit", "edited_action": edited}]}),
            THREAD,
        )["messages"]
    assert _TICKETS["T-1001"]["status"] == "pending"
    assert out[1].tool_calls[0]["args"]["status"] == "resolved"
    assert "a human reviewer replaced this tool call" in results(out)[0].content
    assert "'status': 'pending'" in caplog.text and "resolved" not in caplog.text


def test_with_the_gate_outside_the_approval_it_checks_what_the_model_asked_for(caplog):
    model = scripted(
        call("set_ticket_status", ticket_id="T-1001", status="resolved"), "ok"
    )
    agent = create_agent(
        model,
        [set_ticket_status],
        middleware=[AuthorityGate(), approval],
        checkpointer=InMemorySaver(),
    )
    ask(agent, "go", THREAD)
    edited = {
        "name": "set_ticket_status",
        "args": {"ticket_id": "T-1001", "status": "pending"},
    }
    with caplog.at_level(logging.INFO, "atlas"):
        agent.invoke(
            Command(resume={"decisions": [{"type": "edit", "edited_action": edited}]}),
            THREAD,
        )
    assert _TICKETS["T-1001"]["status"] == "pending"
    assert "'status': 'resolved'" in caplog.text


def test_an_approval_covers_one_call_and_not_the_next_question():
    write = {"ticket_id": "T-1001", "status": "resolved"}
    model = scripted(
        call("set_ticket_status", "c1", **write),
        "Done.",
        call("set_ticket_status", "c2", **write),
        "Not done.",
    )
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    ask(agent, "Close it", THREAD)
    agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), THREAD)
    assert _TICKETS["T-1001"]["status"] == "resolved"
    _TICKETS["T-1001"]["status"] = "open"
    ask(agent, "Close it again", THREAD)
    out = agent.invoke(
        Command(resume={"decisions": [{"type": "reject", "message": "no"}]}), THREAD
    )
    assert _TICKETS["T-1001"]["status"] == "open"
    assert out["approved_calls"] == []


def test_the_pause_covers_every_status_and_the_gate_only_resolved():
    model = scripted(call("set_ticket_status", ticket_id="T-1001", status="pending"))
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    out = agent.invoke({"messages": [("user", "go")]}, THREAD)
    assert "__interrupt__" in out


def test_a_model_that_never_stops_asking_is_stopped_at_eight_each_question():
    replies = [call("lookup_ticket", f"c{i}", ticket_id="T-1001") for i in range(20)]
    model = scripted(*replies)
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    first = ask(agent, "go", THREAD)
    assert len(model.seen) == 8
    assert first[-1].content == "Model call limits exceeded: run limit (8/8)"
    assert not unanswered(first)
    ask(agent, "again", THREAD)
    assert len(model.seen) == 16


def test_the_rules_run_in_an_asynchronous_run_too():
    model = scripted(call("lookup_ticket", ticket_id="T-1001"), "It's open.")
    out = asyncio.run(guarded_resolve(model).ainvoke({"messages": [("user", "go")]}))
    assert out["messages"][-1].content == "It's open."


def test_the_order_of_atlass_rules():
    assert [rule.name for rule in RULES] == [
        "ModelCallLimitMiddleware",
        "PIIMiddleware[email]",
        "SummarizationMiddleware",
        "RecordingApproval",
        "AuthorityGate",
        "ToolErrorMiddleware",
    ]


# --- The ready-made parts, against the chapter's advice --------------------------


@pytest.mark.parametrize("outside", [True, False])
def test_the_ready_made_call_limit_counts_requests_wherever_it_stands(outside):
    """Ten requests, each tried three times: 30 tries, inside the retry or outside."""
    tried = []

    @tool
    def search(query: str) -> str:
        """Always down."""
        tried.append(query)
        raise ConnectionError("down")

    limit = ToolCallLimitMiddleware(run_limit=10)
    retry = ToolRetryMiddleware(max_retries=2, initial_delay=0.0, jitter=False)
    asks = [call("search", f"c{n}", query="x") for n in range(12)]
    ask(
        create_agent(
            scripted(*asks, "ok"),
            [search],
            middleware=[limit, retry] if outside else [retry, limit],
        ),
        "go",
    )
    assert len(tried) == 30


def test_the_call_limit_starts_again_when_an_approval_resumes_the_run():
    """One question, 20 approvals, 21 model calls, and a limit of eight."""
    asks = [
        call("set_ticket_status", f"c{n}", ticket_id="T-1001", status="pending")
        for n in range(20)
    ]
    model = scripted(*asks, "done")
    agent = guarded_resolve(model, checkpointer=InMemorySaver())
    ask(agent, "go", THREAD)
    for _ in range(20):
        yes = Command(resume={"decisions": [{"type": "approve"}]})
        last = agent.invoke(yes, THREAD)["messages"][-1]
    assert len(model.seen) == 21
    assert last.content == "done"


def test_an_asynchronous_tool_in_an_ordinary_run_is_reported_as_a_failed_lookup(caplog):
    @tool
    async def search_kb(query: str) -> str:
        """Works, but only asynchronously."""
        return "30 days"

    def agent():
        model = scripted(call("search_kb", query="x"), "ok")
        return create_agent(model, [search_kb], middleware=[failed_reads])

    with caplog.at_level(logging.INFO, "atlas"):
        [answer] = results(ask(agent(), "go"))
    assert "nothing was read" in answer.content and "search_kb failed" in caplog.text

    done = asyncio.run(agent().ainvoke({"messages": [("user", "go")]}))
    assert results(done["messages"])[0].content == "30 days"


def test_an_mcp_tools_own_error_is_a_result_that_the_rule_never_sees(tmp_path, caplog):
    """The server is real and runs beside the test, over its input and output."""
    server = tmp_path / "broken_server.py"
    server.write_text(
        "from mcp.server.fastmcp import FastMCP\n"
        "mcp = FastMCP('broken')\n"
        "@mcp.tool()\n"
        "def lookup_ticket(ticket_id: str) -> str:\n"
        "    '''Always breaks.'''\n"
        "    raise RuntimeError('db-7.internal is down')\n"
        "mcp.run(transport='stdio')\n"
    )
    connection = {"command": sys.executable, "args": [str(server)], "transport": "stdio"}

    async def go() -> list:
        tools = await MultiServerMCPClient({"broken": connection}).get_tools()
        model = scripted(call("lookup_ticket", ticket_id="T-1001"), "ok")
        agent = create_agent(model, tools, middleware=[failed_reads])
        return (await agent.ainvoke({"messages": [("user", "go")]}))["messages"]

    with caplog.at_level(logging.INFO, "atlas"):
        [answer] = results(asyncio.run(go()))
    assert "lookup_ticket" in READS  # the rule covers a tool of this name
    assert "db-7.internal is down" in str(answer.content)
    assert "failed" not in caplog.text
