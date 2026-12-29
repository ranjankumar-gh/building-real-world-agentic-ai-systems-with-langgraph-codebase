"""Chapter 12, "Context Engineering" - atlas/context.py.

`ContextBudget.wrap_model_call` needs no live
model call to test - it only rewrites the `ModelRequest` before handing it
to `handler`, so a dummy model object standing in for `BaseChatModel` (the
same no-live-call convention `tests/test_middleware.py` and
`tests/test_agent.py` use) is enough to exercise it directly, without
`create_agent` or a real chat model."""

import logging

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ContextEditingMiddleware,
    ModelRequest,
    SummarizationMiddleware,
)
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from atlas.context import (
    BUDGET,
    CLEARED,
    Budget,
    ContextBudget,
    DoesNotFit,
    select_docs,
    trim_history,
)
from atlas.middleware import pii
from tests.test_shared_point import Scripted, call, scripted


def _request(messages: list) -> ModelRequest:
    return ModelRequest(
        model=object(),  # stand-in for BaseChatModel; never invoked in these tests
        messages=messages,
        system_message=SystemMessage("You are Atlas."),
    )


def _long_conversation(turns: int) -> list:
    """A plain-chat history with no tool calls, long enough that a small
    history budget forces a trim."""
    messages = []
    for i in range(turns):
        messages.append(HumanMessage(f"question number {i} about my order"))
        messages.append(AIMessage(f"answer number {i} about your order"))
    return messages


def test_budget_holds_the_two_named_slices():
    budget = Budget(history=4000, retrieved=2000)

    assert budget.history == 4000
    assert budget.retrieved == 2000


def test_trim_history_returns_a_new_list_under_the_slice_and_leaves_the_input():
    """The shared trim (Chapter 12): ContextBudget and the graph's triage
    node both call it. It returns a new list that fits the slice and starts
    on a human turn; the list it was given keeps every message."""
    history = _long_conversation(turns=20)
    before = list(history)

    trimmed = trim_history(history, max_tokens=50)

    assert count_tokens_approximately(trimmed) <= 50
    assert trimmed and trimmed[0].type == "human"
    assert trimmed[-1] is history[-1]
    assert history == before


def test_context_budget_trims_the_view_not_the_request_object_in_place():
    """wrap_model_call must call handler with an OVERRIDDEN request, not
    mutate the one it was given - the durable history is untouched."""
    budget = ContextBudget(Budget(history=50, retrieved=500))
    original = _request(_long_conversation(turns=20))
    seen = {}

    def handler(request: ModelRequest):
        seen["request"] = request
        return "ok"

    result = budget.wrap_model_call(original, handler)

    assert result == "ok"
    assert seen["request"] is not original
    assert len(seen["request"].messages) < len(original.messages)


def test_context_budget_keeps_the_view_under_the_history_slice():
    budget = ContextBudget(Budget(history=200, retrieved=500))
    request = _request(_long_conversation(turns=30))
    captured = []

    budget.wrap_model_call(request, lambda r: captured.append(r) or "ok")

    trimmed = captured[0].messages
    # The system prompt is not in request.messages, so it is not counted:
    # the trimmed history alone stays under the history slice.
    assert count_tokens_approximately(trimmed) <= 200
    assert len(trimmed) < len(request.messages)


def test_context_budget_leaves_the_system_message_field_untouched():
    """The system prompt lives on request.system_message, so no trim can cut it."""
    budget = ContextBudget(Budget(history=40, retrieved=500))
    request = _request(_long_conversation(turns=10))
    captured = []

    budget.wrap_model_call(request, lambda r: captured.append(r) or "ok")

    assert captured[0].system_message == request.system_message


def test_select_docs_keeps_the_highest_scored_docs_first():
    docs = [
        {"id": "1", "text": "short", "score": 0.2},
        {"id": "2", "text": "also short", "score": 0.9},
        {"id": "3", "text": "medium relevance", "score": 0.5},
    ]

    kept = select_docs(docs, max_tokens=1000)

    assert [d["id"] for d in kept] == ["2", "3", "1"]


def test_a_worse_article_never_stands_in_for_a_best_one_that_cannot_fit():
    docs = [
        {"id": "small", "text": "brief", "score": 0.1},  # fits on its own
        {"id": "big", "text": "word " * 200, "score": 0.9},  # far over budget
    ]

    assert select_docs(docs, max_tokens=20) == []


def test_select_docs_skips_a_lower_ranked_doc_that_does_not_fit():
    """Only the best article decides. Behind it, one that would blow the slice
    is skipped, and a smaller one further down is still kept."""
    docs = [
        {"id": "best", "text": "brief", "score": 0.9},
        {"id": "big", "text": "word " * 200, "score": 0.5},
        {"id": "small", "text": "short", "score": 0.1},
    ]

    kept = select_docs(docs, max_tokens=20)

    assert [d["id"] for d in kept] == ["best", "small"]


def test_select_docs_on_empty_input_returns_empty():
    assert select_docs([], max_tokens=1000) == []


def test_select_docs_never_exceeds_the_token_budget():
    docs = [
        {"id": str(i), "text": f"document number {i} " * 5, "score": float(i)}
        for i in range(10)
    ]

    kept = select_docs(docs, max_tokens=40)

    total = sum(count_tokens_approximately([HumanMessage(d["text"])]) for d in kept)
    assert total <= 40


def test_the_system_prompt_travels_outside_request_messages_in_a_real_agent():
    """Why ContextBudget passes no `include_system`: inside a real
    `create_agent` run, `request.messages` holds no SystemMessage - the
    prompt rides on `request.system_message` and is prepended only when the
    model is called. So the trim can neither drop it nor count it."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )

    seen = {}

    class Record(AgentMiddleware):
        def wrap_model_call(self, request, handler):
            seen["messages"] = list(request.messages)
            seen["system"] = request.system_message
            return handler(request)

    model = FakeMessagesListChatModel(responses=[AIMessage("done")])
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="You are Atlas.",
        middleware=[ContextBudget(Budget(history=40, retrieved=500)), Record()],
    )
    agent.invoke({"messages": _long_conversation(turns=10) + [HumanMessage("hi")]})

    assert not any(isinstance(m, SystemMessage) for m in seen["messages"])
    assert seen["system"].content == "You are Atlas."
    assert count_tokens_approximately(seen["messages"]) <= 40


def test_context_budget_trims_the_view_under_ainvoke_too():
    """The async twin: under `ainvoke` the model node calls
    `awrap_model_call`. Without it the run raises NotImplementedError; with
    it, the async path gets the same trimmed view as the sync one."""
    import asyncio

    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )

    seen = {}

    class Record(AgentMiddleware):
        async def awrap_model_call(self, request, handler):
            seen["messages"] = list(request.messages)
            return await handler(request)

    model = FakeMessagesListChatModel(responses=[AIMessage("done")])
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="You are Atlas.",
        middleware=[ContextBudget(Budget(history=40, retrieved=500)), Record()],
    )
    history = _long_conversation(turns=10) + [HumanMessage("hi")]

    result = asyncio.run(agent.ainvoke({"messages": history}))

    assert result["messages"][-1].content == "done"
    assert len(seen["messages"]) < len(history)
    assert count_tokens_approximately(seen["messages"]) <= 40
    assert isinstance(seen["messages"][0], HumanMessage)


# --- The newest turn is larger than its slice (v1.3) --------------------------


def _lookup(call_id: str, size: int) -> list:
    """One call and its result, of about `size` tokens."""
    asked = call("search_kb", call_id, query="refund")
    found = ToolMessage("r" * size * 4, tool_call_id=call_id, name="search_kb")
    return [asked, found]


QUESTION = HumanMessage("Can I still return it?")


def test_langchains_trim_can_leave_a_result_without_its_call_or_nothing():
    """Both ways to call `trim_messages` on a turn that doesn't fit."""
    turn = [QUESTION, *_lookup("c1", 100)]
    slice_ = {"max_tokens": 110, "token_counter": count_tokens_approximately}

    assert [m.type for m in trim_messages(turn, **slice_)] == ["tool"]
    assert trim_messages(turn, start_on="human", **slice_) == []


def test_old_results_are_cleared_and_the_question_and_every_call_stay():
    turn = [QUESTION, *_lookup("c1", 200), *_lookup("c2", 200), *_lookup("c3", 100)]
    history = [*_long_conversation(5), *turn]

    view = trim_history(history, max_tokens=430)

    assert view[0] is QUESTION
    assert [m.type for m in view] == ["human", *["ai", "tool"] * 3]
    assert view[2].content == CLEARED and view[2].tool_call_id == "c1"
    assert view[4:] == turn[4:]  # one result was enough
    assert history[-5].content == "r" * 800  # the saved conversation keeps it


def test_only_the_results_of_lookups_are_cleared():
    """A change, a refusal, a failure, and a result shorter than the note all stay."""
    kept = [
        ("set_ticket_status", "Ticket T-1001 is now pending. " * 10, "success"),
        ("set_ticket_status", "Refused: a person has to approve it. " * 10, "error"),
        ("search_kb", "The lookup failed, so nothing was read. " * 10, "error"),
        ("search_kb", "No article found.", "success"),
        ("somebody_elses_tool", "Sent to the customer. " * 10, "success"),
    ]
    turn = [QUESTION]
    for i, (name, text, status) in enumerate(kept):
        done = {"tool_call_id": f"k{i}", "name": name, "status": status}
        turn += [call(name, f"k{i}"), ToolMessage(text, **done)]
    turn += [*_lookup("c1", 2000), *_lookup("c2", 2500)]

    view = trim_history(turn, 4000)

    texts = [m.content for m in view if m.type == "tool"]
    assert texts[:5] == [text for _, text, _ in kept]
    assert texts[5] == CLEARED and view[-1] is turn[-1]


def test_a_long_run_still_knows_that_it_made_a_change():
    @tool
    def set_ticket_status(ticket_id: str, status: str) -> str:
        """Change a ticket's status."""
        return f"Ticket {ticket_id} is now {status}."

    change = call("set_ticket_status", "s", ticket_id="T-1001", status="pending")
    looks = [call("search_kb", f"c{i}", query=str(i)) for i in range(3)]
    model = scripted(change, *looks, "done")
    rules = [ContextBudget(BUDGET)]
    agent = create_agent(model, [search_kb, set_ticket_status], middleware=rules)
    agent.invoke({"messages": [QUESTION]})

    last = [m.content for m in model.seen[-1] if m.type == "tool"]
    assert last[0] == "Ticket T-1001 is now pending."
    assert last[1:3] == [CLEARED, CLEARED] and len(last[3]) == 8000


def test_a_result_that_the_model_has_not_read_is_never_cleared():
    with pytest.raises(DoesNotFit, match="over 200"):
        trim_history([QUESTION, *_lookup("c1", 50), *_lookup("c2", 500)], 200)


def test_a_question_larger_than_its_slice_stops_the_call():
    with pytest.raises(DoesNotFit):
        trim_history([*_long_conversation(5), HumanMessage("x" * 4000)], 200)


def test_the_error_counts_the_summary_too_and_names_the_limit_that_was_set():
    summary = HumanMessage("s" * 2000, additional_kwargs={"lc_source": "summarization"})
    whole = count_tokens_approximately([summary, HumanMessage("x" * 4000)])

    with pytest.raises(DoesNotFit, match=f"is {whole} tokens, over 1000"):
        trim_history([summary, HumanMessage("x" * 4000)], 1000)
    assert trim_history([summary], 1000) == [summary]
    with pytest.raises(DoesNotFit, match="over 100"):  # the summary alone is too large
        trim_history([summary, QUESTION], 100)


def test_what_comes_before_the_first_question_goes_even_when_it_would_fit():
    greeting = AIMessage("Hello! How can I help?")

    assert trim_history([greeting, QUESTION], 1000) == [QUESTION]
    assert trim_history([SystemMessage("Be kind."), QUESTION], 1000) == [QUESTION]


def test_after_such_a_stop_the_next_question_works():
    turn = [QUESTION, *_lookup("c1", 500)]
    then = HumanMessage("Are you there?")

    assert trim_history([*turn, then], 200) == [then]


def test_an_empty_conversation_stays_empty():
    assert trim_history([], 100) == []


@tool
def search_kb(query: str) -> str:
    """Return a long article."""
    return "r" * 8000  # about 2,000 tokens


def test_the_budget_stops_an_agent_whose_newest_result_is_too_large():
    model = scripted(call("search_kb", query="refund"), "done")
    rule = ContextBudget(Budget(history=1000, retrieved=500))
    agent = create_agent(model, [search_kb], middleware=[rule])

    with pytest.raises(DoesNotFit):
        agent.invoke({"messages": [QUESTION]})
    assert len(model.seen) == 1  # the second call was never sent


def test_the_budget_clears_old_results_inside_a_long_run():
    calls = [call("search_kb", f"c{i}", query=str(i)) for i in range(3)]
    model = scripted(*calls, "done")
    agent = create_agent(model, [search_kb], middleware=[ContextBudget(BUDGET)])

    out = agent.invoke({"messages": [QUESTION]})["messages"]

    last = [m.content for m in model.seen[-1] if m.type == "tool"]
    assert last[:2] == [CLEARED, CLEARED] and len(last[2]) == 8000
    assert [len(m.content) for m in out if m.type == "tool"] == [8000] * 3


# --- What LangChain's ready-made rules do ------------------------------------

RULE = "Please never call me. Write to me."


def _chat(rounds: int, size: int = 600) -> list:
    chat = [HumanMessage(RULE)]
    for i in range(rounds):
        chat += [AIMessage(f"a{i} " + "y" * size), HumanMessage(f"q{i} " + "z" * size)]
    return chat


def _summary_rule(model: Scripted, **settings) -> SummarizationMiddleware:
    settings = {"trigger": ("tokens", 4000), **settings}
    return SummarizationMiddleware(model=model, **settings)


def test_a_rule_given_early_never_reaches_the_model_that_writes_the_summary():
    """By default only the last 4,000 tokens of what is cut are summarized."""
    writer, model = scripted("She wants a refund."), scripted("ok")
    saver, config = InMemorySaver(), {"configurable": {"thread_id": "t"}}
    rules = [_summary_rule(writer)]
    agent = create_agent(model, [], middleware=rules, checkpointer=saver)
    agent.invoke({"messages": _chat(30)}, config)

    assert RULE not in str(writer.seen[0])
    assert RULE not in str(model.seen[0])
    assert RULE not in str(agent.get_state(config).values)
    assert any(RULE in str(s.values) for s in agent.get_state_history(config))


def test_the_summary_rule_does_nothing_until_it_is_given_a_trigger():
    assert SummarizationMiddleware(model=scripted()).trigger is None


def test_a_long_run_can_summarize_the_question_that_started_it():
    """Seven steps with three calls each: 28 messages after one question."""
    steps = []
    for i in range(7):
        wants = [{"name": "note", "args": {}, "id": f"{i}-{j}"} for j in range(3)]
        steps.append(AIMessage("", tool_calls=wants))

    @tool
    def note() -> str:
        """Return a note."""
        return "r" * 700

    writer, model = scripted("S"), scripted(*steps, "done")
    agent = create_agent(model, [note], middleware=[_summary_rule(writer)])
    agent.invoke({"messages": [QUESTION]})

    assert QUESTION.content not in str(model.seen[-1])


def test_the_summary_stays_in_view_when_the_recent_messages_fill_the_slice():
    writer, model = scripted("SUMMARY"), scripted("ok")
    rules = [ContextBudget(BUDGET), _summary_rule(writer)]
    agent = create_agent(model, [], middleware=rules)
    agent.invoke({"messages": _chat(30, size=900)})

    [view] = model.seen
    assert "SUMMARY" in view[0].text and view[1].type == "human"
    assert count_tokens_approximately(view) <= BUDGET.history
    # LangChain's own trim cuts the summary first, because it's the oldest message
    plain = trim_messages(
        [view[0], *_chat(30, size=900)[-20:]],
        max_tokens=4000,
        token_counter=count_tokens_approximately,
        start_on="human",
    )
    assert "SUMMARY" not in str(plain)


def test_a_summary_can_repeat_an_address_that_the_mask_missed():
    spelled = "jane at example dot com"
    writer = scripted(f"Reach her at {spelled}.")
    rules = [pii, _summary_rule(writer, trigger=("messages", 3), keep=("messages", 1))]
    agent = create_agent(scripted("ok"), [], middleware=rules)
    said = [HumanMessage(f"I'm {spelled}, or jane@example.com"), AIMessage("Thanks")]
    out = agent.invoke({"messages": [*said, HumanMessage("Hello?")]})["messages"]

    assert spelled in out[0].text and "jane@example.com" not in str(out)


@pytest.mark.parametrize(("lookups", "cleared"), [(1, 0), (3, 0), (4, 1), (5, 2)])
def test_context_editing_keeps_three_results_however_large(lookups, cleared):
    @tool
    def big(n: int) -> str:
        """Return about 50,000 tokens."""
        return "r" * 200_000

    calls = [call("big", f"c{i}", n=i) for i in range(lookups)]
    model = scripted(*calls, "done")
    agent = create_agent(model, [big], middleware=[ContextEditingMiddleware()])
    out = agent.invoke({"messages": [QUESTION]})["messages"]

    last = [m.content for m in model.seen[-1] if m.type == "tool"]
    assert last.count("[cleared]") == cleared
    assert all(len(m.content) == 200_000 for m in out if m.type == "tool")


def test_an_article_that_can_never_fit_is_logged_by_its_id(caplog):
    docs = [{"id": "kb:9", "text": "x" * 12000, "score": 1.0}]

    with caplog.at_level(logging.WARNING, logger="atlas"):
        assert select_docs(docs, BUDGET.retrieved) == []
    assert caplog.messages == ["article kb:9: 3004 tokens, slice 2000"]
