"""Chapter 4: atlas/graph.py - the Chapter 3 whiteboard wired into a real,
compiled StateGraph. Most tests here monkeypatch the helpers so node, edge
and reducer behavior can be exercised in isolation; the two `..._end_to_end`
tests at the foot of the file drive the real seeded knowledge base through
the compiled graph, standing in only for `classify` (the one live model call).

Chapter 6, "Conditional Edges and Dynamic Control Flow", adds the branching
topology: route validation in `triage`, the two conditional routing
functions, the bounded `retrieve` retry, the `escalate` node, and the
`Command`-based `triage_with_command` alternative.

Chapter 7, "Tools, Models, MCP, and create_agent", replaces `classify` with
a real, structured-output version (atlas.triage.classify) that returns a
validated TriageResult instead of a raw string - `triage`/`triage_with_command`
now read `.route` off that object. These tests monkeypatch `classify` with a
small stand-in (`_decision`) that exposes the same `.route` attribute, so the
routing-boundary behavior can still be exercised without a live model call.
`KnowledgeBaseUnavailable` also moves, to atlas.tools.

Chapter 9, "Persistence and Checkpointing", compiles `graph` onto
`InMemorySaver`, which makes `thread_id` required in `config["configurable"]`
on every `invoke` call - the end-to-end tests below that call `graph.invoke`
directly now pass a `config` with a per-test `thread_id` for exactly that
reason (see tests/test_run.py for the checkpointer/thread_id behavior
itself).

Chapter 10, "Durable Execution, Long-Running Workflows, and State
Migration", adds the `refund` node (Atlas's first crossing of the checkpoint
membrane), its `retry_policy` + `error_handler` (`refund_failed`,
compensating by routing to `escalate`), the additive-migration-safe
`refund_already_done` read, and `RETRIEVE_TIMEOUT` (a `TimeoutPolicy`
exercised against `retrieve_async`, since Atlas's compiled topology has no
async node of its own; Chapter 10's own example node, "research", did not
yet exist in this repo - Chapter 17 is what finally adds it, as the mounted
map-reduce subgraph below).

Chapter 11, "Human-in-the-Loop", adds `approval_gate` in front of the
membrane `refund` crosses. `approval_gate`'s own routing logic (approve /
edit / reject / unknown-decision) is tested in isolation below by
monkeypatching `interrupt` - the same style already used for `classify` and
`search_kb` - so these tests exercise the gate's decision logic without a
real suspend/resume round trip. The end-to-end tests further down drive the
REAL `interrupt()`/`Command(resume=...)` cycle through the compiled graph,
proving the suspension is real (the run returns with `result["__interrupt__"]`
set) and that resuming lands exactly where the chapter promises.

Chapter 12, "Context Engineering": `triage` hands `classify` the history
slice (`trim_history` to `BUDGET.history`) while state keeps every turn, and
`retrieve` caps the search results to `BUDGET.retrieved` with `select_docs`
before routing, so an article larger than the slice retries and escalates
instead of reaching `answer`.

Chapter 13, "Short-Term vs Long-Term Memory": `recall` runs before `triage`
and `remember` after `answer`. The node tests below call them directly
against a `Runtime` on `InMemoryStore`; the cross-thread tests drive the
compiled graph through two conversations for one customer and a third for
a different customer whose id shares a prefix (12 vs 123)."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import GetOp, PutOp, SearchOp
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Overwrite

from atlas import effects, graph_approved, graph_refund
from atlas import graph as graph_module
from atlas.breaks import ScriptedModel
from atlas.context import BUDGET, trim_history
from atlas.effects import RefundError
from atlas.graph import (
    ALLOWED_ROUTES,
    MAX_RETRIEVE_ATTEMPTS,
    RETRIEVE_TIMEOUT,
    AtlasState,
    answer,
    approval_gate,
    build_graph,
    derive_sources,
    escalate,
    graph,
    recall,
    refund,
    refund_already_done,
    refund_failed,
    remember,
    research,
    retrieve,
    retrieve_async,
    route_after_retrieve,
    route_from_triage,
    summarize_findings,
    triage,
    triage_with_command,
)
from atlas.memory import profile_ns
from atlas.tools import KnowledgeBaseUnavailable


def _state(**overrides) -> AtlasState:
    base: AtlasState = {
        "messages": [],
        "ticket": None,
        "retrieved": [],
        "route": "",
        "retrieve_attempts": 0,
        "error": None,
        "refund_done": False,
    }
    base.update(overrides)
    return base


# Three different searches (Chapter 6): as asked, its main word, and, because one
# main word says little, the main words of both messages.
FOLLOW_UP = [
    {"role": "user", "content": "Hello there, Atlas"},
    {"role": "user", "content": "Do you have submarines?"},
]


def _decision(route: str):
    """Stand-in for a validated TriageResult - just enough shape (`.route`)
    for `triage`/`triage_with_command` to read, without going through the
    real Pydantic-validated agent or a live model call."""
    return SimpleNamespace(route=route)


def test_triage_calls_classify_and_wraps_its_result_in_a_delta(monkeypatch):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )

    delta = triage(_state(messages=["hi"]))

    assert delta == {
        "route": "retrieve",
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),
        "approval": None,
        "refund_done": False,
    }


def test_triage_falls_back_to_escalate_when_the_model_proposes_an_off_menu_route(
    monkeypatch,
):
    """The routing boundary still holds as defense in depth even though a
    real TriageResult's `.route` is already Pydantic-constrained to the
    three legal values: an off-menu value on the object still collapses to
    the safe default rather than becoming an invalid transition."""
    for proposed in ("lookup_order", "", "RETRIEVE ", "Let me check on that."):
        monkeypatch.setattr(
            graph_module, "classify", lambda messages, p=proposed: _decision(p)
        )

        delta = triage(_state(messages=["hi"]))

        assert delta["route"] == "escalate"


def test_triage_never_proposes_a_route_outside_the_allowed_set(monkeypatch):
    for allowed in ALLOWED_ROUTES:
        monkeypatch.setattr(
            graph_module, "classify", lambda messages, a=allowed: _decision(a)
        )

        delta = triage(_state(messages=["hi"]))

        assert delta["route"] == allowed


def test_triage_with_command_updates_state_and_names_the_next_node_together(
    monkeypatch,
):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )

    result = triage_with_command(_state(messages=["hi"]))

    assert isinstance(result, Command)
    assert result.update == {
        "route": "retrieve",
        "retrieve_attempts": 0,
        "error": None,
        "retrieved": Overwrite([]),
        "approval": None,
        "refund_done": False,
    }
    assert result.goto == "retrieve"


def test_triage_with_command_also_falls_back_to_escalate_on_an_off_menu_route(
    monkeypatch,
):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("lookup_order")
    )

    result = triage_with_command(_state(messages=["hi"]))

    assert result.update["route"] == "escalate"
    assert result.goto == "escalate"


def test_route_from_triage_reads_the_route_key_and_decides_nothing_else():
    for route in ALLOWED_ROUTES:
        assert route_from_triage(_state(route=route, ticket={"id": "T-1"})) == route


def test_route_after_retrieve_answers_once_results_come_back():
    state = _state(retrieved=["hit-1"], retrieve_attempts=1)

    assert route_after_retrieve(state) == "answer"


def test_route_after_retrieve_retries_while_under_the_cap():
    messages = [HumanMessage(m["content"]) for m in FOLLOW_UP]
    state = _state(messages=messages, retrieve_attempts=MAX_RETRIEVE_ATTEMPTS - 1)

    assert route_after_retrieve(state) == "retrieve"


def test_route_after_retrieve_escalates_once_the_cap_is_reached():
    """The bounded retry's exit: this is what stands between a stuck
    retrieval loop and a GraphRecursionError."""
    state = _state(retrieved=[], retrieve_attempts=MAX_RETRIEVE_ATTEMPTS)

    assert route_after_retrieve(state) == "escalate"


def test_route_after_retrieve_escalates_on_a_recorded_error_even_with_attempts_left():
    state = _state(retrieved=[], retrieve_attempts=1, error="knowledge base is down")

    assert route_after_retrieve(state) == "escalate"


def test_escalate_returns_a_delta_only_and_does_not_touch_the_input_state():
    state = _state(ticket=None, messages=[HumanMessage("hi")])

    delta = escalate(state)

    assert delta["ticket"]["status"] == "escalated"
    assert [m.text for m in delta["messages"]] == ["I'm passing you to a person."]
    assert state["ticket"] is None


def test_retrieve_calls_search_kb_and_wraps_its_result_in_a_delta(monkeypatch):
    hit = {"id": "kb:1", "text": "Refunds take 5 days.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])

    delta = retrieve(_state(messages=["hi"]))

    assert delta == {"retrieved": [hit], "retrieve_attempts": 1}


def test_retrieve_increments_the_attempt_counter_on_every_call(monkeypatch):
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [])

    delta = retrieve(_state(messages=["hi"], retrieve_attempts=2))

    assert delta == {"retrieved": [], "retrieve_attempts": 3}


def test_retrieve_records_a_knowledge_base_failure_instead_of_crashing(monkeypatch):
    def _boom(messages):
        raise KnowledgeBaseUnavailable("knowledge base is down")

    monkeypatch.setattr(graph_module, "search_kb", _boom)

    delta = retrieve(_state(messages=["hi"]))

    assert delta == {"error": "knowledge base is down"}


def test_answer_calls_compose_answer_and_wraps_its_result_in_a_delta(monkeypatch):
    monkeypatch.setattr(
        graph_module, "compose_answer", lambda messages, retrieved, **_: "reply"
    )
    hit = {"id": "kb:1", "text": "Refunds take 5 days.", "score": 1.0}

    delta = answer(_state(messages=["hi"], retrieved=[hit]))

    # Wrapped in an AIMessage: add_messages would coerce a bare str into a
    # HumanMessage and file Atlas's answer as a user turn.
    [message] = delta["messages"]
    assert isinstance(message, AIMessage)
    assert message.content == "reply"


def test_retrieve_enforces_the_retrieved_slice_with_select_docs(monkeypatch):
    """Chapter 12: the retrieved slice is enforced in `retrieve`, before
    routing. Three documents of about 1,500 tokens each against
    BUDGET.retrieved (2,000): only the highest-scored one fits, so it is the
    only one written to `retrieved` - whatever order the search returned."""
    big = "x" * 6000  # about 1,500 tokens at four characters per token
    docs = [
        {"id": "low", "text": big, "score": 0.2},
        {"id": "best", "text": big, "score": 0.9},
        {"id": "mid", "text": big, "score": 0.5},
    ]
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: docs)
    assert BUDGET.retrieved == 2000

    delta = retrieve(_state(messages=["hi"]))

    assert [d["id"] for d in delta["retrieved"]] == ["best"]


def test_answer_composes_from_retrieved_as_retrieve_left_it(monkeypatch):
    """`answer` no longer re-caps: `retrieve` already did, so the documents
    in state are the ones the reply uses."""
    seen = {}

    def fake_compose(messages, retrieved, profile=None):
        seen["docs"] = retrieved
        return "reply"

    monkeypatch.setattr(graph_module, "compose_answer", fake_compose)
    hit = {"id": "kb:1", "text": "Refunds take 5 days.", "score": 1.0}

    answer(_state(messages=["hi"], retrieved=[hit]))

    assert seen["docs"] == [hit]


def test_an_article_larger_than_the_slice_retries_then_escalates(monkeypatch):
    """Chapter 12: a single article bigger than the whole retrieved slice
    is dropped by `select_docs` in `retrieve`, so the list
    `route_after_retrieve` reads is empty. That is Chapter 6's "nothing
    usable" path: retry up to the cap, then escalate. The run never reaches
    `answer`, so the customer never gets a reply that found nothing, nor one
    from the worse article that would have fit."""
    huge = {"id": "kb:huge", "text": "x" * 12000, "score": 1.0}  # ~3,000 tokens
    worse = {"id": "kb:worse", "text": "Close, but no.", "score": 0.2}
    calls: list[str] = []

    def _huge_kb(messages):
        calls.append("search")
        return [worse, huge]

    def _no_answer(*args, **kwargs):
        raise AssertionError("answer must not compose a reply")

    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    monkeypatch.setattr(graph_module, "search_kb", _huge_kb)
    monkeypatch.setattr(graph_module, "compose_answer", _no_answer)
    config = {"configurable": {"thread_id": "test-thread-oversized-article"}}

    result = graph.invoke({"messages": FOLLOW_UP}, config)

    assert len(calls) == MAX_RETRIEVE_ATTEMPTS  # the first try plus two retries
    assert result["retrieved"] == []
    assert result["ticket"]["status"] == "escalated"
    said = [m.text for m in result["messages"] if isinstance(m, AIMessage)]
    assert said == ["I'm passing you to a person."]


def test_a_message_larger_than_the_slice_is_passed_to_a_person(monkeypatch):
    """Chapter 12: `trim_history` stops the call, and `hand_over` answers."""

    def classify(messages):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(graph_module, "classify", classify)
    config = {"configurable": {"thread_id": "test-thread-giant-message"}}

    result = graph.invoke({"messages": [HumanMessage("x" * 20_000)]}, config)

    assert result["messages"][-1].text == (
        "Sorry, I can't answer that right now, so I'm passing you to a person."
    )
    assert result["ticket"]["status"] == "escalated"


def test_triage_hands_classify_the_history_slice_and_state_keeps_every_turn(
    monkeypatch,
):
    """Chapter 12: the graph's own model call is bounded. A thread far
    longer than BUDGET.history reaches `classify` trimmed to the slice,
    starting on a human turn, and ending on the newest question; the stored
    history is untouched."""
    from langchain_core.messages.utils import count_tokens_approximately

    seen = {}

    def fake_classify(messages):
        seen["messages"] = messages
        return _decision("answer")

    monkeypatch.setattr(graph_module, "classify", fake_classify)
    monkeypatch.setattr(
        graph_module, "compose_answer", lambda messages, retrieved, **_: "reply"
    )
    history = []
    for i in range(60):  # about 6,600 tokens, well past the 4,000 slice
        history.append(HumanMessage(f"question {i} " + "about my order " * 25))
        history.append(AIMessage(f"answer {i} " + "about your order " * 25))
    config = {"configurable": {"thread_id": "test-thread-triage-budget"}}
    graph.update_state(config, {"messages": history}, as_node="remember")

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "so will I be charged?"}]}, config
    )

    seen_messages = seen["messages"]
    assert count_tokens_approximately(history) > BUDGET.history
    assert count_tokens_approximately(seen_messages) <= BUDGET.history
    assert len(seen_messages) < len(history)
    assert seen_messages[0].type == "human"
    assert seen_messages[-1].content == "so will I be charged?"
    # state keeps it all: 120 stored turns + the question + the reply
    assert len(result["messages"]) == len(history) + 2


def test_retrieve_async_offloads_the_blocking_call_via_asyncio_to_thread(monkeypatch):
    """The asyncio.to_thread version from Chapter 4's code section -
    the offload happens off the event loop but the returned delta is
    identical in shape to the plain-def retrieve()."""
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: ["hit-1"])

    delta = asyncio.run(retrieve_async(_state(messages=["hi"])))

    assert delta == {"retrieved": ["hit-1"]}


def _conversation(question: str, reply: str = "Here is what to try.") -> list:
    return [HumanMessage(question), AIMessage(reply)]


def test_remember_persists_the_tickets_issue_to_the_customers_profile():
    """Chapter 13: `remember` writes through `runtime.store`, not through
    the checkpointer, under the profile's `last_issue` key."""
    store = InMemoryStore()
    runtime = Runtime(store=store)
    state = _state(
        messages=_conversation("My integration keeps failing."),
        ticket={"id": "T-1001", "customer_id": "cust-1"},
    )

    delta = remember(state, runtime)

    assert delta == {}  # no state channel changes - the store, not state, holds it
    item = store.get(profile_ns("cust-1"), "last_issue")
    assert item.value == {"value": "My integration keeps failing.", "ticket": "T-1001"}


def test_recall_loads_a_remembered_issue_into_customer_profile():
    """Exercise 1: write in one thread, read back on what is logically a new
    one - `recall` never touches thread_id, only the customer's namespace."""
    store = InMemoryStore()
    runtime = Runtime(store=store)
    first = _state(
        messages=_conversation("My integration keeps failing."),
        ticket={"id": "T-1001", "customer_id": "cust-1"},
    )
    remember(first, runtime)
    second = _state(
        messages=[HumanMessage("It's happening again.")],
        ticket={"id": "T-1002", "customer_id": "cust-1"},
    )

    delta = recall(second, runtime)

    expected = {"last_issue": "My integration keeps failing."}
    assert delta == {"customer_profile": expected}


def test_recall_returns_an_empty_profile_for_a_customer_never_seen():
    store = InMemoryStore()
    runtime = Runtime(store=store)
    state = _state(
        messages=[HumanMessage("hi")],
        ticket={"id": "T-2002", "customer_id": "cust-never-seen"},
    )

    assert recall(state, runtime) == {"customer_profile": {}}


def test_recall_and_remember_skip_a_ticket_with_no_customer():
    """Chapter 9's two-turn example sends no ticket at all, and Chapter 10's
    refund tests send one without a customer: both must still run."""
    runtime = Runtime(store=InMemoryStore())
    no_ticket = _state(messages=_conversation("hi"))
    no_customer = _state(messages=_conversation("hi"), ticket={"id": "T-1"})

    for state in (no_ticket, no_customer):
        assert recall(state, runtime) == {"customer_profile": {}}
        assert remember(state, runtime) == {}


def test_recall_never_returns_a_different_customers_memory():
    """Exercise 2's isolation claim, from the node side: two customers'
    facts never cross, because the namespace is keyed by customer_id."""
    store = InMemoryStore()
    runtime = Runtime(store=store)
    remember(
        _state(
            messages=_conversation("billing question"),
            ticket={"id": "T-1", "customer_id": "cust-a"},
        ),
        runtime,
    )

    delta = recall(
        _state(
            messages=[HumanMessage("hi")],
            ticket={"id": "T-2", "customer_id": "cust-b"},
        ),
        runtime,
    )

    assert delta == {"customer_profile": {}}  # cust-b has no memory of its own


def _customer(question: str, ticket_id: str, route: str = "retrieve") -> AtlasState:
    ticket = {"id": ticket_id, "customer_id": "C-1"}
    return _state(messages=[HumanMessage(question)], ticket=ticket, route=route)


def _last_issue(store: InMemoryStore) -> str | None:
    item = store.get(profile_ns("C-1"), "last_issue")
    return item.value["value"] if item else None


def test_a_thank_you_is_not_an_issue():
    """Until v1.3, "Thanks, that's all" replaced the issue it was thanking for."""
    runtime = Runtime(store=InMemoryStore())
    remember(_customer("My sync fails.", "T-1"), runtime)

    remember(_customer("Thanks, that's all", "T-1", route="answer"), runtime)
    remember(_customer("Thanks, that's all", "T-2", route="answer"), runtime)

    assert _last_issue(runtime.store) == "My sync fails."


def test_a_follow_up_does_not_replace_the_question_that_opened_the_ticket():
    runtime = Runtime(store=InMemoryStore())
    remember(_customer("My sync fails.", "T-1"), runtime)

    remember(_customer("What about the other one?", "T-1"), runtime)
    assert _last_issue(runtime.store) == "My sync fails."

    remember(_customer("Where is my invoice?", "T-2"), runtime)
    assert _last_issue(runtime.store) == "Where is my invoice?"


def test_what_is_stored_is_masked_and_short():
    runtime = Runtime(store=InMemoryStore())
    remember(_customer("I'm ana@example.com. " + "x" * 5_000, "T-1"), runtime)

    kept = _last_issue(runtime.store)
    assert kept.startswith("I'm [REDACTED_EMAIL]")  # the pattern takes the period
    assert len(kept) == 200


def test_an_old_issue_is_not_brought_up_again():
    runtime = Runtime(store=InMemoryStore())
    remember(_customer("My sync fails.", "T-1"), runtime)
    item = runtime.store._data[profile_ns("C-1")]["last_issue"]
    item.updated_at = datetime.now(UTC) - timedelta(days=31)

    assert recall(_customer("Hello again", "T-2"), runtime) == {"customer_profile": {}}
    assert _last_issue(runtime.store) == "My sync fails."  # hidden, and not deleted


def test_a_contact_wish_is_kept_until_the_customer_changes_it():
    """Chapter 12: a wish that no summary can lose. It's stored as it arrives, so it
    holds even when the ticket goes to a person and `remember` never runs."""
    runtime = Runtime(store=InMemoryStore())
    said = "Never call me. My sync fails."
    assert recall(_customer(said, "T-1"), runtime) == {
        "customer_profile": {"contact_call": "Never call me"}
    }

    later = recall(_customer("Where is my order?", "T-2"), runtime)
    assert later == {"customer_profile": {"contact_call": "Never call me"}}

    changed = recall(_customer("You can call me again.", "T-3"), runtime)
    assert changed == {"customer_profile": {"contact_call": "You can call me again"}}


def test_a_wish_survives_an_escalated_ticket_and_reaches_the_next_one(monkeypatch):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("escalate")
    )
    g = build_graph()
    say = "Don\u2019t phone me, I work nights. I want a person."
    g.invoke(_ticket_input(say, "T-1", "C-1"), {"configurable": {"thread_id": "w1"}})
    second = g.invoke(
        _ticket_input("Any news?", "T-2", "C-1"), {"configurable": {"thread_id": "w2"}}
    )

    kept = {"contact_call": "Don\u2019t phone me"}
    assert second["customer_profile"] == kept


UNKNOWN = "A wish couldn't be saved or loaded. Ask first."


class BrokenStore(InMemoryStore):
    """Refuses the kinds of request it's told to: every one, unless you say."""

    def __init__(self, *refused: type):
        super().__init__()
        self.refused = refused or (PutOp, GetOp, SearchOp)

    def batch(self, ops):
        ops = list(ops)
        if any(isinstance(op, self.refused) for op in ops):
            raise ConnectionError("the store is down")
        return super().batch(ops)


def test_a_store_that_is_down_costs_the_memory_and_not_the_answer(monkeypatch, caplog):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    hit = {"id": "kb:1", "text": "Re-run the sync.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])

    for store in (BrokenStore(), None):  # None: compiled without a store at all
        g = graph_module.builder.compile(store=store)
        result = g.invoke(_ticket_input("My sync fails.", "T-1", "C-1"))
        assert result["messages"][-1].content.startswith("Re-run the sync.")
        assert result["customer_profile"] == {"contact_unknown": UNKNOWN}
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == [
        "load_wishes failed",
        "load_notes failed",
        "remember failed",
    ] * 2


def _profile(store: InMemoryStore, said: str) -> dict:
    return recall(_customer(said, "T-2"), Runtime(store=store))["customer_profile"]


def test_a_failed_search_does_not_hide_a_wish():
    store = BrokenStore(SearchOp)
    store.put(profile_ns("C-1"), "contact_call", {"value": "Never call me"})
    assert _profile(store, "Hello") == {"contact_call": "Never call me"}


def test_a_failed_write_keeps_the_new_wish_for_this_run_and_loads_the_old_one():
    store = BrokenStore()
    store.refused = ()
    store.put(profile_ns("C-1"), "contact_text", {"value": "Don't text me"})
    store.refused = (PutOp,)
    assert _profile(store, "Never call me.") == {
        "contact_text": "Don't text me",
        "contact_call": "Never call me",
        "contact_unknown": UNKNOWN,
    }


def test_every_new_message_is_searched_for_a_wish_and_no_answered_one():
    store = InMemoryStore()
    say = [HumanMessage("Never text me."), AIMessage("Fine."), HumanMessage("Hi!")]
    say += [HumanMessage("Never call me."), HumanMessage("My sync fails.")]
    state = _state(messages=say, ticket={"id": "T-1", "customer_id": "C-1"})
    recall(state, Runtime(store=store))
    kept = [i.key for i in store.search(profile_ns("C-1"))]
    assert kept == ["contact_call"]


def test_one_customers_notes_never_stay_for_the_next_one(monkeypatch):
    """One conversation that changes hands while the store is down, and then has
    no customer at all."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("escalate")
    )
    store = BrokenStore()
    store.refused = ()
    g = graph_module.builder.compile(store=store, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "shared"}}
    first = g.invoke(_ticket_input("Never call me.", "T-1", "C-1"), config)
    assert first["customer_profile"] == {"contact_call": "Never call me"}

    store.refused = (PutOp, GetOp, SearchOp)
    second = g.invoke(_ticket_input("Hello", "T-2", "C-2"), config)
    assert second["customer_profile"] == {"contact_unknown": UNKNOWN}
    third = {"messages": [HumanMessage("Hi")], "ticket": {"id": "T-3"}}
    assert g.invoke(third, config)["customer_profile"] == {}


def test_a_follow_up_does_not_quote_its_own_ticket(monkeypatch):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    hit = {"id": "kb:1", "text": "Re-run the sync.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])
    g = build_graph()
    config = {"configurable": {"thread_id": "same"}}
    g.invoke(_ticket_input("My sync fails.", "T-1", "C-1"), config)
    again = g.invoke(_ticket_input("And the other one?", "T-1", "C-1"), config)
    assert again["messages"][-1].content.startswith("Re-run the sync.")

    other = {"configurable": {"thread_id": "other"}}
    later = g.invoke(_ticket_input("Hello", "T-2", "C-1"), other)
    assert "My sync fails." in later["messages"][-1].content


def test_whoever_names_a_customer_gets_that_customers_last_issue(monkeypatch):
    """What this chapter does NOT close. The ID comes from the ticket, so a caller
    that may write any ticket reads any profile. Chapter 23 owes the check."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    hit = {"id": "kb:1", "text": "Re-run the sync.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])
    g = build_graph()
    g.invoke(
        _ticket_input("My card was stolen.", "T-1", "C-1"),
        {"configurable": {"thread_id": "ana"}},
    )

    stranger = g.invoke(
        _ticket_input("Hello?", "T-9", "C-1"), {"configurable": {"thread_id": "ben"}}
    )

    assert "My card was stolen." in stranger["messages"][-1].content


def _ticket_input(question: str, ticket_id: str, customer_id: str) -> dict:
    """atlas/run.py's `inputs` shape: the message plus a ticket that names
    its customer."""
    return {
        "messages": [{"role": "user", "content": question}],
        "ticket": {"id": ticket_id, "amount": 49.0, "customer_id": customer_id},
    }


def test_a_second_conversation_sees_the_first_and_another_customer_does_not(
    monkeypatch,
):
    """Gate decision 2, end to end through the compiled graph: conversation
    one (thread t1) for customer 12 is answered and remembered; conversation
    two (thread t2, a fresh checkpoint lineage) for the same customer starts
    with that issue in `customer_profile`; conversation three for customer
    123 - an id that shares customer 12's text prefix - starts with an empty
    profile. Only `classify` (the live model call) and the KB are stubbed."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    hit = {"id": "kb:sync", "text": "Re-run the sync from Settings.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])
    g = build_graph()

    first = g.invoke(
        _ticket_input("My integration keeps failing.", "T-1", "12"),
        {"configurable": {"thread_id": "t1"}},
    )
    second = g.invoke(
        _ticket_input("It's happening again.", "T-2", "12"),
        {"configurable": {"thread_id": "t2"}},
    )
    third = g.invoke(
        _ticket_input("My integration keeps failing.", "T-3", "123"),
        {"configurable": {"thread_id": "t3"}},
    )

    assert first["customer_profile"] == {}  # nothing known yet
    assert second["customer_profile"] == {
        "last_issue": "My integration keeps failing."
    }
    # ...and the answer node reads it: the composed reply names the last issue.
    assert not first["messages"][-1].content.startswith("Following up")
    assert second["messages"][-1].content.startswith(
        'Following up on your last ticket ("My integration keeps failing."). '
    )
    assert not third["messages"][-1].content.startswith("Following up")
    assert len(second["messages"]) == 2  # a new thread: no history carried over
    assert third["customer_profile"] == {}  # customer 123 sees nothing of 12's
    assert g.store.get(profile_ns("12"), "last_issue").value["ticket"] == "T-2"


def test_recall_runs_before_triage_and_remember_after_answer(monkeypatch):
    """The two placements, read off the compiled run: the stream's node order
    for one answered turn is recall, triage, retrieve, answer, remember."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    hit = {"id": "kb:1", "text": "Try again.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])
    g = build_graph()

    order = [
        name
        for chunk in g.stream(
            _ticket_input("Where is my order?", "T-9", "C-1"),
            {"configurable": {"thread_id": "t-order"}},
            stream_mode="updates",
        )
        for name in chunk
    ]

    assert order == ["recall", "triage", "retrieve", "answer", "remember"]


def test_graph_compiles_with_the_chapter_3_branching_topology():
    """Chapter 6 replaces the linear chain with triage/retrieve/answer/
    escalate joined by conditional edges. Chapter 10 adds `refund` - the
    checkpoint-membrane crossing - and its `error_handler` shows up as an
    internal `__error_handler__refund` pseudo-node, filtered out here the
    same way `__start__`/`__end__` are. Chapter 11 adds `approval_gate`,
    sitting in front of `refund`. Chapter 13 adds `recall` (START -> recall
    -> triage) and `remember` (answer -> remember -> END). Chapter 17 adds no
    node: research stays its own compiled graph, since no triage route
    leads to it."""
    node_names = {
        name for name in graph.get_graph().nodes if not name.startswith("__")
    }

    assert node_names == {
        "triage",
        "retrieve",
        "answer",
        "escalate",
        "approval_gate",
        "refund",
        "recall",
        "remember",
    }


def test_messages_channel_accumulates_via_add_messages_instead_of_clobbering(
    monkeypatch,
):
    """The point of Annotated[list, add_messages]: the reply the answer node
    returns is APPENDED to the conversation, not swapped in for it. Routing
    straight to "answer" also proves triage's conditional edge can bypass
    retrieve entirely, and that the reply doesn't then claim a failed search."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("answer")
    )
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [])

    config = {"configurable": {"thread_id": "test-thread-messages-accumulate"}}
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "refund?"}]}, config
    )

    assert len(result["messages"]) == 2
    assert result["messages"][0].content == "refund?"
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == "Glad to help. Anything else?"


def test_a_query_that_keeps_coming_back_empty_retries_then_escalates_gracefully(
    monkeypatch,
):
    """The chapter's central claim, exercised end to end: an empty
    retrieval runs retrieve exactly MAX_RETRIEVE_ATTEMPTS times (the first
    attempt plus two retries) and then escalates - it never raises
    GraphRecursionError."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [])

    config = {"configurable": {"thread_id": "test-thread-retry-then-escalate"}}
    result = graph.invoke({"messages": FOLLOW_UP}, config)

    assert result["retrieve_attempts"] == MAX_RETRIEVE_ATTEMPTS
    assert result["ticket"]["status"] == "escalated"


def test_triage_resets_the_loop_guard_for_every_new_question(monkeypatch):
    """Chapter 6, "The bounded retry": triage starts each question with a
    fresh guard, whatever the previous question left in state."""
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    stale = _state(
        messages=["hi"],
        retrieve_attempts=MAX_RETRIEVE_ATTEMPTS,
        error="knowledge base is down",
    )

    delta = triage(stale)

    assert delta["retrieve_attempts"] == 0
    assert delta["error"] is None
    # retrieved has a reducer, so only an Overwrite can clear it
    assert delta["retrieved"] == Overwrite([])


def test_a_second_question_on_the_same_thread_gets_its_own_retries(monkeypatch):
    """The per-question cap survives a checkpointer. `graph` is compiled on
    an InMemorySaver, so the second invoke on one thread_id starts from the
    first question's saved state. Without triage's reset it would start at
    retrieve_attempts == MAX_RETRIEVE_ATTEMPTS, run retrieve once, and
    escalate with no retry."""
    calls: list[str] = []

    def _empty_kb(messages):
        calls.append("search")
        return []

    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    monkeypatch.setattr(graph_module, "search_kb", _empty_kb)
    config = {"configurable": {"thread_id": "test-thread-guard-per-question"}}

    for _ in range(2):
        calls.clear()
        result = graph.invoke({"messages": FOLLOW_UP}, config)

        assert len(calls) == MAX_RETRIEVE_ATTEMPTS
        assert result["retrieve_attempts"] == MAX_RETRIEVE_ATTEMPTS
        assert result["ticket"]["status"] == "escalated"


def test_a_recorded_failure_does_not_escalate_the_next_question(monkeypatch):
    """A stale `error` from one question must not escalate the next one on
    the same thread: triage clears it, so the second question reaches the
    (now healthy) knowledge base and answers."""
    def _boom(messages):
        raise KnowledgeBaseUnavailable("knowledge base is down")

    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    monkeypatch.setattr(
        graph_module, "compose_answer", lambda messages, retrieved, **_: "the answer"
    )
    config = {"configurable": {"thread_id": "test-thread-stale-error"}}

    monkeypatch.setattr(graph_module, "search_kb", _boom)
    first = graph.invoke({"messages": [{"role": "user", "content": "q1"}]}, config)
    assert first["error"] == "knowledge base is down"

    hit = {"id": "doc-1", "text": "Refunds within 30 days.", "score": 1.0}
    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [hit])
    second = graph.invoke({"messages": [{"role": "user", "content": "q2"}]}, config)

    assert second["error"] is None
    assert second["messages"][-1].content == "the answer"


def test_a_second_question_on_the_same_thread_starts_with_no_documents(
    monkeypatch,
):
    """Without triage's Overwrite([]), dedup_by_id would merge the second
    question's empty search into the first question's documents, and
    route_after_retrieve would "answer" the second question from them."""
    doc = {"id": "kb-1", "text": "Refunds within 30 days.", "score": 1.0}
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    monkeypatch.setattr(
        graph_module, "compose_answer", lambda messages, retrieved, **_: "the answer"
    )
    config = {"configurable": {"thread_id": "test-thread-retrieved-reset"}}

    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [doc])
    first = graph.invoke({"messages": [{"role": "user", "content": "q1"}]}, config)
    assert first["retrieved"] == [doc]

    monkeypatch.setattr(graph_module, "search_kb", lambda messages: [])
    second = graph.invoke({"messages": [{"role": "user", "content": "q2"}]}, config)

    assert second["retrieved"] == []
    assert second["ticket"]["status"] == "escalated"


def test_the_retrieved_reset_keeps_dedup_within_a_question(monkeypatch):
    """The reset clears `retrieved` once, at triage; everything after it in
    the same question still merges through dedup_by_id - a two-branch
    fan-in in one superstep plus a later pass - on every question of a
    checkpointed thread."""
    doc_a = {"id": "a", "text": "A", "score": 1.0}
    doc_b = {"id": "b", "text": "B", "score": 1.0}
    doc_c = {"id": "c", "text": "C", "score": 1.0}
    seen_at_fan_out: list[list[str]] = []

    def branch_a(state: AtlasState) -> dict:
        seen_at_fan_out.append([d["id"] for d in state["retrieved"]])
        return {"retrieved": [doc_a, doc_b]}

    def branch_b(state: AtlasState) -> dict:
        return {"retrieved": [doc_b, doc_c]}

    def later_pass(state: AtlasState) -> dict:
        return {"retrieved": [doc_a, doc_c]}

    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    b = StateGraph(AtlasState)
    b.add_node("triage", triage)  # the real node: route plus the resets
    b.add_node("branch_a", branch_a)
    b.add_node("branch_b", branch_b)
    b.add_node("later_pass", later_pass)
    b.add_edge(START, "triage")
    b.add_edge("triage", "branch_a")
    b.add_edge("triage", "branch_b")
    b.add_edge(["branch_a", "branch_b"], "later_pass")
    b.add_edge("later_pass", END)
    mini = b.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-thread-dedup-within"}}

    for question in ("q1", "q2"):
        result = mini.invoke(
            {"messages": [{"role": "user", "content": question}]}, config
        )
        assert seen_at_fan_out[-1] == []
        assert [d["id"] for d in result["retrieved"]] == ["a", "b", "c"]


def test_a_failing_knowledge_base_routes_to_escalate_instead_of_a_fake_answer(
    monkeypatch,
):
    def _boom(messages):
        raise KnowledgeBaseUnavailable("knowledge base is down")

    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("retrieve")
    )
    monkeypatch.setattr(graph_module, "search_kb", _boom)

    config = {"configurable": {"thread_id": "test-thread-kb-failure"}}
    result = graph.invoke({"messages": [{"role": "user", "content": "hi"}]}, config)

    assert result["error"] == "knowledge base is down"
    assert result["ticket"]["status"] == "escalated"


def test_an_off_menu_triage_route_escalates_without_ever_reaching_a_bad_node(
    monkeypatch,
):
    monkeypatch.setattr(
        graph_module, "classify", lambda messages: _decision("lookup_order")
    )

    config = {"configurable": {"thread_id": "test-thread-off-menu-route"}}
    result = graph.invoke({"messages": [{"role": "user", "content": "hi"}]}, config)

    assert result["route"] == "escalate"
    assert result["ticket"]["status"] == "escalated"


def test_retry_policy_is_attached_to_the_retrieve_node():
    """First look at durable execution (Chapter 10): retrieve carries a
    RetryPolicy so a transient failure re-runs the node instead of failing
    the whole run. Chapter 4 warns against the narrowed
    retry_on=(ConnectionError,), so the policy keeps the default predicate."""
    from langgraph.types import default_retry_on

    pregel_node = graph.nodes["retrieve"]

    assert pregel_node.retry_policy is not None
    assert pregel_node.retry_policy[0].max_attempts == 3
    assert pregel_node.retry_policy[0].retry_on is default_retry_on


# --- Chapter 10: durable execution, the checkpoint membrane, refund -------


def test_refund_already_done_reads_with_a_default_for_pre_chapter_10_checkpoints():
    """"State migration without downtime": a checkpoint written before this
    chapter has no `refund_done` key at all - `.get` with a default reads it
    as False instead of raising KeyError."""
    old_checkpoint_values = {
        "messages": [],
        "ticket": None,
        "route": "",
        "retrieve_attempts": 0,
        "error": None,
        # no "refund_done" key - this is what an old checkpoint looks like.
    }

    assert refund_already_done(old_checkpoint_values) is False


def test_refund_already_done_reads_true_once_the_refund_node_has_run():
    assert refund_already_done(_state(refund_done=True)) is True


def test_refund_computes_a_stable_key_and_returns_a_message_plus_refund_done(
    monkeypatch,
):
    """The node names the job after the ticket, calls the idempotent operation,
    and records `refund_done` in state so the rest of the graph can see the
    membrane was crossed."""
    seen_keys = []

    def _fake_charge(key, ticket_id, amount):
        seen_keys.append((key, ticket_id, amount))
        return f"Refund issued for {ticket_id}."

    monkeypatch.setattr(graph_module, "charge_refund", _fake_charge)

    state = _state(ticket={"id": "T-1001", "amount": 49.0})

    delta = refund(state)

    assert seen_keys == [("refund:T-1001", "T-1001", 49.0)]
    assert delta["refund_done"] is True
    assert isinstance(delta["messages"][0], AIMessage)
    assert delta["messages"][0].content == "Refund issued for T-1001."


def test_refund_recomputes_the_same_key_across_two_calls_for_one_ticket(
    monkeypatch,
):
    """The whole point of a stable key: a retry or a resume recomputes it
    identically, so the SAME key reaches charge_refund both times - the
    provider-side dedup (tested in tests/test_effects.py) is what actually
    stops the double charge."""
    seen_keys = []
    monkeypatch.setattr(
        graph_module,
        "charge_refund",
        lambda key, ticket_id, amount: seen_keys.append(key) or "ok",
    )

    state = _state(ticket={"id": "T-1001", "amount": 49.0})

    refund(state)
    refund(state)  # simulates a retry/resume of the same logical step

    assert seen_keys == [seen_keys[0], seen_keys[0]]


def test_refund_failed_compensates_by_recording_the_error_and_routing_to_escalate():
    """"When the side effect fails: compensation" - error_handler runs after
    retries are exhausted and returns a Command that both updates state and
    routes, in one move."""
    result = refund_failed(_state())

    assert isinstance(result, Command)
    assert result.update["error"] == "refund not confirmed; needs manual review"
    assert "a person will check it" in result.update["messages"][0].content
    assert result.goto == "escalate"


def test_refund_node_carries_a_retry_policy_targeting_refund_error_and_an_error_handler():
    """Chapter 4 forbade retry_policy on side-effecting nodes; Chapter 10
    earns it back because refund is now idempotent. error_handler is the
    compensation hook that runs once the retry policy gives up."""
    pregel_node = graph.nodes["refund"]

    assert pregel_node.retry_policy is not None
    assert pregel_node.retry_policy[0].max_attempts == 3
    assert pregel_node.retry_policy[0].retry_on == (RefundError,)
    assert pregel_node.error_handler_node == "__error_handler__refund"


def test_allowed_routes_grows_to_include_refund_across_the_membrane():
    assert ALLOWED_ROUTES == ("answer", "retrieve", "escalate", "refund")


def test_refund_charges_exactly_once_end_to_end_through_the_compiled_graph(
    monkeypatch,
):
    """End-to-end, through the Chapter 11 approval gate: triage routes to
    "refund", which now lands on `approval_gate` first. Resuming with an
    approve decision continues on to the real `refund` node, which calls
    the real charge_refund from atlas.effects - the completed run carries
    the refund message plus refund_done=True."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))

    config = {"configurable": {"thread_id": "test-thread-refund-e2e"}}
    graph.invoke(
        {
            "messages": [{"role": "user", "content": "refund please"}],
            "ticket": {"id": "T-1001", "amount": 49.0},
        },
        config,
    )
    result = graph.invoke(
        Command(resume={"type": "approve", "by": "lead@support"}), config
    )

    assert result["refund_done"] is True
    assert result["messages"][-1].content.startswith("Refund of $")


def test_a_refund_that_keeps_failing_exhausts_retries_then_escalates_end_to_end(
    monkeypatch,
):
    """The retry_policy/error_handler composition, end to end, past an
    approved gate: three failed attempts at charge_refund, then
    refund_failed compensates by routing to escalate - the run finishes
    gracefully instead of crashing."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))
    attempts = []

    def _always_fails(key, ticket_id, amount):
        attempts.append(key)
        raise RefundError("payment backend rejected the refund")

    monkeypatch.setattr(graph_module, "charge_refund", _always_fails)

    config = {"configurable": {"thread_id": "test-thread-refund-fails-e2e"}}
    graph.invoke(
        {
            "messages": [{"role": "user", "content": "refund please"}],
            "ticket": {"id": "T-1001", "amount": 49.0},
        },
        config,
    )
    result = graph.invoke(
        Command(resume={"type": "approve", "by": "lead@support"}), config
    )

    assert len(attempts) == 3  # max_attempts on the refund node's RetryPolicy
    assert result["ticket"]["status"] == "escalated"
    assert result["error"] == "refund not confirmed; needs manual review"


# --- Chapter 11: the approval gate ----------------------------------------


def test_approval_gate_surfaces_the_proposed_refund_and_approves_to_refund(
    monkeypatch,
):
    """"Suspend, surface, resume": the gate calls interrupt() with the
    proposed action, and an approve decision routes onward to refund with no
    state update of its own."""
    seen_payloads = []
    monkeypatch.setattr(
        graph_approved,
        "interrupt",
        lambda payload, response_schema: seen_payloads.append(payload)
        or {"type": "approve", "by": "lead@support"},
    )
    state = _state(ticket={"id": "T-1001", "amount": 49.0})

    result = approval_gate(state)

    assert seen_payloads == [
        {
            "action": "issue_refund",
            "ticket_id": "T-1001",
            "customer_id": None,  # the ticket names no customer
            "amount": 49.0,
            "customer_wrote": [],
        }
    ]
    assert isinstance(result, Command)
    assert result.goto == "refund"
    assert set(result.update) == {"approval"}
    assert result.update["approval"]["decision"] == "approve"


def test_approval_gate_rejects_and_routes_to_escalate_with_the_reason_recorded(
    monkeypatch,
):
    monkeypatch.setattr(
        graph_approved,
        "interrupt",
        lambda payload, response_schema: {
            "type": "reject",
            "reason": "duplicate refund request",
            "by": "lead@support",
        },
    )
    state = _state(ticket={"id": "T-1001", "amount": 49.0})

    result = approval_gate(state)

    assert result.goto == "escalate"
    assert result.update["error"] == "refund rejected: duplicate refund request"
    assert result.update["approval"]["decision"] == "reject"


def test_approval_gate_accepts_an_edit_within_policy_and_updates_the_ticket_amount(
    monkeypatch,
):
    """The edit decision is untrusted input, re-validated against policy -
    here it passes (the edited amount is within the original amount) and the
    gate updates `ticket` before routing to refund."""
    monkeypatch.setattr(
        graph_approved,
        "interrupt",
        lambda payload, response_schema: {"type": "edit", "amount": 24.0, "by": "lead@support"},
    )
    state = _state(ticket={"id": "T-1001", "amount": 49.0})

    result = approval_gate(state)

    assert result.goto == "refund"
    assert result.update["ticket"] == {"id": "T-1001", "amount": 24.0}
    assert result.update["approval"]["decision"] == "edit"


def test_approval_gate_rejects_an_out_of_policy_edit_and_escalates_instead(
    monkeypatch,
):
    """A fat-fingered (or malicious) edit above the original amount must be
    caught the same way a hallucinated tool argument is - it never reaches
    refund."""
    monkeypatch.setattr(
        graph_approved,
        "interrupt",
        lambda payload, response_schema: {"type": "edit", "amount": 4900.0, "by": "lead@support"},
    )
    state = _state(ticket={"id": "T-1001", "amount": 49.0})

    result = approval_gate(state)

    assert result.goto == "escalate"
    assert result.update["error"] == "edited amount 4900.0 out of policy"
    assert result.update["approval"]["decision"] == "edit"


def test_an_unrecognized_decision_is_refused_and_the_question_stays_open(monkeypatch):
    """The gate's schema checks an answer before it's saved, so a wrong one can be
    followed by a right one (tests/test_graph_approved.py has the case without)."""
    config = _suspend_refund(
        monkeypatch, "test-thread-shrug", {"id": "T-1001", "amount": 49.0}
    )
    with pytest.raises(ValueError, match="shrug"):
        graph.invoke(Command(resume={"type": "shrug"}), config)
    result = graph.invoke(Command(resume={"type": "approve"}), config)
    assert result["refund_done"] is True


def test_a_refund_with_no_ticket_goes_to_a_person_and_asks_nobody(monkeypatch):
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))
    config = {"configurable": {"thread_id": "test-thread-no-ticket"}}
    result = graph.invoke({"messages": [("user", "refund please")]}, config)
    assert "__interrupt__" not in result
    assert result["ticket"]["status"] == "escalated"


def test_the_graph_drawing_shows_both_of_the_approval_gates_destinations():
    """Chapter 11 types the gate `-> Command[Literal["refund", "escalate"]]`.
    The gate has no static outgoing edge, so that annotation is the only
    place the graph learns where it can go: `get_graph()` draws
    approval_gate -> refund and approval_gate -> escalate, and no false
    approval_gate -> __end__ edge (which is what a bare `-> Command` draws)."""
    edges = {(e.source, e.target) for e in graph.get_graph().edges}

    assert ("approval_gate", "refund") in edges
    assert ("approval_gate", "escalate") in edges
    assert ("approval_gate", "__end__") not in edges
    assert ("triage", "approval_gate") in edges
    assert ("triage", "refund") not in edges


def test_the_refund_route_suspends_at_the_approval_gate_end_to_end(monkeypatch):
    """The durable-pause claim, exercised for real: no monkeypatched
    interrupt here - the compiled graph's own checkpointer is what makes the
    suspension possible. The run returns with `__interrupt__` set instead of
    a finished answer, carrying the exact payload the gate proposed."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))

    config = {"configurable": {"thread_id": "test-thread-approval-suspend"}}
    result = graph.invoke(
        {
            "messages": [{"role": "user", "content": "refund please"}],
            "ticket": {"id": "T-1001", "amount": 49.0},
        },
        config,
    )

    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value == {
        "action": "issue_refund",
        "ticket_id": "T-1001",
        "customer_id": None,
        "amount": 49.0,
        "customer_wrote": ["refund please"],
    }


def test_resuming_with_an_edit_re_validates_before_crossing_the_membrane(
    monkeypatch,
):
    """Exercise 2: submit an out-of-policy edit against a REAL suspended
    gate and confirm it never reaches refund - the run escalates instead,
    and refund_done stays unset."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))

    config = {"configurable": {"thread_id": "test-thread-approval-bad-edit"}}
    graph.invoke(
        {
            "messages": [{"role": "user", "content": "refund please"}],
            "ticket": {"id": "T-1001", "amount": 49.0},
        },
        config,
    )
    result = graph.invoke(
        Command(resume={"type": "edit", "amount": 4900.0, "by": "lead@support"}), config
    )

    assert result.get("refund_done") is not True
    assert result["ticket"]["status"] == "escalated"
    assert result["error"] == "edited amount 4900.0 out of policy"


def _suspend_refund(monkeypatch, thread_id: str, ticket: dict) -> dict:
    """Drive the real compiled graph to the approval gate for `ticket`."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke(
        {"messages": [{"role": "user", "content": "refund please"}], "ticket": ticket},
        config,
    )
    return config


def test_an_approved_edit_charges_the_edited_amount_end_to_end(monkeypatch):
    """Chapter 11's edit, honored at the membrane: a $2,400 refund corrected
    to $240 at the gate charges $240 at the real seeded backend - the
    refund node reads the amount from state, after the edit."""
    from atlas import effects

    effects._REFUNDS["T-2400"] = {"status": "pending", "amount": 2400.0}
    config = _suspend_refund(
        monkeypatch, "test-thread-edit-240", {"id": "T-2400", "amount": 2400.0}
    )

    result = graph.invoke(
        Command(resume={"type": "edit", "amount": 240.0, "by": "lead@example.com"}),
        config,
    )

    assert result["refund_done"] is True
    assert result["messages"][-1].content == "Refund of $240.00 issued for T-2400."
    assert result["ticket"]["amount"] == 240.0


def test_a_resume_with_the_same_key_still_charges_once(monkeypatch):
    """The idempotency key is unchanged by the amount: re-running the refund
    step on the same thread (what a crash-and-resume does) recomputes the
    same key, and the backend hands back the first result instead of
    charging again."""
    from atlas import effects

    effects._REFUNDS["T-2401"] = {"status": "pending", "amount": 2400.0}
    config = _suspend_refund(
        monkeypatch, "test-thread-edit-resume", {"id": "T-2401", "amount": 2400.0}
    )
    graph.invoke(
        Command(resume={"type": "edit", "amount": 240.0, "by": "lead@support"}), config
    )
    charged = dict(effects._LEDGER)

    # Re-run the refund node against the checkpointed state, same thread.
    again = refund(graph.get_state(config).values)

    assert again["messages"][0].content == "Refund of $240.00 issued for T-2401."
    assert effects._LEDGER == charged  # no second entry, no second charge


def test_an_amount_above_the_original_is_refused_and_escalates_end_to_end(
    monkeypatch,
):
    """The backend's cap, end to end: the ticket asks for more than the
    original charge, the gate's own check (against the ticket) passes it,
    and the real charge_refund refuses with RefundRefused. retry_on does
    not cover it, so there is ONE attempt, then refund_failed compensates."""
    from atlas import effects

    effects._REFUNDS["T-0049"] = {"status": "pending", "amount": 49.0}
    attempts = []
    real_charge = effects.charge_refund

    def _counting(key, ticket_id, amount):
        attempts.append(amount)
        return real_charge(key, ticket_id, amount)

    monkeypatch.setattr(graph_module, "charge_refund", _counting)
    config = _suspend_refund(
        monkeypatch, "test-thread-over-cap", {"id": "T-0049", "amount": 4900.0}
    )

    result = graph.invoke(
        Command(resume={"type": "approve", "by": "lead@support"}), config
    )

    assert attempts == [4900.0]  # deterministic refusal: not retried
    assert result.get("refund_done") is not True
    assert result["ticket"]["status"] == "escalated"
    assert result["error"] == "refund not confirmed; needs manual review"
    assert effects._REFUNDS["T-0049"]["status"] == "pending"


def test_an_approved_refund_carries_the_approval_record_in_its_final_state(
    monkeypatch,
):
    """Chapter 1's "every refund traceable to an approval": the gate writes
    who decided, what, and when to the `approval` channel, and the finished
    run's state still carries it after the refund."""
    from datetime import datetime

    config = _suspend_refund(
        monkeypatch, "test-thread-approval-record", {"id": "T-1001", "amount": 49.0}
    )

    result = graph.invoke(
        Command(resume={"type": "approve", "by": "lead@example.com"}), config
    )

    assert result["refund_done"] is True
    record = result["approval"]
    assert record["decision"] == "approve"
    assert record["by"] == "lead@example.com"
    assert datetime.fromisoformat(record["at"]).tzinfo is not None


def test_a_rejected_refund_records_the_decision_too(monkeypatch):
    """A reject is a decision as well: it is recorded, and `escalate`
    overwriting `ticket` does not erase it, because `approval` is a channel
    of its own."""
    config = _suspend_refund(
        monkeypatch, "test-thread-reject-record", {"id": "T-1001", "amount": 49.0}
    )

    result = graph.invoke(
        Command(resume={"type": "reject", "reason": "dup", "by": "lead@example.com"}),
        config,
    )

    assert result.get("refund_done") is not True
    assert result["ticket"]["status"] == "escalated"
    assert result["approval"]["decision"] == "reject"
    assert result["approval"]["by"] == "lead@example.com"


def test_a_resume_without_by_leaves_an_empty_decider_on_purpose(monkeypatch):
    """The gate reads `by` with .get, so a caller that omits it still
    routes - and leaves `by` as None, an audit record that names no one.
    Ch11's Production considerations warn against exactly this; the test
    pins the behavior so the warning stays true."""
    config = _suspend_refund(
        monkeypatch, "test-thread-no-by", {"id": "T-1001", "amount": 49.0}
    )

    result = graph.invoke(Command(resume={"type": "approve"}), config)

    assert result["approval"]["decision"] == "approve"
    assert result["approval"]["by"] is None

def test_timeout_policy_is_accepted_on_an_async_node():
    """"Timeouts are async-only": TimeoutPolicy attaches cleanly to an async
    node - retrieve_async, Atlas's real async candidate - and compiles."""
    builder = StateGraph(AtlasState)
    builder.add_node("retrieve", retrieve_async, timeout=RETRIEVE_TIMEOUT)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", END)

    compiled = builder.compile()  # must not raise

    assert compiled.nodes["retrieve"].timeout == RETRIEVE_TIMEOUT


def test_timeout_policy_is_rejected_at_compile_time_on_a_sync_node():
    """The other half of the same claim: attaching `timeout=` to a sync node
    (retrieve, Atlas's real sync node) is rejected at compile, not at run
    time - the chapter's "async-only" rule enforced by LangGraph itself."""
    builder = StateGraph(AtlasState)
    builder.add_node("retrieve", retrieve, timeout=RETRIEVE_TIMEOUT)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", END)

    with pytest.raises(ValueError, match="async"):
        builder.compile()


# --- Chapter 17: subgraphs, parallelism, and map-reduce --------------------


def test_derive_sources_reads_the_source_list_off_the_ticket():
    """The parent-to-subgraph input adapter: AtlasState has no native
    "sources" key, so it comes from the same free-form ticket dict
    approval_gate/refund already read ticket-scoped fields from."""
    state = _state(ticket={"id": "T-1001", "sources": ["docs.internal/sla"]})

    assert derive_sources(state) == ["docs.internal/sla"]


def test_derive_sources_defaults_to_empty_when_the_ticket_has_no_sources():
    assert derive_sources(_state(ticket={"id": "T-1001"})) == []


def test_derive_sources_tolerates_a_missing_ticket_entirely():
    assert derive_sources(_state(ticket=None)) == []


def test_summarize_findings_reports_a_result_line_per_successful_source():
    message = summarize_findings(
        [{"source": "docs.internal/sla", "result": "4-hour first response."}]
    )

    assert isinstance(message, AIMessage)
    assert "docs.internal/sla: 4-hour first response." in message.content


def test_summarize_findings_reports_an_unavailable_line_for_an_error_finding():
    """Partial failure surfaces in the summary rather than being dropped -
    the reduce step's job, per "Handle partial failure in the worker, not
    around it"."""
    message = summarize_findings(
        [{"source": "missing/source", "error": "source unreachable: missing/source"}]
    )

    assert "missing/source: unavailable (source unreachable: missing/source)" in (
        message.content
    )


def test_research_node_adapts_atlas_state_into_the_subgraph_and_back():
    """End-to-end through the REAL compiled research_graph (Chapter 17's
    seeded backend, no mocking needed) - proof the wrapping node in
    atlas/graph.py actually round-trips AtlasState through ResearchState."""
    state = _state(ticket={"id": "T-1001", "sources": ["docs.internal/sla"]})

    delta = research(state)

    [message] = delta["messages"]
    assert isinstance(message, AIMessage)
    assert "docs.internal/sla" in message.content
    assert "4-hour first response" in message.content


def test_research_node_survives_an_unreachable_source_without_crashing():
    state = _state(ticket={"id": "T-1001", "sources": ["nope/does-not-exist"]})

    delta = research(state)

    assert "unavailable" in delta["messages"][0].content


def test_research_is_its_own_graph_not_an_unreachable_node_in_atlas():
    """No triage route leads to research, so Atlas's support graph does not
    carry it as a node; `research` (the wrapper) and `research_graph` stay
    callable on their own."""
    assert "research" not in graph.nodes
    assert callable(research)


def test_build_graph_mounts_a_custom_resolve_node() -> None:
    """The answering node is a seam: pass one in and the graph uses it."""
    seen: list[str] = []

    def fake_resolve(state: AtlasState) -> dict:
        seen.append("called")
        return {"messages": [AIMessage("from the mounted node")]}

    graph = build_graph(
        model=ScriptedModel([AIMessage("answer")]),
        resolve_node=fake_resolve,
    )
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "hello"}], "retrieved": []},
        {"configurable": {"thread_id": "test-a1"}},
    )
    assert seen == ["called"]
    assert result["messages"][-1].content == "from the mounted node"


def test_atlas_answers_a_knowledge_base_question_end_to_end(monkeypatch):
    """The answer path, end to end, through the real compiled graph.

    Chapter 4 promised `search_kb`/`compose_answer` would be filled in for
    real; until they were, `retrieve` raised NotImplementedError and this
    path had no coverage at all - every other test in this file monkeypatches
    the helpers, so a stubbed answer path stayed green. Only `classify` is
    stood in for here (it is the one live model call); everything downstream
    is the real seeded knowledge base.
    """
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("retrieve"))

    config = {"configurable": {"thread_id": "test-thread-answer-e2e"}}
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "what is the refund window?"}]},
        config,
    )

    assert result["retrieved"], "the seeded KB should have matched"
    assert result["retrieved"][0]["text"].startswith("Refunds are available")
    assert "30 days" in result["messages"][-1].content


def test_a_knowledge_base_miss_retries_then_escalates_end_to_end(monkeypatch):
    """The other half of the same path: a real miss returns no documents, so
    `route_after_retrieve` drives the bounded retry and then escalates
    gracefully rather than composing an answer it cannot ground. One message
    offers two different searches, so the run stops before the cap of three."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("retrieve"))

    config = {"configurable": {"thread_id": "test-thread-answer-miss-e2e"}}
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "do you sell submarines?"}]},
        config,
    )

    assert result["retrieved"] == []
    assert result["retrieve_attempts"] == 2
    assert result["ticket"]["status"] == "escalated"


@pytest.mark.parametrize(
    "earlier", ["What's the refund window?", "How do I reset my password?"]
)
def test_a_new_subject_is_not_answered_from_the_last_one(monkeypatch, earlier):
    """Chapter 6: the second question on a thread, about something the
    articles don't cover, must not fetch the first question's article."""
    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("retrieve"))
    config = {"configurable": {"thread_id": f"test-thread-new-subject-{earlier}"}}
    first = graph.invoke({"messages": [{"role": "user", "content": earlier}]}, config)
    assert first["retrieved"]

    second = graph.invoke(
        {"messages": [{"role": "user", "content": "Do you sell submarines?"}]}, config
    )
    assert second["retrieved"] == []
    assert second["ticket"]["status"] == "escalated"


def test_the_scripted_triage_sees_the_budgeted_slice():
    """Since Chapter 12, triage classifies the budgeted history slice, and
    `build_graph(model=...)`'s scripted triage (Chapter 21's replay fixture)
    must see the same slice the real one does, not the whole thread."""
    seen: list[int] = []

    class Recording(ScriptedModel):
        def invoke(self, messages: list) -> AIMessage:
            seen.append(len(messages))
            return super().invoke(messages)

    long = [HumanMessage("x " * 400) for _ in range(60)]
    build_graph(model=Recording([AIMessage("answer")])).invoke(
        {"messages": long}, {"configurable": {"thread_id": "slice"}}
    )
    assert seen == [len(trim_history(long, BUDGET.history))]
    assert seen[0] < 60


def test_a_scripted_route_is_read_past_a_thinking_block():
    """`build_graph(model=...)` also takes a live model, and Claude Sonnet 5's
    reply can be a thinking block and then the text. Comparing `content`, a
    list, with the route names would send every turn to "escalate"."""
    reply = AIMessage(
        content=[
            {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"},
            {"type": "text", "text": "answer"},
        ]
    )

    result = build_graph(model=ScriptedModel([reply])).invoke(
        {"messages": [HumanMessage("hello")]},
        {"configurable": {"thread_id": "t-thinking", "customer_id": "C-1"}},
    )

    assert result["route"] == "answer"


def test_an_old_approval_does_not_outlive_its_question(monkeypatch):
    """Chapter 11: a yes covers one refund. Until this reset, an approved refund that
    failed left a yes behind, and a run sent straight to `refund` could spend it."""
    ticket = {"id": "T-1001", "amount": 20.0}
    config = _suspend_refund(monkeypatch, "test-thread-old-yes", ticket)

    def down(*args):
        raise RefundError("no reply")

    charge = graph_module.charge_refund
    monkeypatch.setattr(graph_module, "charge_refund", down)
    graph.invoke(Command(resume={"type": "approve"}), config)
    monkeypatch.setattr(graph_module, "charge_refund", charge)

    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("answer"))
    graph.invoke({"messages": [("user", "Thanks")]}, config)
    state = graph.get_state(config).values
    assert state["approval"] is None and state["refund_done"] is False

    result = graph.invoke(Command(goto="refund", update={"ticket": ticket}), config)
    assert not result["refund_done"]


def test_build_graphs_own_triage_clears_the_old_approval_too():
    fixture = build_graph(model=ScriptedModel([AIMessage("answer")]))
    config = {"configurable": {"thread_id": "test-thread-built-old-yes"}}
    old = {"decision": "approve", "by": "lead"}
    start = {"messages": [("user", "hi")], "approval": old, "refund_done": True}
    result = fixture.invoke(start, config)
    assert result["approval"] is None and result["refund_done"] is False


def test_a_refund_the_service_refuses_is_not_called_unconfirmed(monkeypatch):
    ticket = {"id": "T-404", "amount": 20.0}  # nobody paid for it
    config = _suspend_refund(monkeypatch, "test-thread-refused", ticket)
    result = graph.invoke(Command(resume={"type": "approve"}), config)
    said = "I can't make that refund, so a person will help."
    assert result["messages"][-1].text == said


def test_a_refused_approval_is_explained_to_the_customer(monkeypatch):
    ticket = {"id": "T-1001", "amount": 20.0}
    config = _suspend_refund(monkeypatch, "test-thread-said-no", ticket)
    result = graph.invoke(Command(resume={"type": "reject"}), config)
    assert result["messages"][-1].text == graph_approved.NOT_APPROVED


@pytest.mark.parametrize("make", ["approving_atlas", "the finished graph"])
@pytest.mark.parametrize("dies_in", ["triage", "refund"])
@pytest.mark.parametrize("fails", [False, True])
def test_giving_up_on_a_paid_refund_in_the_graphs_with_an_approval(
    monkeypatch, make, dies_in, fails
):
    """Chapter 10's `carry_on` and `give_up`, on the graphs that ask first."""

    class Killed(BaseException):
        pass

    def die(*args):
        if dies_in == "refund":
            effects.charge_refund(*args)
        raise Killed

    def no_answer(key):
        raise TimeoutError(key)

    monkeypatch.setattr(graph_module, "classify", lambda messages: _decision("refund"))
    monkeypatch.setattr(graph_refund, "classify", lambda messages: _decision("refund"))
    if make == "approving_atlas":
        atlas = graph_approved.approving_atlas(InMemorySaver())
    else:
        atlas = graph_module._make_builder(graph_module.triage).compile(
            checkpointer=InMemorySaver(), store=InMemoryStore()
        )
    config = {"configurable": {"thread_id": "t"}}
    ticket = {"id": "T-1001", "amount": 20.0}
    asked = graph_refund.question("Refund me", ticket)
    name = "classify" if dies_in == "triage" else "charge_refund"
    if dies_in == "triage":  # paid, and nothing after Triage was saved
        effects.charge_refund("refund:T-1001", "T-1001", 20.0)
    else:
        atlas.invoke(asked, config, durability="sync")
        asked = Command(resume={"type": "approve"})
    for module in (graph_module, graph_refund):
        monkeypatch.setattr(module, name, die)
    with pytest.raises(Killed):
        atlas.invoke(asked, config, durability="sync")
    if fails:
        monkeypatch.setattr(graph_refund, "find_refund", no_answer)

    left = atlas.get_state(config)
    assert left.next == (dies_in,)
    assert graph_refund.carry_on(atlas, config, {}, limit=0) == "stuck"

    left = atlas.get_state(config)
    said = left.values["messages"][-1].text
    receipt = "Refund of $20.00 issued for T-1001."
    known = {"triage": f"{receipt} Sorry, I couldn't finish this", "refund": receipt}
    unknown = {"triage": graph_refund.MAYBE, "refund": graph_refund.UNSURE}
    assert left.next == () and said.startswith((unknown if fails else known)[dies_in])
    finished = dies_in == "refund" and not fails
    assert left.values.get("refund_done", False) is finished
    assert (left.values["ticket"].get("status") == "escalated") is not finished
    assert effects._REFUNDS["T-1001"]["refunded"] == 20.0
