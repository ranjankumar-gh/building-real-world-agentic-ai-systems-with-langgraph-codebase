"""Chapter 7: a model in Triage, its form, and one layer of retries. The model is
scripted, or is Anthropic's real client talking to a stand-in for its server."""

import json
import logging

import anthropic
import httpx2
import pytest
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from atlas import graph_triage as module
from atlas import triage as finished
from atlas.graph_triage import TriageResult, builder, graph


class Scripted(GenericFakeChatModel):
    seen: list = []

    def bind_tools(self, *args: object, **kwargs: object) -> "Scripted":
        return self

    def _generate(self, messages: list, *args: object, **kwargs: object):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _form(route: str) -> str:
    return json.dumps({"reason": "Because.", "route": route})


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch):
    def _script(*texts: str) -> Scripted:
        model = Scripted(messages=iter([AIMessage(t) for t in texts]), seen=[])
        agent = create_agent(model, [], response_format=ProviderStrategy(TriageResult))
        monkeypatch.setattr(module, "triage_agent", agent)
        return model

    return _script


def _ask(text: str) -> dict:
    return {"messages": [("user", text)]}


def _steps(compiled, text: str, config: dict | None = None) -> list[str]:
    chunks = compiled.stream(_ask(text), config, stream_mode="updates")
    return [name for chunk in chunks for name in chunk]


@pytest.mark.parametrize(
    ("said", "route", "steps"),
    [
        ("What's the refund window?", "retrieve", ["triage", "retrieve", "answer"]),
        ("Thanks, that's all", "answer", ["triage", "answer"]),
        ("This is the third time I've asked!", "escalate", ["triage", "escalate"]),
    ],
)
def test_the_form_decides_the_path(replies, said, route, steps) -> None:
    replies(_form(route))
    assert _steps(graph, said) == steps


def test_a_valid_form_with_the_wrong_route_gives_a_cheerful_wrong_answer(
    replies, caplog: pytest.LogCaptureFixture
) -> None:
    replies(_form("answer"))
    result = graph.invoke(_ask("What's the refund window?"))
    assert result["messages"][-1].content == "Glad to help. Anything else?"
    assert not caplog.records


@pytest.mark.parametrize("text", [_form("lookup_order"), _form("answer")[:20], ""])
def test_an_unusable_form_goes_to_a_person_after_one_call(
    replies, caplog: pytest.LogCaptureFixture, text: str
) -> None:
    model = replies(text)
    with caplog.at_level(logging.WARNING, logger="atlas.graph_triage"):
        assert _steps(graph, "hi") == ["triage", "escalate"]
    assert len(model.seen) == 1
    assert "can't be used" in caplog.text


def test_the_list_still_catches_a_form_that_has_grown(monkeypatch) -> None:
    """Chapter 10 adds a route to the form. Add it there and forget the list of
    steps, and the customer goes to a person."""
    grown = finished.TriageResult(reason="Money back.", route="refund")
    monkeypatch.setattr(module, "classify", lambda messages: grown)
    assert _steps(graph, "Refund me") == ["triage", "escalate"]


def test_two_questions_in_one_conversation(replies) -> None:
    """Neither the first question's passages nor Triage's form leak into the second."""
    model = replies(_form("retrieve"), _form("answer"), _form("retrieve"))
    atlas = builder.compile(checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "one conversation"}}

    first = atlas.invoke(_ask("What's the refund window?"), thread)
    assert "30 days" in first["messages"][-1].content
    second = atlas.invoke(_ask("Thanks, that's all"), thread)
    assert second["messages"][-1].content == "Glad to help. Anything else?"
    third = _steps(atlas, "Do you sell submarines?", thread)
    assert third == ["triage", "retrieve", "retrieve", "escalate"]

    assert [m.type for m in model.seen[1]] == ["human", "ai", "human"]
    assert "Because." not in str(second["messages"])


# --- One layer of retries


def _count_requests(monkeypatch, model, max_retries: int | None = None) -> list:
    """Anthropic's own client, with a server that's always overloaded."""
    requests = []

    def _overloaded(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(529, json={"type": "error", "error": {}})

    client = anthropic.Anthropic(
        api_key="offline",
        max_retries=model.max_retries if max_retries is None else max_retries,
        http_client=httpx2.Client(transport=httpx2.MockTransport(_overloaded)),
    )
    monkeypatch.setitem(model.__dict__, "_client", client)
    monkeypatch.setattr(
        anthropic.Anthropic, "_calculate_retry_timeout", lambda *a, **k: 0.0
    )
    return requests


@pytest.mark.parametrize(("client_retries", "sent"), [(None, 3), (2, 9)])
def test_three_tries_of_the_step_send_three_requests_and_not_nine(
    monkeypatch, client_retries: int | None, sent: int
) -> None:
    """None keeps Triage's own setting. Two is the client's default."""
    requests = _count_requests(monkeypatch, module.triage_model, client_retries)
    with pytest.raises(anthropic.APIStatusError):
        graph.invoke(_ask("hi"))
    assert len(requests) == sent


def test_only_triage_turns_the_clients_retries_off() -> None:
    from atlas.agent import model as resolve_model

    assert module.triage_model.max_retries == finished.triage_model.max_retries == 0
    assert resolve_model.max_retries == 2
