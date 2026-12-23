"""Chapter 2: atlas/hello.py - the create_agent baseline, no hand-rolled loop."""

import runpy

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from atlas import hello


def test_kb_lookup_answers_a_matching_query():
    result = hello.kb_lookup.invoke({"query": "What's the refund window?"})

    assert result == "Refunds are available within 30 days of purchase."


def test_kb_lookup_reports_no_match_for_an_unrelated_query():
    result = hello.kb_lookup.invoke({"query": "Where is my order?"})

    assert result == "No knowledge-base article matched."


def test_agent_compiles_to_an_invokable_graph_without_calling_the_model():
    # Constructing the agent must not require a live API key - it is only
    # needed if the graph is actually invoked, which this test deliberately
    # avoids (no external accounts, per the book's own local-only promise).
    assert hasattr(hello.agent, "invoke")


def test_the_script_prints_the_answer_when_the_reply_opens_with_thinking(
    monkeypatch, capsys
):
    """Claude Sonnet 5 thinks by default, so `content` can be a list of blocks.
    The script must print the answer, not the list."""
    reply = AIMessage(
        content=[
            {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"},
            {"type": "text", "text": "Within 30 days."},
        ]
    )

    class Fake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    monkeypatch.setattr(
        "langchain.agents.factory.init_chat_model",
        lambda *args, **kwargs: Fake(messages=iter([reply])),
    )

    runpy.run_path(hello.__file__, run_name="__main__")

    assert capsys.readouterr().out == "Within 30 days.\n"
