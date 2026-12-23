"""Chapter 1: atlas/naive.py - the fragile first draft, not yet broken on purpose."""

from langchain_core.messages import AIMessage

from atlas import naive


def test_issue_refund_marks_ticket_refunded_and_records_the_call():
    naive._REFUNDS["T-1001"] = {"status": "pending", "amount": 49.0}
    naive.refund_calls.clear()

    result = naive.issue_refund.invoke({"ticket_id": "T-1001"})

    assert result == "Refund of $49.00 issued for T-1001."
    assert naive._REFUNDS["T-1001"]["status"] == "refunded"
    assert naive.refund_calls == ["T-1001"]


def test_text_of_handles_plain_string_content():
    message = AIMessage(content="hello")

    assert naive.text_of(message) == "hello"


def test_text_of_handles_content_block_list():
    message = AIMessage(
        content=[{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]
    )

    assert naive.text_of(message) == "hello world"


# Claude Sonnet 5 thinks by default and hides the thinking text, so a reply can
# open with a block like this one, and `content` is then a list.
THINKING = {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"}


def test_text_of_skips_a_thinking_block_before_the_text():
    message = AIMessage(content=[THINKING, {"type": "text", "text": "Done."}])

    assert naive.text_of(message) == "Done."


def test_run_sends_a_thinking_block_back_with_its_tool_call():
    """The API needs the thinking that led to a call, so the loop must append
    the reply whole."""
    naive._REFUNDS["T-1001"] = {"status": "pending", "amount": 49.0}
    naive.refund_calls.clear()
    call = {"name": "issue_refund", "args": {"ticket_id": "T-1001"}, "id": "c1"}
    asks = AIMessage(content=[THINKING], tool_calls=[call])
    done = AIMessage(content=[THINKING, {"type": "text", "text": "Refunded."}])
    seen = []

    class Model:
        def invoke(self, messages):
            seen.append(list(messages))
            return asks if len(seen) == 1 else done

    assert naive.run("Refund T-1001", Model()) == "Refunded."
    assert naive.refund_calls == ["T-1001"]
    assert seen[1][2].content == [THINKING]


def test_build_model_sends_no_sampling_parameters(monkeypatch):
    """Claude Sonnet 5 answers a non-default one with a 400 error."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")

    payload = naive.build_model().bound._get_request_payload("hi")

    assert not {"temperature", "top_p", "top_k"} & payload.keys()
