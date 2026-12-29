"""Chapter 15, "Is Atlas's split worth it?" - Chapter 16's supervisor graph, and
one agent with both of its specialists' tools, on the same two lookups. `-s` prints
the table.

No model is called. `ChatAnthropic` gives scripted replies and counts what it's
sent, so the graph, the prompts, and the tools are the real ones, and the answers
prove nothing. The counter takes four characters for a token, and counts the tools'
descriptions. The supervisor delegates one task at a time (`make_handoff`)."""

from dataclasses import dataclass, field
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGeneration, ChatResult

from atlas import tools
from atlas.research import supervisor_graph

QUESTION = "I'm in Germany. How does our refund window compare with other vendors'?"
PAGE = 20_000  # characters, so about 5,000 tokens


def asks(**tasks: str) -> AIMessage:
    """One reply that calls each tool named, with its text as the only argument."""
    return AIMessage(
        "",
        tool_calls=[
            {
                "name": name,
                "args": {"task" if name.startswith("delegate") else "query": text},
                "id": f"{name}-1",
            }
            for name, text in tasks.items()
        ],
    )


DOCS, WEB = {"search_kb": "refund window"}, {"web_search_tool": "refund policy"}
ANSWER = AIMessage("Ours is 30 days, and most vendors offer the same.")
REPLIES = {
    "docs": [asks(**DOCS), AIMessage("Our refund window is 30 days.")],
    "web": [asks(**WEB), AIMessage("Most vendors offer refunds within 30 days.")],
    "lead": [
        asks(delegate_to_doc_research="Find our refund window."),
        asks(delegate_to_web_research="Find other vendors' refund policy."),
        ANSWER,
    ],
    "both at once": [asks(**DOCS, **WEB), ANSWER],
    "one at a time": [asks(**DOCS), asks(**WEB), ANSWER],
}


@dataclass
class Bill:
    replies: dict[str, list[AIMessage]]
    sent: list[tuple[str, int, str]] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.sent)

    @property
    def read(self) -> int:
        return sum(size for _, size, _ in self.sent)

    def last(self, who: str) -> int:
        return [size for name, size, _ in self.sent if name == who][-1]


def run(monkeypatch: pytest.MonkeyPatch, way: str) -> Bill:
    """`way` is "supervisor", or how the one agent asks for its two lookups."""
    bill = Bill({name: list(replies) for name, replies in REPLIES.items()})

    def reply(self: Any, messages: list, *args: Any, **kwargs: Any) -> ChatResult:
        names = {tool["name"] for tool in kwargs["tools"]}
        if names == {"search_kb", "web_search_tool"}:
            who = way
        elif names == {"search_kb"} or names == {"web_search_tool"}:
            who = "docs" if "search_kb" in names else "web"
        else:
            who = "lead"
        size = count_tokens_approximately(messages, tools=kwargs["tools"])
        bill.sent.append((who, size, " ".join(str(m.content) for m in messages)))
        message = bill.replies[who].pop(0)
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatAnthropic, "_generate", reply)
    question = {"messages": [("user", QUESTION)]}
    if way == "supervisor":
        out = supervisor_graph.invoke({**question, "handoffs": 0})
        assert len(out["findings"]) == 2
    else:
        out = create_agent(
            model="claude-sonnet-5",
            tools=[tools.search_kb, tools.web_search_tool],
            system_prompt="Look up what the request needs, and then answer it.",
        ).invoke(question)
    assert out["messages"][-1].content == ANSWER.content
    return bill


@pytest.fixture
def long_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(tools._KB, "refund window", "x" * PAGE)
    monkeypatch.setitem(tools._WEB, "refund policy", "x" * PAGE)


def show(pages: str, bills: dict[str, Bill]) -> None:
    for name, bill in bills.items():
        last = bill.sent[-1][1]
        print(f"\n{pages} pages, {name}: {bill.calls} calls, {bill.read:,} tokens")
        print(f"  read, {last:,} of them in the last call", end="")


WAYS = ("supervisor", "both at once", "one at a time")


def test_with_short_pages_the_split_only_costs(monkeypatch):
    bills = {way: run(monkeypatch, way) for way in WAYS}
    show("short", bills)

    assert [bills[way].calls for way in WAYS] == [7, 2, 3]
    assert bills["supervisor"].read > 2.5 * bills["both at once"].read


def test_with_long_pages_the_split_beats_only_one_lookup_at_a_time(
    monkeypatch, long_pages
):
    bills = {way: run(monkeypatch, way) for way in WAYS}
    show("long", bills)
    split, once, turns = (bills[way].read for way in WAYS)

    assert once < split < 1.15 * once
    assert split < 0.8 * turns
    # What the next question would send again.
    assert bills["supervisor"].last("lead") < 500
    assert bills["both at once"].last("both at once") > 10_000


def test_a_specialist_never_hears_what_the_lead_didnt_pass_on(monkeypatch):
    bill = run(monkeypatch, "supervisor")

    heard = [text for who, _, text in bill.sent if who in ("docs", "web")]
    assert len(heard) == 4
    assert not any("Germany" in text for text in heard)


def test_no_model_is_called_in_the_part_that_runs_side_by_side(monkeypatch):
    """Chapter 17's workers are plain lookups."""
    from atlas.research import research_graph

    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a model was called")

    monkeypatch.setattr(ChatAnthropic, "_generate", never)
    out = research_graph.invoke(
        {"sources": ["docs.internal/refund-policy", "docs.internal/sla"]}
    )
    assert len(out["findings"]) == 2
