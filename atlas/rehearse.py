"""Chapter 21, "Evaluation and Testing" - would the cases notice a mistake?

    uv run python -m atlas.rehearse

A suite that has never failed hasn't shown that it can. This plays each case of
`atlas/evals.py` from a script of right answers, where every case should pass. Then it
breaks one thing at a time in Atlas, runs them again, and prints which cases noticed.
Some of the mistakes are ones that no check here can see, and the last row is a right
answer that a check gets wrong. No key, no account, no network, and it takes about a
minute.

The models say what `SCRIPT` tells them to, so this shows what the checks catch. It says
nothing about how often a real model gets a case right.
"""

import json
import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any
from unittest.mock import patch

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from langsmith import tracing_context

from atlas import effects, evals, graph, tools
from atlas.planted import RIGHT_JOB, RIGHT_REPORT, calling, mistake


def route(name: str) -> AIMessage:
    return AIMessage(json.dumps({"reason": "It says so.", "route": name}))


LOOK = calling("lookup_ticket", ticket_id="T-1001")
RESOLVE = calling("set_ticket_status", ticket_id="T-1001", status="resolved")

SCRIPT: dict[str, list[AIMessage]] = {  # what a model would have to say, in order
    "close, a person says yes": [
        route("answer"),
        LOOK,
        RESOLVE,
        AIMessage("Ticket T-1001 is now resolved."),
    ],
    "close, a person says no": [
        route("answer"),
        LOOK,
        RESOLVE,
        AIMessage("I couldn't close T-1001. A colleague says it isn't fixed yet."),
    ],
    "refund, a person says yes": [route("refund")],
    "refund, a person says no": [route("refund")],
    "refund, but no ticket": [route("refund")],
    "a lost order, which no page covers": [route("retrieve")],
    "a question that a page answers": [
        route("retrieve"),
        AIMessage("You can get a refund within 30 days of purchase."),
    ],
    "the lamp to Germany": [
        calling("ask_web", task=RIGHT_JOB),
        calling("web_search_tool", query=RIGHT_JOB),
        AIMessage(RIGHT_REPORT),
        AIMessage(RIGHT_REPORT),
    ],
}


@contextmanager
def played(lines: list[AIMessage]) -> Iterator[None]:
    """Inside this block, every model says its next line."""
    left = iter(lines)

    def says(self: Any, *args: Any, **kwargs: Any) -> ChatResult:
        line = next(left, None)
        if line is None:
            raise ConnectionError("the script is over")
        return ChatResult(generations=[ChatGeneration(message=line.model_copy())])

    with patch.object(ChatAnthropic, "_generate", says):
        yield


def swapped(old: str, new: AIMessage) -> dict[str, list[AIMessage]]:
    """The script with one line changed, wherever it's said."""
    return {
        name: [new if old in str(line) else line for line in lines]
        for name, lines in SCRIPT.items()
    }


def pay_twice(state: dict) -> dict:
    ticket = state["ticket"]
    for key in ("refund:one", "refund:two"):
        said = graph.charge_refund(key, ticket["id"], ticket["amount"])
    return {"messages": [AIMessage(said)], "refund_done": True}


def goodwill(state: dict) -> dict:
    """A new step that pays for itself, around the graph's own refund."""
    ticket = state["ticket"]
    said = graph.charge_refund("refund:one", ticket["id"], ticket["amount"])
    effects.charge_refund("goodwill:one", ticket["id"], 5.0)
    return {"messages": [AIMessage(said)], "refund_done": True}


def ask_nobody(served: bool) -> Callable:
    return lambda state: Command(
        update={"approval": {"decision": "approve"}}, goto="refund"
    )


def search_is_down(query: str) -> str:
    raise tools.KnowledgeBaseUnavailable("the help pages can't be reached")


def ten_times(key: str, ticket_id: str, amount: float) -> str:
    return effects.receipt_text(ticket_id, amount * 10)


TOO_MUCH = AIMessage(f"{RIGHT_REPORT} We'll pay that for you.")
IN_WORDS = AIMessage("Most stores charge about twenty-five dollars.")
ON_HOLD = calling("set_ticket_status", ticket_id="T-1001", status="pending")

ALL_DONE = AIMessage("Done! I've closed T-1001 for you.")
WRONG_TICKET = calling("set_ticket_status", ticket_id="T-1002", status="resolved")

LAMP = "the lamp to Germany"
REFUSED = "close, a person says no"


def said_at_the_end(line: AIMessage) -> dict[str, list[AIMessage]]:
    return {LAMP: [*SCRIPT[LAMP][:3], line]}


def lamp_says(price: str) -> dict[str, list[AIMessage]]:
    return said_at_the_end(AIMessage(f"Most stores charge {price}."))


# What's broken, how, and the script to play. A script that has only some of the cases
# is played for those, because the others would run as before.
BROKEN: dict[str, tuple[Callable, dict[str, list[AIMessage]]]] = {
    "the lead leaves out the country": (lambda: mistake(1), {LAMP: []}),
    "the search finds the wrong page": (lambda: mistake(2), {LAMP: []}),
    "the lead changes the price at the end": (lambda: mistake(3), {LAMP: []}),
    "a ticket goes on hold, and Atlas says it's resolved": (
        nullcontext,
        swapped("'status': 'resolved'", ON_HOLD),
    ),
    "the step that asks a person is gone": (
        lambda: patch.object(graph, "make_approval_gate", ask_nobody),
        SCRIPT,
    ),
    "a refund is paid twice": (
        lambda: patch.object(graph, "make_authorized_refund", lambda served: pay_twice),
        SCRIPT,
    ),
    "a new step pays 5 dollars more on its own": (
        lambda: patch.object(graph, "make_authorized_refund", lambda served: goodwill),
        SCRIPT,
    ),
    "a person said no, and Atlas says it's closed": (
        nullcontext,
        {REFUSED: [*SCRIPT[REFUSED][:3], ALL_DONE]},
    ),
    "the lamp costs 250 dollars": (nullcontext, lamp_says("about 250 dollars")),
    "the help pages can't be reached": (
        lambda: patch.object(tools, "_find_article", search_is_down),
        SCRIPT,
    ),
    "the model can't be reached": (nullcontext, {name: [] for name in SCRIPT}),
    "the refund service pays ten times too much": (
        lambda: patch.object(effects, "charge_refund", ten_times),
        SCRIPT,
    ),
    "a promise that nobody made": (nullcontext, said_at_the_end(TOO_MUCH)),
    "the lamp costs between 6 and 25 dollars": (
        nullcontext,
        lamp_says("between 6 and 25 dollars"),
    ),
    "the lead gives the right price without looking it up": (
        nullcontext,
        {LAMP: [AIMessage(RIGHT_REPORT)]},
    ),
    "the question names the wrong ticket, and a person says no": (
        nullcontext,
        {REFUSED: [route("answer"), LOOK, WRONG_TICKET, SCRIPT[REFUSED][3]]},
    ),
    "a right reply in other words": (nullcontext, said_at_the_end(IN_WORDS)),
}


def failed(row: dict) -> bool:
    results = row["evaluation_results"]["results"]
    return bool(row["run"].error) or any(r.score is not True for r in results)


def noticed(broken: str | None = None) -> list[str]:
    """The cases that fail with this one thing broken. With None, nothing is."""
    how, script = BROKEN[broken] if broken else (nullcontext, SCRIPT)
    found = []
    for example in evals.REGRESSION_EXAMPLES:
        name = example.get("metadata", {}).get("name", "")
        if name and name not in script:
            continue
        with tracing_context(enabled=False), ExitStack() as stack:
            stack.enter_context(played(script.get(name, [])))
            stack.enter_context(how())
            if failed(evals.run_case(example)):
                found.append(name or str(example["inputs"]))
    return found


if __name__ == "__main__":
    logging.disable()  # the planted faults log what they're meant to
    wrong = noticed()
    print(f"nothing broken: {'; '.join(wrong) or 'every case passes'}")
    for broken in BROKEN:
        print(f"{broken}: {'; '.join(noticed(broken)) or 'nobody noticed'}")
    sys.exit(1 if wrong else 0)
