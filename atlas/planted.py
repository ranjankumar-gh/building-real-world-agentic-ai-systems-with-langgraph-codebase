"""Chapter 20, "Which Step Went Wrong?" - three planted mistakes to find in a trace.

    uv run python -m atlas.planted 1

A customer in Germany asks what other stores charge to ship a lamp to her. Each number
from 1 to 3 plants one mistake in another place, and each run ends with the same wrong
answer. The command prints the run's sheet. Find the first step that was given the right
thing and passed on the wrong one, and then look in `WHERE`.

The agent is Chapter 16's `research_lead`, as it is. Its models are played from a script
and the web page is made up, so this needs no key, no account, and no network. It shows
what a trace can tell you, and nothing about how often a model makes such a mistake.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler

from atlas import tools
from atlas.research_lead import build_lead
from atlas.tracing import sheet, trace_config

QUESTION = "I'm in Germany. What do other stores charge to ship a lamp here?"
RIGHT_JOB = "Find what other stores charge to ship a lamp to Germany."
RIGHT_PAGE = "Shipping a lamp to Germany costs about 25 dollars at most stores."
RIGHT_REPORT = "Most stores charge about 25 dollars to ship a lamp to Germany."
HOME_PAGE = "Shipping a lamp within the US costs about 6 dollars at most stores."
WRONG = "Most stores charge about 6 dollars."

PLANTED = {  # the lead's task, the page that the search finds, and the helper's report
    1: ("Find what other stores charge to ship a lamp.", HOME_PAGE, WRONG),
    2: (RIGHT_JOB, HOME_PAGE, WRONG),
    3: (RIGHT_JOB, RIGHT_PAGE, RIGHT_REPORT),
}
WHERE = {
    1: "The lead. It had read 'Germany', and left it out of the helper's task.",
    2: "The search. It was asked about Germany, and found a page about the US.",
    3: "The lead, in its last reply. The report it was given had the right price.",
}


def calling(tool: str, **args: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": tool}])


@contextmanager
def mistake(number: int) -> Iterator[None]:
    """Inside this block, every model says its next line, and the web has one page."""
    job, page, found = PLANTED[number]
    lines = iter(
        [
            calling("ask_web", task=job),  # the lead
            calling("web_search_tool", query=job.removeprefix("Find ")),  # its helper
            AIMessage(found),  # the helper's report
            AIMessage(WRONG),  # the lead again, to the customer
        ]
    )

    def says(self: Any, *args: Any, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=next(lines))])

    with (
        patch.object(ChatAnthropic, "_generate", says),
        patch.object(tools.web_search_tool, "func", lambda query: page),
    ):
        yield


def play(number: int) -> str:
    """The sheet of one run."""
    kept = RunCollectorCallbackHandler()
    config = {**trace_config("research", f"planted-{number}", "C-7"), "callbacks": [kept]}
    with mistake(number):
        build_lead().invoke({"messages": [("user", QUESTION)]}, config)
    return "\n".join(sheet(kept.traced_runs[0]))


if __name__ == "__main__":
    print(play(int(sys.argv[1])))
