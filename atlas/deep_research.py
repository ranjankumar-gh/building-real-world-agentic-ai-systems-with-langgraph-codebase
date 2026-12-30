"""Chapter 18 - Atlas's deep research agent, on a ready-made setup.

`create_deep_agent` brings the parts that Chapters 16 and 17 built by hand: a tool that
starts helpers (`task`), file tools, and a rule that summarizes a long conversation.
This module takes out what the job doesn't need and adds what the setup doesn't have.

What it takes out. The setup's general helper is switched off, with
`register_harness_profile`, a beta API that applies only to a model named with its
provider. The lead can't look
anything up. It lists and reads files, and starts `source_researcher`, which looks up a
source and writes the finding, and can't read the customer's files. Nobody gets the
edit, delete, and search tools.

What it adds:

- Limits. `MAX_HELPERS` for one question, `MAX_STEPS` tools for the lead, and
  `MAX_LOOKUPS` tools for each helper. That's at most 41 calls to the model by the lead
  and 8 by each of 10 helpers: 121, not counting the setup's own summaries.
- A report for a helper that fails. Without `ToolErrorMiddleware`, one failure raises
  out of the whole run.
- `HonestList`. The list of sources is the model's own (`TodoListMiddleware`, opt-in
  since deepagents 0.7), and LangChain's tool only stores it. `HonestList` opens a
  source again if it's marked done without a finding from this question, and puts back
  one that has gone. "SLA page (not needed: it's about delivery)" is the way to let one
  go. `left_open` and `not_needed` tell the caller, whatever the report claims.
- `FindingsOnly`. The helper can write only the finding for a source that it has just
  read. So an unreadable source has no finding, and stays open.
- `InjectionGuard` on every agent (Chapter 23), because the lead reads what a helper
  wrote about a stranger's page, next week too.

What this doesn't do. A finding proves that the source was read, and not that what's
written about it is right. Two helpers sent to one source write one file, and the last
one wins. Two questions at once from one customer share the files, so one's finding can
count for the other's source. The lead may never add a source it should have. Nothing
says when the answer is good enough, or limits how long a model call takes, or the whole
run. After a crash, ten more helpers can start. The lead reads the customer's files and
then names the helper's source, so a stranger's page could still ask it to put her words
into a name.

Who can read the files. `research_namespace` puts them under the customer, so the lead
can read them in every later conversation of theirs. The setup also saves the old part
of a summarized conversation there, word for word, email addresses included, and very
long lookup results. `erase_customer` deletes them all. An id that could widen a match
in the store is refused (`SAFE_ID`, Chapter 13). A `Runtime` doesn't carry `config`, so
the id comes from `get_config()`.

Chapter 19 streams the line that `source_lookup` sends with `get_stream_writer()`, which
works only inside a run. Chapter 20 finds helpers by `source_researcher`'s name.
"""

import posixpath
import re
from collections.abc import Awaitable, Callable, Collection
from datetime import UTC, datetime
from typing import Annotated, Any, NotRequired

from deepagents import (
    FilesystemMiddleware,
    FilesystemPermission,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends.protocol import ReadResult
from deepagents.backends.store import StoreBackend
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
)
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config, get_stream_writer
from langgraph.runtime import Runtime
from langgraph.types import Command

from atlas.memory import SAFE_ID, build_dev_store
from atlas.models import claude
from atlas.research import (
    SECONDS,
    NoAnswer,
    SourceUnavailable,
    in_time,
    search_source,
)
from atlas.research_lead import MAX_LOOKUPS, LastWord, say_no_report
from atlas.security import (
    UNTRUSTED_NOTE,
    WITHHELD,
    InjectionGuard,
    screen_untrusted,
    tag_untrusted,
)

MAX_HELPERS = 10  # for one question, however many sources end up on the list
MAX_STEPS = 40  # tools that the lead can call for one question, helpers included


@tool
def source_lookup(source: str) -> str:
    """Look up findings for a single research source."""
    writer = get_stream_writer()  # Chapter 19: progress, and never what it was given
    writer({"progress": "checking a source"})
    try:
        text = in_time(SECONDS, search_source, source)
    except (SourceUnavailable, NoAnswer) as exc:
        return f"error: {exc}"  # as in Chapter 17: a missing source is a result
    return screen_untrusted(text, source)  # Chapter 23: withheld or tagged


def research_namespace(runtime: Runtime) -> tuple[str, str, str]:
    """One customer's files. An id that could widen a match in the store is refused."""
    customer_id = get_config()["configurable"]["customer_id"]
    if not SAFE_ID.fullmatch(customer_id):
        raise ValueError(f"unsafe customer id: {customer_id!r}")
    return ("customer", customer_id, "research")


# Chapter 9 / Chapter 13 dev defaults; production swaps both.
checkpointer = InMemorySaver()
store = build_dev_store()
backend = StoreBackend(store=store, namespace=research_namespace)


# --- What the setup doesn't have: an honest list, and limits. ---------------

Todos = list[dict]
NOT_NEEDED = re.compile(r"(.+?) \(not needed: (.*\S.*)\)")


def finding(source: str) -> str:
    """Where a source's finding is kept. The setup tidies paths, so this does too."""
    return posixpath.normpath(f"/findings/{source}.md".replace("\\", "/"))


def named(item: dict) -> str:
    """The source, without the reason for leaving it out."""
    match = NOT_NEEDED.fullmatch(item["content"])
    return match[1] if match else item["content"]


def honest(new: Todos, old: Todos, on_file: Collection[str]) -> tuple[Todos, list[str]]:
    """The list to keep, and what was changed in the lead's version of it."""
    todos, notes = [], []
    for item in new:
        left_out = NOT_NEEDED.fullmatch(item["content"])
        proven = left_out or finding(item["content"]) in on_file
        if item["status"] == "completed" and not proven:
            item = {**item, "status": "pending"}
            notes.append(f"{item['content']} is open again: it has no finding yet.")
        todos.append(item)
    for item in old:
        if named(item) not in map(named, new):
            todos.append(item)
            notes.append(f"{item['content']} is back on the list.")
    return todos, notes


def left_open(result: dict) -> list[str]:
    """What the run didn't finish, from its own list and not from its report."""
    todos = result.get("todos")
    if not todos:
        return ["there was no list of sources"]
    return [item["content"] for item in todos if item["status"] != "completed"]


def not_needed(result: dict) -> dict[str, str]:
    """The sources that the lead left out, each with its reason."""
    done = [t for t in result.get("todos") or [] if t["status"] == "completed"]
    matches = (NOT_NEEDED.fullmatch(t["content"]) for t in done)
    return {match[1]: match[2] for match in matches if match}


class ListState(AgentState):
    began: Annotated[NotRequired[str], PrivateStateAttr]


class HonestList(AgentMiddleware):
    """Compares every `write_todos` with the files, and starts each question clean."""

    state_schema = ListState

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any]:
        return {"todos": [], "began": datetime.now(UTC).isoformat()}

    def _claimed(self, request: ToolCallRequest) -> list[str]:
        """The files that would have to exist."""
        if request.tool_call["name"] != "write_todos":
            return []
        try:
            todos = request.tool_call["args"]["todos"]
            done = [t["content"] for t in todos if t["status"] == "completed"]
            return [finding(source) for source in done]
        except (KeyError, TypeError):  # the list tool says what's wrong with it
            return []

    def _corrected(
        self, request: ToolCallRequest, files: dict[str, ReadResult]
    ) -> tuple[ToolCallRequest, list[str]]:
        if request.tool_call["name"] != "write_todos":
            return request, []
        began = request.state["began"]
        on_file = {
            path
            for path, read in files.items()
            if read.file_data
            and read.file_data["content"].strip()
            and read.file_data.get("modified_at", "") >= began
        }
        old = request.state.get("todos") or []
        try:
            todos, notes = honest(request.tool_call["args"]["todos"], old, on_file)
        except (KeyError, TypeError):
            return request, []
        call = {**request.tool_call, "args": {"todos": todos}}
        return request.override(tool_call=call), notes

    def _told(
        self, answer: ToolMessage | Command, notes: list[str]
    ) -> ToolMessage | Command:
        """The lead hears about it in our words, after what the list tool says."""
        if notes and isinstance(answer, Command) and isinstance(answer.update, dict):
            for message in answer.update["messages"]:
                message.content += "\n" + "\n".join(notes)
        return answer

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        files = {path: _read(path) for path in self._claimed(request)}
        request, notes = self._corrected(request, files)
        return self._told(handler(request), notes)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        files = {path: await _aread(path) for path in self._claimed(request)}
        request, notes = self._corrected(request, files)
        return self._told(await handler(request), notes)


def _read(path: str) -> ReadResult:
    try:
        return backend.read(path)
    except ValueError as exc:  # not a name that a file can have
        return ReadResult(error=str(exc))


async def _aread(path: str) -> ReadResult:
    try:
        return await backend.aread(path)
    except ValueError as exc:
        return ReadResult(error=str(exc))


FAILED = tag_untrusted("error:", "source_lookup").removesuffix("</untrusted-content>")


def sources_read(messages: list[Any]) -> set[str]:
    """The sources that this helper has looked up, and got something back from."""
    asked = {
        call["id"]: call["args"].get("source")
        for message in messages
        if message.type == "ai"
        for call in message.tool_calls
        if call["name"] == "source_lookup"
    }
    return {
        str(asked[m.tool_call_id])
        for m in messages
        if m.type == "tool" and m.tool_call_id in asked
        if m.status != "error" and m.text != WITHHELD and not m.text.startswith(FAILED)
    }


class FindingsOnly(AgentMiddleware):
    """A helper writes one thing: the finding for a source that it has just read."""

    def _refusal(self, request: ToolCallRequest) -> ToolMessage | None:
        call = request.tool_call
        if call["name"] != "write_file":
            return None
        path = str(call["args"].get("file_path")).replace("\\", "/")
        read = {finding(s) for s in sources_read(request.state["messages"])}
        if posixpath.normpath(path) not in read:
            why = "You can only write the finding for a source that you've read."
        elif not str(call["args"].get("content") or "").strip():
            why = "The finding is empty."
        else:
            return None
        return ToolMessage(
            f"Nothing was written. {why} If you couldn't read it, report that.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        return self._refusal(request) or await handler(request)


def rules(steps: int, *file_tools: str) -> list[AgentMiddleware]:
    """For one agent: how many tools it can call, and which file tools it has."""
    return [
        ModelCallLimitMiddleware(run_limit=steps + 1),
        ToolCallLimitMiddleware(run_limit=steps),
        LastWord(steps),
        FilesystemMiddleware(backend=backend, tools=list(file_tools)),
        InjectionGuard(),  # Chapter 23: files and reports are outside text too
    ]


# --- The lead and its helper. -----------------------------------------------

source_researcher = {
    "name": "source_researcher",
    "description": "Investigates one research source and writes a finding to disk.",
    "system_prompt": (
        "Investigate the assigned source using source_lookup. Write your finding to "
        "/findings/<source>.md via write_file. Investigate only the assigned source. "
        "If it can't be read, write no finding, and say so in your report. In your "
        f"report, name any other source that the finding points to. {UNTRUSTED_NOTE}"
    ),
    "tools": [source_lookup],
    "middleware": [FindingsOnly(), *rules(MAX_LOOKUPS, "read_file", "write_file")],
    # `read_file` can't be taken out. It's for a lookup so long that the setup saves it.
    "permissions": [
        FilesystemPermission(operations=["read"], paths=["/large_tool_results/**"]),
        FilesystemPermission(operations=["read"], paths=["/**"], mode="deny"),
    ],
}

subagents = [source_researcher]

LEAD = (
    "You are Atlas's deep research agent. You can't look anything up yourself. "
    "Delegate each source to source_researcher via the task tool. If a report points "
    "to a source that the request needs, add it to your list. Then compose a final "
    "report from the files under /findings/, and name every source that's still open "
    f"or that you left out. {UNTRUSTED_NOTE}"
)

LIST = (
    "Keep the list of sources with write_todos: one item for each source, written "
    "exactly as the source's name, and nothing else. Send the whole list every time. "
    "Mark a source completed when its finding is under /findings/. If a source turns "
    "out not to matter, write it as `name (not needed: your reason)` and mark it "
    "completed. Don't remove one."
)
# LangChain's own words tell the model to remove tasks that no longer matter.
list_of_sources = TodoListMiddleware(
    system_prompt=LIST, tool_description="Replace the list of sources."
)

# No general helper: this job doesn't need one, and it wouldn't get the rules here.
register_harness_profile(
    "anthropic:claude-sonnet-5",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)
    ),
)

deep_research_agent = create_deep_agent(
    model=claude(),
    system_prompt=LEAD,
    subagents=subagents,
    middleware=[
        HonestList(),
        *rules(MAX_STEPS, "ls", "read_file"),
        ToolCallLimitMiddleware(tool_name="task", run_limit=MAX_HELPERS),
        ToolErrorMiddleware(say_no_report, tools=["task"]),
        list_of_sources,
    ],
    backend=backend,
    checkpointer=checkpointer,
    store=store,
)
