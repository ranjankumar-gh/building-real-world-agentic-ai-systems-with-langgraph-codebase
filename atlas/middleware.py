"""Chapter 8, "The Middleware System" - the rules around Atlas's agent loop.

Each rule covers every model call or every tool call, so it lives here and not in
`atlas/tools.py`. `atlas/resolve_guarded.py` puts them around Resolve, in order.

- `call_limit` ends a run after eight model calls. A paused run that resumes counts
  from zero again.
- `pii` is a `PIIMiddleware` that replaces email addresses in what customers write
  and in the text of the model's replies. It doesn't touch tool results, tool
  arguments, the model's thinking, traces, or the checkpoint saved when a message
  arrives. `PIIMiddleware` names itself by `pii_type` alone, so two instances for
  one type (one for input, one for output) make `create_agent` raise
  `AssertionError: Please remove duplicate middleware instances.` One instance
  with both flags covers both directions.
- `summarizer` replaces old messages with a summary past a token threshold, in
  the saved conversation. Chapter 12's budget trims only what one call sees.
- `approval` is a `RecordingApproval`, a `HumanInTheLoopMiddleware` that pauses
  after the model on a call that would close a ticket, and writes the ids of the calls
  a human approved (or edited) to the `approved_calls` state key. An edit's new
  arguments travel in a private state key `HumanInTheLoopMiddleware` declares, so
  `ApprovalState` extends that middleware's own schema: with a plain `AgentState`
  the edit would be dropped without an error and the model's arguments would run
  (langchain 1.7.1). Without a checkpointer the pause stops the run but can never
  resume it; Chapter 9 adds the checkpointer and Chapter 11 operates the pause.
- `AuthorityGate` logs every tool call that reaches the tools node, with addresses
  masked, and refuses `set_ticket_status(..., "resolved")` unless `approval`
  recorded that exact call. `HumanInTheLoopMiddleware` leaves an approved call
  exactly as it leaves one it never paused on, so without the record the gate
  could not tell them apart.
- `failed_reads` turns a failed lookup into an error the model can read.
- `failed_changes` and `StopWhenUnsure` (Chapter 10) do the same for a failed
  change, except that the run then ends and a person takes over.

List order is nesting order (first = outermost). `approval` sits outside the gate
so that the gate logs and checks the arguments a reviewer edited in, which
`approval` substitutes in its own `wrap_tool_call`.

Chapter 20, "Observability and Debugging with LangSmith", closes a gap
between `pii`'s wire-level redaction and what LangSmith's tracing client
records - see "The PII redaction ordering bug, made concrete". `pii`
redacting the stream says nothing about what a trace stores; the two are
independent sinks fed by independent mechanisms. `EMAIL_PATTERN` is the one
shared definition of what counts as an email: its `.pattern` string form is
`pii`'s `detector=` (matching `PIIMiddleware`'s actual contract - a custom
`detector` is a callable returning `list[PIIMatch]` or a plain regex pattern
string; a callable returning a *redacted string* - the earlier draft's
mistake - raises `AttributeError: 'str' object has no attribute 'get'` the
moment content is scanned). `atlas/tracing.py`'s trace anonymizer uses the same compiled
pattern, and `redact_email` applies it to a plain string; all three write
`[REDACTED_EMAIL]`, `PIIMiddleware`'s own token, so every sink agrees.
"""

import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
    hook_config,
)
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from atlas.tools import READS

log = logging.getLogger("atlas")

# --- PII redaction: redact email addresses in, and again out. ----------------
# One PIIMiddleware instance covers both directions - two separate instances
# for the same pii_type collide on create_agent's duplicate-middleware check
# (both resolve to the name "PIIMiddleware[email]"). See the module docstring.

# Chapter 20: the ONE shared definition of "what is an email" - PIIMiddleware
# below uses its .pattern string as a detector; atlas/tracing.py's trace
# anonymizer uses the compiled pattern directly, as redact_email does.
EMAIL_PATTERN = re.compile(r"(?:(?<![\w.+-])[\w.+-]+|[\w.+-]{1,64})@[\w-]+\.[\w.-]+")

pii = PIIMiddleware(
    "email",
    strategy="redact",
    apply_to_input=True,
    apply_to_output=True,
    detector=EMAIL_PATTERN.pattern,
)


def redact_email(text: str) -> str:
    """Atlas's own string-level redaction, built from the same EMAIL_PATTERN
    passed to `pii` above and the same token it writes - so the wire and the
    trace (atlas/tracing.py's anonymizer) never disagree about what
    "redacted" means.
    """
    return EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)


# The detector is a regex pattern string, not a callable. `detector=` accepts None
# (its own built-in detector), a pattern string, or a callable that returns
# `list[PIIMatch]`. A callable that returns a *redacted string*, as `redact_email`
# does, satisfies none of those and breaks the moment content is scanned.

# --- History summarization: bound context growth, keep recent turns. -------
summarizer = SummarizationMiddleware(
    model=init_chat_model("claude-sonnet-5"),
    trigger=("tokens", 4000),  # summarize once history crosses 4k tokens
    keep=("messages", 20),  # always keep the 20 most recent messages verbatim
)

# Writes that change a ticket's terminal state need a human (full HITL: Ch 11).
_NEEDS_APPROVAL = {"set_ticket_status"}


class AuthorityGate(AgentMiddleware):
    """Log every tool call; refuse a terminal ticket write no human approved."""

    def _refusal(self, request: ToolCallRequest) -> ToolMessage | None:
        name, args = request.tool_call["name"], request.tool_call["args"]
        log.info("tool_call name=%s args=%s", name, redact_email(str(args)))
        if name not in _NEEDS_APPROVAL or args.get("status") != "resolved":
            return None
        if request.tool_call["id"] in request.state.get("approved_calls", []):
            return None
        return ToolMessage(
            "Blocked: marking a ticket resolved requires human approval.",
            tool_call_id=request.tool_call["id"],
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        refusal = self._refusal(request)
        return handler(request) if refusal is None else refusal

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        refusal = self._refusal(request)
        return await handler(request) if refusal is None else refusal


# --- A failed lookup the model can see. --------------------------------------
# At the pins the tools node re-raises any exception a tool raises, so a search
# that is down would end the run, and leave a tool call without an answer in a
# saved conversation (Chapter 7). This layer answers the call instead. It covers
# only the tools that read: nothing was changed, so "nothing was read" is true.
# A tool that changes something may have changed it before it failed, so its error
# still stops the run, and what to do next is not the model's to choose.
# `READS` names them, in atlas/tools.py.


def say_it_failed(exc: Exception, request: ToolCallRequest) -> str:
    """The model hears that nothing was read; the details stay in the log."""
    log.error("%s failed", request.tool_call["name"], exc_info=exc)
    return (
        "The lookup failed, so nothing was read. "
        "Tell the customer so, and don't answer from memory."
    )


failed_reads = ToolErrorMiddleware(say_it_failed, tools=READS)

# --- A limit on one run. -----------------------------------------------------
# create_agent's own backstop is about 5,000 model calls (Chapter 6). Eight is a
# judgment: the longest run this agent should need is four or five. Resuming after an
# approval starts the count again, so it doesn't bound a question. At the limit the
# run ends with LangChain's own message, "Model call limits exceeded: ...".
call_limit = ModelCallLimitMiddleware(run_limit=8)


# --- Human approval: pause, then record what the human let through. --------
# Without a checkpointer the pause stops the run but can never resume it
# (Ch 9 adds the checkpointer; Ch 11 decides what to ask about, and which edits
# count). Until v1.3's Chapter 11, `approval` asked about every change of status.


class ApprovalState(HumanInTheLoopMiddleware.state_schema):  # carries edits too
    approved_calls: NotRequired[list[str]]  # tool-call ids a human let through


_EDITS = "hitl_edited_tool_calls"  # where the ready-made rule keeps a reviewer's edits


def same_job(call: ToolCall, edit: dict[str, Any]) -> bool:
    """A reviewer may change what is done to a ticket, not which tool or ticket."""
    ticket = call["args"].get("ticket_id")
    return edit["name"] == call["name"] and edit["args"].get("ticket_id") == ticket


def other_job(call: ToolCall) -> ToolMessage:
    return ToolMessage(
        "Not done: the reviewer's change was for another tool or another ticket.",
        name=call["name"],
        tool_call_id=call["id"],
        status="error",
    )


class RecordingApproval(HumanInTheLoopMiddleware):
    """Pause for a human, then record which paused calls went ahead."""

    state_schema = ApprovalState

    def after_model(
        self, state: ApprovalState, runtime: Runtime
    ) -> dict[str, Any] | None:
        update = super().after_model(state, runtime)
        if "messages" not in (update or {}):
            return update  # nobody was asked, though an old edit may need dropping
        ai_msg, *answered = update["messages"]
        edits = update[_EDITS]
        for call in ai_msg.tool_calls:
            if call["id"] in edits and not same_job(call, edits[call["id"]]):
                del edits[call["id"]]  # answered here, so the call never runs
                answered.append(other_job(call))
        answered_ids = {m.tool_call_id for m in answered}
        approved = [
            call["id"]
            for call in ai_msg.tool_calls
            if (config := self.interrupt_on.get(call["name"]))
            and self._should_interrupt(call, config, state, runtime)  # it was asked
            and call["id"] not in answered_ids
        ]
        return {**update, "messages": [ai_msg, *answered], "approved_calls": approved}


def closes_the_ticket(request: ToolCallRequest) -> bool:
    return request.tool_call["args"].get("status") == "resolved"


# Chapter 11: a person is asked only before a ticket is closed. The other statuses
# leave it with somebody who will look at it again. "respond" isn't on the list,
# because it would tell the model that the change was made when it wasn't.
approval = RecordingApproval(
    interrupt_on={
        "set_ticket_status": {
            "allowed_decisions": ["approve", "edit", "reject"],
            "when": closes_the_ticket,
        }
    },
    interrupt_mode="batched",  # what `after_model` above is written for
)


# --- A failed change: nobody knows whether it was made. ----------------------
# Chapter 10. `failed_reads` leaves a failed change to end the run, with its call
# unanswered in the saved conversation. These two rules answer the call truthfully
# and end the run themselves, before the model can choose what to do next. They
# cover a tool that fails while the program lives. A killed program still leaves
# the call open, and carrying on makes the change again.
UNSURE = "Nobody knows whether this was done."


def say_nobody_knows(exc: Exception, request: ToolCallRequest) -> str:
    log.error("%s: no answer", request.tool_call["name"], exc_info=exc)
    return UNSURE


class FailedChanges(ToolErrorMiddleware):
    """An agent takes one rule of each name, and `failed_reads` has the other."""


failed_changes = FailedChanges(say_nobody_knows, tools=["set_ticket_status"])


class StopWhenUnsure(AgentMiddleware):
    """End the run after such an answer, and say that a person will check."""

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Runtime) -> dict[str, Any] | None:
        for message in reversed(state["messages"]):
            if not isinstance(message, ToolMessage):
                return None  # past the newest results, and none of them was unsure
            if message.content == UNSURE:
                sorry = "I couldn't confirm that change, so a person will check it."
                return {"messages": [AIMessage(sorry)], "jump_to": "end"}
        return None
