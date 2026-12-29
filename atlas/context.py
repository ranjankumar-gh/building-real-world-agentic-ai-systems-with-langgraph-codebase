"""Chapter 12, "Context Engineering" - the context budget.

`Budget` says how many tokens of each model call go to the conversation and how many
to looked-up articles. `BUDGET` is Atlas's one budget, so its users can't drift apart.

`trim_history` makes the view of a conversation that one model call gets. It returns a
new list and never touches the one it was given, so the saved conversation keeps every
message. Three callers use it: `triage` and `triage_with_command` in atlas/graph.py
(with the scripted Triage of `build_graph(model=...)`), and `ContextBudget`, a rule
that covers every call of the finished Resolve in atlas/agent.py.

Older turns leave whole, so a tool result never loses its call. A summary at the front
stays, because the turns that it replaced are gone from the saved conversation: until
v1.3 the trim cut it first. The newest question is always kept too. Until v1.3 a newest
turn larger than its slice left nothing at all, and the model was called with no
messages. Now `clear_results` empties that turn's older
lookups, and `DoesNotFit` stops the call if that isn't enough. In Triage the graph's
`hand_over` turns the error into a sentence for the customer. In Resolve it ends the run.

`ContextBudget` works in `wrap_model_call`, which changes the request. `before_model`
would change the saved conversation. The system prompt and the tool definitions travel
outside `request.messages`, so they are neither trimmed nor counted.

`select_docs` picks the articles. `retrieve` calls it before `route_after_retrieve`
reads the list. If the best article is larger than the whole slice, the list is empty,
even when a worse article would fit, and then a person gets the question unless another
search finds a best article that fits. The log is the only place that says why.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AnyMessage, HumanMessage, trim_messages
from langchain_core.messages.utils import (
    convert_to_messages,
    count_tokens_approximately,
)

from atlas.state import Doc
from atlas.tools import READS

log = logging.getLogger("atlas")


@dataclass
class Budget:
    """Tokens of each model call, by use. The system prompt, the tool definitions,
    and the reply are outside it, so leave room for them."""

    history: int  # the conversation, with the newest question
    retrieved: int  # looked-up articles


BUDGET = Budget(history=4000, retrieved=2000)  # Atlas's budget

CLEARED = "[Removed to save space. Look it up again if you need it.]"


class DoesNotFit(ValueError):
    """The newest turn, with any summary, is too large even with old lookups cleared."""


def can_be_repeated(message: AnyMessage) -> bool:
    """A lookup's result that's longer than the note. A change's result is the only
    word that the change was made, and a refusal says not to try again."""
    return (
        message.type == "tool"
        and message.name in READS
        and message.status == "success"
        and len(str(message.content)) > len(CLEARED)
    )


def clear_results(turn: list[AnyMessage], max_tokens: int) -> list[AnyMessage]:
    """Clear the oldest lookups of one turn until it fits, if it can. The question,
    every call, every change's result, and what the model hasn't read yet stay whole."""
    turn = list(turn)
    newest_call = max((i for i, m in enumerate(turn) if m.type == "ai"), default=0)
    for i, message in enumerate(turn[:newest_call]):
        if count_tokens_approximately(turn) <= max_tokens:
            break
        if can_be_repeated(message):
            cleared = {"content": CLEARED, "artifact": None}
            turn[i] = message.model_copy(update=cleared)
    return turn


def is_summary(message: AnyMessage) -> bool:
    """LangChain marks the message that its summary rule writes."""
    return message.additional_kwargs.get("lc_source") == "summarization"


def trim_history(messages: list[AnyMessage], max_tokens: int) -> list[AnyMessage]:
    """The newest question and what followed it, then the older turns that fit. What
    comes before the first question goes, even when it would fit, except a summary."""
    messages = convert_to_messages(messages)  # a bare string is a question
    summary = [m for m in messages[:1] if is_summary(m)]  # the old turns are gone
    turns = messages[len(summary) :]
    room = max_tokens - count_tokens_approximately(summary)
    view = trim_messages(
        turns,
        max_tokens=room,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",  # a turn stays or goes as a whole
    )
    if not view:  # the newest turn is too large
        starts = [i for i, m in enumerate(turns) if m.type == "human"]
        view = clear_results(turns[starts[-1] if starts else 0 :], room)
    if (size := count_tokens_approximately([*summary, *view])) > max_tokens:
        raise DoesNotFit(f"The shortest version is {size} tokens, over {max_tokens}.")
    return [*summary, *view]


class ContextBudget(AgentMiddleware):
    """Trim what each model call sees. The saved conversation keeps everything."""

    def __init__(self, budget: Budget) -> None:
        self.budget = budget

    def _view(self, request: ModelRequest) -> ModelRequest:
        view = trim_history(request.messages, self.budget.history)
        return request.override(messages=view)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._view(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._view(request))


def select_docs(docs: list[Doc], max_tokens: int) -> list[Doc]:
    """The best-scored articles that fit. One that can never fit is logged, and if
    that's the best one, nothing is kept: a worse article must not answer for it."""
    kept, used = [], 0
    for rank, doc in enumerate(sorted(docs, key=lambda d: d["score"], reverse=True)):
        cost = count_tokens_approximately([HumanMessage(doc["text"])])
        if cost > max_tokens:
            log.warning("article %s: %d tokens, slice %d", doc["id"], cost, max_tokens)
            if rank == 0:
                return []
        if used + cost <= max_tokens:
            kept.append(doc)
            used += cost
    return kept
