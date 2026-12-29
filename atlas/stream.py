"""Chapter 19, "Streaming" - everything that a run sends, for the people who build it.

A customer sees atlas/live.py, which never passes on a word that a model wrote. This is
the other view: `stream_atlas` runs a compiled graph and yields every step's update,
every model's text, and every tool's own progress, with email addresses masked. Show it
to a developer who may read the conversation, and to nobody else. It masks addresses, and
it can't tell a name, a phone number, or a wrong claim.

`version="v2"` is passed on purpose. The default of `stream()` is still "v1" in langgraph
1.3.6, and there the shape of a chunk depends on `stream_mode`. With "v2" it's always
`{"type": mode, "ns": namespace_tuple, "data": payload}`. `ns` is `()` for the graph's
own steps, which becomes `("main",)` here, and otherwise the path of the step that
started the inner graph.

The masking is here because nothing earlier covers the whole stream. With
`PIIMiddleware(apply_to_output=True)`, langchain 1.7 masks a model's reply before
`stream()` sends it, and the reply arrives whole. A tool call's arguments, a tool's
result and progress, and the models outside that agent stay as they are. Where a model
does send pieces, `hold_back` keeps the last word until the next space, so an address
that was split across pieces is masked whole. Text that has no spaces is held to its end,
and a run that fails never sends what was held.

The loop that reads `stream_atlas` is the loop that drives the run. If the reader stops,
so does the run, after the step it's in. atlas/live.py gives a run a thread of its own.

`context=` goes to the graph. The module-level graph ignores it. The one from
`build_resolved_graph()` needs an `AtlasContext` (Chapter 23), because its rules read
`customer_id` from it.
"""

from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langgraph.pregel import Pregel
from langgraph.types import Interrupt

from atlas.graph import graph as atlas_graph
from atlas.middleware import EMAIL_PATTERN

REDACTED = "[REDACTED_EMAIL]"  # PIIMiddleware's own token, so both sinks agree


def redact(value: Any) -> Any:
    """Mask every email address in an event payload, however deep it sits."""
    if isinstance(value, str):
        return EMAIL_PATTERN.sub(REDACTED, value)
    if isinstance(value, BaseMessage):
        update: dict[str, Any] = {"content": redact(value.content)}
        if isinstance(value, AIMessage):
            update["tool_calls"] = redact(value.tool_calls)
        return value.model_copy(update=update)
    if isinstance(value, Interrupt):
        return Interrupt(value=redact(value.value), id=value.id)
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item) for item in value)
    return value


def hold_back(held: dict[str, str], chunk: AIMessageChunk) -> AIMessageChunk:
    """Release a token stream only up to its last whitespace, so an address
    split across deltas is redacted whole. The model's final chunk
    (`chunk_position="last"`) releases the rest. Tool-call chunks pass
    through, redacted fragment by fragment; the whole call, redacted as one,
    arrives on `updates`."""
    key = chunk.id or ""
    text = held.pop(key, "") + chunk.text
    if chunk.chunk_position == "last":
        cut = len(text)
    else:
        cut = max(text.rfind(" "), text.rfind("\n"), text.rfind("\t")) + 1
    if cut < len(text):
        held[key] = text[cut:]
    return AIMessageChunk(
        content=redact(text[:cut]),
        id=chunk.id,
        chunk_position=chunk.chunk_position,
        tool_call_chunks=redact(chunk.tool_call_chunks),
    )


def stream_atlas(
    inputs: dict, config: dict, graph: Pregel = atlas_graph, context: Any = None
) -> Iterator[dict]:
    """Multiplex step status, tokens, and tool progress into one tagged,
    redacted stream."""
    held: dict[str, str] = {}  # per model call: text not yet safe to send
    for chunk in graph.stream(
        inputs,
        config,
        context=context,  # the run's AtlasContext, when the graph reads one
        stream_mode=["updates", "messages", "custom"],
        subgraphs=True,
        version="v2",
    ):
        data = chunk["data"]
        if chunk["type"] == "messages" and isinstance(data[0], AIMessageChunk):
            data = (hold_back(held, data[0]), redact(data[1]))
        else:
            data = redact(data)  # updates, custom, whole messages
        yield {
            "kind": chunk["type"],  # "updates" | "messages" | "custom"
            "source": chunk["ns"] or ("main",),
            "data": data,
        }
