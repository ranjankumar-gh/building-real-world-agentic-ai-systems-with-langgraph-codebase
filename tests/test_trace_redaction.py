"""Chapters 20 and 23: no raw address leaves the process in a trace.

These tests drive the path the code really uses. `configure_tracing` builds
and installs the client, `build_resolved_graph` mounts the resolve agent with
the whole `RESOLVE_MIDDLEWARE` stack, and `stream_atlas` or `ainvoke` runs it
under `trace_config`. The LangSmith endpoint is an HTTP server on the loopback
interface that keeps every request body, so whatever is in a kept body is what
would have reached LangSmith, whichever HTTP client the SDK used. It advertises
zstd compression as the hosted API does, and the bodies are decompressed before
they are searched.

`PIIMiddleware` does not cover this sink. langchain 1.7.1 redacts the reply
before it reaches the state or the stream, but the model span still records
the raw reply, and each middleware wrapper now has a span of its own that
records the whole model request. Only the client's anonymizer covers those, so
every scenario has a control that runs the same turn without it.
"""

import asyncio
import copy
import json
import re
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import langsmith as ls
import pytest
import zstandard
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langsmith.anonymizer import create_anonymizer
from langsmith.utils import get_env_var

import atlas.agent as agent_module
from atlas import graph as graph_module
from atlas.memory import profile_ns
from atlas.middleware import EMAIL_PATTERN
from atlas.resolve import build_resolved_graph
from atlas.security import AtlasContext
from atlas.stream import stream_atlas
from atlas.tracing import configure_tracing, mask_email, trace_config

ADDRESS = "jane.doe@example.com"
ANY_ADDRESS = re.compile(rb"[\w.+-]+@[\w-]+\.[\w.-]+")
SPLIT = ["Reach ", "me at jane", ".doe@exa", "mple", ".com today."]


class _Collector(BaseHTTPRequestHandler):
    """The LangSmith API, as far as a tracing client can tell."""

    def _answer(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
            return self.rfile.read(int(self.headers.get("Content-Length", 0)))
        parts = []
        while size := int(self.rfile.readline().split(b";")[0], 16):
            parts.append(self.rfile.read(size))
            self.rfile.readline()
        self.rfile.readline()
        return b"".join(parts)

    def do_GET(self) -> None:
        flags = {"zstd_compression_enabled": True}
        self._answer({"version": "0.12.0", "instance_flags": flags})

    def _keep(self) -> None:
        body = self._body()
        encoding = self.headers.get("Content-Encoding", "")
        if encoding == "zstd":
            reader = zstandard.ZstdDecompressor().stream_reader(
                body, read_across_frames=True
            )
            body = reader.read()
        self.server.encodings.add(encoding)  # type: ignore[attr-defined]
        self.server.bodies.append(body)  # type: ignore[attr-defined]
        self._answer({})

    do_POST = do_PATCH = _keep

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def langsmith_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    server.bodies, server.encodings = [], set()  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("ATLAS_LANGSMITH_KEY", "not-a-real-key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", url)
    # configure_tracing assigns these itself; setenv makes monkeypatch undo it.
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(name, "unset-by-test")
    # tests/conftest.py switches these older names off, and the SDK reads them.
    for name in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    get_env_var.cache_clear()  # the SDK caches each variable it has read
    yield server
    ls.configure(client=None)
    server.shutdown()
    server.server_close()
    monkeypatch.undo()
    get_env_var.cache_clear()


class _AddressModel(BaseChatModel):
    """First call: a tool call whose arguments carry the address, some of it
    deeply nested. Second call: a reply with the address split across deltas."""

    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "address"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_AddressModel":
        return self

    def _reply(self) -> AIMessage:
        self.calls += 1
        if self.calls > 1:
            return AIMessage("".join(SPLIT))
        nested: Any = ADDRESS
        for level in range(12):
            nested = {f"level{level}": nested} if level % 2 else [nested]
        args = {"query": f"refund window for {ADDRESS}", "nested": nested}
        return AIMessage(
            "", tool_calls=[{"name": "search_kb", "args": args, "id": "call-1"}]
        )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._reply())])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._reply()
        if reply.tool_calls:
            [call] = reply.tool_calls
            chunk = {**call, "args": json.dumps(call["args"]), "index": 0}
            yield ChatGenerationChunk(
                message=AIMessageChunk("", tool_call_chunks=[chunk])
            )
            return
        for delta in SPLIT:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=delta))
            if run_manager:
                run_manager.on_llm_new_token(delta, chunk=chunk)
            yield chunk


def _production_graph(monkeypatch: pytest.MonkeyPatch):
    class _Answer:
        route = "answer"

    monkeypatch.setattr(graph_module, "classify", lambda messages: _Answer())
    monkeypatch.setattr(agent_module, "model", _AddressModel())
    graph = build_resolved_graph()
    # What recall loads for this customer, and the reference text carries.
    graph.store.put(profile_ns("C-1"), "contact", {"value": ADDRESS})
    return graph


def _run(graph: Any, how: str) -> None:
    inputs = {
        "messages": [{"role": "user", "content": f"I am {ADDRESS}"}],
        "ticket": {"id": "T-1001", "customer_id": "C-1", "reply_to": ADDRESS},
    }
    config = trace_config("support", f"trace-{how}", "C-1")
    context = AtlasContext(role="support_agent", customer_id="C-1")
    if how == "stream":
        list(stream_atlas(inputs, config, graph=graph, context=context))
    elif how == "ainvoke":
        asyncio.run(graph.ainvoke(inputs, config, context=context))
    else:
        graph.invoke(inputs, config, context=context)


def _ready(client: ls.Client) -> ls.Client:
    """The client asks the server in the background whether it takes zstd, and sends
    whatever comes earlier uncompressed. So wait for the answer before the run."""
    end = time.monotonic() + 30
    while client.compressed_traces is None and time.monotonic() < end:
        time.sleep(0.01)
    return client


def _sent(server: ThreadingHTTPServer, client: ls.Client) -> bytes:
    client.flush()
    assert "zstd" in server.encodings  # type: ignore[attr-defined]
    return b"\n".join(server.bodies)  # type: ignore[attr-defined]


@pytest.mark.parametrize("how", ["invoke", "stream", "ainvoke"])
def test_a_production_turn_exports_no_address(langsmith_api, monkeypatch, how):
    client = _ready(configure_tracing("dev"))

    _run(_production_graph(monkeypatch), how)
    sent = _sent(langsmith_api, client)

    # The capture saw the turn: root span, tool call, wrapper span, reply.
    for expected in (b"atlas-support", b"search_kb", b"PIIMiddleware[email]"):
        assert expected in sent
    assert b"Reach me at [REDACTED_EMAIL] today." in sent
    assert not ANY_ADDRESS.search(sent)


def test_an_address_three_objects_deep_in_an_argument_is_masked():
    """The SDK's default walk stops ten containers down. In a model span's
    outputs, `args` is the ninth, so this shape was sent unmasked."""
    args = {"customer": {"contact": {"email": ADDRESS}}}
    message = {"kwargs": {"tool_calls": [{"name": "search_kb", "args": args}]}}
    outputs = {"generations": [[{"message": message}]]}

    assert ADDRESS in json.dumps(
        create_anonymizer([{"pattern": EMAIL_PATTERN}])(copy.deepcopy(outputs))
    )
    assert ADDRESS not in json.dumps(mask_email(outputs))


@pytest.mark.parametrize("how", ["invoke", "stream", "ainvoke"])
def test_without_the_anonymizer_the_same_turn_exports_the_address(
    langsmith_api, monkeypatch, how
):
    """The control: PIIMiddleware is in the stack and the trace is raw."""
    client = _ready(configure_tracing("dev"))
    client._anonymizer = None

    _run(_production_graph(monkeypatch), how)

    assert f"Reach me at {ADDRESS} today.".encode() in _sent(langsmith_api, client)


def test_an_exception_that_quotes_the_address_is_masked_in_the_span(
    langsmith_api, monkeypatch
):
    """A failed step's `error` field holds the message and the traceback."""
    client = _ready(configure_tracing("dev"))
    graph = _production_graph(monkeypatch)

    def refuse(messages: list) -> None:
        raise ValueError(f"cannot classify a turn from {ADDRESS}")

    monkeypatch.setattr(graph_module, "classify", refuse)
    _run(graph, "invoke")  # Chapter 10's handler passes the customer to a person
    sent = _sent(langsmith_api, client)

    assert b"cannot classify a turn from [REDACTED_EMAIL]" in sent
    assert not ANY_ADDRESS.search(sent)
