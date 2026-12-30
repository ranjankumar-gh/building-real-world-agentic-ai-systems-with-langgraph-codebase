"""Chapter 24 - atlas/models.py: Atlas's own clients, and a server on this machine that
takes every question and never says a word. No key is needed, and none is looked for:
the client's search for a login on this machine is switched off, and so is its check.
"""

import re
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import date
from functools import partialmethod
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import openai
import pytest
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from atlas import ends, middleware, models, triage
from atlas.graph import build_graph, recall
from atlas.live import Busy
from atlas.memory import LONGEST_QUESTION, profile_ns
from tests.test_door import (  # noqa: F401  (fixtures)
    ADA,
    DSN,
    LEAD,
    door,
    end,
    saves,
    two_customers,
)

needs_a_database = pytest.mark.skipif(not DSN, reason="needs a live Postgres")
PIECE = b'event: ping\r\ndata: {"type": "ping"}\r\n\r\n'


class Server:
    """It counts what it's asked. With `pieces`, it sends one every 0.2 seconds."""

    def __init__(self, pieces: int = 0) -> None:
        self.pieces, self.asked, self.open = pieces, [], []
        self.said = b""
        self.door = socket.create_server(("127.0.0.1", 0))
        threading.Thread(target=self.stay, daemon=True).start()

    def stay(self) -> None:
        while True:
            try:
                line, _ = self.door.accept()
            except OSError:
                return
            self.open.append(line)
            threading.Thread(target=self.serve, args=(line,), daemon=True).start()

    def serve(self, line: socket.socket) -> None:
        try:
            while said := line.recv(65536):
                self.said += said
                if said.startswith(b"POST"):
                    self.asked.append(time.monotonic())
                    if self.pieces:
                        kind = b"Content-Type: text/event-stream\r\n"
                        line.sendall(b"HTTP/1.1 200 OK\r\n" + kind + b"\r\n")
                    for _ in range(self.pieces):
                        time.sleep(0.2)
                        line.sendall(PIECE)
        except OSError:
            pass

    def close(self) -> None:
        """And hang up, so that whoever still waits hears about it."""
        self.door.close()
        for line in self.open:
            with suppress(OSError):
                line.shutdown(socket.SHUT_RDWR)
            line.close()


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Server]]:
    """From here on, `claude()` asks this server, and waits half a second for it."""
    servers = []

    def build(**how: Any) -> Server:
        servers.append(Server(**how))
        port = servers[-1].door.getsockname()[1]
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
        return servers[-1]

    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("anthropic._client.default_credentials", lambda **about: None)
    monkeypatch.setattr(anthropic.Anthropic, "_validate_headers", lambda *a: None)
    monkeypatch.setattr(models, "SECONDS", 0.5)
    yield build
    for server in servers:
        server.close()


def within(seconds: float, do: Callable[[], Any]) -> Any:
    """What came of it, or a failed test, and never a test that hangs."""
    came: list = []

    def work() -> None:
        try:
            came.append(do())
        except Exception as exc:
            came.append(exc)

    threading.Thread(target=work, daemon=True).start()
    until = time.monotonic() + seconds
    while not came and time.monotonic() < until:
        time.sleep(0.05)
    assert came, f"still waiting after {seconds} seconds"
    return came[0]


def test_a_silent_model_is_asked_three_times_and_then_given_up(serve):
    server = serve()
    came = within(20, lambda: models.claude(max_tokens=16_000).invoke("Hello?"))
    assert isinstance(came, anthropic.APITimeoutError)
    assert len(server.asked) == 3
    first, second, third = server.asked
    assert second - first > 0.5 and third - second > 0.5


def test_the_limit_is_on_silence_and_not_on_the_whole_answer(serve):
    """Eight signs of life in 1.6 seconds, with a limit of half a second."""
    server, begun = serve(pieces=8), time.monotonic()
    came = within(20, lambda: list(models.claude(max_retries=0).stream("Hello?")))
    assert isinstance(came, anthropic.APITimeoutError)  # the silence after the last
    assert len(server.asked) == 1 and time.monotonic() - begun > 2


def test_triage_gives_up_and_hands_her_to_a_person(serve, monkeypatch):
    server = serve()
    quick = models.claude(max_tokens=16_000, max_retries=0)
    monkeypatch.setitem(triage.triage_model.__dict__, "_client", quick._client)
    said = {"messages": [HumanMessage("Hello?")]}
    config = {"configurable": {"thread_id": "t"}}
    came = within(30, lambda: build_graph().invoke(said, config))
    assert came["error"] == "triage failed" and "a person" in came["messages"][-1].text
    assert len(server.asked) == 3


@needs_a_database
def test_when_resolve_gives_up_her_conversation_is_free_again(door, serve):  # noqa: F811
    server = serve()
    here = door(model=models.claude(max_tokens=16_000))
    chat = here.message(ADA, "Hello?")
    while not server.asked:
        time.sleep(0.05)
    for do in (
        lambda: here.message(ADA, "Are you there?", chat),
        lambda: here.forget(LEAD, "C-7"),
        lambda: here.hold(LEAD, "C-7", date(2999, 1, 1)),
    ):
        with pytest.raises(Busy):
            do()
    assert "passing you to a person" in within(20, lambda: end(here, ADA, chat))
    assert len(server.asked) == 3
    assert b"max_tokens" in server.said and b'"stream"' not in server.said  # all at once
    server.close()
    here.message(ADA, "Are you there?", chat)
    end(here, ADA, chat)
    here.hold(LEAD, "C-7", date(2999, 1, 1))
    assert ends.on_hold(here.store, "C-7")
    here.end_hold(LEAD, "C-7")
    here.forget(LEAD, "C-7")
    assert list(here.copy.atlas.checkpointer.list(None)) == []


def test_the_limit_reaches_the_line_that_waits():
    """600 seconds, on the clients that the import of Atlas has made."""
    for model in (triage.triage_model, middleware.summarizer.model):
        assert model._client._client.timeout.read == 600


def test_every_model_in_atlas_comes_from_there():
    """A name in quotes would build a model without a limit. These four may: Chapter 1's
    draft, Chapter 2's first agent, a builder that Atlas doesn't call, and a setting."""
    found = {}
    for path in Path(models.__file__).parent.rglob("*.py"):
        code = re.sub(r'""".*?"""', "", path.read_text("utf-8"), flags=re.S)
        for line in code.splitlines():
            if re.search(r'"(anthropic:)?claude-', line.split("#")[0]):
                found.setdefault(path.name, []).append(line.strip())
    assert found == {
        "models.py": [
            'return init_chat_model("claude-sonnet-5", timeout=SECONDS, **settings)'
        ],
        "naive.py": ['model = init_chat_model("claude-sonnet-5")'],
        "hello.py": [found["hello.py"][0]],
        "agent.py": [
            'def build_resolve_agent_from_model_id(model_id: str = "claude-sonnet-5"):'
        ],
        "deep_research.py": ['"anthropic:claude-sonnet-5",'],
    }


@pytest.fixture
def silent_search(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    """`embeddings()` asks this server, and waits half a second. There's no key."""
    server = Server()
    port = server.door.getsockname()[1]
    monkeypatch.setenv("OPENAI_API_KEY", "")  # an empty one, and nobody checks
    for kind in (openai.OpenAI, openai.AsyncOpenAI):
        unchecked = partialmethod(kind.__init__, _enforce_credentials=False)
        monkeypatch.setattr(kind, "__init__", unchecked)
        monkeypatch.setattr(kind, "_validate_headers", lambda *about: None)
    monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setattr(models, "SEARCH_SECONDS", 0.5)
    yield server
    server.close()


def test_a_silent_search_is_asked_twice_and_nothing_is_fetched_first(
    silent_search, monkeypatch
):
    """The file for counting tokens would come from the internet, without a limit."""
    fetched = []
    monkeypatch.setattr("tiktoken.load.read_file", lambda path: fetched.append(path))
    monkeypatch.setattr("tiktoken.get_encoding", lambda name: fetched.append(name))
    monkeypatch.setattr("tiktoken.encoding_for_model", lambda name: fetched.append(name))
    came = within(20, lambda: models.embeddings().embed_query("Hello?"))
    assert isinstance(came, openai.APITimeoutError)
    assert len(silent_search.asked) == 2 and fetched == []


def test_when_the_search_of_her_notes_is_silent_atlas_goes_on_without(silent_search):
    store = InMemoryStore(index={"embed": models.embeddings(), "dims": 1536})
    wish = {"value": "Never call me.", "ticket": "T-1"}
    store.put(profile_ns("C-7"), "contact_call", wish, index=False)
    state = {
        "ticket": {"customer_id": "C-7", "id": "T-2"},
        "messages": [HumanMessage("Hello? " * 10_000)],
    }
    came = within(20, lambda: recall(state, SimpleNamespace(store=store)))
    assert came == {"customer_profile": {"contact_call": "Never call me."}}
    assert len(silent_search.asked) == 2
    assert len(silent_search.said) < 2 * (LONGEST_QUESTION + 2_000)


def test_every_search_model_comes_from_there_too():
    found = [
        path.name
        for path in Path(models.__file__).parent.rglob("*.py")
        if re.search(r"init_embeddings\(|OpenAIEmbeddings", path.read_text("utf-8"))
    ]
    assert found == ["models.py"]
