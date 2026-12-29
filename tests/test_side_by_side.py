"""Chapter 17, "Subgraphs, Parallelism, and Map-Reduce": ten lookups side by side, on
the days when they go wrong.

"Is anything down?" goes to ten status pages. The pages are made up, and no model is
called. `tests/test_research.py` tests each part of `research_graph` on its own.
"""

import os
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable

import pytest

from atlas import research
from atlas.research import (
    SourceRateLimited,
    SourceUnavailable,
    research_builder,
    research_graph,
)
from atlas.run import run_research

NAMES = "email login search files chat calls maps ads pay api"
PAGES = [f"status/{name}" for name in NAMES.split()]
DSN = os.environ.get("ATLAS_POSTGRES_TEST_DSN", "")


class Pages:
    """Ten status pages. `wait` and `fail` say which ones are slow or broken."""

    def __init__(self) -> None:
        self.asked: Counter[str] = Counter()
        self.wait: dict[str, float] = {}
        self.fail: dict[str, Callable[[], Exception]] = {}
        self.at_once = self.most = 0
        self.lock = threading.Lock()

    def look(self, page: str) -> str:
        with self.lock:
            self.asked[page] += 1
            self.at_once += 1
            self.most = max(self.most, self.at_once)
        try:
            time.sleep(self.wait.get(page, 0))
            if page in self.fail:
                raise self.fail[page]()
            return "fine"
        finally:
            with self.lock:
                self.at_once -= 1


@pytest.fixture
def pages(monkeypatch: pytest.MonkeyPatch) -> Pages:
    pages = Pages()
    monkeypatch.setattr(research, "search_source", pages.look)
    return pages


def results(out: dict) -> list[str]:
    return [f["source"] for f in out["findings"] if "result" in f]


def test_the_answers_come_in_any_order_and_are_kept_in_the_lists(pages) -> None:
    pages.wait = {page: 0.02 * (10 - i) for i, page in enumerate(PAGES)}
    out = research_graph.invoke({"sources": PAGES})
    assert results(out) == PAGES
    assert out["missing"] == []


def test_ten_together_take_as_long_as_the_slowest(pages) -> None:
    pages.wait = dict.fromkeys(PAGES, 0.1) | {PAGES[4]: 0.5}
    took = {}
    for at_once in (1, 10):
        start = time.perf_counter()
        research_graph.invoke({"sources": PAGES}, {"max_concurrency": at_once})
        took[at_once] = time.perf_counter() - start
    print(f"\none by one {took[1]:.2f} s, together {took[10]:.2f} s")
    assert took[1] >= 1.35 and took[10] >= 0.45
    assert took[10] < took[1]


def test_one_that_never_answers_is_given_up_on(pages, monkeypatch) -> None:
    monkeypatch.setattr(research, "SECONDS", 0.5)
    pages.wait = {"status/pay": 30}
    start = time.perf_counter()
    out = research_graph.invoke({"sources": PAGES})
    assert time.perf_counter() - start < 15
    assert out["missing"] == ["status/pay"]
    assert len(results(out)) == 9
    late = {"source": "status/pay", "error": "no answer in 0.5 seconds"}
    assert late in out["findings"]
    assert pages.at_once == 1  # we stopped waiting, and the call itself goes on


def test_a_pages_own_time_limit_isnt_ours_and_every_failure_is_logged(
    pages, caplog
) -> None:
    pages.fail = {
        "status/pay": TimeoutError,
        "status/ads": lambda: SourceUnavailable("gone"),
    }
    out = research_graph.invoke({"sources": PAGES})
    errors = {f["source"]: f["error"] for f in out["findings"] if "error" in f}
    assert errors == {"status/pay": "the lookup failed", "status/ads": "gone"}
    assert "status/pay" in caplog.text and "status/ads" in caplog.text


def test_silent_pages_go_on_in_the_background_past_the_cap(pages, monkeypatch) -> None:
    monkeypatch.setattr(research, "SECONDS", 0.2)
    silent = [f"status/{i}" for i in range(50)]
    pages.wait = dict.fromkeys(silent, 12)
    out = run_research(silent, "silent", max_concurrency=8)
    assert out["missing"] == silent and pages.at_once == 50


@pytest.mark.parametrize(
    "error, tries", [(KeyError, 1), (ConnectionError, 3), (SourceRateLimited, 3)]
)
def test_whatever_breaks_one_costs_only_that_one(pages, error, tries) -> None:
    pages.fail = {"status/pay": error}
    out = research_graph.invoke({"sources": PAGES})
    assert out["missing"] == ["status/pay"] and len(results(out)) == 9
    assert pages.asked == Counter(PAGES) + Counter({"status/pay": tries - 1})


def test_all_ten_can_fail_and_the_caller_hears_of_ten(pages) -> None:
    pages.fail = dict.fromkeys(PAGES, SourceRateLimited)
    out = research_graph.invoke({"sources": PAGES})
    assert out["missing"] == PAGES and results(out) == []
    assert sum(pages.asked.values()) == 30  # three tries each, at a busy service


def test_the_meeting_is_held_once_however_many_failed(pages) -> None:
    for broken in (PAGES[:3], PAGES):
        pages.fail = dict.fromkeys(broken, KeyError)
        steps = research_graph.stream({"sources": PAGES}, stream_mode="updates")
        names = [name for step in steps for name in step]
        assert names.count("meet") == 1 and names[-1] == "meet"


def test_an_empty_list_still_reaches_the_meeting(pages) -> None:
    out = research_graph.invoke({"sources": []})
    assert out["findings"] == [] and out["missing"] == []


def test_the_same_page_twice_is_asked_once(pages) -> None:
    out = research_graph.invoke({"sources": ["status/pay", "status/pay"]})
    assert results(out) == ["status/pay"] and pages.asked["status/pay"] == 1


def test_a_list_of_a_thousand_is_refused_before_anybody_is_asked(pages) -> None:
    with pytest.raises(ValueError, match="1000 sources, and the limit is 50"):
        research_graph.invoke({"sources": [f"status/{i}" for i in range(1000)]})
    assert not pages.asked


def test_a_second_question_in_the_same_conversation_starts_clean(pages) -> None:
    run_research(PAGES[:3], "again")
    pages.fail = {"status/pay": ConnectionError}
    out = run_research(PAGES[3:], "again")
    assert [f["source"] for f in out["findings"]] == PAGES[3:]
    assert out["missing"] == ["status/pay"]


def test_the_cap_holds_for_one_run_and_not_for_two(pages) -> None:
    pages.wait = dict.fromkeys(PAGES, 0.3)
    run_research(PAGES, "alone", max_concurrency=3)
    assert pages.most == 3
    runs = [
        threading.Thread(target=run_research, args=(PAGES, f"both-{i}", 3))
        for i in range(2)
    ]
    for run in runs:
        run.start()
    for run in runs:
        run.join()
    assert 3 < pages.most <= 6


# Six pages answer and four never do. Once six results are saved, the plug is pulled.
DIE = """
import os, sys, threading
from langgraph.checkpoint.postgres import PostgresSaver
from atlas import research
from tests.test_side_by_side import PAGES
dsn, thread = sys.argv[1:]
config = {"configurable": {"thread_id": thread}}
def look(page):
    if page in PAGES[6:]:
        threading.Event().wait()
    return "fine"
def watch(graph):
    while sum(bool(t.result) for t in graph.get_state(config).tasks) < 6:
        pass
    os._exit(9)
research.search_source = look
build = research.research_builder.compile
with PostgresSaver.from_conn_string(dsn) as a, PostgresSaver.from_conn_string(dsn) as b:
    threading.Thread(target=watch, args=(build(b),), daemon=True).start()
    build(a).invoke({"sources": PAGES}, config, durability="sync")
"""


@pytest.mark.skipif(not DSN, reason="needs a live Postgres")
def test_after_a_kill_only_the_unfinished_ones_are_asked_again(pages) -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    thread = str(uuid.uuid4())
    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        child = subprocess.run([sys.executable, "-c", DIE, DSN, thread], timeout=100)
        assert child.returncode == 9
        graph = research_builder.compile(checkpointer=saver)
        out = graph.invoke(None, {"configurable": {"thread_id": thread}})
    assert pages.asked == Counter(PAGES[6:])
    assert results(out) == PAGES and out["missing"] == []
