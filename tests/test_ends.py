"""Chapter 24 - atlas/ends.py and `Copy.sweep`, on a real Postgres. Months go by because
the tests move every date in the database back.
"""

import re
import time
from pathlib import Path

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from atlas import ends, research, tools
from atlas.alerts import reply
from atlas.audit import lines
from atlas.cost import budget_ns, spend_ns
from atlas.door import NotAllowed
from atlas.ends import ENDS, without_an_end
from atlas.graph import retrieve
from atlas.live import NotTheirs
from atlas.memory import load_wishes, profile_ns
from atlas.resolve import changes_ns
from atlas.serve import NotSettled, Tries, on, places
from tests.test_door import (  # noqa: F401  (fixtures)
    ADA,
    AGENT,
    BEN,
    DSN,
    LEAD,
    YES,
    asked_for_money,
    call,
    door,
    end,
    saves,
    two_customers,
)
from tests.versions import CHANGES

pytestmark = pytest.mark.skipif(not DSN, reason="needs a live Postgres")
HOLD = call("set_ticket_status", ticket_id="T-1001", status="pending")


def later(days: int) -> None:
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute("UPDATE store SET updated_at = updated_at - %s * interval '1 day'", [days])
        db.execute(
            """UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', to_jsonb(
            to_char((checkpoint->>'ts')::timestamptz AT TIME ZONE 'UTC'
            - %s * interval '1 day', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')))""",
            [days],
        )


def kinds(here) -> set[str]:
    """What's left, by kind. A conversation counts as one, too."""
    left = {ends.kind(ns) for ns in here.store.list_namespaces(limit=1000)}
    chats = any(here.copy.atlas.checkpointer.list(None))
    return left | ({"conversation"} if chats else set())


def a_full_house(here) -> str:
    """One of everything that Atlas keeps about a customer."""
    chat = here.message(ADA, "The app crashes. Don't call me.", about="T-1001")
    end(here, ADA, chat)
    refund, question = asked_for_money(here)
    here.answer(LEAD, refund, question, YES)
    note = {"value": "It crashes.", "ticket": "T-1001"}
    here.store.put(profile_ns("C-7"), "last_issue", note)
    here.store.put(("customer", "C-7", "research"), "/findings/sla.md", {"content": ["x"]})
    Tries(here.store)["a-save"] = 1
    here.copy.tick()
    return chat


def test_a_year_later_only_what_has_a_reason_is_left(door):
    here = door(HOLD, "It's on hold.")
    chat = a_full_house(here)
    everything = {"conversation", "changes", "profile", "to_read", "research", "tries"}
    assert everything | {"spend", "budget", "audit", "clock"} == kinds(here)
    later(29)
    here.copy.sweep()
    assert everything <= kinds(here)  # nothing's over yet
    later(340)
    here.copy.sweep()
    assert kinds(here) == {"profile", "audit", "clock"}
    assert load_wishes(here.store, "C-7") == {"contact_call": "Don't call me"}
    assert here.store.get(profile_ns("C-7"), "last_issue") is None
    assert len(lines(here.store, "C-7")) >= 4  # the proof
    with pytest.raises(NotTheirs):  # it has ended, so she starts a new one
        here.message(ADA, "Me again", chat)


def test_the_clock_does_it_once_a_day(door, monkeypatch):
    here = door("Hello.")
    end(here, ADA, here.message(ADA, "Hi"))
    later(91)
    here.copy.tick()
    assert "conversation" not in kinds(here)
    done = []
    monkeypatch.setattr(here.copy, "sweep", lambda: done.append(1))
    here.copy.tick()
    assert done == []


def test_nothing_ends_while_somebody_waits(door):
    here = door("Hello.", "Hello.", "Hello.")
    atlas = here.copy.atlas
    paused, _ = asked_for_money(here)
    promised, stopped, settled = (here.message(ADA, "Hi") for _ in range(3))
    for chat in (promised, stopped, settled):
        end(here, ADA, chat)
    promise = {"messages": [AIMessage("I'm passing this to a person.")]}
    for chat in (promised, settled):
        atlas.update_state(on(chat), promise, as_node="remember")
    reply(atlas, on(settled), "It's done.")
    atlas.update_state(on(stopped), {"route": "retrieve"}, as_node="triage")
    later(400)
    here.copy.sweep()
    left = {s.config["configurable"]["thread_id"] for s in atlas.checkpointer.list(None)}
    assert left == {paused, promised, stopped}


def test_a_run_that_waits_for_a_step_with_another_name_is_kept(door):
    """To this version it looks finished, and there's a refund in it."""
    here = door()
    chat, _ = asked_for_money(here)
    here.copy.atlas = CHANGES["renamed"](here.copy.atlas)
    assert here.copy.stands(chat) == "finished"
    later(400)
    here.copy.sweep()
    assert "conversation" in kinds(here)


def test_a_customer_with_a_run_going_is_left_for_tomorrow(door):
    here = door("Hello.", "Hello.")
    end(here, ADA, here.message(ADA, "Hi"))
    end(here, BEN, here.message(BEN, "Hi"))
    later(400)
    with here.copy.claim() as take:
        assert take(places("C-7")[2])
        here.copy.sweep()
        saves = here.copy.atlas.checkpointer.list(None)
        assert {s.metadata["customer_id"] for s in saves} == {"C-7"}
    here.copy.sweep()
    assert "conversation" not in kinds(here)


def test_what_was_written_since_the_look_stays(door, monkeypatch):
    here = door("Hello.", "Hello again.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    ns, look = profile_ns("C-7"), ends.old_chats
    here.store.put(ns, "last_issue", {"value": "old", "ticket": None})
    later(400)

    def then_she_writes(atlas, now):
        found = look(atlas, now)
        end(here, ADA, here.message(ADA, "Me again", chat))
        return found

    def rows_too(atlas, now):
        found = ends.old_rows(atlas, now)
        here.store.put(ns, "last_issue", {"value": "new", "ticket": None})
        return found

    monkeypatch.setattr("atlas.serve.old_chats", then_she_writes)
    monkeypatch.setattr("atlas.serve.old_rows", rows_too)
    here.copy.sweep()
    assert here.store.get(ns, "last_issue").value["value"] == "new"
    assert end(here, ADA, chat) == "Hello again."


@pytest.mark.parametrize("why", ["set aside", "stopped", "everybody stopped"])
def test_a_person_can_say_not_now(door, why):
    here = door("Hello.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    later(400)
    with pytest.raises(NotAllowed):
        here.keep(AGENT, "C-7")
    if why == "set aside":
        here.keep(LEAD, "C-7")
        with pytest.raises(NotSettled):
            here.forget(LEAD, "C-7")
    else:
        here.stop(AGENT, "C-7" if why == "stopped" else None)
    here.copy.sweep()
    said: list = []
    here.copy.send = said.append
    here.copy.daily()
    assert ("nothing of theirs ends: C-7." in said[0]) == (why == "set aside")
    assert end(here, ADA, chat) == "Hello."
    if why == "set aside":
        here.keep(LEAD, "C-7", on=False)
        said = [line["event"] for line in lines(here.store, "C-7")]
        assert said == ["set aside", "not set aside any more"]
    else:
        here.go_on(LEAD, "C-7" if why == "stopped" else None)
    here.copy.sweep()
    assert "conversation" not in kinds(here)


def test_one_that_cannot_be_deleted_does_not_keep_the_others(door, monkeypatch):
    here = door("Hello.", "Hello.")
    for one in (ADA, BEN):
        end(here, one, here.message(one, "Hi"))
    later(400)
    saver = here.copy.atlas.checkpointer
    real, first = saver.delete_thread, []

    def fails_once(chat):
        if not first:
            first.append(chat)
            raise OSError("the disk is full")
        real(chat)

    monkeypatch.setattr(saver, "delete_thread", fails_once)
    with pytest.raises(ExceptionGroup):
        here.copy.sweep()
    left = {s.config["configurable"]["thread_id"] for s in saver.list(None)}
    assert left == set(first)
    here.copy.sweep()
    assert kinds(here) <= {"audit"}


def test_a_save_that_cannot_be_read_does_not_keep_the_rows(door, monkeypatch):
    here = door()
    here.store.put(spend_ns("C-7", "2025-01-01"), "a", {"dollars": 0.1})
    later(400)

    def broken(*args, **kwargs):
        raise ValueError("a save from a version that's gone")

    monkeypatch.setattr(here.copy.atlas.checkpointer, "list", broken)
    with pytest.raises(ExceptionGroup):
        here.copy.sweep()
    assert here.store.search(("customer",)) == []


def test_the_neighbor_keeps_hers(door):
    """12 and 123, and the changes of a conversation that goes on."""
    here = door("Hello.")
    old = here.message(ADA, "Hi")
    end(here, ADA, old)
    for chat in (old, "another"):
        row = {"thread": chat, "change": "x", "result": "y", "at": "2026"}
        here.store.put(changes_ns("C-7"), f"{chat}:c1", row)
    later(400)
    here.store.put(changes_ns("C-71"), f"{old}:c1", {"thread": old})
    here.store.put(budget_ns("C-71", "2026-12"), "spent", {"tokens": 5})
    here.copy.sweep()
    left = [(row.namespace[1], row.key) for row in here.store.search(("customer",))]
    assert sorted(left) == [
        ("C-7", "another:c1"), ("C-71", f"{old}:c1"), ("C-71", "spent")
    ]


def test_a_kind_that_nobody_gave_an_end_is_in_the_daily_report(door):
    here, said = door(), []
    here.copy.send = said.append
    here.copy.daily()
    assert "how long to keep" not in said[0]
    here.store.put(("customer", "C-7", "birthday"), "a", {"value": "May 5"})
    here.store.put(("weather",), "a", {"value": "rain"})
    here.copy.daily()
    assert said[1].endswith("Nobody has said how long to keep: birthday, weather.")
    later(4000)
    here.copy.sweep()  # and it isn't deleted by a guess
    assert without_an_end(here.store) == ["birthday", "weather"]


def test_every_kind_in_the_code_has_an_end_or_a_reason():
    """Whoever adds a kind has to answer. Only the last label of ("customer", id, ...)
    and the names that stand alone are found like this."""
    code = "\n".join(p.read_text("utf-8") for p in Path(ends.__file__).parent.glob("*.py"))
    found = set(re.findall(r'\("customer", (?:customer_id|"\{customer_id\}"), "(\w+)"', code))
    found |= set(re.findall(r'return \("(\w+)",', code)) - {"customer"}
    found |= set(re.findall(r'(?:put|get)\(\("(\w+)",\)', code))
    assert {"changes", "spend", "audit", "tries", "sla_watch", "langmem"} <= found
    assert found <= set(ENDS)
    assert all(isinstance(days, str) or days > 0 for days in ENDS.values())


# --- A search that never answers ------------------------------------------------------


@pytest.fixture
def hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "_find_article", lambda query: time.sleep(20))
    monkeypatch.setattr(research, "SECONDS", 0.2)


def test_atlas_stops_waiting_for_the_help_pages(hangs):
    begun = time.monotonic()
    said = retrieve({"messages": [HumanMessage("reset password")]})
    assert said == {"error": "The knowledge base didn't answer."}  # so a person gets it
    assert time.monotonic() - begun < 5


def test_so_does_resolve_and_her_conversation_is_free_again(door, hangs):
    search = call("search_kb", query="reset password")
    here = door(search, "I can't look that up now.", "Hi.")
    begun = time.monotonic()
    chat = here.message(ADA, "How do I reset my password?")
    assert end(here, ADA, chat) == "I can't look that up now."
    assert end(here, ADA, here.message(ADA, "Hello?", chat)) == "Hi."
    assert time.monotonic() - begun < 15


