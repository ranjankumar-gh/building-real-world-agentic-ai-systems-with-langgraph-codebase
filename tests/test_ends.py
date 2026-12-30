"""Chapter 24 - atlas/ends.py and `Copy.sweep`, on a real Postgres. Months go by because
the tests move every date in the database back.
"""

import re
import time
from datetime import date, datetime, timedelta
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
from atlas.live import Busy, NotTheirs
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
    end,
    saves,
    two_customers,
)
from tests.test_door import door as closed_door  # noqa: F401
from tests.versions import CHANGES

pytestmark = pytest.mark.skipif(not DSN, reason="needs a live Postgres")
HOLD = call("set_ticket_status", ticket_id="T-1001", status="pending")
SOON, PAST = date(2999, 1, 1), date(2020, 1, 1)


@pytest.fixture
def door(closed_door):  # noqa: F811
    """A lead has read the list and has allowed the cleaning."""

    def build(*says, **more):
        here = closed_door(*says, **more)
        here.allow_cleaning(LEAD)
        return here

    return build


def daily(here) -> str:
    said: list = []
    here.copy.send = said.append
    here.copy.daily()
    return said[0]


def chats(here) -> set[str]:
    with psycopg.connect(DSN) as db:
        return {row[0] for row in db.execute("SELECT DISTINCT thread_id FROM checkpoints")}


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
    assert everything | {"spend", "budget", "audit", "clock", "cleaning"} == kinds(here)
    later(29)
    here.copy.sweep()
    assert everything <= kinds(here)  # nothing's over yet
    later(340)
    here.copy.sweep()
    assert kinds(here) == {"profile", "audit", "clock", "cleaning"}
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
    ns, look = profile_ns("C-7"), ends.old_things
    here.store.put(ns, "last_issue", {"value": "old", "ticket": None})
    later(400)

    def then_she_writes(*args):
        found = look(*args)
        end(here, ADA, here.message(ADA, "Me again", chat))
        here.store.put(ns, "last_issue", {"value": "new", "ticket": None})
        return found

    monkeypatch.setattr(ends, "old_things", then_she_writes)
    here.copy.sweep()
    assert here.store.get(ns, "last_issue").value["value"] == "new"
    assert end(here, ADA, chat) == "Hello again."


@pytest.mark.parametrize("why", ["on hold", "stopped", "everybody stopped"])
def test_a_person_can_say_not_now(door, why):
    here = door("Hello.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    later(400)
    with pytest.raises(NotAllowed):
        here.hold(AGENT, "C-7", SOON)
    if why == "on hold":
        here.hold(LEAD, "C-7", SOON)
        with pytest.raises(NotSettled):
            here.forget(LEAD, "C-7")
    else:
        here.stop(AGENT, "C-7" if why == "stopped" else None)
    here.copy.sweep()
    said = daily(here)
    assert ("On hold, so nothing is deleted: C-7." in said) == (why == "on hold")
    assert ("Stopped: C-7." in said) == (why == "stopped")
    assert ("Stopped: everybody." in said) == (why == "everybody stopped")
    assert end(here, ADA, chat) == "Hello."
    if why == "on hold":
        here.end_hold(LEAD, "C-7")
        said = [line["event"] for line in lines(here.store, "C-7")]
        assert said == ["wants a hold", "on hold", "asked to be forgotten", "hold ended"]
    else:
        here.go_on(LEAD, "C-7" if why == "stopped" else None)
    here.copy.sweep()
    assert "conversation" not in kinds(here)


def test_nothing_is_deleted_before_a_lead_has_allowed_it(closed_door, monkeypatch):
    here = closed_door("Hello.", "Hello.")
    for one in (ADA, BEN):
        end(here, one, here.message(one, "Hi"))
    later(400)
    here.hold(LEAD, "C-8", SOON)
    here.copy.sweep()
    assert len(chats(here)) == 2
    for token in (ADA, AGENT):
        with pytest.raises(NotAllowed):
            here.allow_cleaning(token)
    said = daily(here)
    assert "The cleaning is off until a lead allows it." in said
    assert "Past its end: budget 1, conversation 1, spend 1, to_read 1." in said
    here.allow_cleaning(LEAD)
    assert "The cleaning" not in daily(here)
    monkeypatch.setitem(ENDS, "conversation", 9)  # a yes to 90 isn't a yes to 9
    here.copy.sweep()
    assert len(chats(here)) == 2 and "The cleaning is off" in daily(here)
    monkeypatch.setitem(ENDS, "conversation", 90)
    here.allow_cleaning(AGENT, on=False)  # any colleague may
    here.copy.sweep()
    assert len(chats(here)) == 2
    here.allow_cleaning(LEAD)
    here.copy.sweep()
    assert len(chats(here)) == 1
    said = [line["event"] for line in lines(here.store, None)]
    assert said[:3] == ["allowed the cleaning", "stopped the cleaning", "allowed the cleaning"]


def test_what_was_deleted_is_in_the_daybook_as_numbers(door):
    here = door("Hello.")
    end(here, ADA, here.message(ADA, "My name is Ada Smith"))
    later(400)
    here.copy.sweep()
    counts = {"budget": 1, "conversation": 1, "spend": 1, "to_read": 1}
    first, second = lines(here.store, "C-7")
    assert first.pop("at") <= second.pop("at")
    assert first == {"event": "wants to clean", "by": "the clock", "over": counts}
    assert second == {"event": "cleaned", "by": "the clock", "deleted": counts}
    here.copy.sweep()
    assert len(lines(here.store, "C-7")) == 2


@pytest.mark.parametrize("event", ["wants to clean", "cleaned"])
def test_without_the_first_line_nothing_is_deleted(door, monkeypatch, event):
    here, said = door("Hello.", "Hello."), []
    for one in (ADA, BEN):
        end(here, one, here.message(one, "Hi"))
    later(400)
    real = ends.write_line

    def no_daybook(store, customer_id, what, *more, **facts):
        if (customer_id, what) == ("C-7", event):
            raise OSError("the disk is full")
        real(store, customer_id, what, *more, **facts)

    monkeypatch.setattr(ends, "write_line", no_daybook)
    here.copy.send = said.append
    here.copy.sweep()
    left = {s.metadata["customer_id"] for s in here.copy.atlas.checkpointer.list(None)}
    assert left == ({"C-7"} if event == "wants to clean" else set())
    assert said == ["Couldn't be read or deleted: the daybook, for C-7 (OSError)."]


def test_a_name_that_a_model_picked_is_not_in_a_message(door, monkeypatch):
    here, said = door(), []
    name = "/findings/ada-smith-is-ill.md"
    here.store.put(("customer", "C-7", "research"), name, {"content": ["x"]})
    later(400)
    where = "customer/C-7/research: a name of its own"
    assert here.past_its_end(LEAD) == {"C-7": [where]}

    def full(*args):
        raise OSError(f"can't delete {name}")

    monkeypatch.setattr(here.store, "delete", full)
    here.copy.send = said.append
    here.copy.sweep()
    assert said == [f"Couldn't be read or deleted: {where} (OSError)."]
    assert "smith" not in daily(here) + str(lines(here.store, "C-7"))


@pytest.mark.parametrize("who", ["the clock", "forget"])
def test_a_hold_waits_for_a_deletion_that_has_begun(door, monkeypatch, who):
    """It says `Busy`, and never "on hold" while something of hers is deleted."""
    here = door("Hello.", "Hello.")
    for _ in range(2):
        end(here, ADA, here.message(ADA, "Hi"))
    later(400)
    saver, came = here.copy.atlas.checkpointer, []
    real = saver.delete_thread

    def meanwhile(chat):
        with pytest.raises(Busy):
            here.hold(LEAD, "C-7", SOON)
        came.append(chat)
        real(chat)

    monkeypatch.setattr(saver, "delete_thread", meanwhile)
    here.copy.sweep() if who == "the clock" else here.forget(LEAD, "C-7")
    assert len(came) == 2 and not ends.on_hold(here.store, "C-7")
    here.hold(LEAD, "C-7", SOON)  # and now it can


def test_a_hold_that_comes_right_before_the_erasure_counts(door, monkeypatch):
    here = door("Hello.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    real = here.copy.forget

    def a_lead_was_faster(customer_id):
        here.hold(LEAD, "C-7", SOON)
        return real(customer_id)

    monkeypatch.setattr(here.copy, "forget", a_lead_was_faster)
    with pytest.raises(NotSettled):
        here.forget(LEAD, "C-7")
    assert chats(here) == {chat}


def test_a_hold_finds_a_conversation_whose_last_save_has_no_name(door):
    here = door("Hello.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    reply(here.copy.atlas, on(chat), "It's done.")
    later(400)
    here.hold(LEAD, "C-7", SOON)
    here.copy.sweep()
    assert chats(here) == {chat}


def test_two_names_on_one_conversation_are_for_a_person(door):
    here, said = door("Hello."), []
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    ticket = {"id": "T-2002", "amount": 80.0, "customer_id": "C-8"}
    here.copy.atlas.update_state(on(chat), {"ticket": ticket}, as_node="remember")
    later(400)
    here.copy.send = said.append
    here.copy.sweep()
    assert chats(here) == {chat} and chat in said[0]


def test_a_hold_has_a_day_and_does_not_end_by_itself(door):
    here = door("Hello.")
    end(here, ADA, here.message(ADA, "Hi"))
    later(400)
    here.hold(LEAD, "C-7", SOON)
    assert "still needed" not in daily(here)
    here.hold(LEAD, "C-7", datetime(2020, 1, 1, 9))  # a time of day does no harm
    assert "Is the hold still needed? Look again at: C-7." in daily(here)
    here.copy.sweep()
    assert len(chats(here)) == 1
    for wrong in ("soon", None):
        with pytest.raises(AttributeError):
            here.hold(LEAD, "C-7", wrong)
    assert ends.holds(here.store) == {"C-7": PAST}


def test_a_refused_request_stays_in_the_report(door):
    here = door("Hello.")
    end(here, ADA, here.message(ADA, "Hi"))
    here.hold(LEAD, "C-7", SOON)
    today = date.today()
    assert "forgotten" not in daily(here)
    with pytest.raises(NotSettled):
        here.forget(LEAD, "C-7")
    asked = f"Asked to be forgotten, and still here: C-7 (since {today}"[:-2]
    assert asked in daily(here)
    with pytest.raises(NotAllowed):
        here.stays(AGENT, "C-7")
    here.stays(LEAD, "C-7")
    assert "forgotten" not in daily(here)
    with here.copy.claim() as take, pytest.raises(Busy):
        assert take(places("C-7")[0])
        here.forget(LEAD, "C-7")  # a run of hers is going
    assert asked in daily(here)
    here.end_hold(LEAD, "C-7")
    here.forget(LEAD, "C-7")
    assert "forgotten" not in daily(here)


def test_nobody_is_left_out_of_the_report(door):
    here = door()
    for n in range(120):
        ends.hold(here.store, f"H-{n}", SOON)
        here.store.put(("containment", f"S-{n}"), "revocation", {"reason": "x"})
    here.store.put(("containment", "S-free"), "allowed", {})
    said = daily(here)
    assert all(f"H-{n}" in said and f"S-{n}" in said for n in range(120))
    assert "S-free" not in said


def test_a_part_of_the_report_that_fails_does_not_keep_the_others(door, monkeypatch):
    here = door()
    here.stop(AGENT, "C-7")

    def broken(*about):
        raise ValueError("a save from a version that's gone")

    monkeypatch.setattr("atlas.serve.longest_wait", broken)
    said = daily(here)
    assert "This part of the report failed: numbers." in said and "Stopped: C-7." in said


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
    said: list = []
    here.copy.send = said.append
    here.copy.sweep()
    assert chats(here) == set(first)
    assert said == [f"Couldn't be read or deleted: conversation {first[0]} (OSError)."]
    here.copy.sweep()
    assert not chats(here) and len(said) == 1


def test_one_that_cannot_be_read_does_not_keep_the_others(door):
    """A save, a note that's dated without a time zone, and a change without its chat."""
    here, said = door("Hello.", "Hello."), []
    broken, fine = (here.message(one, "Hi") for one in (ADA, BEN))
    end(here, ADA, broken), end(here, BEN, fine)
    note = {"value": "x", "said_on": "2025-01-01T00:00:00"}
    here.store.put(profile_ns("C-7"), "last_issue", note)
    here.store.put(("customer", "C-7", "changes"), "a", {"change": "x"})
    here.store.put(spend_ns("C-8", "2025-01-01"), "a", {"dollars": 0.1})
    later(400)
    with psycopg.connect(DSN, autocommit=True) as db:
        bad = "UPDATE checkpoint_blobs SET blob = %s, type = 'msgpack' WHERE thread_id = %s"
        db.execute(bad, [b"\xc1", broken])
    here.copy.send = said.append
    here.copy.sweep()
    assert chats(here) == {broken}
    assert here.store.search(("customer", "C-8")) == []
    for name in (f"conversation {broken}", "C-7/profile: last_issue", "C-7/changes: a"):
        assert name in said[0]


def test_the_neighbor_keeps_hers(door):
    """12 and 123, and the changes of a conversation that goes on."""
    here = door("Hello.")
    old = here.message(ADA, "Hi")
    end(here, ADA, old)
    for chat in (old, "another"):
        row = {"thread": chat, "change": "x", "result": "y", "at": "2026"}
        here.store.put(changes_ns("C-7"), f"{chat}:c1", row)
        later(400 if chat == old else 0)
    here.store.put(changes_ns("C-71"), f"{old}:c1", {"thread": old})
    here.store.put(budget_ns("C-71", "2026-12"), "spent", {"tokens": 5})
    here.copy.sweep()
    left = [(row.namespace[1], row.key) for row in here.store.search(("customer",))]
    assert sorted(left) == [
        ("C-7", "another:c1"), ("C-71", f"{old}:c1"), ("C-71", "spent")
    ]


def test_a_kind_that_nobody_gave_an_end_is_in_the_daily_report(door):
    here = door()
    here.store.put(profile_ns("C-7"), "contact_call", {"value": "Don't call me"})
    assert "how long to keep" not in daily(here)
    here.store.put(("customer", "C-7", "birthday"), "a", {"value": "May 5"})
    here.store.put(("customer", "C-7"), "a", {"value": "no third part"})
    here.store.put(("weather",), "a", {"value": "rain"})
    here.store.put(profile_ns("C-7"), "address", {"value": "9 Oak Road"})
    names = "birthday, customer, the note 'address', weather"
    assert f"Nobody has said how long to keep: {names}." in daily(here)
    later(4000)
    here.copy.sweep()  # and it isn't deleted by a guess
    assert ", ".join(without_an_end(here.store)) == names


def test_the_changes_of_a_conversation_that_is_gone_go_too(door):
    here = door("Hello.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    promise = {"messages": [AIMessage("I'm passing this to a person.")]}
    here.copy.atlas.update_state(on(chat), promise, as_node="remember")
    for thread in ("gone", chat):
        here.store.put(changes_ns("C-7"), f"{thread}:c1", {"thread": thread})
    later(80)
    here.copy.sweep()
    assert len(here.store.search(changes_ns("C-7"))) == 2
    later(20)
    here.copy.sweep()
    assert [r.key for r in here.store.search(changes_ns("C-7"))] == [f"{chat}:c1"]


def test_a_lead_can_read_the_list_before_saying_yes(closed_door):
    here = closed_door("Hello.", "Hello.")
    mine, his = (here.message(one, "Hi, I'm Ada Smith") for one in (ADA, BEN))
    end(here, ADA, mine), end(here, BEN, his)
    assert here.past_its_end(LEAD) == {}
    later(400)
    here.hold(LEAD, "C-8", SOON)
    with pytest.raises(NotAllowed):
        here.past_its_end(AGENT)
    listed = here.past_its_end(LEAD)
    assert list(listed) == ["C-7"] and f"conversation {mine}" in listed["C-7"]
    assert len(listed["C-7"]) == 4 and "Smith" not in str(listed)
    assert len(chats(here)) == 2


def test_one_that_cannot_be_read_does_not_hide_who_waits(closed_door):
    """The cleaning is off. Two wait for a colleague, and nobody can read the third."""
    here = closed_door("Hello.")
    broken = here.message(BEN, "Hi")
    end(here, BEN, broken)
    waits, _ = asked_for_money(here)
    later(2)
    with psycopg.connect(DSN, autocommit=True) as db:
        bad = "UPDATE checkpoint_blobs SET blob = %s, type = 'msgpack' WHERE thread_id = %s"
        db.execute(bad, [b"\xc1", broken])
    said = daily(here)
    assert "longest wait for a person, in hours is 48" in said, said
    assert f"These conversations can't be read: {broken}." in said
    here.copy.pick_up()  # and the clock can still look for abandoned runs


def test_a_reason_for_conversations_keeps_them_and_nothing_breaks(door, monkeypatch):
    here = door("Hello.")
    chat = here.message(ADA, "Hi")
    end(here, ADA, chat)
    later(4000)
    monkeypatch.setitem(ENDS, "conversation", "the law wants ten years")
    here.allow_cleaning(LEAD)
    here.copy.sweep()
    assert chats(here) == {chat} and "spend" not in kinds(here)
    assert not ends.has_ended(here.copy.atlas, chat, datetime.now() + timedelta(1))


@pytest.mark.parametrize("days", [0, -1, True, None, "", " ", 1.5])
def test_days_that_would_delete_todays_things_are_refused(days):
    ends.check(ENDS)
    with pytest.raises(ValueError):
        ends.check({**ENDS, "spend": days})
    with pytest.raises(ValueError):
        ends.check({k: v for k, v in ENDS.items() if k != "conversation"})


def test_every_kind_in_the_code_has_an_end_or_a_reason():
    """Whoever adds a kind has to answer. Only the last label of ("customer", id, ...)
    and the names that stand alone are found like this."""
    code = "\n".join(p.read_text("utf-8") for p in Path(ends.__file__).parent.glob("*.py"))
    found = set(re.findall(r'\("customer", (?:customer_id|"\{customer_id\}"), "(\w+)"', code))
    found |= set(re.findall(r'return \("(\w+)",', code)) - {"customer"}
    found |= set(re.findall(r'(?:put|get)\(\("(\w+)",\)', code))
    assert {"changes", "spend", "audit", "tries", "sla_watch", "langmem"} <= found
    assert found <= set(ENDS)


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


