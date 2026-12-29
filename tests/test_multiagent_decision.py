"""Chapter 15, "When and Why to Go Multi-Agent" - atlas/multiagent_decision.py.

`conversation` is arithmetic, so the tests are the chapter's sums, worked out a
second way: every call written out, and not the function's own loop."""

import pytest

from atlas import multiagent_decision as sums
from atlas.multiagent_decision import (
    all_at_once,
    conversation,
    dollars,
    helper,
    lead,
    one_by_one,
    questions_until_even,
    seconds,
    with_helpers,
)


def test_one_call_costs_what_it_reads_and_five_times_what_it_writes():
    assert conversation([(1_500, 500)]) == 1_500 + 5 * 500


def test_every_call_sends_everything_before_it_and_the_agents_own_reply():
    assert conversation([(1_500, 500), (5_000, 500)]) == 1_500 + 7_000 + 5 * 1_000


def test_a_cache_stores_what_is_new_and_rereads_the_rest():
    """The second call has 1,500 old tokens, and 5,500 new ones."""
    stored, reread = 1.25 * (1_500 + 5_500), 0.1 * 1_500
    assert conversation([(1_500, 500), (5_000, 500)], cached=True) == pytest.approx(
        stored + reread + 5 * 1_000
    )


def test_the_camp_table_by_hand():
    read_one_by_one = sum(1_500 + 5_500 * k for k in range(11))
    assert read_one_by_one == 319_000
    assert conversation(one_by_one()) == 319_000 + 5 * 5_500 == 346_500
    assert conversation(all_at_once()) == 1_500 + 52_000 + 5 * 5_500 == 81_000
    assert conversation(all_at_once(replies=1)) == 1_500 + 52_000 + 5 * 1_000 == 58_500
    assert conversation(helper()) == 1_500 + 7_000 + 5 * 1_000 == 13_500
    assert conversation(lead()) == 1_500 + 7_000 + 5 * 1_000 == 13_500
    assert with_helpers() == 11 * 13_500 == 148_500


def test_the_camp_table_in_dollars():
    def cents(bill: float) -> int:
        return round(100 * dollars(bill))

    assert cents(conversation(one_by_one())) == 69
    assert cents(conversation(one_by_one(), cached=True)) == 25
    assert cents(conversation(all_at_once())) == 16
    assert cents(conversation(all_at_once(), cached=True)) == 19
    assert cents(with_helpers()) == cents(with_helpers(cached=True)) == 30


def test_a_cache_makes_a_helper_dearer_because_it_reads_its_page_once():
    assert conversation(helper(), cached=True) > conversation(helper())


def test_more_questions_pay_the_helpers_back():
    """Two without a cache, 11 with one, if nobody clears the handbooks."""
    assert questions_until_even() == 2
    assert questions_until_even(cached=True) == 11


def test_seconds_by_hand():
    assert seconds() == {
        "one by one": 5 + 10 * (2 + 5),
        "all at once": 5 + 2 + 50,
        "all at once, one short answer": 12,
        "ten helpers": 5 + 12 + 5,
    }


def test_a_lead_never_gets_below_its_own_two_calls(monkeypatch):
    """Forty camps and forty helpers take as long as ten."""
    ten = seconds()["ten helpers"]
    monkeypatch.setattr(sums, "CAMPS", 40)
    assert seconds()["ten helpers"] == ten
