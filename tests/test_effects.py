"""Chapter 10, "Durable Execution, Long-Running Workflows, and State Migration":
the refund's name and the stand-in refund service in atlas/effects.py, without the
graph. Chapter 20 adds `@traceable` to `idempotency_key`; calling it here needs no
LangSmith connection."""

import threading

import pytest

from atlas import effects
from atlas.effects import (
    RefundError,
    RefundRefused,
    charge_refund,
    find_refund,
    idempotency_key,
)


@pytest.fixture(autouse=True)
def ticket() -> None:
    effects._REFUNDS["T-1"] = {"status": "pending", "amount": 49.0}


def test_the_name_is_the_job():
    assert idempotency_key("T-1") == idempotency_key("T-1") == "refund:T-1"
    assert idempotency_key("T-1") != idempotency_key("T-2")


def test_a_refund_is_paid_and_recorded():
    assert charge_refund("k", "T-1", 10.0) == "Refund of $10.00 issued for T-1."
    assert effects._REFUNDS["T-1"]["status"] == "refunded"
    assert effects._REFUNDS["T-1"]["refunded"] == 10.0


def test_a_repeat_gets_the_first_receipt_and_pays_nothing():
    first = charge_refund("k", "T-1", 10.0)
    assert charge_refund("k", "T-1", 10.0) == first
    assert effects._REFUNDS["T-1"]["refunded"] == 10.0


def test_a_known_name_with_another_amount_or_ticket_is_refused():
    effects._REFUNDS["T-2"] = {"status": "pending", "amount": 49.0}
    charge_refund("k", "T-1", 10.0)
    for ticket_id, amount in [("T-1", 5.0), ("T-2", 10.0)]:
        with pytest.raises(RefundRefused, match="different refund"):
            charge_refund("k", ticket_id, amount)
    assert effects._REFUNDS["T-1"]["refunded"] == 10.0
    assert "refunded" not in effects._REFUNDS["T-2"]


def test_more_than_was_paid_is_refused_and_leaves_no_trace():
    with pytest.raises(RefundRefused, match="exceeds the original 49.00"):
        charge_refund("k", "T-1", 4900.0)
    assert find_refund("k") is None
    assert effects._REFUNDS["T-1"]["status"] == "pending"


def test_a_ticket_with_no_payment_is_refused():
    with pytest.raises(RefundRefused, match="no payment for T-9"):
        charge_refund("k", "T-9", 1.0)


def test_the_cap_counts_what_other_names_have_already_refunded():
    charge_refund("a", "T-1", 30.0)
    with pytest.raises(RefundRefused, match="30.00 already refunded"):
        charge_refund("b", "T-1", 30.0)
    assert charge_refund("b", "T-1", 19.0) == "Refund of $19.00 issued for T-1."
    assert effects._REFUNDS["T-1"]["refunded"] == 49.0


def test_looking_a_refund_up_changes_nothing():
    assert find_refund("k") is None
    receipt = charge_refund("k", "T-1", 10.0)
    assert find_refund("k") == receipt
    assert effects._REFUNDS["T-1"]["refunded"] == 10.0


def test_many_requests_at_once_with_one_name_pay_once():
    start = threading.Barrier(20)

    def ask() -> None:
        start.wait()
        charge_refund("k", "T-1", 1.0)

    workers = [threading.Thread(target=ask) for _ in range(20)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert effects._REFUNDS["T-1"]["refunded"] == 1.0


def test_no_answer_and_no_are_different_errors():
    """The refund step repeats the first and never the second."""
    assert issubclass(RefundError, RuntimeError)
    assert issubclass(RefundRefused, ValueError)
    assert not issubclass(RefundRefused, RefundError)


def test_the_name_can_be_traced():
    assert hasattr(idempotency_key, "__wrapped__")
