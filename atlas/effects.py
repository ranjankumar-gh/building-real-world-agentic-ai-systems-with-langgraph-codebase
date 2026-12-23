"""Chapter 10, "Durable Execution, Long-Running Workflows, and State Migration":
Atlas's first step that changes something outside its own record, a refund.

A saved run repeats the step it was in when its program died (Chapter 9), so the
refund service has to be able to recognize a refund it has already made. This module
holds both sides of that: the name each refund goes under, and a stand-in for the
service that pays a name once.

- `idempotency_key` names the job and never the attempt. It's made from the ticket
  alone, so a retry, a resume, and a second conversation about one ticket all ask
  for the same refund. (Until v1.3 it held the conversation's thread ID too, and
  two conversations could refund one ticket twice.) One ticket therefore gets one
  refund. A second, deliberate one needs a ticket of its own.
- `charge_refund` checks and pays in one move, answers a repeat with the first
  result, and refuses a known name that asks for something else.
- `find_refund` looks a name up and changes nothing.

`RefundError` means that nobody knows whether the refund was made. `RefundRefused`
means that the service said no, and would again.

Chapter 20, "Observability and Debugging with LangSmith", adds `@traceable` to
`idempotency_key`, because a plain function called inside a traced node is
otherwise invisible in a trace. It needs no live LangSmith connection:
`@traceable` submits a run only when `LANGSMITH_TRACING` is "true".
"""

import threading

from langsmith import traceable


@traceable(run_type="tool", name="idempotency_key")
def idempotency_key(ticket_id: str) -> str:
    """The refund's name: the job, and never the attempt or the conversation."""
    return f"refund:{ticket_id}"


# The refund service's side, a stand-in. _REFUNDS holds what each customer paid,
# and _LEDGER the service's own memory of the names it has paid.
_REFUNDS = {"T-1001": {"status": "pending", "amount": 49.0}}
_LEDGER: dict[str, str] = {}
_ONE_AT_A_TIME = threading.Lock()


class RefundError(RuntimeError):
    """No answer, or the service broke. Nobody knows if the refund was made."""


class RefundRefused(ValueError):
    """The service said no. Asking again would get the same answer."""


def receipt_text(ticket_id: str, amount: float) -> str:
    """The same words each time, so two receipts can be compared."""
    return f"Refund of ${amount:.2f} issued for {ticket_id}."


def charge_refund(key: str, ticket_id: str, amount: float) -> str:
    """Pay a refund once for each key, and never more than the customer paid."""
    with _ONE_AT_A_TIME:  # the check and the payment are one move
        receipt = receipt_text(ticket_id, amount)
        if key in _LEDGER:
            if _LEDGER[key] != receipt:
                raise RefundRefused(f"{key} was used for a different refund")
            return receipt  # already paid: the first result again
        if ticket_id not in _REFUNDS:
            raise RefundRefused(f"no payment for {ticket_id}")
        record = _REFUNDS[ticket_id]
        refunded = record.get("refunded", 0.0)
        if refunded + amount > record["amount"]:
            raise RefundRefused(
                f"{amount:.2f} plus {refunded:.2f} already refunded exceeds the "
                f"original {record['amount']:.2f}"
            )
        record["refunded"] = refunded + amount
        record["status"] = "refunded"
        _LEDGER[key] = receipt
        return receipt


def find_refund(key: str) -> str | None:
    """The receipt, if a refund was made under this key. Looking changes nothing."""
    return _LEDGER.get(key)
