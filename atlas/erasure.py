"""Chapter 23, "Security, Privacy, Cost, and Governance" - the deletion path.

See "Retention, and the erasure request the audit log cannot honor".
Everything Atlas persists it persists forever: checkpoints accumulate per
superstep per thread (Ch9), the store holds customer profiles and learned
facts (Ch13-14), and Ch23's audit log deliberately keeps raw tool arguments
and every approval decision, so a refund stays traceable to an approval.
None of it had a delete path.

`erase_customer` is that path, and it is deliberately partial. It removes
what Atlas is free to remove and reports what it kept, because the honest
answer to a subject-erasure request on a system with a compliance audit log
is not "done" - it is "here is what was deleted, here is what was retained,
and here is the basis for retaining it." A function that silently deleted the
audit record would trade one compliance problem for a worse one.

What legal basis lets you retain an audit record is a question for the people
who own that decision at your company, not for this book. What this module
insists on is that the retention be deliberate and visible rather than an
accident of nobody having written a deletion path.

Every namespace and item is checked against the exact customer before it is
deleted or reported. Through langgraph-checkpoint-postgres 3.1.0,
PostgresStore matched a namespace prefix as SQL text:
`list_namespaces(prefix=("customer", "12"))` became `prefix LIKE
'customer.12%'`, which also listed customer 123's namespaces, and a search on
`("audit", "12")` also returned `("audit", "123")` items. Without the checks,
erasing customer 12 on such a version deletes customer 123's data. The pinned
version matches whole labels, as InMemoryStore does, and the checks stay: a
deletion should not depend on how a store reads a prefix. See
tests/test_erasure.py's 12-vs-123 tests.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore, Item

from atlas.audit import audit_ns
from atlas.containment import revocation_ns
from atlas.memory import SAFE_ID
from atlas.reflect import cancel_jobs

T = TypeVar("T")

# `list_namespaces` and `search` both paginate, and both default to a page
# far smaller than a real tenant's data (search returns ten). `_every` reads
# page after page until a short one, so nothing is left behind a page edge.
_PAGE = 1000


def _every(fetch: Callable[[int], list[T]]) -> list[T]:
    """Every result of a paginated call, read before anything is deleted."""
    results: list[T] = []
    while True:
        page = fetch(len(results))
        results.extend(page)
        if len(page) < _PAGE:
            return results


@dataclass
class ErasureReport:
    """What an erasure actually did, and what it deliberately did not."""

    customer_id: str
    namespaces_deleted: list[tuple[str, ...]] = field(default_factory=list)
    items_deleted: int = 0
    threads_deleted: list[str] = field(default_factory=list)
    retained: list[tuple[tuple[str, ...], str]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True only when nothing was retained.

        Deliberately not the same as "the function ran". A caller answering a
        regulator needs to know the difference between erased and mostly
        erased, and the default answer here is `False`.
        """
        return not self.retained


def customer_ns_prefix(customer_id: str) -> tuple[str, ...]:
    return ("customer", customer_id)


def is_customers(namespace: tuple[str, ...], customer_id: str) -> bool:
    """The exact customer segment, not a text prefix of it."""
    return len(namespace) > 1 and namespace[1] == customer_id


def _own_items(store: BaseStore, namespace: tuple[str, ...]) -> list[Item]:
    """Items in exactly this namespace: a search also returns its children,
    and PostgresStore before 3.1.1 returned ("audit", "123") for "12" too."""
    found = _every(lambda offset: store.search(namespace, limit=_PAGE, offset=offset))
    return [item for item in found if item.namespace == namespace]


def _own_audit(store: BaseStore, customer_id: str) -> list[Item]:
    return _own_items(store, audit_ns(customer_id))


def erase_customer(
    store: BaseStore,
    customer_id: str,
    thread_ids: list[str],
    checkpointer: BaseCheckpointSaver | None = None,
    retain_audit: bool = True,
) -> ErasureReport:
    """Delete a customer's durable data, and report what was retained.

    `thread_ids` is passed in rather than discovered: a checkpointer indexes
    by thread, not by customer, so the mapping from customer to threads lives
    in whatever system issued the thread ids. Pretending otherwise would hide
    the one piece of work a real deployment has to do for itself.
    """
    if not SAFE_ID.fullmatch(customer_id):  # a "%" or "_" would widen the match
        raise ValueError(f"unsafe customer id: {customer_id!r}")
    report = ErasureReport(customer_id=customer_id)
    errors: list[Exception] = []

    def gone(delete: Callable[..., None], *what: Any) -> bool:
        try:  # one that can't be deleted doesn't keep the others
            delete(*what)
        except Exception as exc:
            errors.append(exc)
            return False
        return True

    cancel_jobs(store, customer_id)  # first: a late job must not write notes again

    namespaces = _every(
        lambda offset: store.list_namespaces(
            prefix=customer_ns_prefix(customer_id), limit=_PAGE, offset=offset
        )
    )
    for namespace in namespaces:
        if not is_customers(namespace, customer_id):
            continue  # "customer.123..." also matches the prefix of "12"
        for item in _own_items(store, namespace):
            if gone(store.delete, namespace, item.key):
                report.items_deleted += 1
        report.namespaces_deleted.append(namespace)

    if checkpointer is not None:
        for thread_id in thread_ids:
            if gone(checkpointer.delete_thread, thread_id):
                report.threads_deleted.append(thread_id)

    if retain_audit:
        # NOT deleted, and said out loud. The audit log is the record that a
        # refund was approved by a named human - the artifact Ch1 made a
        # success criterion and Ch23 built precisely so it would outlive
        # trace retention.
        for item in _own_audit(store, customer_id):
            report.retained.append((audit_ns(customer_id), item.key))
    else:
        for item in _own_audit(store, customer_id):
            store.delete(audit_ns(customer_id), item.key)
            report.items_deleted += 1

    # When she was allowed again: only a yes of hers needed that, and those are gone.
    gone(store.delete, revocation_ns(customer_id), "allowed")

    # A revocation is an operator's decision about authority, not customer
    # data. Deleting it would hand authority back, which only a human does
    # (atlas/containment.py), so it is always kept and always reported.
    if store.get(revocation_ns(customer_id), "revocation") is not None:
        report.retained.append((revocation_ns(customer_id), "revocation"))

    if errors:
        raise ExceptionGroup("not everything is deleted, so run it again", errors)
    return report
