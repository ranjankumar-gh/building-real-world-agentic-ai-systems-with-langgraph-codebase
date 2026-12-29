"""Chapter 13, "Short-Term vs Long-Term Memory" - atlas/memory.py's
BaseStore-backed long-term memory: the namespace convention that makes it a
privacy boundary (`profile_ns`), semantic search over it
(`relevant_memories`), and the dev/prod backend swap (`build_dev_store` /
`build_prod_store`).

`build_prod_store` needs a live Postgres instance and a real embedding
provider (`init_embeddings("openai:text-embedding-3-small")`, which itself
requires the `langchain-openai` package and API credentials) - the
external-service exception, same shape as tests/test_run.py's
`ATLAS_POSTGRES_TEST_DSN` guard. It is skip-guarded below and not required
for the rest of the suite to pass.

Chapter 14, "Advanced Memory: Extraction, Compaction, and LangMem", adds
the extraction/compaction/reflection pipeline: `CustomerFact`/`Extraction`
(the extraction schema), `extractor` (the structured-output agent),
`compact` (reconcile candidates against the store - one current value per
key), `reflect` (extract then compact), and `build_langmem_pipeline` (the
LangMem drop-in). The `compact`/`reflect` tests below monkeypatch
`extractor.invoke` - same no-live-API-key convention as
tests/test_triage.py's `classify` tests - so no live model call happens.
`build_langmem_pipeline` IS constructed for real (no live model call is
needed to build a `MemoryStoreManager`/`ReflectionExecutor`, only to run
one), but `ReflectionExecutor.__init__` starts a live, non-daemon worker
thread immediately - the test calls `.shutdown()` in a `finally` so the
pytest process doesn't hang waiting on that thread.

The 12-vs-123 tests cover the namespace-prefix leak PostgresStore had through
langgraph-checkpoint-postgres 3.1.0. No Postgres is needed for the default
suite. One group builds the real SQL with the pinned `PostgresStore`
(conn=None, no query reaches Postgres) and evaluates its namespace condition
in SQLite, whose LIKE ... ESCAPE reads these patterns the same way: the pinned
version does not leak. Another runs `relevant_memories` against
`LikePrefixStore`, an InMemoryStore wrapper with the old version's matching:
Atlas's own checks hold even there. A third, skip-guarded on
`ATLAS_POSTGRES_TEST_DSN`, runs against a live PostgresStore."""

import os
import re
import sqlite3
import time
import uuid

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.config import get_config, get_store
from langgraph.runtime import Runtime
from langgraph.store.base import (
    IndexConfig,
    ListNamespacesOp,
    MatchCondition,
    SearchOp,
)
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres.base import PostgresStore, _namespace_to_text
from pydantic import ValidationError

from atlas import memory as memory_module
from atlas.memory import (
    CustomerFact,
    Extraction,
    build_dev_store,
    build_langmem_pipeline,
    build_prod_store,
    compact,
    contact_wishes,
    extractor,
    load_notes,
    load_wishes,
    profile_ns,
    reflect,
    relevant_memories,
    save_wishes,
    submit_langmem_reflection,
)

requires_postgres = pytest.mark.skipif(
    not os.environ.get("ATLAS_POSTGRES_TEST_DSN"),
    reason="requires a live Postgres connection (ATLAS_POSTGRES_TEST_DSN)",
)
requires_openai = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="requires a live embedding provider (OPENAI_API_KEY)",
)


def test_profile_ns_scopes_by_customer_id():
    """The namespace is the privacy boundary: two different customers get
    two different, non-overlapping namespaces."""
    assert profile_ns("cust-1") == ("customer", "cust-1", "profile")
    assert profile_ns("cust-1") != profile_ns("cust-2")


def test_build_dev_store_is_a_working_in_memory_store():
    store = build_dev_store()
    assert isinstance(store, InMemoryStore)

    store.put(profile_ns("cust-1"), "plan", {"tier": "pro"})
    item = store.get(profile_ns("cust-1"), "plan")

    assert item.value == {"tier": "pro"}


def test_namespaces_isolate_two_customers_from_each_other():
    """Exercise 2: store facts for two different customers, then confirm a
    search in one customer's namespace never returns the other's."""
    store = build_dev_store()
    store.put(profile_ns("cust-a"), "plan", {"value": "enterprise"})
    store.put(profile_ns("cust-b"), "plan", {"value": "free"})

    results_a = relevant_memories(store, "cust-a", "what plan?")
    results_b = relevant_memories(store, "cust-b", "what plan?")

    assert [item.value for item in results_a] == [{"value": "enterprise"}]
    assert [item.value for item in results_b] == [{"value": "free"}]


# --- 12 vs 123: how PostgresStore matches a namespace prefix ---------------


def _like(pattern: str, text: str) -> bool:
    """SQL LIKE, as Postgres evaluates it: `%` is any run, `_` any one
    character, everything else literal (case-sensitive)."""
    rx = "".join(
        ".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in pattern
    )
    return re.fullmatch(rx, text, flags=re.DOTALL) is not None


def _pinned_search_finds(prefix: tuple[str, ...], stored: tuple[str, ...]) -> bool:
    """Whether the pinned PostgresStore's search on `prefix` returns an item
    stored under `stored`: the namespace condition out of the SQL it builds,
    with the parameters it binds, evaluated by SQLite."""
    op = SearchOp(namespace_prefix=prefix, filter=None, limit=5, offset=0)
    queries, _ = PostgresStore(conn=None)._prepare_batch_search_queries([(0, op)])
    [(sql, params)] = queries
    condition = re.search(r"\(store\.prefix = .*? ESCAPE '.'\)", sql).group()
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA case_sensitive_like = ON")  # as Postgres's LIKE is
    db.execute("CREATE TABLE store (prefix TEXT)")
    db.execute("INSERT INTO store VALUES (?)", [_namespace_to_text(stored)])
    marks = condition.count("%s")
    query = f"SELECT count(*) FROM store WHERE {condition.replace('%s', '?')}"
    [found] = db.execute(query, params[:marks]).fetchone()
    db.close()
    return found == 1


def _pinned_listing_finds(prefix: tuple[str, ...], stored: tuple[str, ...]) -> bool:
    """The same for `list_namespaces(prefix=...)`, which erasure uses. It
    binds a regular expression to Postgres's `~` operator."""
    match = MatchCondition(match_type="prefix", path=prefix)
    op = ListNamespacesOp(match_conditions=(match,), limit=5)
    store = PostgresStore(conn=None)
    [(sql, params)] = store._get_batch_list_namespaces_queries([(0, op)])
    assert "prefix ~ %s" in sql
    [pattern] = [p for p in params if isinstance(p, str)]
    return re.search(pattern, _namespace_to_text(stored)) is not None


class LikePrefixStore:
    """InMemoryStore with the prefix matching PostgresStore had through
    langgraph-checkpoint-postgres 3.1.0: `search` keeps every item whose
    dotted namespace text matches `LIKE '<dotted prefix>%'`."""

    def __init__(self) -> None:
        self.inner = InMemoryStore()

    def put(self, namespace: tuple[str, ...], key: str, value: dict) -> None:
        self.inner.put(namespace, key, value)

    def search(self, namespace_prefix: tuple[str, ...], *, query=None, limit=10):
        pattern = f"{_namespace_to_text(namespace_prefix)}%"
        every = self.inner.search((), limit=10_000)
        hits = [i for i in every if _like(pattern, _namespace_to_text(i.namespace))]
        return hits[:limit]


@pytest.mark.parametrize("finds", [_pinned_search_finds, _pinned_listing_finds])
def test_the_pinned_postgres_store_matches_a_prefix_label_by_label(finds):
    """The leak is closed in the library this repo pins: customer 12's prefix
    finds customer 12's namespaces, at any depth, and never customer 123's.
    `_` and `%` in an id are ordinary characters, not wildcards."""
    assert finds(("customer", "12"), ("customer", "12"))
    assert finds(("customer", "12"), ("customer", "12", "profile"))
    assert not finds(("customer", "12"), ("customer", "123"))
    assert not finds(("customer", "12"), ("customer", "123", "profile"))
    assert not finds(("customer", "1_"), ("customer", "12", "profile"))
    assert not finds(("customer", "1%"), ("customer", "12", "profile"))
    assert finds(("customer", "1_"), ("customer", "1_", "profile"))


def test_the_old_prefix_pattern_matched_customer_123_for_customer_12():
    """What langgraph-checkpoint-postgres 3.1.0 and earlier bound: LIKE
    'customer.12%'. The full profile namespace was already safe there, and an
    id with a LIKE wildcard was not, which is why profile_ns refuses one."""
    assert _like("customer.12%", "customer.123.profile")  # the leak
    assert not _like("customer.12.profile%", "customer.123.profile")
    assert _like("customer.1_.profile%", "customer.12.profile")


def test_old_prefix_search_leaks_customer_123_and_relevant_memories_does_not():
    """Same leak, end to end through a store with the old matching. The
    pre-fix search, `store.search(("customer", customer_id), ...)`, returns
    customer 123's memory to customer 12; `relevant_memories` returns only
    customer 12's. InMemoryStore matches label by label, so it hides the
    leak - the reason the dev store cannot be the only test."""
    store = LikePrefixStore()
    store.put(profile_ns("12"), "last_issue", {"value": "sync fails"})
    store.put(profile_ns("123"), "last_issue", {"value": "card 4242 declined"})

    old_logic = store.search(("customer", "12"), query="any", limit=5)
    leaked = {item.namespace[1] for item in old_logic}
    assert leaked == {"12", "123"}  # reproduced

    fixed = relevant_memories(store, "12", "any")
    assert [(i.namespace[1], i.value["value"]) for i in fixed] == [("12", "sync fails")]

    dev = InMemoryStore()
    dev.put(profile_ns("12"), "last_issue", {"value": "sync fails"})
    dev.put(profile_ns("123"), "last_issue", {"value": "card 4242 declined"})
    assert {i.namespace[1] for i in dev.search(("customer", "12"))} == {"12"}


@pytest.mark.parametrize("bad", ["1_", "12%", "a.b", "", "x y", "c@example"])
def test_profile_ns_refuses_ids_that_could_widen_a_match(bad):
    with pytest.raises(ValueError):
        profile_ns(bad)


def test_relevant_memories_keeps_only_the_exact_namespace():
    """Belt and braces: even a store that returned a sub-namespace or a
    neighbor would not get it past the exact-match filter."""
    store = LikePrefixStore()
    store.put(profile_ns("12"), "a", {"value": "mine"})
    store.put((*profile_ns("12"), "archive"), "b", {"value": "sub-namespace"})

    assert [i.value["value"] for i in relevant_memories(store, "12", "q")] == ["mine"]


def test_relevant_memories_over_fetches_so_sub_namespace_hits_cannot_starve_it():
    """Five sub-namespace items ahead of the two real entries would fill a
    plain limit=5 page and leave nothing after the exact-namespace filter;
    over-fetching, then filtering, then slicing keeps the real entries."""
    store = LikePrefixStore()
    for i in range(5):
        store.put((*profile_ns("12"), "archive"), f"old-{i}", {"value": "archived"})
    store.put(profile_ns("12"), "last_issue", {"value": "sync fails"})
    store.put(profile_ns("12"), "contact_preference", {"value": "email"})

    plain = [i for i in store.search(profile_ns("12"), limit=5)
             if i.namespace == profile_ns("12")]
    assert plain == []  # what a filter-after-limit would have returned

    found = relevant_memories(store, "12", "q")
    assert sorted(i.key for i in found) == ["contact_preference", "last_issue"]


@requires_postgres
def test_live_postgres_prod_store_with_a_scripted_embedding(monkeypatch):
    """`build_prod_store` for real, except that no text leaves the machine: the
    tables and the index from the migration script, a wish and an issue from one
    conversation, and only the notes' words handed to the embedding."""
    from langchain import embeddings
    from langchain_core.embeddings import Embeddings

    from scripts.setup_store import create_store_tables

    sent: list[str] = []

    class Scripted(Embeddings):
        def embed_documents(self, texts):
            sent.extend(texts)
            return [v + [0.0] * 1531 for v in _embed(texts)]

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    monkeypatch.setattr(embeddings, "init_embeddings", lambda name: Scripted())
    dsn, who = os.environ["ATLAS_POSTGRES_TEST_DSN"], f"P-{uuid.uuid4().hex}"
    create_store_tables(dsn)
    create_store_tables(dsn)  # a second run changes nothing
    ns = profile_ns(who)
    with build_prod_store(dsn) as store:
        store.put(ns, "contact_call", {"value": "Never call me.", "ticket": "T-1"})
        store.put(ns, "last_issue", {"value": "Sync fails", "ticket": "T-1"})
        store.put(("audit", who), "row", {"tool": "refund", "args": "secret"})
        assert sent == ["Never call me.", "Sync fails"]  # no ticket, and no audit row

        assert load_wishes(store, who) == {"contact_call": "Never call me."}
        known = load_notes(store, who, "The sync again", ticket_id="T-2")
        assert known == {"contact_call": "Never call me.", "last_issue": "Sync fails"}
        store.delete(ns, "contact_call")
        store.delete(ns, "last_issue")
        store.delete(("audit", who), "row")


@requires_postgres
def test_live_postgres_end_dates_need_somebody_to_sweep():
    """Nothing expires by itself: an item past its end date is still read, until a
    sweep, unless `omit_expired` is on. An ordinary read moves the end date, and an
    overwrite without `ttl` removes it."""
    dsn, ns = os.environ["ATLAS_POSTGRES_TEST_DSN"], (uuid.uuid4().hex, "ttl")

    def ends(key: str) -> object:
        with psycopg.connect(dsn) as conn:
            query = "SELECT expires_at FROM store WHERE prefix = %s AND key = %s"
            return conn.execute(query, (".".join(ns), key)).fetchone()[0]

    with PostgresStore.from_conn_string(dsn) as store:
        store.setup()
        store.put(ns, "short", {"value": "x"}, ttl=0.001)
        store.put(ns, "long", {"value": "x"}, ttl=5)
        time.sleep(0.5)
        assert store.get(ns, "short", refresh_ttl=False) is not None

        before = ends("long")
        store.get(ns, "long")
        assert ends("long") > before
        store.put(ns, "long", {"value": "y"})
        assert ends("long") is None

        with PostgresStore.from_conn_string(dsn, ttl={"omit_expired": True}) as strict:
            assert strict.get(ns, "short") is None  # hidden, and still in the table
        assert store.sweep_ttl() >= 1
        assert store.get(ns, "short") is None
        store.delete(ns, "long")


@requires_postgres
def test_live_postgres_prefix_search_keeps_customers_apart():
    """Skipped by default. On a live PostgresStore (no index needed), neither
    the two-label prefix nor `relevant_memories` returns customer 123's row
    for customer 12. Unique ids per run, cleaned up after."""
    dsn = os.environ["ATLAS_POSTGRES_TEST_DSN"]
    run = uuid.uuid4().hex[:8]
    a, b = f"12{run}", f"12{run}3"  # b extends a's text, as 123 extends 12
    with PostgresStore.from_conn_string(dsn) as store:
        store.setup()  # test database only; production runs scripts/setup_store.py
        store.put(profile_ns(a), "k", {"value": "mine"})
        store.put(profile_ns(b), "k", {"value": "theirs"})
        try:
            found = {i.namespace[1] for i in store.search(("customer", a))}
            assert found == {a}
            assert [i.namespace[1] for i in relevant_memories(store, a, "q")] == [a]
        finally:
            store.delete(profile_ns(a), "k")
            store.delete(profile_ns(b), "k")


def test_relevant_memories_searches_within_the_customer_namespace_and_caps_at_limit():
    store = build_dev_store()
    for i in range(7):
        store.put(profile_ns("cust-1"), f"note-{i}", {"text": f"fact {i}"})
    # A different customer's memory must never leak into the search below.
    store.put(profile_ns("cust-2"), "note-0", {"text": "someone else's fact"})

    results = relevant_memories(store, "cust-1", "what does this customer prefer?")

    assert len(results) == 5  # capped to the retrieved slice (limit=5)
    assert all(item.namespace[1] == "cust-1" for item in results)


CALL, TEXT, EMAIL = "contact_call", "contact_text", "contact_email"


@pytest.mark.parametrize(
    ("said", "wishes"),
    [
        ("Don't call me.", {CALL: "Don't call me"}),
        ("Please don\u2019t ever call me", {CALL: "don\u2019t ever call me"}),
        ("Stop emailing me. Thanks", {EMAIL: "Stop emailing me"}),
        ("Email me, never phone.", {CALL: "never phone"}),
        ("Don't text me, call me.", {TEXT: "Don't text me"}),
        ("Don't call and don't text me", {CALL: "Don't call", TEXT: "don't text me"}),
        ("Can you stop calling me?", {CALL: "stop calling me"}),
        ("My sync fails, and please stop texting me", {TEXT: "stop texting me"}),
        ("I want you to stop emailing me", {EMAIL: "stop emailing me"}),
        # and taking it back
        ("Call me from now on.", {CALL: "Call me from now on"}),
        ("Please call me", {CALL: "Please call me"}),
        ("I changed my mind, call me", {CALL: "I changed my mind, call me"}),
        # neither
        ("You can call me Ann.", {}),
        ("You never called me back", {}),
        ("You never call me back", {}),
        ("Why don't you call me back?", {}),
        ("I never call your office", {}),
        ("It's not true that you can call me", {}),
        ("Don't call the API", {}),
        # they want the messages
        ("Why did you stop emailing me?", {}),
        ("Don't stop texting me.", {}),
        ("Your bot won't stop texting me", {}),  # a refusal, and missed
        # missed: put another way
        ("I'd rather not get phone calls", {}),
        # wrong, on the side of "don't"
        ("Don't call me ma'am", {CALL: "Don't call me"}),
    ],
)
def test_contact_wishes_finds_fixed_phrases_and_leans_toward_dont(said, wishes):
    assert contact_wishes(said) == wishes


@pytest.mark.parametrize(
    "said", ["You can call or text me again", "Don't call or text me"]
)
def test_one_wish_about_two_ways_fills_both_places(said):
    assert contact_wishes(said) == {CALL: said, TEXT: said}


def test_a_list_of_three_fills_three_places():
    assert set(contact_wishes("don't call, text, or email me")) == {CALL, TEXT, EMAIL}


@pytest.mark.parametrize("unclear", ["You can call me on Monday.", "You can call me Ann."])
def test_an_unclear_sentence_does_not_undo_a_refusal_before_it(unclear):
    assert contact_wishes(f"Never call me. {unclear}") == {CALL: "Never call me"}


def test_of_two_plain_wishes_the_later_one_counts():
    assert contact_wishes("Never call me. Sorry. You can call me.") == {
        CALL: "You can call me"
    }


def test_only_the_words_of_the_wish_are_kept():
    said = "x " * 300 + "so never call me on +1 555 0100, my PIN is 4417."
    assert contact_wishes(said) == {CALL: "never call me"}


def _embed(texts: list[str]) -> list[list[float]]:
    """A scripted embedding: one number for each word it knows. Not a real one."""
    known = ("sync", "invoice", "tuesday", "call")
    return [[float(w in t.lower()) for w in known] + [0.01] for t in texts]


def test_a_wish_is_saved_while_the_embedding_service_is_down():
    def down(texts):
        raise ConnectionError("no embeddings today")

    store = InMemoryStore(index={"embed": down, "dims": 5, "fields": ["value"]})
    save_wishes(store, "C-1", {CALL: "Never call me"}, "T-1")
    assert load_wishes(store, "C-1") == {CALL: "Never call me"}
    with pytest.raises(ConnectionError):  # an ordinary note does need it
        store.put(profile_ns("C-1"), "last_issue", {"value": "sync fails"})


def test_a_search_can_rank_a_wish_out_and_the_key_still_finds_it():
    store = InMemoryStore(index=IndexConfig(embed=_embed, dims=5, fields=["value"]))
    ns = profile_ns("C-1")
    store.put(ns, "contact_call", {"value": "Never call me."})
    for i in range(6):
        store.put(ns, f"note-{i}", {"value": f"Sync {i} failed on Tuesday"})
    question = "Why did the sync fail on Tuesday?"

    found = [item.key for item in relevant_memories(store, "C-1", question)]
    assert "contact_call" not in found and len(found) == 5
    assert load_wishes(store, "C-1") == {"contact_call": "Never call me."}


def test_a_search_by_meaning_returns_something_even_when_nothing_fits():
    store = InMemoryStore(index=IndexConfig(embed=_embed, dims=5, fields=["value"]))
    store.put(profile_ns("C-1"), "note", {"value": "Sync failed"})

    [item] = relevant_memories(store, "C-1", "Where is my invoice?")
    assert item.value["value"] == "Sync failed" and item.score < 0.01


@pytest.mark.parametrize("last", ["A", "B"])
def test_read_change_write_loses_one_of_two_updates_without_an_error(last):
    """Two conversations read the same list, and each puts back its own copy. In
    either order the later put wins. A key for each writer keeps both."""
    store, ns = build_dev_store(), profile_ns("C-1")
    store.put(ns, "open", {"value": []})
    seen = {who: store.get(ns, "open").value["value"] for who in "AB"}
    first = "B" if last == "A" else "A"
    for who in (first, last):
        store.put(ns, "open", {"value": [*seen[who], who]})
        store.put(ns, f"open-{who}", {"value": who})

    assert store.get(ns, "open").value["value"] == [last]
    assert store.get(ns, "open-A") and store.get(ns, "open-B")


def test_a_node_reaches_the_store_through_runtime_store():
    """`runtime.store` is the same handle every node receives - the pattern
    atlas/graph.py's `remember`/`recall` use."""
    store = build_dev_store()
    runtime = Runtime(store=store)

    runtime.store.put(profile_ns("cust-1"), "plan", {"tier": "enterprise"})
    item = runtime.store.get(profile_ns("cust-1"), "plan")

    assert item.value == {"tier": "enterprise"}


def test_customer_fact_rejects_a_kind_outside_the_literal():
    with pytest.raises(ValidationError):
        CustomerFact(key="contact_preference", value="email", kind="mood", source_turn=0)


def test_extraction_defaults_to_no_facts():
    """"If nothing durable was said, return no facts" - the container's
    default, not an error, for an empty extraction."""
    assert Extraction().facts == []


def test_extractor_is_built_tool_free():
    """Extraction decides what to remember; it does not act - same
    tool-free shape as atlas/triage.py's triage_agent, and for the same
    reason (sidesteps the response_format-plus-tools sharp edge)."""
    assert hasattr(extractor, "invoke")


def test_compact_inserts_a_new_candidate_fact():
    store = build_dev_store()
    fact = CustomerFact(
        key="contact_preference", value="email", kind="preference", source_turn=1
    )

    compact(store, "cust-1", [fact])

    item = store.get(profile_ns("cust-1"), "contact_preference")
    assert item.value == fact.model_dump()


def test_compact_skips_an_exact_duplicate():
    """A candidate with the same key AND the same value is a no-op, not a
    rewrite - `store.put` must not be called again for it. `InMemoryStore`
    doesn't allow patching `.put` on the instance (it's read-only), so this
    wraps a real dev store in a thin counting proxy that only tracks calls
    - `compact` never sees the difference, since it only calls `.get`/
    `.put`."""

    class CountingStoreProxy:
        def __init__(self, inner):
            self._inner = inner
            self.put_calls = 0

        def get(self, *args, **kwargs):
            return self._inner.get(*args, **kwargs)

        def put(self, *args, **kwargs):
            self.put_calls += 1
            return self._inner.put(*args, **kwargs)

    store = CountingStoreProxy(build_dev_store())
    fact = CustomerFact(
        key="contact_preference", value="email", kind="preference", source_turn=1
    )
    compact(store, "cust-1", [fact])
    assert store.put_calls == 1

    compact(store, "cust-1", [fact])  # identical candidate again
    assert store.put_calls == 1  # unchanged - the duplicate was skipped


def test_compact_reconciles_a_contradiction_to_one_current_value():
    """Exercise 1: three conflicting `contact_preference` facts, written on
    three different "days" - compact must collapse them to exactly one
    current value, keyed by `fact.key`, not an append-only log."""
    store = build_dev_store()
    ns = profile_ns("cust-1")  # the same profile recall reads

    for value in ("prefers email", "prefers phone", "no strong preference"):
        fact = CustomerFact(
            key="contact_preference", value=value, kind="preference", source_turn=1
        )
        compact(store, "cust-1", [fact])

    results = store.search(ns)
    assert len(results) == 1
    assert results[0].value["value"] == "no strong preference"


def _fake_extraction(monkeypatch, *facts: CustomerFact) -> None:
    monkeypatch.setattr(
        memory_module.extractor,
        "invoke",
        lambda payload: {"structured_response": Extraction(facts=list(facts))},
    )


def test_reflect_extracts_then_compacts(monkeypatch):
    """`reflect` is the full pass - extract, check, compact - and this is the
    seam a background task/queue calls off the hot path. Monkeypatching
    `extractor.invoke` keeps the assertion on reflect's own wiring, not on
    a live model call."""
    _fake_extraction(
        monkeypatch,
        CustomerFact(
            key="contact_preference", value="prefers email",
            kind="preference", source_turn=0,
        ),
    )

    store = build_dev_store()
    reflect(store, "cust-1", [HumanMessage("I prefer email.")])

    item = store.get(profile_ns("cust-1"), "contact_preference")
    assert item.value["value"] == "prefers email"


def test_reflect_numbers_the_messages_and_the_check_uses_those_numbers(
    monkeypatch,
):
    """The extractor sees each message prefixed with its [n] number, so
    source_turn names a visible index rather than a position the model has
    to count. Each line also names who wrote it ("customer" or "Atlas"),
    matching the chapter's extraction figure. This stand-in extractor cites
    whatever number it sees in front of each line: the customer's preference survives, and the fact lifted
    from Atlas's reply is dropped."""
    seen = {}

    def extract_by_visible_number(payload: dict) -> dict:
        seen["contents"] = [m.content for m in payload["messages"]]
        facts = []
        for m in payload["messages"]:
            n = int(m.content[1 : m.content.index("]")])
            if "email" in m.content:
                facts.append(CustomerFact(
                    key="contact_preference", value="prefers email",
                    kind="preference", source_turn=n,
                ))
            if "legacy plan" in m.content:
                facts.append(CustomerFact(
                    key="plan", value="legacy plan", kind="account", source_turn=n,
                ))
        return {"structured_response": Extraction(facts=facts)}

    monkeypatch.setattr(memory_module.extractor, "invoke", extract_by_visible_number)
    messages = [
        HumanMessage("Hi, quick question."),
        AIMessage("Sure. You're on the legacy plan."),
        HumanMessage("Please email me rather than calling."),
    ]

    store = build_dev_store()
    reflect(store, "cust-1", messages)

    assert seen["contents"] == [
        "[0] customer: Hi, quick question.",
        "[1] Atlas: Sure. You're on the legacy plan.",
        "[2] customer: Please email me rather than calling.",
    ]
    assert messages[0].content == "Hi, quick question."  # originals untouched
    kept = {item.key for item in store.search(profile_ns("cust-1"))}
    assert kept == {"contact_preference"}


def test_reflect_drops_a_fact_whose_source_turn_is_not_a_real_customer_turn(
    monkeypatch,
):
    """Gate decision 4: the hallucinated "legacy plan". A fact citing the
    assistant's message, or an index past the end of the conversation, is
    dropped before compaction; the fact citing the customer's turn is kept."""
    _fake_extraction(
        monkeypatch,
        CustomerFact(
            key="contact_preference", value="prefers email",
            kind="preference", source_turn=0,
        ),
        CustomerFact(key="plan", value="legacy plan", kind="account", source_turn=1),
        CustomerFact(key="region", value="EU", kind="account", source_turn=7),
        CustomerFact(key="tier", value="gold", kind="account", source_turn=-1),
    )
    messages = [
        HumanMessage("Please email me rather than calling."),
        AIMessage("Noted. You're on the legacy plan, so email works."),
    ]

    store = build_dev_store()
    reflect(store, "cust-1", messages)

    kept = {item.key for item in store.search(profile_ns("cust-1"))}
    assert kept == {"contact_preference"}


def test_reflected_facts_reach_the_next_thread_through_recall(monkeypatch):
    """compact writes into the profile namespace, so Chapter 13's `recall`
    loads an extracted fact on the customer's next thread unchanged."""
    from atlas.graph import recall

    _fake_extraction(
        monkeypatch,
        CustomerFact(
            key="contact_preference", value="prefers email",
            kind="preference", source_turn=0,
        ),
    )
    store = build_dev_store()
    reflect(store, "cust-1", [HumanMessage("Email me, please.")])

    state = {
        "messages": [HumanMessage("New question")],
        "ticket": {"id": "T-2", "customer_id": "cust-1"},
    }
    delta = recall(state, Runtime(store=store))

    assert delta == {"customer_profile": {"contact_preference": "prefers email"}}


def test_build_langmem_pipeline_constructs_a_manager_and_a_reflection_executor():
    """The "build vs. adopt" drop-in: no live model call is needed to
    *construct* `create_memory_store_manager`/`ReflectionExecutor`, only to
    run one - so this test exercises the real LangMem objects. Must shut
    the executor down: `ReflectionExecutor.__init__` starts a live,
    non-daemon worker thread immediately, and that thread otherwise keeps
    the pytest process alive after the run finishes."""
    store = build_dev_store()
    manager, reflection = build_langmem_pipeline(store)
    try:
        assert hasattr(manager, "invoke")
        assert hasattr(reflection, "submit")
        # LangMem gets its own namespace, filled from `configurable`:
        config = {"configurable": {"customer_id": "C-1"}}
        assert manager.namespace(config) == ("customer", "C-1", "langmem")
    finally:
        reflection.shutdown()


def test_langmem_submit_without_a_config_fails_outside_a_graph_run():
    """The listing's old call, `reflection.submit({...}, after_seconds=0)`,
    raises before any model call: there is no configurable context to read
    `customer_id` from."""
    _manager, reflection = build_langmem_pipeline(build_dev_store())
    try:
        with pytest.raises(ValueError, match="configurable context"):
            reflection.submit({"messages": []}, after_seconds=0)
    finally:
        reflection.shutdown()


def test_submit_langmem_reflection_refuses_an_unsafe_customer_id():
    """LangMem fills `{customer_id}` into its namespace verbatim, so an id
    with a LIKE wildcard is refused before submit, as profile_ns refuses it."""
    _manager, reflection = build_langmem_pipeline(build_dev_store())
    try:
        with pytest.raises(ValueError, match="unsafe customer id"):
            submit_langmem_reflection(reflection, "1_", "t-1", {"messages": []})
    finally:
        reflection.shutdown()


def test_submit_langmem_reflection_carries_the_customer_into_the_namespace():
    """`submit_langmem_reflection` passes `customer_id` in `configurable`;
    inside the executor's worker that config is what LangMem's namespace
    template reads. A stand-in reflector records the namespace the real
    manager would write to and the store it would write into - no model
    call."""
    from langmem import ReflectionExecutor

    store = build_dev_store()
    manager, real_executor = build_langmem_pipeline(store)
    real_executor.shutdown()

    class RecordingReflector:
        namespace = manager.namespace  # ReflectionExecutor requires one

        def invoke(self, payload: dict) -> tuple:
            return manager.namespace(get_config()), get_store() is store

    reflection = ReflectionExecutor(RecordingReflector(), store=store)
    try:
        future = submit_langmem_reflection(
            reflection, "C-1", "t-1", {"messages": [HumanMessage("Email me.")]}
        )
        assert future.result(timeout=10) == (("customer", "C-1", "langmem"), True)
    finally:
        reflection.shutdown()


def test_langmem_without_thread_id_one_customer_cancels_another():
    """Why submit_langmem_reflection passes thread_id. LangMem keys pending
    work by thread_id; with none, every submit shares one key, so customer
    C-2's submit cancels customer C-1's pending reflection. With distinct
    thread_ids both run. A stand-in reflector, no model call."""
    import time

    from langmem import ReflectionExecutor

    store = build_dev_store()
    manager, real_executor = build_langmem_pipeline(store)
    real_executor.shutdown()

    class Done:
        namespace = manager.namespace

        def invoke(self, payload: dict) -> str:
            return "done"

    def two_customers(thread_ids: tuple) -> list:
        reflection = ReflectionExecutor(Done(), store=store)
        futures = []
        try:
            for cid, tid in zip(("C-1", "C-2"), thread_ids, strict=True):
                conf = {"customer_id": cid, **({"thread_id": tid} if tid else {})}
                payload = {"messages": [HumanMessage(cid)]}
                futures.append(
                    reflection.submit(payload, config={"configurable": conf},
                                      after_seconds=1)
                )
                time.sleep(0.05)  # distinct clock readings: no tie TypeError
            futures[1].result(timeout=10)
            time.sleep(0.2)
            return [f.cancelled() for f in futures]
        finally:
            reflection.shutdown(wait=False)

    assert two_customers((None, None)) == [True, False]  # C-1's work was lost
    assert two_customers(("t-1", "t-2")) == [False, False]


@requires_postgres
@requires_openai
def test_build_prod_store_sets_up_a_real_postgres_backed_semantic_store():
    """Skipped by default - see `requires_postgres`/`requires_openai` above."""
    dsn = os.environ["ATLAS_POSTGRES_TEST_DSN"]

    from scripts.setup_store import create_store_tables

    create_store_tables(dsn)  # the deploy step, run once - not build_prod_store
    with build_prod_store(dsn) as store:
        store.put(profile_ns("cust-prod"), "plan", {"value": "enterprise"})
        item = store.get(profile_ns("cust-prod"), "plan")
        assert item.value == {"value": "enterprise"}
