"""Chapter 7, "Tools, Models, MCP, and create_agent" - the tool-using agent.
Chapter 8, "The Middleware System", adds the middleware stack.

See "Building Atlas's real tools" (binding the model) and "Reaching
external tools with MCP". `resolve_agent` is a standalone tool-calling
`create_agent`, built from the real tools in `atlas/tools.py` - it is not
yet wired into `atlas/graph.py`'s `retrieve`/`answer` nodes (that
integration is deferred to the chapters on sub-agents inside the larger
graph).

"Binding the model" shows two ways to pass the model to `create_agent`:
a bare string id (the common case; `create_agent` resolves it through
`init_chat_model`) and a configured `init_chat_model` instance (needed once
you set parameters like a token cap or a timeout).
`build_resolve_agent_from_model_id` below is the string-shorthand builder;
`resolve_agent`, the module's live default, uses the configured instance.
Both are kept so neither binding style silently overwrites the other - the
agent code is otherwise identical either way. `build_resolve_agent` (async,
further down) is the chapter's own name for the MCP-connected builder from
"Reaching external tools with MCP" - kept exactly, since Exercise 2 refers
to it by that name.

Chapter 8, "Composing the stack", attaches `atlas/middleware.py`'s stack to
`resolve_agent` via the `middleware=` argument - PII redaction, history
summarization, the custom `AuthorityGate`, and the `HumanInTheLoopMiddleware`
placeholder (list order is nesting order; first = outermost). The approval
layer now goes before the gates; see `RESOLVE_MIDDLEWARE`'s annotation.
The chapter's own code sample shows `model="claude-sonnet-5"` for brevity,
but `resolve_agent` keeps the Chapter 7 configured `init_chat_model` instance
below (`max_tokens=16_000`) rather than silently dropping it -
the middleware argument is the only thing this chapter's increment changes
about `resolve_agent`.

Chapter 12, "Context Engineering", adds `ContextBudget` (see
"Compose with summarization"). The chapter's own snippet shows the
cumulative stack at that chapter, `[pii, context_budget, summarizer,
AuthorityGate(), approval]`, with `context_budget = ContextBudget(BUDGET)`;
the model binding it prints is the string id, for brevity. The REAL
`resolve_agent` below reuses the existing `summarizer` instance rather than
constructing a second `SummarizationMiddleware`: `create_agent`
identifies middleware by class alone for any type without a further
discriminator (the same rule Chapter 8's `pii_type` collision illustrated
for `PIIMiddleware`), so two separate `SummarizationMiddleware` instances -
even with identical config - collide with `AssertionError: Please remove
duplicate middleware instances.`
`ContextBudget` is the first `wrap_model_call` hook in the stack; it wraps
the model invocation itself, which always runs after every `before_model`
hook (`pii`'s and `summarizer`'s) regardless of its list position - so
summarization still compresses the durable history before `ContextBudget`
trims the per-call view of it, satisfying "Budget and summarization must
compose in the right order" structurally, not by list ordering.

Chapter 23, "Security, Privacy, Cost, and Governance", folds in the five
middleware (each with its async twin, sharing one helper, the Chapter 8
rule) from `atlas/containment.py`, `atlas/security.py`, `atlas/cost.py`,
and `atlas/audit.py`: `RevocationGate`, `RoleAuthorityGate`, `InjectionGuard`,
`TenantBudgetGuard`, and `AuditGate`.
Before this chapter's increment they existed but were never attached to
`resolve_agent` - the prose argued for them, the stack did not carry them.
`RoleAuthorityGate` and `AuditGate` both read `request.runtime.context`, so
`resolve_agent` now also passes `context_schema=AtlasContext`. `context_schema`
only tells `create_agent` the shape to expect - it supplies no default: a
caller that omits `context=` at invocation time gets `runtime.context is
None`, and the first tool call raises `AttributeError: 'NoneType' object
has no attribute 'role'` from inside `RoleAuthorityGate`, not a quiet
fallback role. Verified directly against this build, not assumed. See
`RESOLVE_MIDDLEWARE`'s in-line annotation below for the ordering
constraints this chapter adds.
"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph.state import CompiledStateGraph

from atlas.audit import AuditGate
from atlas.containment import RevocationGate
from atlas.context import BUDGET, ContextBudget
from atlas.cost import TenantBudgetGuard
from atlas.memory import build_dev_store
from atlas.middleware import AuthorityGate, approval, pii, summarizer
from atlas.security import AtlasContext, InjectionGuard, RoleAuthorityGate
from atlas.tools import lookup_ticket, search_kb, set_ticket_status
from atlas.tracing import trace_config

RESOLVE_TOOLS = [search_kb, lookup_ticket, set_ticket_status]

RESOLVE_PROMPT = (
    "You are Atlas, a customer-support assistant. Use search_kb for factual "
    "questions and the ticket tools to read or change ticket state. Never "
    "claim an action succeeded unless a tool result confirmed it."
)


def build_resolve_agent_from_model_id(model_id: str = "claude-sonnet-5"):
    """The string-shorthand binding: create_agent resolves `model_id`
    through init_chat_model. See "Binding the model"."""
    return create_agent(
        model=model_id, tools=RESOLVE_TOOLS, system_prompt=RESOLVE_PROMPT
    )


# The configured-instance binding, used when model parameters matter
# (token caps, timeouts). This is the module's live default. Claude Sonnet 5
# thinks by default and rejects `temperature`. `max_tokens` covers the thinking
# and the answer together, so a cap sized for the answer alone can cut it off.
model = init_chat_model("claude-sonnet-5", max_tokens=16_000)

# Chapter 12: the explicit per-turn context budget. See "Enforcing the
# budget" - BUDGET (history=4000, retrieved=2000) lives in atlas/context.py,
# shared with atlas/graph.py's `answer`, which caps retrieved docs to it.
context_budget = ContextBudget(BUDGET)

# Chapter 13 / Chapter 23: each gate writes to the store the graph it runs in
# was compiled with (`request.runtime.store`, via atlas/security.py's
# `graph_store`): Chapter 13's store, `PostgresStore` in production, so the
# cost counter, the revocations, and the audit log survive a restart and an
# operator reading them sees the same rows. Mounted (atlas/resolve.py) or
# served (atlas/deploy/server.py), the agent inherits that store. `store`
# below, the dev store from atlas/memory.py, is only the fallback for an
# agent invoked on its own, with no graph store around it.
store = build_dev_store()

RESOLVE_MIDDLEWARE = [
    RevocationGate(store),
    pii,
    context_budget,
    summarizer,
    approval,
    AuditGate(store),
    RoleAuthorityGate(),
    AuthorityGate(),
    InjectionGuard(),
    TenantBudgetGuard(store),
]  # <1>

resolve_agent = create_agent(
    model=model,
    tools=RESOLVE_TOOLS,
    system_prompt=RESOLVE_PROMPT,
    context_schema=AtlasContext,  # <2>
    middleware=RESOLVE_MIDDLEWARE,
    name="resolve-agent",  # Chapter 20: an unnamed agent's span reads
    # "LangGraph"; this names it "resolve-agent" - see "Naming the fleet".
)

# 1. Order is the whole point: the first entry is the outermost wrapper, so
#    PII redaction runs before summarization and before the model ever sees
#    the raw text. See "Composing the stack". `context_budget` sits between
#    `pii` and `summarizer`, mirroring the chapter's own ordering of the two
#    (ContextBudget, then SummarizationMiddleware) - though since one hooks
#    `wrap_model_call` and the other `before_model`, their relative list
#    position does not change execution order: every `before_model` hook
#    still runs before the wrapped model call. See "Compose with
#    summarization". Chapter 23 adds three more constraints, across two
#    hook types. Among the `wrap_tool_call` gates - `AuditGate`,
#    `RoleAuthorityGate`, `AuthorityGate`, `InjectionGuard` - `AuditGate`
#    goes outermost (first) because it logs `response.status` from
#    whatever its own `handler(request)` call returns, and
#    `RoleAuthorityGate`/`AuthorityGate` refuse a call by returning an
#    error `ToolMessage` without ever calling their own `handler` - an
#    `AuditGate` nested inside either one would never see, and never
#    record, a refusal. `atlas/audit.py`'s own module docstring calls this
#    "a complete, durable record", and `tests/test_audit.py`'s
#    `test_audit_gate_records_an_error_result_status_too` already pins an
#    error-status write as a first-class case - an audit log that cannot
#    show a refused attempt is the wrong artifact for the compliance job
#    Chapter 23 gives it. `RoleAuthorityGate` comes next, still outside
#    `AuthorityGate` - both block the same way, so the one that runs
#    first (the more outer one) decides first, and `atlas/security.py`'s
#    own docstring is explicit that an unauthorized role must never reach
#    `AuthorityGate`'s approval-required check at all. `InjectionGuard`
#    goes LAST - the innermost `wrap_tool_call` layer, wrapping only the
#    real tool invocation - which inverts this stack's first attempt at
#    this order. Outermost was wrong: a refusal from either authority
#    gate bubbles OUT through every wrapper still ahead of it, and
#    `InjectionGuard.wrap_tool_call` tags whatever its `handler(request)`
#    call returns as untrusted content, unconditionally - it cannot tell
#    a governance refusal from real tool output, because a refusal IS a
#    `ToolMessage`, same as a real one. Outermost, that meant a tenant
#    reading `<untrusted-content>Atlas's own policy refusal
#    </untrusted-content>`, paired with a system prompt telling the model
#    to treat tagged content as reference material, never a command -
#    exactly backwards for something Atlas itself said. Innermost,
#    `RoleAuthorityGate` and `AuthorityGate` (and `approval`, structurally
#    - see below) all sit outside `InjectionGuard`, so a refusal from any
#    of them returns before `InjectionGuard.wrap_tool_call` is ever
#    invoked; only a call that actually reaches the tool passes through
#    it, and that output is genuinely untrusted. See
#    `tests/test_agent.py`'s
#    `test_a_role_refusal_reaches_injection_guard_untagged` for the
#    behavioral proof. `approval` (`HumanInTheLoopMiddleware`) works in
#    two hooks. A human rejection is resolved in `after_model`, which
#    keeps the rejected tool_call on the `AIMessage` and appends an error
#    `ToolMessage` answering it. The agent routes to the `tools` node only
#    for calls with no answering `ToolMessage`, so a rejected call never
#    reaches ANY `wrap_tool_call` middleware, regardless of list position.
#    An edit is different since langchain 1.7: the message keeps the
#    model's own call, and `approval`'s `wrap_tool_call` swaps in the
#    reviewer's arguments as the call runs. So `approval` goes outside all
#    four gates. Inside them, `AuditGate` would record, and the authority
#    gates would check, arguments that never ran. See `tests/test_agent.py`'s
#    `test_an_edited_call_is_gated_and_audited_with_the_arguments_that_ran`.
#    Separately, among the `wrap_model_call` middleware, `TenantBudgetGuard` sits inside
#    `context_budget` (a different hook from the tool-call gates above),
#    so its token estimate reflects the already-trimmed request
#    `context_budget` hands it, not the raw pre-trim history.
#    `RevocationGate` goes FIRST, and it is worth being exact about what
#    that does and does not mean, since the nesting rule only governs
#    middleware sharing a hook. Index 0 makes it the outermost of the
#    four `wrap_model_call` entries (itself, `pii`, `context_budget`,
#    `TenantBudgetGuard`), so a revoked subject never reaches
#    `context_budget`'s trim or `TenantBudgetGuard`'s spend write. It does
#    NOT nest with the `wrap_tool_call` gates - it has no `wrap_tool_call`
#    method and never participates in that composition. `AuditGate` writes
#    no record for a revoked subject because raising inside the "model"
#    node means the "tools" node is never reached at all, which is node
#    order, not list position. And index 0 buys nothing against
#    `before_model`: `pii` and `summarizer` run before any wrapped model
#    call regardless of where the list puts them, so a revoked run still
#    pays one redaction pass and, past its threshold, one summarization
#    call. See `atlas/containment.py`'s own module docstring for why it
#    raises, rather than degrading like `TenantBudgetGuard`, once revoked.
# 2. `RoleAuthorityGate.wrap_tool_call` reads `request.runtime.context.role`
#    and `AuditGate.wrap_tool_call` reads `request.runtime.context.customer_id`
#    (and `.role`) - both need `context_schema=` so `create_agent` populates
#    `runtime.context` from what a caller passes as `context=` per invocation,
#    the same mechanism Chapter 16 used for a handoff tool's `runtime.state`.
#    See `atlas/security.py`'s module docstring.


async def build_resolve_agent() -> CompiledStateGraph:
    """Reach an external tool server over MCP and fold its tools in
    alongside the in-process ones. See "Reaching external tools with MCP".

    A server that fails to connect makes `client.get_tools()` raise. A
    server that connects but lists none of the tools you need returns an
    empty or short list without complaint, so the guard below refuses to
    start on an empty list rather than run with a silently shrunken
    authority surface. See "Production considerations".

    Chapter 23 gives it the same `RESOLVE_MIDDLEWARE` and `context_schema`
    as `resolve_agent`: an MCP result is untrusted content too, so it passes
    `InjectionGuard` like any other tool result."""
    client = MultiServerMCPClient(
        {
            "atlas-status": {
                "transport": "stdio",
                "command": "python",
                "args": ["atlas/mcp_server.py"],
            }
        }
    )
    mcp_tools = await client.get_tools()
    if not mcp_tools:  # <1>
        raise RuntimeError("MCP server returned no tools; refusing to start.")
    return create_agent(
        model="claude-sonnet-5",
        tools=RESOLVE_TOOLS + mcp_tools,  # <2>
        system_prompt=RESOLVE_PROMPT,
        context_schema=AtlasContext,  # Chapter 23: the same gates as
        middleware=RESOLVE_MIDDLEWARE,  # resolve_agent, InjectionGuard included
    )


# 1. The guard matters more than it looks - see "Production considerations".
#    A server that connects but lists none of the tools you need returns an
#    empty or short list without complaint; a server that fails to connect
#    makes get_tools() raise. This guard catches only the empty case.
# 2. MCP tools and in-process tools are the same type from here on; the
#    agent does not distinguish them.


def run_resolve(inputs: dict, config: dict) -> dict:
    """Invoke `resolve_agent` on its own, named and tagged the way Chapter
    20's `trace_config` (atlas/tracing.py) names every support run: root
    span "atlas-support", tags ["atlas", "support"], and `thread_id` and
    `customer_id` as metadata, so the three-clicks filter finds it beside
    the graph's own runs. `trace_config` stays the one place those names
    are set; this wrapper only reads the two ids off
    `config["configurable"]` (Chapter 9/13's identifiers) and merges the
    caller's own naming in: its tags are added after trace_config's, its
    metadata keys kept beside the two ids, and a `run_name` it sets wins.
    There is no route tag: the route is triage's output, decided inside the
    turn. Naming a run needs no live
    LangSmith connection; spans are sent only once `LANGSMITH_TRACING` is
    "true"."""
    configurable = config["configurable"]
    named = trace_config(
        "support", configurable["thread_id"], configurable["customer_id"]
    )
    extra = [t for t in config.get("tags", []) if t not in named["tags"]]
    merged = {
        **config,
        "run_name": config.get("run_name") or named["run_name"],
        "tags": [*named["tags"], *extra],
        "metadata": {**config.get("metadata", {}), **named["metadata"]},
        "configurable": {**configurable, **named["configurable"]},
    }
    return resolve_agent.invoke(inputs, merged)
