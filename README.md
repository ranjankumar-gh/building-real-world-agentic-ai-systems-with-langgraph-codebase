# Building Real-World Agentic AI Systems with LangGraph - Companion Code

Companion repository for *Building Real-World Agentic AI Systems with LangGraph*. Builds one
running project, **Atlas**, incrementally across the book's chapters.

Atlas starts as a customer-support assistant and later grows a research extension that justifies a
multi-agent boundary: a supervisor with a web specialist and an internal-docs specialist, which
Chapter 18 rebuilds as a Deep Research Agent. All backends (knowledge base, ticket API, research
corpus) ship as small seeded, in-memory fakes inline in the module that owns them
(`_KB`/`_TICKETS` in `atlas/tools.py`, `_REFUNDS`/`_LEDGER` in `atlas/effects.py`, plus the
Chapter 1/2 stand-ins in `atlas/naive.py`/`atlas/hello.py`) - everything here runs locally, with no
external accounts.

**The book:** [langgraph.ranjankumar.in](https://langgraph.ranjankumar.in/) - the landing page,
with the contents, the online appendices (A-G), and where to buy the Kindle and paperback editions.

## Tags

The book's v1.2 printing matches the
[`code-v1.2`](https://github.com/ranjankumar-gh/building-real-world-agentic-ai-systems-with-langgraph-codebase/tree/code-v1.2)
tag. Check it out to run the code as the book prints it:

```
git checkout code-v1.2
```

Each chapter and appendix also has its own git tag, matching the book's own chapter slugs (e.g.
`ch01-agent-reliability-problem`). Those tags are historical: they mark each increment as the
first printing built it, so a chapter whose code changed in the v1.2 revision no longer matches its
tag. Use `code-v1.2` for the code the book prints.

## Running the tests

```
uv sync
uv run pytest tests/ -v
```

Some tests are skip-guarded behind environment variables when a chapter integrates with a real
external service (see the chapter-specific notes below as they're added). They skip cleanly
without one - they are not required for the rest of the suite to pass.

### Chapter-specific notes

- **Chapter 9, Persistence and Checkpointing.** The chapter's own code is `atlas/graph_saved.py`: Chapter 7's graph with
  somewhere to save, and names made from the login and the chat. In the finished agent, `atlas/graph.py`'s `graph` now compiles onto
  `InMemorySaver` for tests/dev; `atlas/graph.py`'s `run_durable` compiles the same graph onto
  `AsyncPostgresSaver` for production, needing the `langgraph-checkpoint-postgres` package with
  psycopg's `binary` extra (`uv add "langgraph-checkpoint-postgres" "psycopg[binary,pool]"` -
  already in this repo's `pyproject.toml`). Its test is skip-guarded behind
  `ATLAS_POSTGRES_TEST_DSN`; set it to a reachable Postgres connection string (for example
  `postgresql://atlas:atlas@localhost:5432/atlas`) to exercise it, otherwise it skips cleanly.
  Before that test can pass against a fresh database, run the schema migration once:
  `uv run python scripts/setup_checkpointer.py`. That is the chapter's own rule in practice -
  `.setup()` is a migration, so `run_durable` never calls it. On Windows the script also selects a
  selector event loop, because psycopg's async driver refuses the default `ProactorEventLoop`;
  your own code calling `run_durable` there needs the same two lines.
- **Chapter 10, Durable Execution, Long-Running Workflows, and State Migration.** The chapter's own
  code is `atlas/graph_refund.py`: Chapter 9's Atlas with a refund that's safe to repeat, a way out
  for a step that keeps failing, and a limit on how often a run is carried on. `atlas/effects.py`
  holds the refund's name, made from the ticket alone, and a stand-in for the refund service. The
  finished agent in `atlas/graph.py` uses the same name and puts Chapter 11's approval in front.
  `CAREFUL_RULES` in `atlas/resolve_guarded.py` answers a failed change with "Nobody knows whether
  this was done." and ends the run. Nothing here needs an external service. The tests that kill a
  program need `ATLAS_POSTGRES_TEST_DSN`, as in Chapter 9, and are skipped without it.
- **Chapter 11, Human-in-the-Loop.** The chapter's own code is `atlas/graph_approved.py`: Chapter
  10's Atlas with a person in front of the refund. `decide` takes an answer for the one question it
  names, and `hear` puts a customer's message on the slip while somebody is deciding. The finished
  agent in `atlas/graph.py` uses the same `approval_gate`. `approval` in `atlas/middleware.py` now
  asks only before a ticket is closed. The name in an answer is a claim, unless it comes through
  Chapter 23's `Door`.
- **Chapter 16, The Supervisor Pattern.** The chapter's own code is `atlas/research_lead.py`, where
  each helper is an ordinary tool and code adds the customer's own words to its briefing. The
  supervisor in `atlas/research.py` is the version built by hand, and later chapters run it. Every
  question to it has to send `"handoffs": 0`.
- **Chapter 22, Deployment and Scaling.** The chapter's own code is `atlas/serve.py`. `open_copy(dsn)`
  gives you a `Copy`: the finished Atlas on one Postgres database, next to as many other copies as
  you like. It lets one copy at a time into a conversation, picks up abandoned runs, does the jobs of
  the clock, and leaves within a limit. A run goes to a person after three tries, or when it's nearly
  as old as the payment service's memory: set `REMEMBERED`. `lost` lists the conversations that a new
  version can't go on with. It isn't a web server, and Chapter 23's `Door` checks the login. Its claims
  need a direct connection, and not a pooler that lends connections out between transactions. Create
  the tables first, with `scripts/setup_checkpointer.py` and `scripts/setup_store.py`.
  `tests/test_serve.py` starts and kills real programs on `ATLAS_POSTGRES_TEST_DSN`, empties the
  tables there, and is skipped without it.
  LangGraph's Agent Server is the other way to run Atlas. `langgraph.json` and `atlas/deploy/` are for
  it, and it goes around `Copy`. `langgraph dev` and `langgraph up` come from the `langgraph-cli`
  package, which isn't a dependency here: `uv tool install langgraph-cli`. `langgraph up` also needs
  Docker, and a license or a LangSmith key. On Windows, set `PYTHONIOENCODING=utf-8` first, because
  the command prints an emoji.
- **Chapter 23, Security, Privacy, and Governance.** `atlas/door.py` is the way in: `Door(copy,
  prove, ticket_of)` stands in front of Chapter 22's `Copy`, and your web server calls nothing else.
  It takes a customer's number and a colleague's name from a pass, and a ticket's owner and amount
  from the ticket system. `signed` is a stand-in for your login. `atlas/guard.py` puts two checks on
  every model call, tool, and refund of a run: has somebody stopped this customer, or everybody
  (`atlas/containment.py`), and is there money left for her today (`atlas/cost.py`)? `Copy` wraps its
  runs in it. A graph that you call yourself isn't guarded, unless you do the same with `guarded`.
  `atlas/audit.py` writes a line before each change and one after, and one when somebody else's ticket
  was asked for. A line has no text from the customer, a model, or the payment service.
  `scripts/lock_daybook.sql` makes Postgres refuse to change or delete a line. Run it as the owner of
  the tables, and let Atlas connect as `atlas_app`, which gets exactly the rights that it needs. A
  yes to a refund that's older than a stop is asked again. `Door.forget` erases a customer. `tests/test_door.py` needs `ATLAS_POSTGRES_TEST_DSN`, empties the tables there, and is
  skipped without it.
  `atlas/auth.py` is a login for the Agent Server, which goes around all of `Door` and `guarded`. It
  isn't switched on, so that a local server needs no token: add
  `"auth": {"path": "./atlas/auth.py:auth"}` to `langgraph.json` when you deploy. The tokens in
  `DEV_IDENTITIES` are made up, and `verify_token` is what a real login replaces.
- **Chapter 24, Patterns from Production.** `atlas/ends.py` says how long each kind of thing is
  kept, or why it has no end, and `Copy.sweep` deletes what's over, once a day. It's off until a
  lead has called `Door.allow_cleaning`. Until then, the daily report counts what would go, and
  `Door.past_its_end` gives a lead the list. The days are guesses: set your own first, because a yes is only good for the days that were set then.
  `Door.hold` keeps everything of one customer until `Door.end_hold`. The daily report asks about
  the hold when its day has come, and it names who's stopped, who has asked to be forgotten and is
  still here, and what has no end. After you've put back a backup, turn the cleaning off, and put
  back the holds first, then the stops, and the open requests last, from the daybook, before you start
  Atlas. A request that comes before its hold erases somebody for good. The search of the help pages
  gives up after ten seconds. The monthly count of tokens has a row for each call. The store that `run_research`
  could keep its findings in is gone. `tests/test_ends.py` needs `ATLAS_POSTGRES_TEST_DSN`, empties the
  tables there, and is skipped without it.
  Every model that Atlas asks for an answer comes from `atlas/models.py`, which gives up after ten
  minutes of silence. The client tries three times, so one silent call takes half an hour. The search
  of a customer's notes gets ten seconds and two tries, and then Atlas answers without them.
- **Chapter 25, Choosing Your Stack.** One small job, twice: `atlas/job_plain.py` keeps it in a list,
  which is one table, and `atlas/job_graph.py` does it with LangGraph. Neither is part of Atlas. Read
  the limits at the top of `atlas/job_plain.py` before you copy it. `tests/test_both_ways.py` kills
  the programs of both at the same places, and does the same to LangGraph with nothing added. It
  needs `ATLAS_POSTGRES_TEST_DSN`, whose saved conversations it deletes. `scripts/count_lines.py`
  counts lines of code, in files or, with `--atlas`, in all of Atlas. The function that recommended a
  stack from two answers is gone.
- **Chapter 26, The Frontier and Future-Proofing.** `tests/test_reasons.py` checks two lines in
  `pyproject.toml` that are only there because of how a library works today. When one of the tests
  fails, that's good news: its message names the line to take out. `filterwarnings` in the same file
  makes a test fail when LangGraph or LangChain warns that something will go away. To try newer
  versions, make a second folder with `git worktree add ../atlas-next -b try-new-versions`, and run
  `uv add` and the tests there. LangGraph, LangChain, and LangSmith often have to move together.
  `atlas/deploy/upgrade_check.py` is gone, because it moved one package at a time, and `agentevals`
  is gone from the dependencies, because nothing here used it.
- **Chapter 27, From a Request to a System You Can Answer For.** `atlas/sla_watch.py` looks once an
  hour for customers who have waited longer than a day, asks a lead for each of them, and sends one
  fixed message after a yes. There's no model in it. Open Atlas with `open_watch` in place of
  `open_copy`, and use `WatchDoor` where `Door` was. `atlas/desk.py` has the two functions that you
  write for your own tickets and mail. Its tables are made by `scripts/setup_sla_watch.py`, after
  the other two, in a schema of their own: `uv run python -m scripts.setup_sla_watch`. Give both
  functions in `atlas/desk.py` a time limit, because SLA Watch has none. It also remembers customers
  who wrote "unsubscribe" or "no more emails," in more ways than Chapter 13 looks for. If you've
  used `scripts/lock_daybook.sql`, make `atlas_app` before you run it. What it doesn't do is at the
  top of the module: read that before you put back a backup. `uv run python -m tests.month DSN` is
  the chapter's made-up month, and it empties the tables in that database. The first edition's
  version, which ran as a second graph on the Agent Server, is gone, with its tools, its cases in
  `atlas/evals.py`, and its entry in `langgraph.json`.

## Reading paths

| Path | Reader | Chapters |
| --- | --- | --- |
| Atlas fast path | Engineer shipping a first reliable agent | 1-13, 16-17, 19-27 |
| Architecture path | Tech lead choosing a stack | 1-3, 15-18, 21-26 |
| Multi-agent path | Practitioner with a single-agent baseline | 5, 12, 15-18, 21, 23 |
| Migration path | LangGraph/LangChain 0.x user | 2, Appendix B, Appendix C, then 4-11, 22, 26 |

Each chapter's end state is a tag named for its file stem - `git tag --list` prints them all, and
`git checkout ch09-persistence-checkpointing` gets you Atlas exactly as that chapter left it.

A path is a route, not a self-contained subset: chapters name the code they build on, and a path
occasionally sends you back one chapter for a module it assumes. The book's preface carries the
same table with the outcome each path is aiming at.
