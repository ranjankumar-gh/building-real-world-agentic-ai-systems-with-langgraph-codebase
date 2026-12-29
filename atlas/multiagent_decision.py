"""Chapter 15, "When and Why to Go Multi-Agent" - what a split costs, before you
build it.

`conversation` prices one agent's calls. A job that's split is several
conversations, so its price is their sum: see "What does a split cost?" and
"In code" in the chapter. The unit is one input token at the full price, so
multiply by your model's input price for money. The four rates are Claude
Sonnet 5's, compared with its input price of $2 for a million tokens
(Anthropic's price page, December 29, 2026).

The numbers in the chapter's camp example are here too, so that a reader can
change one and see what happens: ten camps, a handbook of 5,000 tokens for each,
instructions of 1,500, and replies of 500 tokens, thinking included.

Until v1.2 this module had `should_split`, which answered yes or no from four
flags. It's gone: a job that fits in one agent's context can still be worth
splitting (a fresh reader, say), and a wall between two parts of a job often
needs no second agent. That judgment is the chapter's table. The old
`multi_agent_cost` charged every agent for the whole context, on every call,
and added one coordinator call for each agent. A helper that starts with a
clean page doesn't cost that, and a lead can start ten helpers in one call."""

INPUT_PRICE = 2.00  # dollars for a million tokens

STORE, REREAD, WRITE = 1.25, 0.10, 5.0  # against 1.0 for a token read once


def conversation(turns: list[tuple[int, int]], cached: bool = False) -> float:
    """One agent's bill. A turn is one call: the tokens that are new to the
    agent, and the tokens it writes. Everything earlier is sent again."""
    bill = kept = reply = 0
    for new, written in turns:
        new += reply  # its own last reply comes back as new text
        if cached:
            bill += kept * REREAD + new * STORE
        else:
            bill += kept + new
        bill += written * WRITE
        kept, reply = kept + new, written
    return bill


def dollars(bill: float) -> float:
    return bill * INPUT_PRICE / 1_000_000


# --- The chapter's example -------------------------------------------------

CAMPS, HANDBOOK, INSTRUCTIONS, REPLY = 10, 5_000, 1_500, 500


def one_by_one() -> list[tuple[int, int]]:
    """One agent that asks for a handbook, reads it, and asks for the next."""
    return [(INSTRUCTIONS, REPLY)] + [(HANDBOOK, REPLY)] * CAMPS


def all_at_once(replies: int = CAMPS) -> list[tuple[int, int]]:
    """One agent that asks for all of them in one call. It then writes as much
    about each as a helper would, or with `replies=1`, one short answer."""
    return [(INSTRUCTIONS, REPLY), (CAMPS * HANDBOOK, replies * REPLY)]


def helper() -> list[tuple[int, int]]:
    """Asks for its one handbook, and reports."""
    return [(INSTRUCTIONS, REPLY), (HANDBOOK, REPLY)]


def lead(replies: int = 1) -> list[tuple[int, int]]:
    """Starts every helper in one call, and adds one short reply. With
    `replies=CAMPS`, it writes the notes out again."""
    return [(INSTRUCTIONS, REPLY), (CAMPS * REPLY, replies * REPLY)]


def with_helpers(more: int = 0, cached: bool = False, one_ahead: bool = False) -> float:
    """The whole split, and `more` questions to the lead. The helpers can share
    their instructions in a cache, and nothing else: each reads its handbook once,
    so storing that would only cost more. Started together, every helper stores
    the instructions. With `one_ahead`, the first stores them for the rest, who
    wait until its first reply has begun."""
    helpers = CAMPS * conversation(helper())
    if cached:
        reads = 2 * CAMPS  # each helper sends its instructions twice
        stores = 1 if one_ahead else CAMPS
        shared = stores * STORE + (reads - stores) * REREAD
        helpers += INSTRUCTIONS * (shared - reads)
    return helpers + conversation(lead() + [(0, REPLY)] * more, cached)


def questions_until_even(cached: bool = False, one_ahead: bool = False) -> int:
    """How many more questions, each answered from what's on the page, until the
    split has cost no more than the one agent that read everything. A question's
    own words count as nothing. With a cache, no pause may be long enough to empty
    it: five minutes, unless you pay for more."""
    for more in range(1, 1_000):
        alone = conversation(all_at_once() + [(0, REPLY)] * more, cached)
        if with_helpers(more, cached, one_ahead) <= alone:
            return more
    raise ValueError("Never, within 1,000 questions.")


SECONDS_PER_REPLY, SECONDS_PER_LOOKUP = 5, 2  # 500 tokens written, one page fetched


def seconds() -> dict[str, int]:
    """Time spent writing and fetching. Reading time isn't counted. A helper's
    report is one reply, whether it's a camp's notes or a yes or no, thinking
    included, so ten helpers take as long for a short answer as for the notes."""
    write, fetch = SECONDS_PER_REPLY, SECONDS_PER_LOOKUP
    helpers = write + (write + fetch + write)
    return {
        "one by one": write + CAMPS * (fetch + write),
        "all at once": write + fetch + CAMPS * write,
        "all at once, one short answer": write + fetch + write,
        "ten helpers": helpers + write,
        "ten helpers, and the lead writes it all again": helpers + CAMPS * write,
    }
