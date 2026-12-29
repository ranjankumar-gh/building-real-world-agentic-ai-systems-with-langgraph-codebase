"""Chapter 21, "Evaluation and Testing" - what a pile of verdicts can tell you, and what
it can't.

Give both versions the same cases, and have each answer judged right or wrong. Then:

- `how_sure(17, 20)` says how far from the truth 17 of 20 can be: 62 to 97 in 100;
- `compare(old, new)` looks only at the cases whose verdict changed, because the others
  say nothing about which version is better. `chance` is how often a coin would split
  that many cases at least that unevenly;
- `check_judge(person, judge)` compares a second model's verdicts with a person's. The
  number to read is `missed`, the wrong answers that the judge let through. A judge that
  says "right" every time agrees with a person on 85 of 100, if 85 are right.

No model and no network. The verdicts come from you: `atlas/evals.py` is for the cases
that have to pass every time, and Atlas has no customers yet to take a sample from.
"""

from math import comb


def at_most(count: int, of: int, share: float) -> float:
    """The chance of seeing `count` or fewer, if `share` is the truth."""
    return sum(
        comb(of, k) * share**k * (1 - share) ** (of - k) for k in range(count + 1)
    )


def how_sure(right: int, of: int, doubt: float = 0.05) -> tuple[float, float]:
    """The lowest and the highest true share that would make this count unsurprising."""
    if not 0 <= right <= of or of == 0:
        raise ValueError(f"{right} of {of} is no count of verdicts")
    shares = [step / 1000 for step in range(1001)]
    fits = [
        share
        for share in shares
        if at_most(right, of, share) > doubt / 2
        and 1 - at_most(right - 1, of, share) > doubt / 2
    ]
    return fits[0], fits[-1]


def verdicts(*piles: dict[str, bool]) -> None:
    """Every pile needs a plain yes or no for the same names. "no" is a string, and a
    string counts as true."""
    if any(pile.keys() != piles[0].keys() for pile in piles):
        raise ValueError("every case needs a verdict in both")
    unsure = [n for pile in piles for n in pile if not isinstance(pile[n], bool)]
    if unsure:
        raise ValueError(f"neither True nor False: {unsure}")


def compare(old: dict[str, bool], new: dict[str, bool]) -> dict[str, object]:
    """Two versions, judged on the same cases."""
    verdicts(old, new)
    fixed = [name for name in old if new[name] and not old[name]]
    broken = [name for name in old if old[name] and not new[name]]
    changed, fewer = len(fixed) + len(broken), min(len(fixed), len(broken))
    chance = min(1.0, 2 * at_most(fewer, changed, 0.5))
    return {"fixed": fixed, "broken": broken, "chance": chance}


def check_judge(person: dict[str, bool], judge: dict[str, bool]) -> dict[str, object]:
    """A judge's verdicts next to a person's, on the same answers."""
    verdicts(person, judge)
    wrong = [name for name in person if not person[name]]
    return {
        "agreed": sum(person[name] is judge[name] for name in person),
        "wrong": len(wrong),
        "missed": [name for name in wrong if judge[name]],
        "refused": [name for name in person if person[name] and not judge[name]],
    }
