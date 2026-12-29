"""Chapter 21, "Evaluation and Testing" - atlas/compare.py. Every number that the chapter
prints about chance is computed here."""

from math import comb

import pytest

from atlas.compare import at_most, check_judge, compare, how_sure


@pytest.mark.parametrize(
    ("right", "of", "low", "high"),
    [(17, 20, 62, 97), (85, 100, 76, 91), (340, 400, 81, 88), (30, 30, 88, 100)],
)
def test_how_far_off_a_count_can_be(right, of, low, high):
    found = how_sure(right, of)
    assert found[0] == pytest.approx(low / 100, abs=0.008)
    assert found[1] == pytest.approx(high / 100, abs=0.008)


def test_nothing_right_and_everything_right_and_one_case():
    assert how_sure(0, 30)[0] == 0 and how_sure(30, 30)[1] == 1
    assert how_sure(1, 1) == (0.025, 1.0)
    for right, of in ((1, 0), (0, 0), (3, 2), (-1, 5)):
        with pytest.raises(ValueError):
            how_sure(right, of)


def piles(fixed: int, broken: int, same: int = 10) -> tuple[dict, dict]:
    names = [f"f{n}" for n in range(fixed)] + [f"b{n}" for n in range(broken)]
    old = {n: n[0] == "b" for n in names} | {f"s{n}": True for n in range(same)}
    new = {n: n[0] == "f" for n in names} | {f"s{n}": True for n in range(same)}
    return old, new


@pytest.mark.parametrize(
    ("fixed", "broken", "chance"),
    [(8, 5, 0.58), (5, 0, 0.06), (6, 0, 0.03), (9, 1, 0.02), (11, 2, 0.02), (15, 5, 0.04)],
)
def test_only_the_cases_that_changed_count(fixed, broken, chance):
    small, large = (compare(*piles(fixed, broken, same)) for same in (0, 500))
    assert small["chance"] == large["chance"] == pytest.approx(chance, abs=0.005)
    assert (len(small["fixed"]), len(small["broken"])) == (fixed, broken)


def test_nothing_changed_and_nothing_at_all():
    assert compare(*piles(0, 0)) == {"fixed": [], "broken": [], "chance": 1.0}
    assert compare({}, {})["chance"] == 1.0


@pytest.mark.parametrize("odd", ["no", None, 0.5, 1])
def test_a_verdict_is_true_or_false(odd):
    with pytest.raises(ValueError, match="neither"):
        compare({"a": True}, {"a": odd})
    with pytest.raises(ValueError, match="neither"):
        check_judge({"a": True}, {"a": odd})


def test_both_piles_need_the_same_cases():
    with pytest.raises(ValueError, match="both"):
        compare({"a": True}, {"b": True})


def test_a_judge_that_agrees_on_93_of_100_and_misses_7_of_15():
    person = {str(n): n >= 15 for n in range(100)}
    judge = {str(n): n >= 8 for n in range(100)}
    found = check_judge(person, judge)
    assert (found["agreed"], found["wrong"], len(found["missed"])) == (93, 15, 7)
    assert sum(judge.values()) == 92 and found["refused"] == []


def test_a_judge_that_always_says_right():
    person = {str(n): n >= 15 for n in range(100)}
    found = check_judge(person, dict.fromkeys(person, True))
    assert found["agreed"] == 85 and len(found["missed"]) == 15


def test_the_chances_that_the_chapter_prints():
    assert at_most(16, 20, 0.85) == pytest.approx(0.352, abs=0.001)  # 20 a day
    assert at_most(84, 100, 0.90) == pytest.approx(0.040, abs=0.001)
    assert 0.9**3 == pytest.approx(0.73, abs=0.001)
    assert 0.99**30 == pytest.approx(0.74, abs=0.001)
    assert sum(comb(3, k) for k in (2, 3)) == 4
