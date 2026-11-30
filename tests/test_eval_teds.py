import pytest

from astro_weights.eval.teds import _levenshtein, _table, csv_teds


def test_identical_is_one() -> None:
    t = "x,y,z\n1,2,3\n4,5,6"
    assert csv_teds(t, t) == 1.0


@pytest.mark.parametrize(
    ("pred", "gold", "want"),
    [
        # one cell differs by 1 of 4 characters: rename 0.25 over 6 nodes
        ("a,b\nc,abxd", "a,b\nc,abcd", 1 - 0.25 / 6),
        ("a,b\nc,x", "a,b\nc,d", 1 - 1 / 6),
        # last row missing: delete one tr and two td over 6 nodes
        ("a,b", "a,b\nc,d", 0.5),
        # the other way round: insert them
        ("a,b\nc,d", "a,b", 0.5),
        # ragged: one td missing
        ("a,b\nc", "a,b\nc,d", 1 - 1 / 6),
        # a row inserted in the middle: one tr and one td
        ("a\nc", "a\nb\nc", 1 - 2 / 6),
        # two rows swapped: two cell renames of 1 over 4 nodes
        ("b\na", "a\nb", 0.5),
        # a cell is empty on one side only: rename is lev / max = 1
        ("a,", "a,b", 1 - 1 / 3),
    ],
)
def test_hand_computed(pred: str, gold: str, want: float) -> None:
    assert csv_teds(pred, gold) == pytest.approx(want)


def test_both_cells_empty_cost_nothing() -> None:
    assert csv_teds("a,,c", "a,,c") == 1.0


@pytest.mark.parametrize("bad", ["", "\n\n", "  \n"])
def test_nothing_to_parse_is_zero(bad: str) -> None:
    assert csv_teds(bad, "a,b") == 0.0
    assert csv_teds("a,b", bad) == 0.0
    assert csv_teds(bad, bad) == 0.0


def test_whitespace_blank_lines_and_quotes() -> None:
    assert csv_teds("a , b\n\n c,d\n", "a,b\nc,d") == 1.0
    assert len(_table('"a,b",c\n"x ""y""",z').children[0].children) == 2  # type: ignore[union-attr]
    # several tables separated by blank lines are one table
    assert csv_teds("a,b\n\nc,d", "a,b\nc,d") == 1.0


def test_unparseable_csv_is_zero() -> None:
    huge = '"' + "x" * 200_000 + '"'  # beyond csv's field size limit
    assert csv_teds(huge, "a") == 0.0


def test_levenshtein() -> None:
    assert _levenshtein("kitten", "sitting") == 3
    assert _levenshtein("", "abc") == 3
    assert _levenshtein("abc", "") == 3


def test_score_stays_in_unit_interval() -> None:
    assert csv_teds("q", "a,b,c\n1,2,3\n4,5,6") >= 0.0
    assert csv_teds("a,b,c\n1,2,3\n4,5,6", "q") >= 0.0
