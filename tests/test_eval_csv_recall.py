"""csv_recall: Research's cases for the chartnet_summary proxy."""

import pytest

from astro_weights.eval.csv_recall import csv_recall, gold_cells


@pytest.mark.parametrize(
    ("gold", "summary", "want"),
    [
        ("4.63", "it rose to 4.6", 1.0),
        ("4.63", "it rose to 4.7", 0.0),
        ("1234", "about 1.2k units", 1.0),
        ("1234", "about 1,200 units", 1.0),
        ("1234", "about 1200 units", 0.0),
        ("-3", "sales fell 3%", 1.0),
        ("2020", "in 2020", 1.0),
        ("2020", "in 2021", 0.0),
        ("4500000", "4.5 million", 1.0),
        ("4500000", "4.5m", 1.0),
        ("45%", "45 percent", 1.0),
        ("New Jersey", "new-jersey leads", 1.0),
        ("New Jersey", "newjersey leads", 0.0),
        ("New Jersey", "jersey, new", 0.0),
    ],
)
def test_single_cell(gold: str, summary: str, want: float) -> None:
    assert csv_recall(summary, gold) == want


def test_mean_of_label_and_number_recall() -> None:
    gold = "State,Sales\nTexas,10\nOhio,20\n"
    # labels {state, sales, texas, ohio}: 2 of 4; numbers {10, 20}: 1 of 2
    assert csv_recall("Texas sales hit 10.", gold) == pytest.approx((0.5 + 0.5) / 2)
    assert csv_recall("State sales: Texas 10, Ohio 20", gold) == 1.0


def test_empty_summary_and_empty_gold() -> None:
    assert csv_recall("   ", "a,1") == 0.0
    assert gold_cells(",\n , ") == ([], [])
    with pytest.raises(ValueError, match="no cell"):
        csv_recall("x", ",,")


def test_gold_cells_unique_and_typed() -> None:
    labels, numbers = gold_cells("Year,Value\n2020,$1,234\n2021,1234\n2020,\u22125\n")
    assert labels == [("year",), ("value",)]
    assert numbers == [2020.0, 1.0, 234.0, 2021.0, 1234.0, -5.0]


def test_absurd_number_does_not_overflow() -> None:
    # 361-digit integer with ',' groups: tolerance would be 10**360 (Research G2b crash)
    assert csv_recall("1" + ",000" * 120, "a,1") == 0.0
    assert (
        csv_recall("9" * 400 + " and 1", "1") == 1.0
    )  # inf value skipped, 1 still hits
