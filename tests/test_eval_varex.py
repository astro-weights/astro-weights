import itertools
import json
import random
from typing import Any

import pytest

from astro_weights.eval.varex import (
    _assign,
    align_arrays,
    flatten,
    grade_varex,
    n_fields,
    norm_full,
    score_doc,
    varex_prompt,
)

# Cases of `norm_full` in varex-bench evaluation/score.py @3cce9c1: lowercase,
# collapse whitespace, strip a trailing ".0" of an integer, strip trailing ",;".
NORM = [
    (None, ""),
    ("", ""),
    ("  Acme   CORP \n", "acme corp"),
    ("12.0", "12"),
    ("-5.0", "-5"),
    ("1,234.0", "1,234"),
    ("12.50", "12.50"),
    ("abc.0", "abc.0"),
    (".0", ".0"),
    ("x,", "x"),
    ("x;,", "x"),
    ("1.0,", "1.0"),
    (7, "7"),
    (7.0, "7"),
    (True, "true"),
]


@pytest.mark.parametrize(("value", "want"), NORM)
def test_norm_full(value: Any, want: str) -> None:
    assert norm_full(value) == want


def test_flatten_paths() -> None:
    gt = {
        "a": 1,
        "b": {"c": "x", "d": {"e": None}},
        "t": [{"k": "1"}, {"k": "2", "m": {"z": "3"}}],
        "plain": ["p", "q"],
        "empty": [],
    }
    assert flatten(gt) == {
        "a": 1,
        "b.c": "x",
        "b.d.e": None,
        "t[0].k": "1",
        "t[1].k": "2",
        "t[1].m.z": "3",
        "plain": ["p", "q"],
        "empty": [],
    }


GT = {
    "inv": "001",
    "vendor": {"name": "Acme", "tax": None},
    "note": "",
    "tags": [],
    "items": [{"desc": "Pen", "qty": "2.0"}, {"desc": "Ink", "qty": "3"}],
}


def test_nested_and_table_schema() -> None:
    # None, "" and [] fields are not scored: inv, vendor.name, 4 table fields
    assert n_fields(GT) == 6
    pred = {
        "inv": "001",
        "vendor": {"name": " ACME "},
        "items": [{"desc": "pen", "qty": "2"}, {"desc": "INK", "qty": "3.0"}],
    }
    assert score_doc(GT, pred) == (6, 6)
    pred["vendor"] = {}
    assert score_doc(GT, pred) == (5, 6)
    assert score_doc(GT, {}) == (0, 6)
    assert score_doc(GT, None) == (0, 6)
    assert score_doc(GT, ["not", "a", "dict"]) == (0, 6)


def test_arrays_are_matched_order_invariantly() -> None:
    pred = {
        "inv": "001",
        "vendor": {"name": "Acme"},
        "items": [{"desc": "Ink", "qty": "3"}, {"desc": "Pen", "qty": "2"}],
    }
    assert score_doc(GT, pred) == (6, 6)
    # a missing row leaves its fields wrong; an extra row is not penalised
    pred["items"] = [{"desc": "Ink", "qty": "3"}]
    assert score_doc(GT, pred) == (4, 6)
    pred["items"] = [*pred["items"], {"desc": "Pen", "qty": "2"}, {"desc": "Zzz"}]
    assert score_doc(GT, pred) == (6, 6)


def test_align_arrays_reorders_to_ground_truth() -> None:
    gt = {"t": [{"a": "1"}, {"a": "2"}, {"a": "3"}]}
    pred = {"t": [{"a": "3"}, {"a": "1"}], "other": 5}
    assert align_arrays(gt, pred) == {"t": [{"a": "1"}, {}, {"a": "3"}], "other": 5}
    assert align_arrays(gt, [1]) == [1]  # not an object: unchanged
    assert align_arrays({"t": [{"a": "1"}]}, {"t": None}) == {"t": None}


def test_exclusions_are_not_scored() -> None:
    assert n_fields(GT, ["inv", "items[1].qty"]) == 4
    pred = {"inv": "wrong", "vendor": {"name": "Acme"}, "items": []}
    assert score_doc(GT, pred, ["inv", "items[0].desc", "items[0].qty",
                                "items[1].desc", "items[1].qty"]) == (1, 1)  # fmt: skip


def test_grade_varex() -> None:
    item = {"gold": json.dumps(GT), "excluded": ["inv"]}
    assert grade_varex(item, json.dumps(GT)) == 1.0
    assert grade_varex(item, json.dumps({"vendor": {"name": "Acme"}})) == 1 / 5
    assert grade_varex(item, "not json") == 0.0
    assert grade_varex(item, "[1, 2]") == 0.0
    assert grade_varex({"gold": "{}"}, "{}") == 0.0  # nothing scored


def test_prompt_is_the_cards() -> None:
    schema = '{"type":"object","properties":{"a":{"type":"string"}}}'
    assert varex_prompt(schema) == (
        "Extract structured data from this document.\n"
        "Return a JSON object matching this schema:\n\n"
        + json.dumps(json.loads(schema), indent=2)
        + "\n\nReturn null for fields you cannot find.\n"
        "Return ONLY valid JSON.\n"
        "Return an instance of the JSON with extracted values, not the schema itself."
    )


def _best(cost: list[list[float]]) -> float:
    n, m = len(cost), len(cost[0])
    if n > m:
        return _best([list(r) for r in zip(*cost, strict=True)])
    return min(
        sum(cost[i][c] for i, c in enumerate(cols))
        for cols in itertools.permutations(range(m), n)
    )


def test_assignment_is_optimal() -> None:
    rng = random.Random(0)
    for _ in range(60):
        n, m = rng.randint(1, 5), rng.randint(1, 5)
        cost = [[rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(m)] for _ in range(n)]
        pairs = _assign(cost)
        assert len(pairs) == min(n, m)
        assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
        assert sum(cost[i][j] for i, j in pairs) == pytest.approx(_best(cost))
