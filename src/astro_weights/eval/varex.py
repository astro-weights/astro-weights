"""VAREX key-value extraction: prompt and normalized-exact-match scorer (stdlib only).

Ported from `evaluation/score.py` of https://github.com/udibarzi/varex-bench at
3cce9c18530748cfc843f38c02e2f43e0694d167 (Apache-2.0): `norm_full`, `flatten`,
`align_arrays` and `_align_array`, `score_field` (the `exact_match_normalized`
column only) and the per-document loop of `score_model_mode`: a ground-truth field
that is `None`, `""` or `[]`, or that the document's exclusions list, is not
scored; every other field is correct when `norm_full(gt) == norm_full(pred)`.
Arrays of objects are aligned to the ground truth with the Hungarian algorithm
first, as the reference does (it uses scipy; the assignment here is a stdlib
implementation, which can pick another optimal assignment on exact ties).

Left out: the other five columns of `score_field` (ANLS needs rapidfuzz) and the
Flat/Nested/Table report. A prediction that is not a JSON object scores every
field wrong, as `json.loads` failing does in `score_model_mode`.

The prompt is the KVP prompt of the Granite Vision 5.0 card
(https://huggingface.co/ibm-granite/granite-vision-5.0-4b, revision
3f336654..., "Key-Value Pair Extraction"), which is the `SYSTEM_PROMPT` of
varex-bench `example_inference.py`.
"""

import contextlib
import json
from collections.abc import Collection, Mapping
from typing import Any

__all__ = ["grade_varex", "n_fields", "norm_full", "score_doc", "varex_prompt"]

_PROMPT = """Extract structured data from this document.
Return a JSON object matching this schema:

{schema}

Return null for fields you cannot find.
Return ONLY valid JSON.
Return an instance of the JSON with extracted values, not the schema itself."""


def varex_prompt(schema: str) -> str:
    """The card's prompt for a document whose JSON schema text is `schema`."""
    return _PROMPT.format(schema=json.dumps(json.loads(schema), indent=2))


def norm_full(value: Any) -> str:
    """Lowercase, collapse whitespace, strip a trailing `.0` of an integer and
    trailing `,` or `;` (`norm_full` of the reference scorer)."""
    if value is None:
        return ""
    s = " ".join(str(value).lower().split())
    if s.endswith(".0") and s[:-2].lstrip("-").replace(",", "").isdigit():
        s = s[:-2]
    return s.rstrip(",;")


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Leaf paths of a JSON object: `a.b` for objects, `a[0].b` for lists of objects."""
    items: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.update(flatten(v, key))
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    items.update(flatten(item, f"{key}[{i}]"))
                else:
                    items[f"{key}[{i}]"] = item
        else:
            items[key] = v
    return items


def _leaves(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        items: dict[str, Any] = {}
        for k, v in obj.items():
            items.update(_leaves(v, f"{prefix}.{k}" if prefix else k))
        return items
    if isinstance(obj, list):
        items = {}
        for i, v in enumerate(obj):
            items.update(_leaves(v, f"{prefix}[{i}]"))
        return items
    return {prefix: obj}


def _assign(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Minimum-cost (row, column) pairs of a rectangular matrix (Hungarian)."""
    n, m = len(cost), len(cost[0])
    if n > m:
        return [(i, j) for j, i in _assign([list(r) for r in zip(*cost, strict=True)])]
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [inf] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    return [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]


def _align_array(gt_arr: list[Any], pred_arr: list[Any]) -> list[Any]:
    """Reorder `pred_arr` to the ground-truth array (`_align_array`)."""
    gt_leaves = [_leaves(e) for e in gt_arr]
    pred_leaves = [_leaves(e) for e in pred_arr]
    sim = [[0.0] * len(pred_arr) for _ in gt_arr]
    for i, gl in enumerate(gt_leaves):
        if not gl:
            continue
        for j, pl in enumerate(pred_leaves):
            hits = sum(
                1 for k, v in gl.items() if k in pl and norm_full(v) == norm_full(pl[k])
            )
            sim[i][j] = hits / len(gl)
    aligned: list[Any] = [None] * len(gt_arr)
    used: set[int] = set()
    for gi, pi in _assign([[1.0 - s for s in row] for row in sim]):
        if sim[gi][pi] > 0:
            aligned[gi] = pred_arr[pi]
            used.add(pi)
    out = [
        align_arrays(gt_arr[i], a) if a is not None else {}
        for i, a in enumerate(aligned)
    ]
    return out + [p for j, p in enumerate(pred_arr) if j not in used]


def align_arrays(gt: Any, pred: Any) -> Any:
    """`pred` with every array of objects reordered to match `gt`'s."""
    if not isinstance(gt, dict) or not isinstance(pred, dict):
        return pred
    result: dict[str, Any] = {}
    for key, gt_val in gt.items():
        pred_val = pred.get(key)
        if pred_val is None:
            continue
        if (
            isinstance(gt_val, list)
            and gt_val
            and isinstance(gt_val[0], dict)
            and isinstance(pred_val, list)
            and pred_val
            and isinstance(pred_val[0], dict)
        ):
            result[key] = _align_array(gt_val, pred_val)
        elif isinstance(gt_val, dict) and isinstance(pred_val, dict):
            result[key] = align_arrays(gt_val, pred_val)
        else:
            result[key] = pred_val
    for key, pred_val in pred.items():
        result.setdefault(key, pred_val)
    return result


def _scored(gt: Mapping[str, Any], excluded: Collection[str]) -> dict[str, Any]:
    return {
        k: v
        for k, v in flatten(gt).items()
        if v is not None and v != "" and v != [] and k not in excluded
    }


def score_doc(
    gt: Mapping[str, Any], pred: object, excluded: Collection[str] = ()
) -> tuple[int, int]:
    """`(correct, total)` fields of one document, by normalized exact match."""
    fields = _scored(gt, excluded)
    if not isinstance(pred, dict):
        return 0, len(fields)
    aligned: Any = pred
    with contextlib.suppress(Exception):  # the reference falls back to unaligned
        aligned = align_arrays(gt, pred)
    try:
        fp = flatten(aligned)
    except (AttributeError, TypeError):
        fp = {}
    return sum(norm_full(v) == norm_full(fp.get(k)) for k, v in fields.items()), len(
        fields
    )


def n_fields(gt: Mapping[str, Any], excluded: Collection[str] = ()) -> int:
    """How many fields of `gt` are scored."""
    return len(_scored(gt, excluded))


def grade_varex(item: Mapping[str, Any], answer: str) -> float:
    """Share of the document's scored fields the answer got right, in [0, 1].

    `item["gold"]` is the ground-truth JSON text and `item["excluded"]` the
    document's excluded field paths. `answer` is parsed as a JSON object (the
    suite grader removes a Markdown code fence first); anything else scores 0.
    Pool the corpus score as `sum(score * n_fields) / sum(n_fields)`, which is the
    reference's field-level exact match.
    """
    try:
        pred = json.loads(answer)
    except ValueError:
        pred = None
    correct, total = score_doc(json.loads(item["gold"]), pred, item.get("excluded", ()))
    return correct / total if total else 0.0
