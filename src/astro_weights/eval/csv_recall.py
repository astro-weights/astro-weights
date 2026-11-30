"""`csv_recall`: share of a gold CSV's cells that a chart summary mentions (stdlib only).

Proxy metric for ChartNet chart2summary, rule by Research (vault GV0 note, "Summary
proxy metric"). Every cell of the gold CSV (header row and body, first column too)
is a NUMBER when, after NFKC, removing spaces, `$ € £ %` and `,`, and reading U+2212
as `-`, `float()` parses it to a finite value; else a LABEL.

- Labels: NFKC, casefold, every non-alphanumeric character becomes a space, runs of
  spaces collapse; empty labels drop, duplicates count once. A label is hit when its
  tokens occur as a contiguous run of whole tokens of the summary normalized the
  same way ("New Jersey" is in "new-jersey", not in "newjersey").
- Numbers: the summary's numbers are `[sign]digits[,ddd...][.decimals][%][scale]`,
  scale `k`/`thousand` 1e3, `m`/`mn`/`million` 1e6, `b`/`bn`/`billion` 1e9 (any
  case); `%` is dropped (45% reads as 45). A written number covers values within
  half a unit of its last written digit: `4.6` covers 4.55 to 4.65, `1.2k` 1150 to
  1250; an integer written with `,` groups or a scale word counts its trailing zeros
  as rounding (`1,200` covers 1150 to 1250); a plain integer (`2020`) covers only
  +-0.5. Signs are ignored ("fell 3%" hits a gold -3). Gold numbers count once per
  value.

Score = mean of label recall and number recall; when the CSV has only one kind, that
recall alone. A CSV with neither has no score (`gold_cells` lets a loader drop it).
"""

import csv
import io
import math
import re
import unicodedata

__all__ = ["csv_recall", "gold_cells"]

_STRIP = re.compile(r"[\s$€£%,]")
_NON_ALNUM = re.compile(r"[\W_]+")
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6}
_SCALE |= {"b": 1e9, "bn": 1e9, "billion": 1e9}
_NUMBER = re.compile(
    r"(?<![\w.])[-+]?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*%?"
    r"(?:\s*(thousand|million|billion|mn|bn|k|m|b)\b)?",
    re.IGNORECASE,
)


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("\u2212", "-")


def _tokens(text: str) -> list[str]:
    return _NON_ALNUM.sub(" ", _nfkc(text).casefold()).split()


def _as_number(cell: str) -> float | None:
    try:
        v = float(_STRIP.sub("", _nfkc(cell)))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def gold_cells(gold_csv: str) -> tuple[list[tuple[str, ...]], list[float]]:
    """Unique label token tuples and unique numbers of every cell of `gold_csv`."""
    labels: dict[tuple[str, ...], None] = {}
    numbers: dict[float, None] = {}
    for row in csv.reader(io.StringIO(gold_csv)):
        for cell in row:
            v = _as_number(cell)
            if v is not None:
                numbers[v] = None
            elif toks := tuple(_tokens(cell)):
                labels[toks] = None
    return list(labels), list(numbers)


def _summary_numbers(text: str) -> list[tuple[float, float]]:
    """(absolute value, tolerance) of each number written in `text`."""
    out = []
    for m in _NUMBER.finditer(_nfkc(text)):
        whole, decimals, word = m.group(1), m.group(2), m.group(3)
        scale = _SCALE[word.lower()] if word else 1.0
        digits = whole.replace(",", "")
        value = float(digits + ("." + decimals if decimals else "")) * scale
        if decimals:
            tol = 0.5 * 10 ** -len(decimals) * scale
        elif "," in whole or word:
            zeros = len(digits) - len(digits.rstrip("0"))
            tol = 0.5 * float(f"1e{zeros}") * scale  # float: inf, not OverflowError
        else:
            tol = 0.5
        if math.isfinite(value) and math.isfinite(tol):  # absurd numbers match nothing
            out.append((value, tol))
    return out


def _has_run(hay: list[str], needle: tuple[str, ...]) -> bool:
    n = len(needle)
    return any(tuple(hay[i : i + n]) == needle for i in range(len(hay) - n + 1))


def csv_recall(summary: str, gold_csv: str) -> float:
    """Score in [0, 1] of `summary` against `gold_csv`; 0 for an empty summary.

    Raises ValueError when the gold CSV has no label and no number.
    """
    labels, numbers = gold_cells(gold_csv)
    if not labels and not numbers:
        raise ValueError("gold CSV has no cell to recall")
    if not summary.strip():
        return 0.0
    parts = []
    if labels:
        toks = _tokens(summary)
        parts.append(sum(_has_run(toks, lab) for lab in labels) / len(labels))
    if numbers:
        said = _summary_numbers(summary)
        hit = sum(any(abs(s - abs(g)) <= t + 1e-9 for s, t in said) for g in numbers)
        parts.append(hit / len(numbers))
    return sum(parts) / len(parts)
