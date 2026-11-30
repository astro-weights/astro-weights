"""`teds_csv`: TEDS for CSV tables with our own CSV to table rule (stdlib only).

Not comparable with the TEDS numbers on the Granite Vision 5.0 card (see below).

TEDS is Zhong et al. 2020, https://arxiv.org/abs/1911.10683 (PubTabNet): both
tables become trees, `1 - tree edit distance / max(node counts)`. Costs follow
`TEDS.evaluate` and `CustomConfig` in `src/metric.py` of
https://github.com/ibm-aur-nlp/PubTabNet at 8ffde9024bd331f5a61c3c549fdf30dd3c3e43a5:
insert and delete cost 1; renaming a node costs 1 when the tags differ, and for
two `td` nodes the normalized Levenshtein distance of their text (0 when both are
empty); the node count leaves out the `table` root. The tree edit distance is
Zhang-Shasha (the reference uses APTED, which returns the same distance).

Granite Vision 5.0 scores Chart2CSV with TEDS "between the predicted and
reference data tables" and publishes no CSV to HTML rule. This module uses the
plainest one: each CSV row is a `tr`, each cell a `td` (no `thead`, no spans),
cells stripped of surrounding whitespace, blank lines skipped (so a CSV holding
several tables separated by blank lines is one table).
"""

import csv
import io
from dataclasses import dataclass, field
from functools import lru_cache

__all__ = ["teds_csv"]


@dataclass
class _Node:
    tag: str
    text: str = ""
    children: list["_Node"] = field(default_factory=list)


@lru_cache(maxsize=1 << 16)
def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _rename(a: _Node, b: _Node) -> float:
    """PubTabNet `CustomConfig.rename` (spans are always 1 here)."""
    if a.tag != b.tag:
        return 1.0
    if a.tag == "td" and (a.text or b.text):
        return _levenshtein(a.text, b.text) / max(len(a.text), len(b.text))
    return 0.0


def _postorder(root: _Node) -> tuple[list[_Node], list[int], list[int]]:
    """Nodes in postorder, leftmost-leaf index of each, and the keyroots."""
    nodes: list[_Node] = []
    lml: list[int] = []

    def walk(n: _Node) -> int:
        first = -1
        for c in n.children:
            leaf = walk(c)
            first = leaf if first < 0 else first
        nodes.append(n)
        lml.append(len(nodes) - 1 if first < 0 else first)
        return lml[-1]

    walk(root)
    last: dict[int, int] = {}
    for i, leaf in enumerate(lml):
        last[leaf] = i
    return nodes, lml, sorted(last.values())


def _distance(a: _Node, b: _Node) -> float:
    """Zhang-Shasha tree edit distance, unit insert/delete, PubTabNet rename."""
    na, la, ka = _postorder(a)
    nb, lb, kb = _postorder(b)
    td = [[0.0] * len(nb) for _ in na]
    for i in ka:
        for j in kb:
            li, lj = la[i], lb[j]
            rows, cols = i - li + 2, j - lj + 2
            fd = [[0.0] * cols for _ in range(rows)]
            for x in range(1, rows):
                fd[x][0] = x
            for y in range(1, cols):
                fd[0][y] = y
            for x in range(1, rows):
                p = li + x - 1
                for y in range(1, cols):
                    q = lj + y - 1
                    ins_del = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1)
                    if la[p] == li and lb[q] == lj:
                        d = min(ins_del, fd[x - 1][y - 1] + _rename(na[p], nb[q]))
                        fd[x][y] = td[p][q] = d
                    else:
                        fd[x][y] = min(ins_del, fd[la[p] - li][lb[q] - lj] + td[p][q])
    return td[-1][-1]


def _size(n: _Node) -> int:
    """Descendants of `n`: the node count of a table, root left out."""
    return sum(1 + _size(c) for c in n.children)


def _table(text: str) -> _Node | None:
    """The `table > tr > td` tree of a CSV text, or None when it has no cell."""
    try:
        stripped = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text))]
    except csv.Error:
        return None
    rows = [r for r in stripped if r and r != [""]]  # blank lines
    if not rows:
        return None
    return _Node(
        "table",
        children=[_Node("tr", children=[_Node("td", c) for c in row]) for row in rows],
    )


def teds_csv(pred: str, gold: str) -> float:
    """`teds_csv` in [0, 1] between two CSV texts; 0 when either has no cell."""
    p, g = _table(pred), _table(gold)
    if p is None or g is None:
        return 0.0
    nodes = max(_size(p), _size(g))
    return 1.0 - _distance(p, g) / nodes
