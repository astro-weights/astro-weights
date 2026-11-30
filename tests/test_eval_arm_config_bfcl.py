"""bfcl arm keys `categories`, `run_ids`, `shard` and the task selection."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from astro_weights.eval.arm_config import (
    load_arm_config,
    parse_shard,
    read_run_ids,
    select_tasks,
)


@dataclass(frozen=True)
class _T:
    task_id: str


IDS = [f"multi_turn_base_{i}" for i in range(10)]
TASKS = [_T(i) for i in IDS]


def _cfg(tmp: Path, extra: str = "") -> Path:
    p = tmp / "ARM.toml"
    p.write_text(
        'kind = "bfcl"\narm = "a"\nbase_url = "http://x"\nmodel = "m"\n'
        'max_new_tokens = 8\nout = "o.jsonl"\nbfcl_root = "g"\n' + extra
    )
    return p


def test_keys_and_defaults(tmp_path: Path) -> None:
    c = load_arm_config(_cfg(tmp_path))
    assert (c.categories, c.run_ids, c.shard) == (("multi_turn_base",), None, None)
    c = load_arm_config(
        _cfg(
            tmp_path,
            'categories = ["multi_turn_base", "multi_turn_miss_func"]\n'
            'run_ids = "ids.txt"\nshard = "1/3"\n',
        )
    )
    assert c.categories == ("multi_turn_base", "multi_turn_miss_func")
    assert (c.run_ids, c.shard) == (tmp_path / "ids.txt", (1, 3))


@pytest.mark.parametrize(
    ("extra", "msg"),
    [
        ("categories = []", "categories: must be a non-empty list"),
        ('categories = ["a", "a"]', "categories: must be a non-empty list"),
        ("categories = 3", "categories: must be a non-empty list"),
        ('shard = "3/3"', "shard"),
        ("shard = 1", "shard: must be a non-empty string"),
        ("run_ids = 1", "run_ids: must be a non-empty string"),
    ],
)
def test_bad_keys(tmp_path: Path, extra: str, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        load_arm_config(_cfg(tmp_path, extra))


def test_other_kinds_refuse_the_keys(tmp_path: Path) -> None:
    p = tmp_path / "h.toml"
    p.write_text(
        'kind = "http"\narm = "a"\nbase_url = "http://x"\nmodel = "m"\n'
        'max_new_tokens = 8\nout = "o"\nitems = "i"\ngrader = "exact"\nshard = "0/2"\n'
    )
    with pytest.raises(ValueError, match="unknown keys"):
        load_arm_config(p)


@pytest.mark.parametrize(
    "bad", ["3/3", "-1/2", "a/b", "1/0", "1", "1/2/3", " ", "0/-1"]
)
def test_bad_shard_strings(bad: str) -> None:
    with pytest.raises(ValueError, match="shard"):
        parse_shard(bad)


def test_shard_parse() -> None:
    assert parse_shard("0/1") == (0, 1)
    assert parse_shard("2/3") == (2, 3)


def test_shards_are_disjoint_and_cover_the_selection() -> None:
    parts = [[t.task_id for t in select_tasks(TASKS, None, (i, 3))] for i in range(3)]
    assert [len(p) for p in parts] == [4, 3, 3]
    flat = [i for p in parts for i in p]
    assert len(flat) == len(set(flat))
    assert set(flat) == set(IDS)
    again = [
        [t.task_id for t in select_tasks(TASKS[::-1], None, (i, 3))] for i in range(3)
    ]
    assert again == parts  # independent of input order


def test_run_ids_then_shard() -> None:
    want = IDS[2:8]
    assert [t.task_id for t in select_tasks(TASKS, want, None)] == want
    parts = [select_tasks(TASKS, want, (i, 2)) for i in range(2)]
    assert sorted(t.task_id for p in parts for t in p) == sorted(want)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="no task 'nope'"):
        select_tasks(TASKS, [IDS[0], "nope"], None)
    with pytest.raises(ValueError, match="no tasks selected"):
        select_tasks(TASKS, [IDS[0]], (1, 2))  # shard 1 of one id is empty
    with pytest.raises(ValueError, match="no tasks selected"):
        select_tasks(TASKS, [], None)


def test_read_run_ids(tmp_path: Path) -> None:
    j = tmp_path / "a.json"
    j.write_text('["x", "y", "x"]')
    t = tmp_path / "b.txt"
    t.write_text("x\n\n y \n")
    assert read_run_ids(j) == ["x", "y"]
    assert read_run_ids(t) == ["x", "y"]
    j.write_text("[1]")
    with pytest.raises(ValueError, match="list of strings"):
        read_run_ids(j)
