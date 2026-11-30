"""`astro-weights join`: shard files of one arm into one file; eval on the result."""

import json
from pathlib import Path
from typing import Any

import pytest

from astro_weights.cli import main
from astro_weights.eval import Turn, header_path, read_header, write_header, write_tasks
from astro_weights.eval.tasks import TaskRecord, ToolCall, read_tasks

IDS = [f"cat_a_{i}" for i in range(4)] + [f"cat_b_{i}" for i in range(2)]
HEADER: dict[str, Any] = {"max_new_tokens": 1024, "seed": 0, "run_id": "x"}


def _rec(arm: str, tid: str, passed: bool = True) -> TaskRecord:
    turns = [Turn("user", "go"), Turn("assistant", "a", (ToolCall("f", "{}"),), 4)]
    return TaskRecord.from_turns(tid, 0, arm, f"h-{tid}", turns, passed)


def _shards(tmp: Path, arm: str, n: int = 3, **over: Any) -> list[Path]:
    paths = []
    for i in range(n):
        p = tmp / f"{arm}.shard{i}of{n}.jsonl"
        write_tasks(p, [_rec(arm, t) for t in sorted(IDS)[i::n]])
        n_tasks = len(sorted(IDS)[i::n])
        meta = {"shard": f"{i}/{n}", "tasks": n_tasks, "selection": "s"}
        write_header(header_path(p), {**HEADER, **meta, **over})
        paths.append(p)
    return paths


def test_join_and_eval_against_unsharded_edit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shards = _shards(tmp_path, "base")
    out = tmp_path / "base.jsonl"
    assert main(["join", str(out), *map(str, shards[::-1]), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "out": str(out), "shards": 3, "records": 6,
    }  # fmt: skip
    assert sorted(r.task_id for r in read_tasks(out)) == sorted(IDS)
    assert read_header(header_path(out)) == HEADER  # no "shard"
    edit = tmp_path / "edit.jsonl"
    write_tasks(edit, [_rec("edit", t, t != "cat_a_0") for t in IDS])
    write_header(header_path(edit), HEADER)
    assert main(["eval", str(out), str(edit), "--boot", "50"]) == 0
    assert main(["join", str(out), *map(str, shards)]) == 2  # OUT exists


def test_join_refuses_other_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shards = _shards(tmp_path, "base")
    write_header(
        header_path(shards[1]),
        {**read_header(header_path(shards[1])), "max_new_tokens": 256},
    )
    assert main(["join", str(tmp_path / "o.jsonl"), *map(str, shards)]) == 2
    err = capsys.readouterr().err
    assert "shard1of3" in err
    assert "max_new_tokens" in err
    assert not (tmp_path / "o.jsonl").exists()


def test_join_refuses_missing_repeated_and_mixed_shards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s = [str(p) for p in _shards(tmp_path, "base")]
    out = str(tmp_path / "o.jsonl")
    assert main(["join", out, *s[:2]]) == 2
    assert "[2] of 3 missing" in capsys.readouterr().err
    assert main(["join", out, s[0], s[1], s[1]]) == 2
    assert "given twice" in capsys.readouterr().err
    (tmp_path / "x").mkdir()
    other = _shards(tmp_path / "x", "base", n=2)
    assert main(["join", out, s[0], str(other[1])]) == 2
    assert "n = 3" in capsys.readouterr().err
    assert not Path(out).exists()


def test_join_refuses_repeated_task_and_missing_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s = _shards(tmp_path, "base", n=2)
    write_tasks(s[1], [_rec("base", "cat_a_0"), _rec("base", "cat_a_0")])
    out = str(tmp_path / "o.jsonl")
    assert main(["join", out, *map(str, s)]) == 2
    assert "repeats" in capsys.readouterr().err
    header_path(s[1]).unlink()
    assert main(["join", out, *map(str, s)]) == 2
    assert "shard1of2.header.json" in capsys.readouterr().err


def test_join_refuses_unfinished_unsharded_and_other_selection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s = _shards(tmp_path, "base", n=2)
    out = str(tmp_path / "o.jsonl")
    lines = s[1].read_text().splitlines(keepends=True)
    s[1].write_text("".join(lines[:-1]))  # killed gen, not resumed
    assert main(["join", out, *map(str, s)]) == 2
    assert "unfinished" in capsys.readouterr().err
    (tmp_path / "x").mkdir()
    s = _shards(tmp_path / "x", "base", n=2)
    h = read_header(header_path(s[1]))
    write_header(header_path(s[1]), {**h, "selection": "other"})
    assert main(["join", out, *map(str, s)]) == 2
    assert "selection" in capsys.readouterr().err
    plain = tmp_path / "plain.jsonl"
    write_tasks(plain, [_rec("base", "cat_a_0")])
    write_header(header_path(plain), HEADER)
    assert main(["join", out, str(plain)]) == 2
    assert "plain.jsonl: not a shard file" in capsys.readouterr().err
    assert not Path(out).exists()


def test_eval_refuses_task_records_against_item_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from astro_weights.eval import Record, write_jsonl

    b = tmp_path / "b.jsonl"
    e = tmp_path / "e.jsonl"
    write_tasks(b, [_rec("base", "cat_a_0")])
    write_jsonl(e, [Record("cat_a_0", 0, "edit", "h", "o", 1.0, 3, False)])
    assert main(["eval", str(b), str(e)]) == 2
    assert "base is task records, edit is not" in capsys.readouterr().err
    assert main(["eval", str(e), str(b)]) == 2
    assert "edit is task records, base is not" in capsys.readouterr().err
