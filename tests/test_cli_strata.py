"""`astro-weights eval --strata prefix` and the parse-loss line, on task records."""

import json
from pathlib import Path

import pytest

from astro_weights.cli import main
from astro_weights.eval import Turn, write_tasks
from astro_weights.eval.tasks import TaskRecord, ToolCall


def _rec(arm: str, tid: str, passed: bool, text: str = "a") -> TaskRecord:
    call = () if "<tool_call>" in text else (ToolCall("f", "{}"),)
    turns = [Turn("user", "go"), Turn("assistant", text, call, 4)]
    return TaskRecord.from_turns(tid, 0, arm, f"h-{tid}", turns, passed)


def _files(tmp: Path) -> tuple[Path, Path]:
    ids = [f"cat_a_{i}" for i in range(4)] + [f"cat_b_{i}" for i in range(4)]
    base = [_rec("base", t, i % 2 == 0) for i, t in enumerate(ids)]
    edit = [
        _rec("edit", t, i % 4 != 3, "<tool_call>f</tool_call>" if i == 1 else "a")
        for i, t in enumerate(ids)
    ]
    write_tasks(tmp / "base.jsonl", base)
    write_tasks(tmp / "edit.jsonl", edit)
    return tmp / "base.jsonl", tmp / "edit.jsonl"


def test_strata_rows_and_parse_loss(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b, e = _files(tmp_path)
    assert main(["eval", str(b), str(e), "--boot", "50"]) == 0
    plain = capsys.readouterr().out
    assert "stratum" not in plain
    assert "parse loss: base 0/8 (0.00%)  edit 1/8 (12.50%)" in plain
    assert main(["eval", str(b), str(e), "--boot", "50", "--strata", "prefix"]) == 0
    out = capsys.readouterr().out
    rows = [ln for ln in out.splitlines() if ln.startswith("stratum ")]
    assert [r.split(":")[0] for r in rows] == ["stratum cat_a", "stratum cat_b"]
    assert out.replace("\n".join(rows) + "\n", "") == plain  # overall unchanged


def test_strata_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    b, e = _files(tmp_path)
    assert (
        main(["eval", str(b), str(e), "--boot", "50", "--strata", "prefix", "--json"])
        == 0
    )
    got = json.loads(capsys.readouterr().out)
    assert [s["stratum"] for s in got["pass_rate"]["strata"]] == ["cat_a", "cat_b"]
    assert got["parse_loss"] == {
        "base": {"lost": 0, "assistant_turns": 8},
        "edit": {"lost": 1, "assistant_turns": 8},
    }


def test_floor_refused_for_task_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b, e = _files(tmp_path)
    assert main(["eval", str(b), str(e), "--floor", str(b), str(b)]) == 2
    assert "task records" in capsys.readouterr().err


def test_strata_on_item_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from astro_weights.eval import Record, write_jsonl

    ids = ["x_a_0", "x_a_1", "x_b_0", "x_b_1"]
    for arm, hits in (("base", (1, 0, 1, 0)), ("edit", (1, 1, 1, 0))):
        write_jsonl(
            tmp_path / f"{arm}.jsonl",
            [
                Record(i, 0, arm, f"h{i}", "o", float(h), 3, False)
                for i, h in zip(ids, hits, strict=True)
            ],
        )
    args = ["eval", str(tmp_path / "base.jsonl"), str(tmp_path / "edit.jsonl")]
    assert main([*args, "--boot", "50", "--strata", "prefix"]) == 0
    out = capsys.readouterr().out
    assert "stratum x_a:" in out
    assert "stratum x_b:" in out
