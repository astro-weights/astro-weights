"""ChartNet and VAREX suites on synthetic parquet files built here.

No row, image or derived file of either dataset is used or stored.
"""

import hashlib
import inspect
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fake_endpoint import ok, serve

from astro_weights.eval import suites
from astro_weights.eval.images import read_image
from astro_weights.eval.suites import (
    IMAGE_SUITES,
    MORE_PINS,
    PINS,
    load_suite,
    suite_grader,
)
from astro_weights.eval.varex import n_fields
from astro_weights.runners.suites_run import HttpBackend, run_suites

PNG = b"\x89PNG\r\n\x1a\n"
SHARD = "core_permissive/core_permissive_000.parquet"
PARTS = [f"benchmark-0000{i}-of-00004.parquet" for i in range(4)]


def _arrow() -> tuple[Any, Any]:
    return pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")


def _png(i: int) -> bytes:
    return PNG + bytes([i])


def _chartnet(path: Path, ids: list[str], group: int = 4) -> Path:
    pa, pq = _arrow()
    csv = {i: f"k,v\n{i},{n}\nz,{n * 2}" for n, i in enumerate(ids)}
    table = pa.table(
        {
            "id": ids,
            "image": [
                {"bytes": _png(n), "path": f"{i}.png"} for n, i in enumerate(ids)
            ],
            "code": ["plt.plot()"] * len(ids),
            "csv": [csv[i] for i in ids],
            "summary": [f"summary of {i}" for i in ids],
            "chart_type": ["Line"] * len(ids),
            "library": ["matplotlib"] * len(ids),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=group)
    return path


IDS = [f"id{n:02d}" for n in range(12)]


def ids(d: suites.SuiteData) -> list[str]:
    return [i["item_id"] for i in d.items]


def _expected_order(ids: list[str], seed: int) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


def _gt(n: int) -> dict[str, Any]:
    return {
        "name": f"Doc {n}",
        "address": {"city": "Ames", "zip": None},
        "rows": [{"a": str(n), "b": "x"}, {"a": "y", "b": "2.0"}],
    }


SCHEMA = json.dumps({"type": "object", "properties": {"name": {"type": "string"}}})


def _varex_dir(tmp_path: Path, per_part: int = 3) -> Path:
    pa, pq = _arrow()
    d = tmp_path / "varex"
    d.mkdir()
    n = 0
    for part in PARTS:
        docs = [f"d{n + k}" for k in range(per_part)]
        gts = [json.dumps(_gt(n + k)) for k in range(per_part)]
        n += per_part
        table = pa.table(
            {
                "doc_id": docs,
                "split": ["Table"] * per_part,
                "image": [
                    {"bytes": _png(100 + n + k), "path": None} for k in range(per_part)
                ],
                "image_50dpi": [{"bytes": b"x", "path": None}] * per_part,
                "schema": [SCHEMA] * per_part,
                "ground_truth": gts,
                "text_flow": [""] * per_part,
                "text_layout": [""] * per_part,
            }
        )
        pq.write_table(table, d / part, row_group_size=2)
    # every field of d1 is excluded and d2's name is: d1 leaves no scored field
    excl = {"d1": ["name", "address.city", "rows[0].a", "rows[0].b", "rows[1].a", "rows[1].b"],
            "d2": ["name"]}  # fmt: skip
    (d / "field_exclusions.json").write_text(json.dumps({"exclusions": excl}))
    return d


# --- the licence boundary -----------------------------------------------------


def test_chartnet_pins_are_one_core_permissive_shard() -> None:
    pin = PINS["chartnet_csv"]
    assert PINS["chartnet_summary"] is pin
    assert (pin.repo, pin.revision, pin.filename) == (
        "ibm-granite/ChartNet",
        "ee4f3ce8fbfa83a6a995dbbba18c493a2556491d",
        SHARD,
    )
    assert (
        pin.sha256 == "4009cd08ce8078083e5bd4fb1699e5e668c23e7a05633e340394473a9375f2ea"
    )
    every = [p for n in PINS for p in suites._files(n)]
    chartnet = {(p.filename, p.sha256) for p in every if p.repo == pin.repo}
    assert chartnet == {(SHARD, pin.sha256)}
    assert not MORE_PINS.get("chartnet_csv")
    assert not MORE_PINS.get("chartnet_summary")
    # no other config, no config argument, and the word is nowhere in the module
    assert "human" + "_verified" not in Path(suites.__file__).read_text()
    assert set(inspect.signature(load_suite).parameters) == {
        "name", "path", "cache_dir", "verify", "n", "seed",
    }  # fmt: skip


def test_varex_pins() -> None:
    pins = suites._files("varex")
    assert [p.filename for p in pins] == [
        *(f"data/{x}" for x in PARTS),
        "field_exclusions.json",
    ]
    assert {p.repo for p in pins} == {"ibm-research/VAREX"}
    assert {p.revision for p in pins} == {"2dfc3386a4567c7d56bf1abf4d12ff42afed27b6"}
    assert all(len(p.sha256) == 64 for p in pins)
    assert sum(p.rows for p in pins if p.fmt == "parquet") == 1777
    assert IMAGE_SUITES == {"chartnet_csv", "chartnet_summary", "varex"}


# --- ChartNet -----------------------------------------------------------------


def test_chartnet_sample_is_seeded_and_row_order_independent(tmp_path: Path) -> None:
    a = _chartnet(tmp_path / "a" / SHARD, IDS)
    b = _chartnet(tmp_path / "b" / SHARD, IDS[::-1], group=5)
    kw: dict[str, Any] = {"verify": False, "cache_dir": tmp_path / "c"}
    got = ids(load_suite("chartnet_csv", a, n=5, **kw))
    assert got == [f"chartnet-{i}" for i in _expected_order(IDS, 0)[:5]]
    assert ids(load_suite("chartnet_csv", b, n=5, **kw)) == got
    assert ids(load_suite("chartnet_csv", a, n=3, **kw)) == got[:3]
    other = ids(load_suite("chartnet_csv", a, n=5, seed=7, **kw))
    assert other == [f"chartnet-{i}" for i in _expected_order(IDS, 7)[:5]]
    assert other != got
    assert len(ids(load_suite("chartnet_csv", a, n=12, **kw))) == 12


def test_chartnet_refusals(tmp_path: Path) -> None:
    f = _chartnet(tmp_path / SHARD, IDS)
    kw: dict[str, Any] = {"verify": False, "cache_dir": tmp_path / "c"}
    for n in (13, 0, -1):
        with pytest.raises(ValueError, match=r"n must be an int in 1\.\.12"):
            load_suite("chartnet_csv", f, n=n, **kw)
    with pytest.raises(ValueError, match="pass n"):
        load_suite("chartnet_csv", f, **kw)
    with pytest.raises(ValueError, match="n applies only"):
        load_suite("gsm8k", f, n=1, **kw)
    dup = _chartnet(tmp_path / "dup" / SHARD, ["a", "a", "b"])
    with pytest.raises(ValueError, match="duplicate ids"):
        load_suite("chartnet_csv", dup, n=1, **kw)
    with pytest.raises(ValueError, match="expected"):  # the pin still guards the file
        load_suite("chartnet_csv", f, n=1, cache_dir=tmp_path / "c")


def test_chartnet_items_and_images(tmp_path: Path) -> None:
    f = _chartnet(tmp_path / SHARD, IDS)
    cache = tmp_path / "cache"
    data = load_suite("chartnet_csv", f, verify=False, cache_dir=cache, n=4, seed=3)
    assert not data.verified
    assert data.sha256 == hashlib.sha256(f.read_bytes()).hexdigest()
    assert data.source == f"{f}#n=4,seed=3"
    order = _expected_order(IDS, 3)[:4]
    for item, i in zip(data.items, order, strict=True):
        n = IDS.index(i)
        assert item["item_id"] == f"chartnet-{i}"
        assert item["prompt"] == "<chart2csv>"
        assert item["gold"] == f"k,v\n{i},{n}\nz,{n * 2}"
        assert "summary" not in item
        img = item["image"]
        assert set(img) == {"path", "sha256"}
        assert (
            Path(img["path"]) == (cache / "images" / f"{img['sha256']}.png").resolve()
        )
        data_bytes, mime = read_image(item["item_id"], img)  # hash checked
        assert (data_bytes, mime) == (_png(n), "image/png")
    assert len(list((cache / "images").iterdir())) == 4  # written once, nothing else
    s = load_suite("chartnet_summary", f, verify=False, cache_dir=cache, n=2).items
    assert [(i["prompt"], i["summary"]) for i in s] == [
        ("<chart2summary>", f"summary of {i['item_id'][9:]}") for i in s
    ]
    assert s[0]["gold"].startswith("k,v\n")


def test_image_that_is_not_an_image_is_refused(tmp_path: Path) -> None:
    f = _chartnet(tmp_path / SHARD, ["a"])
    pa, pq = _arrow()
    t = pq.read_table(f).to_pydict()
    t["image"] = [{"bytes": b"GIF89a", "path": None}]
    pq.write_table(pa.table(t), f)
    with pytest.raises(ValueError, match="not png, jpeg or webp"):
        load_suite("chartnet_csv", f, verify=False, cache_dir=tmp_path / "c", n=1)


def test_chartnet_end_to_end_perfect_answer(tmp_path: Path) -> None:
    f = _chartnet(tmp_path / SHARD, IDS)
    items = load_suite("chartnet_csv", f, verify=False, cache_dir=tmp_path, n=3).items
    grade = suite_grader("chartnet_csv")
    for item in items:
        assert grade(item, item["gold"]) == 1.0
        assert grade(item, f"```csv\n{item['gold']}\n```") == 1.0
        assert (
            grade(item, f"thinking...</think>Here:\n```\n{item['gold']}\n```\n") == 1.0
        )
        assert grade(item, "") == 0.0
        assert 0.0 < grade(item, "k,v\nq,q\nz,z") < 1.0
    summ = load_suite("chartnet_summary", f, verify=False, cache_dir=tmp_path, n=3)
    grade = suite_grader("chartnet_summary")
    for item in summ.items:
        assert grade(item, item["gold"].replace(",", " ")) == 1.0  # every cell said
        assert grade(item, "") == 0.0


def test_chartnet_summary_leaves_out_charts_with_no_cell(tmp_path: Path) -> None:
    f = _chartnet(tmp_path / SHARD, IDS)
    pa, pq = _arrow()
    t = pq.read_table(f).to_pydict()
    t["csv"][IDS.index(_expected_order(IDS, 0)[0])] = ",\n,"
    pq.write_table(pa.table(t), f)
    n = len(IDS)
    kw: dict[str, Any] = {"verify": False, "cache_dir": tmp_path / "c", "n": n}
    assert len(load_suite("chartnet_csv", f, **kw).items) == n
    assert len(load_suite("chartnet_summary", f, **kw).items) == n - 1


# --- VAREX --------------------------------------------------------------------


def test_varex_items_and_grader(tmp_path: Path) -> None:
    d = _varex_dir(tmp_path)
    data = load_suite("varex", d, verify=False, cache_dir=tmp_path / "c")
    assert not data.verified
    assert data.source == str(d)
    # d1 has no scored field left; it is not an item
    assert [i["item_id"] for i in data.items] == [
        f"varex-d{k}" for k in range(12) if k != 1
    ]
    by = {i["item_id"]: i for i in data.items}
    assert by["varex-d0"]["n_fields"] == n_fields(_gt(0)) == 6
    assert by["varex-d2"]["excluded"] == ["name"]
    assert by["varex-d2"]["n_fields"] == 5
    assert by["varex-d0"]["excluded"] == []
    item = by["varex-d0"]
    assert item["split"] == "Table"
    assert item["prompt"].startswith("Extract structured data from this document.")
    assert json.dumps(json.loads(SCHEMA), indent=2) in item["prompt"]
    assert json.loads(item["gold"]) == _gt(0)
    assert set(item) == {
        "item_id",
        "prompt",
        "gold",
        "image",
        "split",
        "n_fields",
        "excluded",
    }
    assert read_image(item["item_id"], item["image"])[1] == "image/png"
    grade = suite_grader("varex")
    for item in data.items:
        gold = item["gold"]
        assert grade(item, gold) == 1.0
        assert grade(item, f"```json\n{gold}\n```") == 1.0
        assert grade(item, "I cannot read this") == 0.0
    d0 = by["varex-d0"]
    wrong = _gt(0) | {"name": "other"}
    assert grade(d0, json.dumps(wrong)) == 5 / 6
    swapped = _gt(0)
    swapped["rows"].reverse()  # order-invariant arrays
    assert grade(d0, json.dumps(swapped)) == 1.0
    assert (
        grade(by["varex-d2"], json.dumps(_gt(2) | {"name": "other"})) == 1.0
    )  # name is excluded there


def test_varex_sample_and_path_errors(tmp_path: Path) -> None:
    d = _varex_dir(tmp_path)
    kw: dict[str, Any] = {"verify": False, "cache_dir": tmp_path / "c"}
    ids = [i["item_id"] for i in load_suite("varex", d, n=4, **kw).items]
    want = [f"varex-d{k}" for k in range(12) if k != 1]
    assert (
        ids
        == sorted(
            want, key=lambda i: hashlib.sha256(f"0:{i[6:]}".encode()).hexdigest()
        )[:4]
    )
    with pytest.raises(ValueError, match=r"n must be an int in 1\.\.11"):
        load_suite("varex", d, n=12, **kw)
    with pytest.raises(ValueError, match="must be a directory"):
        load_suite("varex", d / PARTS[0], **kw)
    (d / PARTS[2]).unlink()
    with pytest.raises(ValueError, match="lacks"):
        load_suite("varex", d, **kw)


def _pin_all(monkeypatch: pytest.MonkeyPatch, src: dict[str, Path]) -> None:
    """Pin each suite's files to the synthetic ones in `src` (by base name)."""

    def swap(p: suites.Pin) -> suites.Pin:
        return replace(
            p,
            sha256=hashlib.sha256(src[Path(p.filename).name].read_bytes()).hexdigest(),
        )

    monkeypatch.setattr(
        suites,
        "PINS",
        {n: swap(p) for n, p in PINS.items() if Path(p.filename).name in src},
    )
    monkeypatch.setattr(
        suites,
        "MORE_PINS",
        {
            n: tuple(swap(p) for p in ps)
            for n, ps in MORE_PINS.items()
            if all(Path(p.filename).name in src for p in ps)
        },
    )


def test_varex_verified_download_and_combined_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    d = _varex_dir(tmp_path)
    _pin_all(monkeypatch, {f.name: f for f in d.iterdir()})
    got: list[str] = []

    def fake(repo: str, revision: str, filename: str, dest: Path) -> None:
        got.append(filename)
        shutil.copy(d / Path(filename).name, dest)

    monkeypatch.setattr(suites, "_download", fake)
    cache = tmp_path / "cache"
    a = load_suite("varex", cache_dir=cache, n=2)
    assert a.verified
    assert len(got) == 5
    assert a.source.endswith("#n=2,seed=0")
    assert "field_exclusions.json" in a.source
    b = load_suite("varex", d, cache_dir=cache, n=2)  # a directory path, hash-checked
    assert b.verified
    assert b.sha256 == a.sha256
    assert len(got) == 5  # cache hit
    lines = "".join(
        f"{hashlib.sha256((d / Path(p.filename).name).read_bytes()).hexdigest()}  "
        f"{Path(p.filename).name}\n"
        for p in suites._files("varex")
    )
    assert a.sha256 == hashlib.sha256(lines.encode()).hexdigest()
    (d / "field_exclusions.json").write_text('{"exclusions": {}}')
    with pytest.raises(ValueError, match=r"field_exclusions\.json has sha256"):
        load_suite("varex", d, cache_dir=cache)


def test_run_suites_passes_limit_as_sample_and_sends_the_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    f = _chartnet(tmp_path / SHARD, IDS)
    _pin_all(monkeypatch, {f.name: f})
    seen: list[dict[str, Any]] = []

    def answer(body: dict[str, Any]) -> tuple[int, str]:
        seen.append(body)
        return ok("k,v\nq,q")

    with serve(answer) as (url, _):
        out = run_suites(
            ["chartnet_csv"], "base", tmp_path / "out",
            backend=HttpBackend(url, "m"), max_new_tokens=8,
            limit=3, suite_paths={"chartnet_csv": f}, cache_dir=tmp_path / "c",
        )  # fmt: skip
    ids = [f"chartnet-{i}" for i in _expected_order(IDS, 0)[:3]]
    lines = [json.loads(x) for x in out["chartnet_csv"].read_text().splitlines()]
    assert [r["item_id"] for r in lines] == ids
    assert all(
        0.0 < r["score"] < 1.0 for r in lines
    )  # the TEDS grader, not the placeholder
    parts = seen[-1]["messages"][-1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[1]["text"] == "<chart2csv>"
    with pytest.raises(ValueError, match="pass limit"):
        run_suites(
            ["chartnet_csv"], "b2", tmp_path / "out",
            backend=HttpBackend("http://127.0.0.1:1", "m"), max_new_tokens=8,
            suite_paths={"chartnet_csv": f}, cache_dir=tmp_path / "c",
        )  # fmt: skip


def test_hf_backend_hands_its_processor_to_the_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from astro_weights.runners import generate
    from astro_weights.runners.suites_run import HFBackend

    f = _chartnet(tmp_path / SHARD, IDS)
    _pin_all(monkeypatch, {f.name: f})
    seen: dict[str, Any] = {}

    def fake(*args: Any, **kw: Any) -> list[Any]:
        seen.update(kw, n_items=len(args[2]))
        raise RuntimeError("stop")

    monkeypatch.setattr(generate, "generate_records", fake)
    monkeypatch.setattr(generate, "run_header", lambda *a, **k: {})
    proc = object()
    with pytest.raises(RuntimeError, match="stop"):
        run_suites(
            ["chartnet_csv"], "base", tmp_path / "out",
            backend=HFBackend(object(), object(), processor=proc), max_new_tokens=8,
            limit=2, suite_paths={"chartnet_csv": f}, cache_dir=tmp_path / "c",
        )  # fmt: skip
    assert seen["processor"] is proc
    assert seen["n_items"] == 2


def test_grader_error_scores_zero_and_warns(capsys: pytest.CaptureFixture[str]) -> None:
    from astro_weights.runners.suites_run import _score

    def boom(item: Any, output: str) -> float:
        raise OverflowError("too big")

    assert _score(boom, "chartnet_summary", {"item_id": "chartnet-x"}, "out") == 0.0
    err = capsys.readouterr().err
    assert "chartnet-x" in err
    assert "OverflowError" in err
    assert _score(lambda i, o: 0.25, "s", {"item_id": "y"}, "o") == 0.25
