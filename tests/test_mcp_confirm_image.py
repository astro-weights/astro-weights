"""Confirm items with images and suite graders: reading, grading, resume keys.

The model is a stand-in (its ``_run_one`` is replaced), so no vision checkpoint is
needed; the tiny Granite fixture of ``test_mcp_forward_image_text.py`` has no
processor to load.
"""

import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from astro_weights.mcp import confirm
from astro_weights.mcp.confirm import Confirmer, check_grader, passes, read_items
from astro_weights.mcp.handles import HandleStore
from astro_weights.mcp.jobs import ConfirmConfig, load_run_config
from astro_weights.mcp.record import RunRecord

PNG = b"\x89PNG\r\n\x1a\n" + b"fake"
CSV = "k,v\na,1\nb,2"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(tmp: Path, items: list[dict[str, Any]]) -> Path:
    path = tmp / "items" / "items.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(i) + "\n" for i in items))
    return path


def image_item(
    tmp: Path, name: str, data: bytes = PNG, gold: str = CSV
) -> dict[str, Any]:
    (tmp / "items").mkdir(parents=True, exist_ok=True)
    (tmp / "items" / name).write_bytes(data)
    return {
        "item_id": name,
        "prompt": "<chart2csv>",
        "gold": gold,
        "image": {"path": name, "sha256": sha(data)},
    }


# --- read_items ----------------------------------------------------------------


def test_text_only_items_keep_no_rows(tmp_path: Path) -> None:
    path = write(tmp_path, [{"item_id": "a", "prompt": "p", "gold": "g"}])
    assert read_items(path)[:3] == (["p"], ["g"], sha(path.read_bytes()))
    assert read_items(path).rows is None


def test_image_items_are_resolved_and_kept_whole(tmp_path: Path) -> None:
    item = image_item(tmp_path, "a.png") | {"schema": "s"}
    path = write(tmp_path, [item, {"item_id": "t", "prompt": "p", "gold": "g"}])
    items = read_items(path)
    assert items.rows is not None
    row = items.rows[0]
    assert row["schema"] == "s"
    assert row["image"] == {
        "path": str(path.parent / "a.png"),
        "sha256": sha(PNG),
    }
    assert "image" not in items.rows[1]


def bad_shape(tmp: Path) -> dict[str, Any]:
    return image_item(tmp, "a.png") | {"image": {"path": "a.png"}}


def outside(tmp: Path) -> dict[str, Any]:
    item = image_item(tmp, "a.png")
    (tmp / "o.png").write_bytes(PNG)
    item["image"]["path"] = "../o.png"
    return item


def absolute(tmp: Path) -> dict[str, Any]:
    item = image_item(tmp, "a.png")
    item["image"]["path"] = str(tmp / "items" / "a.png")
    return item


def missing(tmp: Path) -> dict[str, Any]:
    item = image_item(tmp, "a.png")
    item["image"]["path"] = "gone.png"
    return item


def wrong_sha(tmp: Path) -> dict[str, Any]:
    item = image_item(tmp, "a.png")
    item["image"]["sha256"] = "0" * 64
    return item


def not_an_image(tmp: Path) -> dict[str, Any]:
    return image_item(tmp, "a.png", data=b"leakgold not an image")


@pytest.mark.parametrize(
    ("make", "msg"),
    [
        (bad_shape, "line 2: image must be"),
        (outside, "line 2: image path must be relative, inside"),
        (absolute, "line 2: image path must be relative, inside"),
        (missing, "line 2: image cannot be read"),
        (wrong_sha, "line 2: image does not match its sha256"),
        (not_an_image, "line 2: image is not png, jpeg or webp"),
    ],
)
def test_bad_images_are_refused_by_line_without_content(
    tmp_path: Path, make: Any, msg: str
) -> None:
    first = {"item_id": "t", "prompt": "leakprompt", "gold": "leakgold"}
    path = write(tmp_path, [first, make(tmp_path)])
    with pytest.raises(ValueError, match=msg) as err:
        read_items(path)
    assert "leak" not in str(err.value)


# --- graders -------------------------------------------------------------------


def test_suite_grader_names(tmp_path: Path) -> None:
    check_grader("suite:chartnet_csv")
    check_grader("suite:varex")
    with pytest.raises(ValueError, match="suite:nope"):
        check_grader("suite:nope")
    base = {"seed": 1, "editor": "e", "model": None, "model_dir": "m"}
    base["limits"] = {"forward_passes": 1, "code_runs": 1, "tokens": 1, "dollars": 1}
    confirm_cfg = {"items": "../i", "margin": 0, "max_queries": 1}
    for grader, ok in [("suite:chartnet_csv", True), ("suite:", False), ("x", False)]:
        body = {**base, "confirm": {**confirm_cfg, "grader": grader}}
        (tmp_path / "run.json").write_text(json.dumps(body))
        if ok:
            got = load_run_config(tmp_path).confirm
            assert got is not None
            assert got.grader == grader
        else:
            with pytest.raises(ValueError, match=r"confirm\.grader"):
                load_run_config(tmp_path)


def test_fractional_scores_compare_exactly() -> None:
    assert passes(2, 1, 2, 0.0)  # ints as before
    assert passes(1.5, 1.0, 2, 0.2)  # 0.5 > 0.4
    assert not passes(1.4, 1.0, 2, 0.2)  # a tie fails
    assert not passes(1.0, 1.0, 2, 0.0)
    assert not passes(12.3, 12, 100, 0.003)  # decimal tie, not binary noise
    assert passes(12.31, 12, 100, 0.003)
    assert confirm.passes_tokens(0.8, 9, 1.0, 10, 2, 0.1)  # -0.2 >= -0.2: holds
    assert not confirm.passes_tokens(0.79, 9, 1.0, 10, 2, 0.1)
    assert confirm.passes_tokens(11.7, 9, 12, 10, 100, 0.003)  # -0.3 floor holds
    assert not confirm.passes_tokens(11.69, 9, 12, 10, 100, 0.003)


def run_query(tmp: Path, cfg: ConfirmConfig, items: Any, gen: Any) -> dict[str, Any]:
    run = tmp / "run"
    run.mkdir(exist_ok=True)
    RunRecord.start(run / "record.jsonl", seed=0, config={}, editor="e", model=None)
    rec = RunRecord.open(run / "record.jsonl")
    store = HandleStore(run)
    handle = Confirmer(cfg, items, gen, store, rec).submit()["handle"]
    deadline = time.monotonic() + 60
    while store.get(handle).state not in {"done", "failed"}:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return next(e for e in rec.read() if e["event"] == "confirm_result")


def test_suite_grader_scores_image_items_fractionally(tmp_path: Path) -> None:
    items = [
        image_item(tmp_path, "a.png"),
        image_item(tmp_path, "b.png"),
        {"item_id": "t", "prompt": "p", "gold": CSV},
    ]
    read = read_items(write(tmp_path, items))
    cfg = ConfirmConfig(Path("x"), "suite:chartnet_csv", 0.0, 3)
    seen: list[dict[str, Any]] = []

    def gen(params: dict[str, Any]) -> dict[str, Any]:
        seen.append(params)
        texts = [CSV, CSV, CSV] if params["arm"] == "edited" else ["", CSV, CSV]
        return {"texts": texts, "tokens": [1, 1, 1], "candidate": params["arm"]}

    res = run_query(tmp_path, cfg, read, gen)
    assert res["passed"] is True
    assert (res["bar"], res["correct"]) == (2.0, 3.0)
    assert [p["arm"] for p in seen] == ["base", "edited"]
    images = seen[0]["images"]
    assert images[2] is None
    assert images[0]["sha256"] == sha(PNG)
    assert Path(images[0]["path"]).is_absolute()


def test_partial_credit_counts(tmp_path: Path) -> None:
    read = read_items(write(tmp_path, [image_item(tmp_path, "a.png")]))
    cfg = ConfirmConfig(Path("x"), "suite:chartnet_csv", 0.0, 3)

    def gen(params: dict[str, Any]) -> dict[str, Any]:
        text = CSV if params["arm"] == "edited" else "k,v\nq,q"
        return {"texts": [text], "tokens": [1], "candidate": params["arm"]}

    res = run_query(tmp_path, cfg, read, gen)
    assert 0 < res["bar"] < res["correct"] == 1.0
    assert isinstance(res["bar"], float)
    assert res["passed"] is True


def test_restore_keeps_float_bars(tmp_path: Path) -> None:
    rec = RunRecord.start(
        tmp_path / "record.jsonl", seed=0, config={}, editor="e", model=None
    )
    rec.event("confirm_query", query=1)
    rec.event("confirm_base", n=1, base_correct=0.25, base_tokens=4)
    rec.event("confirm_result", query=1, passed=True, best=0.75, candidate="c")
    st = confirm._restore(rec.read())
    assert (st.bar, st.base) == (0.75, (0.25, 4))


def test_a_score_outside_0_1_fails_the_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read = read_items(write(tmp_path, [image_item(tmp_path, "a.png")]))
    cfg = ConfirmConfig(Path("x"), "suite:chartnet_csv", 0.0, 3)
    monkeypatch.setattr(
        "astro_weights.mcp.confirm.suite_grader", lambda name: lambda item, text: 2.0
    )

    def gen(params: dict[str, Any]) -> dict[str, Any]:
        return {"texts": [CSV], "tokens": [1], "candidate": "c"}

    res = run_query(tmp_path, cfg, read, gen)
    assert (res["passed"], res["error"]) == (False, "ValueError")


# --- generator -----------------------------------------------------------------


def backend() -> Any:
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0))
    return SimpleNamespace(
        _lock=threading.Lock(),
        _ensure=lambda: None,
        _sync=lambda arm: None,
        _model=model,
        _tok=SimpleNamespace(pad_token_id=0),
        _applied={},
        model_dir=Path("model"),
    )


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Stand-ins for the model calls; the list records (text, image) per call."""
    pytest.importorskip("torch")
    import astro_weights.runners.generate as g

    calls: list[tuple[str, Any]] = []

    def run_one(  # type: ignore[no-untyped-def]
        model, tok, text, templated, cap, eos, sampling=None, proc=None, image=None
    ):
        calls.append((text, image))
        return (f"out:{text}", 3, False)

    def run_batch(model, tok, texts, chat, cap, eos):  # type: ignore[no-untyped-def]
        calls.append(("|".join(texts), "batch"))
        return [(f"out:{t}", 3, False) for t in texts]

    monkeypatch.setattr(g, "_run_one", run_one)
    monkeypatch.setattr(g, "_run_batch", run_batch)
    monkeypatch.setattr(g, "_prompt_text", lambda tok, p, chat: (f"T:{p}", True))
    monkeypatch.setattr(g, "_image_text", lambda proc, p, system: f"I:{p}")
    monkeypatch.setattr(
        g, "_load_image", lambda item: f"pic:{item['image']['sha256'][:4]}"
    )
    monkeypatch.setattr(confirm, "_processor", lambda b: "proc")
    return calls


def img(data: bytes) -> dict[str, str]:
    return {"path": "unused", "sha256": sha(data)}


def test_image_items_run_alone_text_items_batch(
    fake_model: list[tuple[str, Any]], tmp_path: Path
) -> None:
    gen = confirm.generator(backend(), 4)
    params = {
        "arm": "base",
        "prompts": ["a", "b", "c", "d", "e"],
        "images": [None, None, img(PNG), None, None],
        "batch_size": 2,
    }
    out = gen(params)
    assert [c[0] for c in fake_model] == ["T:a|T:b", "I:c", "T:d|T:e"]
    assert fake_model[1][1] == "pic:" + sha(PNG)[:4]
    assert out["texts"] == ["out:T:a", "out:T:b", "out:I:c", "out:T:d", "out:T:e"]
    assert out["candidate"] == "base"


def test_no_images_loads_no_processor(
    fake_model: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(b: Any) -> Any:
        raise AssertionError("processor loaded")

    monkeypatch.setattr(confirm, "_processor", boom)
    out = confirm.generator(backend(), 4)({"arm": "base", "prompts": ["a", "b"]})
    assert out["texts"] == ["out:T:a", "out:T:b"]


def test_resume_reuses_rows_only_with_the_same_image_sha(
    fake_model: list[tuple[str, Any]], tmp_path: Path
) -> None:
    run = tmp_path / "run"
    gen = confirm.generator(backend(), 4, run)
    text = {"arm": "base", "prompts": ["a", "p"]}
    gen(text)  # a text-only row for prompt "p" is checkpointed
    fake_model.clear()
    one = {"arm": "base", "prompts": ["a", "p"], "images": [None, img(PNG)]}
    first = gen(one)
    assert [c[0] for c in fake_model] == ["I:p"]  # "a" reused, "p" not served by text
    fake_model.clear()
    assert gen(one) == first
    assert fake_model == []  # same image sha: all rows reused
    other = {**one, "images": [None, img(PNG + b"x")]}
    gen(other)
    assert [c[0] for c in fake_model] == ["I:p"]  # another image: regenerated
    fake_model.clear()
    assert gen(text)["texts"] == ["out:T:a", "out:T:p"]  # text row still there
    assert fake_model == []
    ckpt = run / "confirm" / "base-1-4.jsonl"
    assert len(ckpt.read_text().splitlines()) == 2 + 1 + 1  # 2 text, 2 image rows


def test_text_checkpoint_key_is_unchanged() -> None:
    p = "w1 w2"
    assert confirm._prompt_sha(p) == hashlib.sha256(p.encode()).hexdigest()
    assert confirm._prompt_sha(p, img(PNG)) != confirm._prompt_sha(p)
    assert confirm._prompt_sha(p, img(PNG)) != confirm._prompt_sha(p, img(b"x"))


def test_processor_is_cached_and_needs_an_image_text_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers")
    from importlib import import_module

    from astro_weights.mcp import forward

    transformers: Any = import_module("transformers")
    loads: list[Path] = []

    def load(path: Path, **kw: Any) -> str:
        loads.append(path)
        return "proc"

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", load)
    text = SimpleNamespace(model_dir=Path("m"), _model=SimpleNamespace(config=None))
    monkeypatch.setattr(forward, "_auto_class", lambda tf, cfg: tf.AutoModelForCausalLM)
    with pytest.raises(ValueError, match="not image-text"):
        confirm._processor(text)
    assert loads == []  # refused before loading anything
    vision = SimpleNamespace(model_dir=Path("m"), _model=SimpleNamespace(config=None))
    monkeypatch.setattr(
        forward, "_auto_class", lambda tf, cfg: tf.AutoModelForImageTextToText
    )
    assert confirm._processor(vision) == "proc"
    assert confirm._processor(vision) == "proc"
    assert loads == [Path("m")]  # cached on the backend
