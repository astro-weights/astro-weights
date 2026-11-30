"""Pinned images of eval items: hash check, mime by magic bytes, path resolution."""

import base64
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from astro_weights.eval.arm_config import load_arm_config, load_items
from astro_weights.eval.images import data_uri, read_image, resolve_image

DATA = Path(__file__).parent / "data" / "images"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pin(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha(path)}


@pytest.mark.parametrize(
    ("name", "mime"),
    [("red.png", "image/png"), ("dot.jpg", "image/jpeg"), ("dot.webp", "image/webp")],
)
def test_mime_by_magic_bytes(name: str, mime: str) -> None:
    data, got = read_image("a", _pin(DATA / name))
    assert (data, got) == ((DATA / name).read_bytes(), mime)
    uri = data_uri("a", _pin(DATA / name))
    assert uri == f"data:{mime};base64,{base64.b64encode(data).decode()}"


def test_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"item 'a'.*not png, jpeg or webp"):
        read_image("a", _pin(DATA / "note.txt"))
    with pytest.raises(ValueError, match=r"item 'a'.*gone\.png"):
        read_image("a", {"path": str(tmp_path / "gone.png"), "sha256": "0" * 64})
    pin = _pin(DATA / "red.png")
    other = _sha(DATA / "dot.jpg")
    with pytest.raises(
        ValueError, match=rf"item 'a'.*red\.png.*{pin['sha256']}.*{other}"
    ):
        read_image("a", {**pin, "sha256": other})


@pytest.mark.parametrize(
    "bad",
    [None, "x.png", {"path": "x.png"}, {"path": "", "sha256": "0" * 64},
     {"path": "x.png", "sha256": "ABC"}, {"path": "x.png", "sha256": "0" * 64, "k": 1}],
)  # fmt: skip
def test_shape_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="item 'a': image must be"):
        resolve_image("a", bad, Path())


def _cfg(tmp: Path, rows: list[dict[str, Any]]) -> Path:
    (tmp / "items").mkdir()
    (tmp / "items" / "items.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    cfg = tmp / "ARM.toml"
    cfg.write_text(
        'kind = "http"\narm = "b"\nbase_url = "http://x"\nmodel = "m"\n'
        'max_new_tokens = 8\ngrader = "exact"\nout = "o.jsonl"\n'
        'items = "items/items.jsonl"\n'
    )
    return cfg


def test_load_items_resolves_relative_to_items_file(tmp_path: Path) -> None:
    pin = {"path": "img/r.png", "sha256": _sha(DATA / "red.png")}
    rows: list[dict[str, Any]] = [
        {"item_id": "a", "prompt": "p", "gold": "g", "image": pin},
        {"item_id": "b", "prompt": "p", "gold": "g"},
    ]
    cfg = _cfg(tmp_path, rows)
    (tmp_path / "items" / "img").mkdir()
    shutil.copy(DATA / "red.png", tmp_path / "items" / "img" / "r.png")
    items, _ = load_items(load_arm_config(cfg))
    assert items[0]["image"] == {
        "path": str(tmp_path / "items" / "img" / "r.png"),
        "sha256": pin["sha256"],
    }
    assert "image" not in items[1]  # text items keep exactly their three keys
    assert list(items[1]) == ["item_id", "prompt", "gold"]


def test_load_items_refuses_bad_pin(tmp_path: Path) -> None:
    pin = {"path": str(DATA / "red.png"), "sha256": "0" * 64}
    cfg = _cfg(tmp_path, [{"item_id": "a", "prompt": "p", "gold": "g", "image": pin}])
    with pytest.raises(ValueError, match=r"item 'a'.*red\.png"):
        load_items(load_arm_config(cfg))
