"""``forward_pass`` with one pinned image per text or prompt, on a tiny Granite
Vision and a fake processor.

Pillow is not installed in the test environment, so a fake ``PIL`` turns the image
bytes into a number and the fake processor builds ``pixel_values`` from it. The
model is the real tiny Granite4Vision: it checks that the image tokens and the
pixel values fit together.
"""

import hashlib
import re
import secrets
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
transformers: Any = pytest.importorskip("transformers")

import numpy as np
import torch
from mcp_tiny_hf import save_tiny_model
from test_mcp_forward_image_text import granite  # noqa: F401  (the tiny model)

from astro_weights.mcp import forward
from astro_weights.mcp.edit_store import EditStore
from astro_weights.mcp.forward import BadRequest, ForwardBackend, check_request
from astro_weights.runners.hooks import capture

PNG = b"\x89PNG\r\n\x1a\n"
CAP = 8
IMAGE_TOKEN = 5  # image_token_index of the tiny model
N_IMAGE_TOKENS = 3  # what its vision side yields for one 28x28 image


def png(tag: bytes) -> bytes:
    return PNG + tag


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeImage:
    def __init__(self, data: bytes) -> None:
        self.seed = sum(data)

    def convert(self, _mode: str) -> "FakeImage":
        return self


class FakeProcessor:
    """Image tokens first, then the tokenized text; pixels are seeded by the image."""

    def __init__(self, tok: Any) -> None:
        self.tok = tok

    def apply_chat_template(self, messages: Any, **_kw: Any) -> str:
        parts = [p["text"] for m in messages for p in m["content"] if "text" in p]
        return " ".join(parts) + " w9"

    def __call__(self, text: list[str], images: list[FakeImage], **_kw: Any) -> Any:
        ids = [1] + [IMAGE_TOKEN] * N_IMAGE_TOKENS
        ids += self.tok(text[0], add_special_tokens=False)["input_ids"]
        gen = torch.Generator().manual_seed(images[0].seed)
        return transformers.BatchFeature(
            {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "pixel_values": torch.randn(1, 2, 3, 28, 28, generator=gen),
                "image_sizes": torch.tensor([[28, 28]]),
            }
        )


@pytest.fixture
def pil(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("PIL.Image")
    mod.open = lambda f: FakeImage(f.read())  # type: ignore[attr-defined]
    top = types.ModuleType("PIL")
    top.Image = mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", top)
    monkeypatch.setitem(sys.modules, "PIL.Image", mod)


@pytest.fixture
def backend(
    granite: Path,  # noqa: F811
    tmp_path: Path,
    pil: None,
    monkeypatch: pytest.MonkeyPatch,
) -> ForwardBackend:
    tok = transformers.AutoTokenizer.from_pretrained(granite)
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        staticmethod(lambda *_a, **_k: FakeProcessor(tok)),
    )
    run = tmp_path / "run"
    (run / "img").mkdir(parents=True)
    return ForwardBackend(granite, EditStore(run, granite), device="cpu")


def put(b: ForwardBackend, name: str, data: bytes) -> dict[str, str]:
    path = b.run_dir / "img" / name
    path.write_bytes(data)
    return {"path": f"img/{name}", "sha256": sha(data)}


TF: dict[str, Any] = {
    "kind": "teacher_forced",
    "texts": ["w1 w3 w4"],
    "return": ["hidden", "logprobs"],
    "layers": [0, 1],
    "last_tokens": 3,
    "arm": "base",
}
GEN: dict[str, Any] = {
    "kind": "generate",
    "prompts": ["w1 w3"],
    "max_new_tokens": 3,
    "arm": "base",
}


def run(b: ForwardBackend, req: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    clean = check_request(req, b, b.store, max_new_tokens=CAP)
    out = b.run_dir / forward.RESULTS / secrets.token_hex(16)
    summary = b.run(clean, out)
    return summary, out


def arrays(out: Path) -> dict[str, Any]:
    return {f.stem: np.load(f) for f in out.glob("*.npy")}


def test_teacher_forced_with_an_image(backend: ForwardBackend) -> None:
    a, b2 = put(backend, "a.png", png(b"a")), put(backend, "b.png", png(b"b"))
    plain, out0 = run(backend, TF)
    with_a, out1 = run(backend, TF | {"images": [a]})
    _, out2 = run(backend, TF | {"images": [b2]})
    assert "images" not in plain
    assert with_a["images"] == [a["sha256"]]
    # the image tokens and the bos count; the text is " w9" longer from the template
    assert with_a["total_tokens"] == 1 + N_IMAGE_TOKENS + 3 + 1
    assert with_a["keys"] == plain["keys"]
    base, got_a, got_b = arrays(out0), arrays(out1), arrays(out2)
    for key in plain["keys"]:
        assert got_a[key].shape == base[key].shape
    assert not np.allclose(got_a["hidden_l0"], base["hidden_l0"])
    assert not np.allclose(got_a["hidden_l1"], got_b["hidden_l1"])


def test_mixed_texts_keep_plain_ones_unchanged(backend: ForwardBackend) -> None:
    pin = put(backend, "a.png", png(b"a"))
    texts = ["w1 w3 w4", "w1 w3 w4"]
    _, solo = run(backend, TF | {"texts": texts[:1]})
    mixed, out = run(backend, TF | {"texts": texts, "images": [None, pin]})
    assert mixed["images"] == [None, pin["sha256"]]
    assert mixed["total_tokens"] == 3 + (1 + N_IMAGE_TOKENS + 4)
    assert np.allclose(arrays(out)["hidden_l1"][0], arrays(solo)["hidden_l1"][0])


def test_generate_with_an_image(backend: ForwardBackend) -> None:
    pin = put(backend, "a.png", png(b"a"))
    summary, out = run(
        backend, GEN | {"prompts": ["w1 w3", "w4"], "images": [pin, None]}
    )
    assert summary["images"] == [pin["sha256"], None]
    assert summary["total_tokens"] == (1 + N_IMAGE_TOKENS + 3) + 1
    assert (out / "texts.json").is_file()
    plain, _ = run(backend, GEN)
    assert "images" not in plain


def test_tokens_count_the_image(
    backend: ForwardBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = put(backend, "a.png", png(b"a"))
    monkeypatch.setattr(forward, "MAX_TEXT_TOKENS", 7)
    check_request(TF, backend, backend.store, max_new_tokens=CAP)  # 3 tokens: fine
    with pytest.raises(BadRequest, match="token limits"):
        check_request(
            TF | {"images": [pin]}, backend, backend.store, max_new_tokens=CAP
        )


def test_the_job_checks_the_file_again(backend: ForwardBackend) -> None:
    pin = put(backend, "a.png", png(b"a"))
    clean = check_request(
        TF | {"images": [pin]}, backend, backend.store, max_new_tokens=CAP
    )
    (backend.run_dir / "img" / "a.png").write_bytes(png(b"swapped"))
    with pytest.raises(BadRequest, match=r"images.\[0\].*sha256"):
        backend.run(clean, backend.run_dir / forward.RESULTS / secrets.token_hex(16))


FIXED = r'"images"\[0\]: not a readable png/jpeg/webp image'


def refuse(
    b: ForwardBackend, images: Any, match: str, base: dict[str, Any] = TF
) -> None:
    with pytest.raises(BadRequest, match=match):
        check_request(base | {"images": images}, b, b.store, max_new_tokens=CAP)


def test_paths_stay_inside_the_run_dir(backend: ForwardBackend, tmp_path: Path) -> None:
    data = png(b"out")
    outside = tmp_path / "outside.png"
    outside.write_bytes(data)
    (backend.run_dir / "img" / "link.png").symlink_to(outside)
    (backend.run_dir / "img" / "dirlink").symlink_to(tmp_path)
    pins = {
        "absolute": {"path": str(outside), "sha256": sha(data)},
        "dotdot": {"path": "../outside.png", "sha256": sha(data)},
        "dotdot_in": {"path": "img/../../outside.png", "sha256": sha(data)},
        "symlink": {"path": "img/link.png", "sha256": sha(data)},
        "symlink_dir": {"path": "img/dirlink/outside.png", "sha256": sha(data)},
    }
    for key in ("absolute", "dotdot", "dotdot_in"):
        refuse(backend, [pins[key]], r'"images"\[0\]: path must be relative')
    for key in ("symlink", "symlink_dir"):
        refuse(backend, [pins[key]], FIXED)


def test_other_bad_images(backend: ForwardBackend) -> None:
    ok = put(backend, "ok.png", png(b"ok"))
    refuse(backend, [{"path": "img/none.png", "sha256": "0" * 64}], FIXED)
    refuse(backend, [{"path": "img", "sha256": "0" * 64}], FIXED)
    refuse(backend, [ok | {"sha256": "0" * 64}], FIXED)
    text = put(backend, "t.png", b"not an image")
    refuse(backend, [text], FIXED)
    refuse(backend, [ok, ok], r"one entry per text \(1\)")
    refuse(backend, "x", "one entry per text")
    refuse(backend, [{"path": "img/ok.png"}], r"null or")
    refuse(backend, [ok | {"extra": 1}], r"null or")
    refuse(backend, [{"path": "", "sha256": "0" * 64}], r"null or")
    refuse(backend, [ok | {"sha256": "A" * 64}], r"null or")
    refuse(backend, [3], r"null or")
    refuse(backend, [{"path": "img/a\0.png", "sha256": "0" * 64}], r"null or")
    refuse(backend, [ok, ok], r"one entry per prompt", GEN)


def test_too_many_images(
    backend: ForwardBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = put(backend, "ok.png", png(b"ok"))
    monkeypatch.setattr(forward, "MAX_IMAGES", 1)
    refuse(backend, [ok, ok], "more than 1 images", TF | {"texts": ["w1", "w3"]})
    big = put(backend, "big.png", png(b"x" * 100))
    monkeypatch.setattr(forward, "MAX_IMAGE_BYTES", 50)
    refuse(backend, [big], FIXED)


def test_errors_leak_neither_paths_nor_hashes(backend: ForwardBackend) -> None:
    ok = put(backend, "ok.png", png(b"ok"))
    other = "f" * 64
    (backend.run_dir / "run.json").write_text("{}")
    bad = [
        ok | {"sha256": other},  # sha mismatch
        {"path": "run.json", "sha256": other},  # a file that is not an image
        {"path": "img/none.png", "sha256": other},  # missing
        {"path": "img", "sha256": other},  # not a file
    ]
    messages = set()
    for pin in bad:
        with pytest.raises(BadRequest) as e:
            check_request(
                TF | {"images": [pin]}, backend, backend.store, max_new_tokens=CAP
            )
        msg = str(e.value)
        messages.add(msg)
        assert str(backend.run_dir) not in msg
        assert not re.search(r"[0-9a-f]{64}", msg)
    assert len(messages) == 1  # existence and hash are not an oracle


def test_no_processor_is_refused(
    backend: ForwardBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = put(backend, "a.png", png(b"a"))

    def missing(*_a: Any, **_k: Any) -> Any:
        raise OSError("no preprocessor_config.json")

    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", staticmethod(missing)
    )
    refuse(backend, [pin], "no processor")


def test_text_only_model_refuses_images(tmp_path: Path, pil: None) -> None:
    tiny = save_tiny_model(tmp_path / "tiny")
    b = ForwardBackend(tiny, EditStore(tmp_path / "run", tiny), device="cpu")
    (b.run_dir / "img").mkdir(parents=True)
    pin = put(b, "a.png", png(b"a"))
    refuse(b, [pin], "not an image-text model")
    refuse(b, [pin], "not an image-text model", GEN)
    clean = check_request(TF | {"images": [None]}, b, b.store, max_new_tokens=CAP)
    assert clean["images"] == [None]  # nothing to load, nothing refused


def test_a_model_without_image_counting_takes_no_images(
    backend: ForwardBackend,
) -> None:
    class Plain:
        count_tokens = backend.count_tokens
        layers = backend.layers

    pin = put(backend, "a.png", png(b"a"))
    with pytest.raises(BadRequest, match="takes no images"):
        check_request(
            TF | {"images": [pin]}, Plain(), backend.store, max_new_tokens=CAP
        )


def test_capture_extra(backend: ForwardBackend) -> None:
    backend._ensure()
    with pytest.raises(ValueError, match="extra has 0 entries for 1 texts"):
        capture(backend._model, [[1, 2]], want=["hidden"], layers=[0], extra=[])
