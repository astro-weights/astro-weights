"""Phi-3/4 fused `qkv_proj` and `gate_up_proj` (#146).

llama.cpp's `Phi3MiniModel` has no `modify_tensors`: both stay fused, as
`attn_qkv` and `ffn_up`, rows unchanged. So the HF weight is written as is.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from astro_weights.edits import Edit, LowRankDelta
from astro_weights.mcp.edit_store import _EDITABLE

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("gguf")

import gguf

from astro_weights.export.gguf import (
    gguf_tensor_name,
    read_lora_gguf,
    save_lora_gguf,
)
from astro_weights.export.peft import load_peft, save_peft
from astro_weights.runners.hf import apply, merged_weights

FUSED = {
    "model.layers.1.self_attn.qkv_proj": (64, 32),
    "model.layers.0.mlp.gate_up_proj": (128, 32),
}


def _edit(rank: int = 2) -> Edit:
    rng = np.random.default_rng(0)
    return Edit(
        deltas=tuple(
            LowRankDelta(
                m,
                rng.standard_normal((out, rank)).astype(np.float32),
                rng.standard_normal((rank, inp)).astype(np.float32),
            )
            for m, (out, inp) in FUSED.items()
        ),
        base_model="tiny-phi3",
    )


def test_fused_shapes(tiny_phi3: Any) -> None:
    mods = dict(tiny_phi3.named_modules())
    for m, (out, inp) in FUSED.items():
        assert tuple(mods[m].weight.shape) == (out, inp)


def test_apply_matches_merged(tiny_phi3: Any, input_ids: Any) -> None:
    edit = _edit()
    with torch.no_grad():
        base = tiny_phi3(input_ids).logits
        merged = merged_weights(tiny_phi3, edit)
        peft_model = apply(tiny_phi3, edit)
        via_adapter = peft_model(input_ids).logits
        assert not torch.allclose(base, via_adapter)
        plain = peft_model.unload()
        for m, w in merged.items():
            dict(plain.named_modules())[m].weight.copy_(w)
        via_merged = plain(input_ids).logits
    torch.testing.assert_close(via_adapter, via_merged, atol=1e-5, rtol=1e-5)


def test_peft_roundtrip(tmp_path: Path) -> None:
    edit = _edit()
    save_peft(edit, tmp_path / "a")
    back = load_peft(tmp_path / "a")
    assert {d.module for d in back.deltas} == set(FUSED)
    got = {d.module: d.dense() for d in back.deltas}
    for d in edit.deltas:
        np.testing.assert_allclose(d.dense(), got[d.module], atol=1e-6)


def test_edit_store_pattern_accepts_fused() -> None:
    for m in FUSED:
        assert _EDITABLE.fullmatch(m + ".weight")


def test_gguf_names_match_converter(tmp_path: Path) -> None:
    # the converter maps names through gguf-py's TensorNameMap
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.PHI3, 2)
    for m in FUSED:
        want = tmap.get_name(m + ".weight", try_suffixes=(".weight",))
        assert want is not None
        assert gguf_tensor_name(m) == want
    assert gguf_tensor_name("model.layers.1.self_attn.qkv_proj") == (
        "blk.1.attn_qkv.weight"
    )
    assert gguf_tensor_name("model.layers.0.mlp.gate_up_proj") == "blk.0.ffn_up.weight"

    path = tmp_path / "phi.gguf"
    save_lora_gguf(_edit(), path, "phi3")
    factors, meta = read_lora_gguf(path)
    shapes = {n: (b.shape[0], a.shape[1]) for n, (b, a) in factors.items()}
    assert shapes == {
        "blk.1.attn_qkv.weight": (64, 32),
        "blk.0.ffn_up.weight": (128, 32),
    }
    assert meta["alpha"] == 2.0
