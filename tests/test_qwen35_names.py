"""Qwen3.5 module names: shared-expert and linear-attention tensors (#162, #164).

Converter facts (llama.cpp b1b770d90d94, conversion/qwen.py): the shared expert
copies as it is to ffn_{gate,up,down}_shexp (qwen35moe); linear-attention
tensors are reordered or merged, so export refuses them.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from astro_weights.edits import Edit, LowRankDelta
from astro_weights.mcp.edit_store import _editable_name

gguf = pytest.importorskip("gguf")

from astro_weights.export.gguf import gguf_tensor_name, read_lora_gguf, save_lora_gguf

L = "model.language_model.layers.3."
SHEXP = {
    "gate_proj": "ffn_gate_shexp",
    "up_proj": "ffn_up_shexp",
    "down_proj": "ffn_down_shexp",
}


def _delta(module: str, out: int, inn: int, rank: int = 2) -> LowRankDelta:
    rng = np.random.default_rng(1)
    return LowRankDelta(
        module,
        rng.standard_normal((out, rank)).astype(np.float32),
        rng.standard_normal((rank, inn)).astype(np.float32),
    )


def test_shared_expert_export_names_and_shapes(tmp_path: Path) -> None:
    # Qwen3.5-35B-A3B: gate/up [512, 2048], down [2048, 512]
    deltas = tuple(
        _delta(
            f"{L}mlp.shared_expert.{p}",
            *((2048, 512) if p == "down_proj" else (512, 2048)),
        )
        for p in SHEXP
    )
    save_lora_gguf(Edit(deltas, "m"), tmp_path / "a.gguf", "qwen35moe")
    tensors, _ = read_lora_gguf(tmp_path / "a.gguf")
    assert sorted(tensors) == sorted(f"blk.3.{n}.weight" for n in SHEXP.values())
    for d, n in zip(deltas, SHEXP.values(), strict=True):
        b, a = tensors[f"blk.3.{n}.weight"]
        assert (b.shape, a.shape) == (d.B.shape, d.A.shape)
        assert np.array_equal(b @ a, d.B @ d.A)


def test_shared_expert_names_exist_in_gguf_py() -> None:
    from gguf import MODEL_ARCH, MODEL_TENSORS, TENSOR_NAMES

    have = {TENSOR_NAMES[t] for t in MODEL_TENSORS[MODEL_ARCH.QWEN35MOE]}
    assert {f"blk.{{bid}}.{n}" for n in SHEXP.values()} <= have
    assert "blk.{bid}.ssm_out" in have


def test_shared_expert_refused_for_dense_arch(tmp_path: Path) -> None:
    edit = Edit((_delta(f"{L}mlp.shared_expert.up_proj", 4, 6),), "m")
    with pytest.raises(ValueError, match="'qwen35' has no shared-expert tensor"):
        save_lora_gguf(edit, tmp_path / "a.gguf", "qwen35")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name", ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]
)
def test_linear_attn_refused(name: str, tmp_path: Path) -> None:
    module = f"{L}linear_attn.{name}"
    with pytest.raises(ValueError, match=r"reorders the V heads"):
        gguf_tensor_name(module)
    with pytest.raises(ValueError, match=r"reorders the V heads"):
        save_lora_gguf(
            Edit((_delta(module, 4, 6),), "m"), tmp_path / "a.gguf", "qwen35moe"
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["gate_up_proj", "down_proj"])
def test_routed_experts_refused(name: str) -> None:
    with pytest.raises(ValueError, match="routed experts are fused 3-D"):
        gguf_tensor_name(f"{L}mlp.experts.{name}")
    with pytest.raises(ValueError, match="routed experts are fused 3-D"):
        gguf_tensor_name(f"{L}mlp.experts.7.{name}")


@pytest.mark.parametrize(
    "key",
    [
        "model.language_model.layers.3.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.linear_attn.out_proj.weight",
    ],
)
def test_edit_store_accepts_names(key: str) -> None:
    assert _editable_name(key)


def _logits(model: Any, ids: Any) -> Any:
    import torch

    with torch.no_grad():
        return model(ids).logits


@pytest.mark.parametrize(
    ("fixture", "modules"),
    [
        (
            "tiny_qwen_text",
            [
                "model.layers.0.linear_attn.out_proj",
                "model.layers.0.linear_attn.in_proj_qkv",
                "model.layers.0.linear_attn.in_proj_z",
            ],
        ),
        (
            "tiny_qwen_vl",
            ["model.language_model.layers.0.linear_attn.out_proj"],
        ),
        (
            "tiny_qwen_moe",
            [
                "model.layers.0.linear_attn.out_proj",
                "model.layers.1.mlp.shared_expert.gate_proj",
                "model.layers.1.mlp.shared_expert.down_proj",
            ],
        ),
    ],
)
def test_apply_equals_merged_weights(
    fixture: str,
    modules: list[str],
    input_ids: Any,
    request: pytest.FixtureRequest,
) -> None:
    import copy

    import torch

    pytest.importorskip("peft")
    from astro_weights.runners.hf import apply, merged_weights

    model = request.getfixturevalue(fixture)
    rng = np.random.default_rng(3)
    deltas = []
    for m in modules:
        w = model.get_submodule(m).weight
        out, inn = w.shape
        deltas.append(
            LowRankDelta(
                m,
                0.5 * rng.standard_normal((out, 1)).astype(np.float32),
                rng.standard_normal((1, inn)).astype(np.float32),
            )
        )
    edit = Edit(tuple(deltas), "tiny")
    base = _logits(model, input_ids)
    merged_model = copy.deepcopy(model)
    for name, w in merged_weights(model, edit).items():
        merged_model.get_submodule(name).weight.data.copy_(w)
    want = _logits(merged_model, input_ids)
    assert not torch.allclose(base, want, atol=1e-4)  # the edit matters
    got = _logits(apply(model, edit), input_ids)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_scripted_arm_accepts_linear_attn_out_proj(tiny_qwen_text: Any) -> None:
    pytest.importorskip("peft")
    from astro_weights.edits import project_out
    from astro_weights.runners.scripted_arm import scripted_arm

    m = "model.layers.0.linear_attn.out_proj"
    w = tiny_qwen_text.get_submodule(m).weight.detach().numpy()
    v = np.random.default_rng(0).standard_normal(32).astype(np.float32)
    like = Edit((project_out(m, w, v),), "tiny")
    ids = [[1, 5, 9, 33, 100, 7, 64, 2], [3, 8, 8, 21, 90, 4, 60, 2]]
    other = [[2, 2, 40, 41, 42, 43, 44, 45], [9, 70, 71, 72, 73, 74, 6, 1]]
    out = scripted_arm(tiny_qwen_text, ids, other, like)
    assert [d.module for d in out.deltas] == [m]


def test_shared_expert_unknown_arch_not_checked(tmp_path: Path) -> None:
    """An arch gguf-py does not know is written as asked, like the other names."""
    edit = Edit((_delta(f"{L}mlp.shared_expert.up_proj", 4, 6),), "m")
    save_lora_gguf(edit, tmp_path / "a.gguf", "futurearch")
    assert (tmp_path / "a.gguf").exists()
