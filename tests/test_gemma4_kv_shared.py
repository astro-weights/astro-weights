"""KV-shared Gemma 4 layers: k_proj/v_proj edits there have no effect (#163)."""

import warnings
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from astro_weights.edits import Edit, LowRankDelta
from astro_weights.runners.hf import apply, resolve_modules

KV_SHARED = (2, 3)


def _delta(layer: int, proj: str = "k_proj") -> LowRankDelta:
    rng = np.random.default_rng(layer)
    return LowRankDelta(
        f"model.layers.{layer}.self_attn.{proj}",
        rng.standard_normal((16, 1)).astype(np.float32),
        rng.standard_normal((1, 32)).astype(np.float32),
    )


def _linear(model: Any, name: str) -> Any:
    return dict(model.named_modules())[name]


def _with_kv_proj(model: Any) -> Any:
    """Give shared layers the k/v_proj that older checkpoints and builds carry."""
    for i in KV_SHARED:
        attn = model.model.layers[i].self_attn
        attn.k_proj = torch.nn.Linear(32, 16, bias=False)
        attn.v_proj = torch.nn.Linear(32, 16, bias=False)
    return model


def _logits(model: Any) -> Any:
    with torch.no_grad():
        return model(torch.arange(10).unsqueeze(0)).logits


@pytest.mark.parametrize("proj", ["k_proj", "v_proj"])
def test_shared_layer_edit_has_no_effect_producer_edit_does(
    tiny_gemma4: Any, proj: str
) -> None:
    model = _with_kv_proj(tiny_gemma4)
    base = _logits(model)
    for layer, changes in ((1, True), (2, False)):
        weight = _linear(model, f"model.layers.{layer}.self_attn.{proj}").weight
        saved = weight.detach().clone()
        with torch.no_grad():
            weight += torch.randn_like(weight)
        diff = (_logits(model) - base).abs().max().item()
        with torch.no_grad():
            weight.copy_(saved)
        assert (diff > 1e-3) is changes, (layer, diff)


def test_warns_naming_shared_modules(tiny_gemma4: Any) -> None:
    model = _with_kv_proj(tiny_gemma4)
    edit = Edit(deltas=(_delta(2), _delta(3, "v_proj")), base_model="t")
    with pytest.warns(UserWarning, match="reuse K/V") as rec:
        peft_model = apply(model, edit)
    msg = str(rec[0].message)
    assert "model.layers.2.self_attn.k_proj" in msg
    assert "model.layers.3.self_attn.v_proj" in msg
    assert peft_model is not None


def test_no_warning_for_producer_layers_or_other_modules(tiny_gemma4: Any) -> None:
    model = _with_kv_proj(tiny_gemma4)
    down = LowRankDelta(
        "model.layers.3.mlp.down_proj",
        np.ones((32, 1), np.float32),
        np.ones((1, 64), np.float32),
    )
    edit = Edit(deltas=(_delta(0), _delta(1, "v_proj"), down), base_model="t")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_modules(model, edit)


def test_missing_shared_proj_raises_with_reason(tiny_gemma4: Any) -> None:
    # transformers builds no k_proj/v_proj in shared layers: nothing to wrap
    edit = Edit(deltas=(_delta(2),), base_model="t")
    with pytest.raises(ValueError, match="reuses K/V"):
        apply(tiny_gemma4, edit)


def test_model_without_kv_sharing_is_untouched(tiny_llama: Any) -> None:
    name = "model.layers.1.self_attn.k_proj"
    shape = tuple(_linear(tiny_llama, name).weight.shape)
    delta = LowRankDelta(
        name, np.ones((shape[0], 1), np.float32), np.ones((1, shape[1]), np.float32)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_modules(tiny_llama, Edit(deltas=(delta,), base_model="t"))
