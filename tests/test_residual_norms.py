from typing import Any

import numpy as np
import pytest

from astro_weights.edits import column_shift

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from astro_weights.runners.residual import residual_gain, residual_norms

IDS = [[5, 9, 3, 77, 21, 8], [4, 100, 6, 2, 30, 31, 90, 12]]
MODULE = "model.layers.1.mlp.down_proj"


def tiny_granite(multiplier: float) -> Any:
    torch.manual_seed(0)
    config = transformers.GraniteConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        residual_multiplier=multiplier,
    )
    return transformers.GraniteForCausalLM(config).eval()


def unit_shift(model: Any) -> Any:
    n_in = model.model.layers[1].mlp.down_proj.in_features
    rng = np.random.default_rng(1)
    shift = rng.standard_normal(32)
    idx = np.arange(0, n_in, 2)
    coef = rng.standard_normal(len(idx))
    return column_shift(MODULE, shift / np.linalg.norm(shift), idx, coef, n_in)


def test_residual_norms_hand_median_skips_pos0() -> None:
    model = tiny_granite(0.22)
    got = residual_norms(model, IDS, [0])
    with torch.no_grad():
        hs = [
            model(input_ids=torch.tensor([t]), output_hidden_states=True)
            .hidden_states[1][0]
            .numpy()
            for t in IDS
        ]
    norms = [np.linalg.norm(h[1:], axis=1) for h in hs]
    assert got[0] == pytest.approx(float(np.median(np.concatenate(norms))), rel=1e-5)


def test_residual_norms_ignores_sink_token() -> None:
    model = tiny_granite(0.22)
    short = [[5, 9], [4, 100]]
    before = residual_norms(model, short, [0])[0]
    with torch.no_grad():
        model.model.embed_tokens.weight[[5, 4]] *= 100  # pos 0 becomes a huge sink
    assert residual_norms(model, short, [0])[0] == pytest.approx(
        before, rel=0.05
    )  # pos 1 attends to pos 0


@pytest.mark.parametrize("mult", [0.22, 1.0])
def test_residual_gain_is_multiplier_times_carrier(mult: float) -> None:
    model = tiny_granite(mult)
    delta = unit_shift(model)
    seen: list[np.ndarray] = []
    linear = model.get_submodule(MODULE)
    h = linear.register_forward_pre_hook(
        lambda _m, a: seen.append(a[0][0, 1:].float().numpy().astype(np.float64))
    )
    with torch.no_grad():
        for t in IDS:
            model(input_ids=torch.tensor([t]))
    h.remove()
    cx = np.concatenate([x @ delta.A[0].astype(np.float64) for x in seen])
    res = residual_gain(model, IDS, delta, 1)
    assert res.gain == pytest.approx(mult * float(np.median(np.abs(cx))), rel=1e-4)
    assert res.residual_multiplier == mult
    assert res.n_tokens == len(cx)
    assert residual_gain(model, IDS, delta, 1).gain == res.gain  # hook was removed


def test_bad_inputs() -> None:
    model = tiny_granite(1.0)
    with pytest.raises(ValueError, match="layer 9"):
        residual_norms(model, IDS, [9])
    with pytest.raises(ValueError, match="at least two tokens"):
        residual_norms(model, [[1]], [0])
    bad = column_shift(
        "model.layers.1.mlp.nope", np.ones(32), np.array([0]), np.ones(1), 64
    )
    with pytest.raises(ValueError, match="no module"):
        residual_gain(model, IDS, bad, 1)
