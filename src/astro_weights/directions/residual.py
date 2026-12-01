"""Residual-stream scale of a model: the unit an edit's strength is measured in.

Torch is imported inside the functions, so importing this module needs numpy
only. `model` is any transformers decoder LM with `model.layers.N` or
`model.language_model.layers.N` blocks.

Per-token norms skip position 0 (attention-sink tokens are 10-100x larger) and
the statistic is the median over all remaining tokens of all texts.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if (
    TYPE_CHECKING
):  # type only: this package imports no other astro_weights package at runtime
    from astro_weights.edits.core import LowRankDelta

NORM_STAT = "median token L2, pos>=1"
_LAYER = re.compile(r"model\.(?:language_model\.)?layers\.(\d+)")


@dataclass(frozen=True)
class ResidualGain:
    """`gain`: median ||h_edit - h_base|| at layer `layer`'s output, tokens at
    pos >= 1, for the delta as given. `residual_multiplier` is the model
    config's value when it has one (cross-check: Granite expects
    gain ~ residual_multiplier x |delta x|)."""

    gain: float
    n_tokens: int
    residual_multiplier: float | None


def _layer_block(model: Any, layer: int) -> Any:
    found = {
        int(m.group(1)): mod
        for name, mod in model.named_modules()
        if (m := _LAYER.fullmatch(name))
    }
    if layer not in found:
        raise ValueError(f"layer {layer} not found; model has {len(found)} layers")
    return found[layer]


def _token_norms(
    model: Any,
    block: Any,
    input_ids: Sequence[Sequence[int]],
    extra: Sequence[Mapping[str, Any]] | None,
) -> list[np.ndarray]:
    """Per text: float64 `[tokens - 1, d]` hidden states of `block`'s output, pos >= 1."""
    import torch

    if not input_ids or any(len(t) < 2 for t in input_ids):
        raise ValueError("input_ids must hold texts of at least two tokens")
    if extra is not None and len(extra) != len(input_ids):
        raise ValueError(f"extra has {len(extra)} entries for {len(input_ids)} texts")
    seen: list[np.ndarray] = []

    def grab(_m: Any, _a: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        seen.append(h[0, 1:].float().cpu().numpy().astype(np.float64))

    device = next(model.parameters()).device
    handle = block.register_forward_hook(grab)
    try:
        with torch.no_grad():
            for i, text in enumerate(input_ids):
                ids = torch.tensor([list(text)], dtype=torch.long, device=device)
                more = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in (extra[i] if extra else {}).items()
                }
                model(input_ids=ids, use_cache=False, logits_to_keep=1, **more)
    finally:
        handle.remove()
    return seen


def residual_norms(
    model: Any,
    input_ids: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    extra: Sequence[Mapping[str, Any]] | None = None,
) -> dict[int, float]:
    """`{layer: median token L2 norm of the layer's output residual}`, pos >= 1.

    `extra[i]` holds more forward keyword arguments for text `i` (an image-text
    model's `pixel_values`); `input_ids[i]` is then the full processor sequence.
    """
    out: dict[int, float] = {}
    for layer in layers:
        hs = _token_norms(model, _layer_block(model, layer), input_ids, extra)
        out[layer] = float(
            np.median(np.concatenate([np.linalg.norm(h, axis=1) for h in hs]))
        )
    return out


@contextmanager
def _added(model: Any, delta: LowRankDelta) -> Iterator[None]:
    """Add `delta` to its linear's output (x @ A.T @ B.T, float32) for the block."""
    import torch

    try:
        linear = model.get_submodule(delta.module)
    except AttributeError as exc:
        raise ValueError(f"model has no module {delta.module!r}") from exc
    w = next(linear.parameters())
    a = torch.from_numpy(delta.A).to(w.device)
    b = torch.from_numpy(delta.B).to(w.device)

    def add(_m: Any, args: Any, out: Any) -> Any:
        return out + ((args[0].float() @ a.T) @ b.T).to(out.dtype)

    handle = linear.register_forward_hook(add)
    try:
        yield
    finally:
        handle.remove()


def residual_gain(
    model: Any,
    input_ids: Sequence[Sequence[int]],
    delta: LowRankDelta,
    layer: int,
    *,
    extra: Sequence[Mapping[str, Any]] | None = None,
) -> ResidualGain:
    """What `delta` actually changes in layer `layer`'s residual output.

    Runs the texts without and with `delta` (a forward hook on its linear; the
    weights are never touched) and returns the median over tokens at pos >= 1
    of ||h_edit - h_base||. Measure with a unit-norm shift: the result is then
    the gain per unit of shift, which folds in `residual_multiplier`, branch
    scaling, post-FFN norms and the carrier factor. It is the local slope: on
    architectures with a norm after the FFN output the response is not linear,
    so a large strength can land away from `strength x gain`.
    """
    block = _layer_block(model, layer)
    base = _token_norms(model, block, input_ids, extra)
    with _added(model, delta):
        edited = _token_norms(model, block, input_ids, extra)
    d = np.concatenate(
        [np.linalg.norm(e - b, axis=1) for e, b in zip(edited, base, strict=True)]
    )
    cfg = model.config
    cfg = getattr(cfg, "text_config", None) or cfg
    mult = getattr(cfg, "residual_multiplier", None)
    return ResidualGain(
        gain=float(np.median(d)),
        n_tokens=len(d),
        residual_multiplier=None if mult is None else float(mult),
    )
