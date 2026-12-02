"""Apply and remove an Edit on a transformers model through PEFT."""

import math
import re
import warnings
from typing import Any

from astro_weights.edits import Edit
from astro_weights.export.peft import PREFIX, SUFFIX_A, SUFFIX_B

try:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
    from peft.tuners.tuners_utils import BaseTunerLayer
    from torch import nn
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        f"{__name__} needs torch, transformers and peft: "
        "pip install 'astro-weights[hf]'",
        name=e.name,
    ) from e

# Only the `layers` anchor is recognized.
_ANCHOR = "layers"
_KV_PROJ = re.compile(r"layers\.(\d+)\.self_attn\.[kv]_proj$")


def _tail(name: str) -> tuple[str, ...] | None:
    """Dot components from the last `layers.<int>` onward, or None without one."""
    parts = name.split(".")
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == _ANCHOR and parts[i + 1].isdigit():
            return tuple(parts[i:])
    return None


def _check_plain(model: nn.Module) -> None:
    """Raise if `model` already carries an adapter (a PeftModel or tuner layers)."""
    if isinstance(model, PeftModel) or any(
        isinstance(m, BaseTunerLayer) for m in model.modules()
    ):
        msg = (
            "an adapter is already applied to this model; use swap() to replace "
            "it, or remove() to get the plain base model back"
        )
        raise ValueError(msg)


def _kv_shared_hits(model: nn.Module, names: list[str]) -> list[str]:
    """Names of `k_proj`/`v_proj` in layers that reuse K/V from an earlier layer.

    Gemma 4 (and Gemma 3n) configs set `num_kv_shared_layers`: the last N layers
    take K and V from an earlier layer, so their own `k_proj`/`v_proj` never run.
    """
    text = getattr(model, "config", None)
    text = text.get_text_config() if text is not None else None
    n = getattr(text, "num_kv_shared_layers", 0) or 0
    first = getattr(text, "num_hidden_layers", 0) - n
    hits = []
    for name in names:
        m = _KV_PROJ.search(name)
        if n > 0 and m and int(m[1]) >= first:
            hits.append(name)
    return hits


def resolve_modules(model: nn.Module, edit: Edit) -> dict[str, str]:
    """Map each edit module name to the model's name for the same linear layer.

    The same checkpoint is named `model.layers.N...` or
    `model.language_model.layers.N...` depending on the class that loads it.
    An exact name wins. Otherwise the name is matched from its last
    `layers.<int>` onward, among linear layers of the edit's shape. No match,
    or more than one, raises: a wrong guess would edit the wrong layer. A model
    that already carries an adapter raises too.

    A `k_proj` or `v_proj` in a KV-shared layer (see `_kv_shared_hits`) has no
    effect on the output: it resolves with a `UserWarning` naming the modules.
    Recent transformers builds no such module; the edit then raises
    `ValueError` with that reason, since there is nothing to wrap.
    """
    _check_plain(model)
    # named_modules() yields a module registered under two names only once
    modules = dict(model.named_modules())
    live = {n: m for n, m in modules.items() if isinstance(m, nn.Linear)}
    others = {n: m for n, m in modules.items() if n and n not in live}
    shared = _kv_shared_hits(model, [d.module for d in edit.deltas])
    for module in shared:
        if not any(_matches(n, module, _tail(module)) for n in live):
            raise ValueError(
                f"{module}: this layer reuses K/V from an earlier layer, so the "
                "model has no k_proj/v_proj here and an edit would have no effect"
            )
    resolved = _resolve(live, edit, others)
    if shared:
        hits = sorted(resolved[m] for m in shared)
        warnings.warn(
            f"{', '.join(hits)}: these layers reuse K/V from an earlier layer "
            "(num_kv_shared_layers), so an edit on k_proj/v_proj has no effect",
            UserWarning,
            stacklevel=2,
        )
    return resolved


def _base_linears(peft_model: PeftModel) -> dict[str, nn.Linear]:
    """The linear layers of the base model under `peft_model`, by base-model name.

    LoRA wrappers count as the linear they wrap; the LoRA factors do not count.
    """
    prefix = "base_model.model."
    wrappers = {
        n: m.base_layer
        for n, m in peft_model.named_modules()
        if isinstance(getattr(m, "base_layer", None), nn.Linear)
    }
    live: dict[str, nn.Linear] = {}
    for n, m in peft_model.named_modules():
        if any(n.startswith(w + ".") for w in wrappers):
            continue
        linear = wrappers.get(n, m if isinstance(m, nn.Linear) else None)
        if linear is not None:
            live[n.removeprefix(prefix)] = linear
    return live


def _matches(name: str, module: str, tail: tuple[str, ...] | None) -> bool:
    """True if `name` is `module` or ends with its `layers.<int>` tail."""
    if name == module:
        return True
    return tail is not None and tuple(name.split(".")[-len(tail) :]) == tail


def _resolve(
    live: dict[str, nn.Linear],
    edit: Edit,
    others: dict[str, nn.Module] | None = None,
) -> dict[str, str]:
    """Map edit names to `live` names; `others` (non-linear modules) only
    sharpen the error when nothing in `live` matches."""
    resolved: dict[str, str] = {}
    for d in edit.deltas:
        if d.module in live:
            name = d.module
        else:
            tail = _tail(d.module)
            found = [
                n
                for n, m in live.items()
                if tail is not None
                and tuple(n.split(".")[-len(tail) :]) == tail
                and tuple(m.weight.shape) == d.shape
            ]
            if not found:
                kinds = sorted(
                    {
                        type(m).__name__
                        for n, m in (others or {}).items()
                        if _matches(n, d.module, tail)
                    }
                )
                if kinds:
                    raise ValueError(
                        f"{d.module}: module is {' or '.join(kinds)}, "
                        "only nn.Linear is supported"
                    )
                raise ValueError(
                    f"{d.module}: no nn.Linear matches in the model (shape {d.shape})"
                )
            if len(found) > 1:
                raise ValueError(
                    f"{d.module}: ambiguous, matches {sorted(found)}; "
                    "use the model's exact module name"
                )
            name = found[0]
        if tuple(live[name].weight.shape) != d.shape:
            raise ValueError(
                f"{d.module}: edit shape {d.shape} != weight "
                f"{tuple(live[name].weight.shape)}"
            )
        resolved[d.module] = name
    if len(set(resolved.values())) != len(resolved):
        raise ValueError(f"several edit modules map to one layer: {resolved}")
    return resolved


def rounding_error(model: nn.Module, edit: Edit) -> dict[str, float]:
    """Relative error of each delta after its factors are cast to the weight dtype.

    Per edit module name, `|cast(B) @ cast(A) - B @ A|_F / |B @ A|_F`, where
    `cast` rounds to that module's weight dtype (what `apply` loads); the math
    is float64. A float32 or float64 model gives 0.0, as does a zero delta.
    A factor that overflows the dtype gives `inf`.
    The model is not modified.
    """
    names = resolve_modules(model, edit)
    modules = dict(model.named_modules())
    errors: dict[str, float] = {}
    for d in edit.deltas:
        dtype = modules[names[d.module]].weight.dtype
        b, a = torch.from_numpy(d.B), torch.from_numpy(d.A)
        cb, ca = b.to(dtype).double(), a.to(dtype).double()
        if not (torch.isfinite(cb).all() and torch.isfinite(ca).all()):
            errors[d.module] = math.inf  # overflow in the model dtype
            continue
        exact = b.double() @ a.double()
        norm = float(torch.linalg.norm(exact))
        err = float(torch.linalg.norm(cb @ ca - exact)) / norm if norm else 0.0
        errors[d.module] = err if math.isfinite(err) else math.inf
    return errors


def apply(
    model: nn.Module,
    edit: Edit,
    adapter_name: str = "astro",
    *,
    max_rounding_error: float | None = None,
) -> PeftModel:
    """Wrap only the edit's modules in LoRA layers carrying the edit's factors.

    Edit module names map to model names through `resolve_modules`. The
    factors are cast to each weight's dtype; with `max_rounding_error` set, a
    module whose `rounding_error` exceeds it raises `ValueError`. Every
    `ValueError` is raised before the model is touched. Raises `RuntimeError`
    (after unwrapping again) if the adapter did not wrap every edit module.
    """
    names = resolve_modules(model, edit)
    if max_rounding_error is not None:
        for module, err in rounding_error(model, edit).items():
            if not err <= max_rounding_error:  # NaN must not pass
                raise ValueError(
                    f"{module}: rounding error {err:.3g} of the factors in the "
                    f"model dtype exceeds max_rounding_error {max_rounding_error:.3g}"
                )
    modules = dict(model.named_modules())
    state: dict[str, torch.Tensor] = {}
    for d in edit.deltas:
        name = names[d.module]
        dtype = modules[name].weight.dtype
        state[f"{PREFIX}{name}{SUFFIX_A}"] = torch.from_numpy(d.A).to(dtype)
        state[f"{PREFIX}{name}{SUFFIX_B}"] = torch.from_numpy(d.B).to(dtype)

    cfg = LoraConfig(
        r=edit.rank,
        lora_alpha=edit.rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(names.values()),
    )
    peft_model = get_peft_model(model, cfg, adapter_name=adapter_name)
    result: Any = set_peft_model_state_dict(
        peft_model, state, adapter_name=adapter_name
    )
    # An adapter that "loads" but changes nothing is the common silent failure.
    wrapped = sum(
        n.endswith(f".lora_A.{adapter_name}") for n, _ in peft_model.named_modules()
    )
    if result.unexpected_keys or wrapped != len(edit.deltas):
        peft_model.unload()
        raise RuntimeError(
            f"adapter did not load cleanly: {wrapped} of {len(edit.deltas)} modules "
            f"wrapped, unexpected keys {list(result.unexpected_keys)}"
        )
    return peft_model


def remove(peft_model: PeftModel) -> nn.Module:
    """Drop the LoRA layers (no merge); base weights were never modified."""
    base: nn.Module = peft_model.unload()
    return base


def swap(peft_model: PeftModel, edit: Edit, adapter_name: str = "astro") -> PeftModel:
    """Replace the applied edit with another: remove, then apply on the base.

    The new edit's modules are resolved first, so a bad edit raises before
    anything is removed and `peft_model` stays usable.
    """
    _resolve(_base_linears(peft_model), edit)
    return apply(remove(peft_model), edit, adapter_name)


def merged_weights(model: nn.Module, edit: Edit) -> dict[str, torch.Tensor]:
    """Edited weights `W0 + B @ A` per module, keyed by the model's module name.

    `model` must be the plain base model with floating-point weights. The sum
    is done in at least float32 (float64 weights stay float64) and cast back
    to the weight's dtype; results live on CPU. The model is not modified.
    """
    names = resolve_modules(model, edit)
    modules = dict(model.named_modules())
    merged: dict[str, torch.Tensor] = {}
    for d in edit.deltas:
        name = names[d.module]
        w0 = modules[name].weight.detach().cpu()
        if not w0.is_floating_point():
            msg = f"{name}: weight dtype {w0.dtype} is not floating point"
            raise ValueError(msg)
        dense = torch.from_numpy(d.B) @ torch.from_numpy(d.A)
        acc = torch.promote_types(w0.dtype, torch.float32)
        merged[name] = (w0.to(acc) + dense.to(acc)).to(w0.dtype)
    return merged
