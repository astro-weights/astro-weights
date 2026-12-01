"""Rebuild an Edit from a small JSON recipe plus the .npy arrays it names."""

import copy
import hashlib
import io
import json
import math
import os
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npformat

from astro_weights.edits.core import Edit, LowRankDelta
from astro_weights.edits.recipes import (
    column_shift,
    masked_rank1,
    project_out,
    rank1,
    scale_column,
    scale_head,
    zero_head,
)

FORMAT = 1
MAX_NPY_BYTES = 256 * 1024 * 1024  # larger .npy side files are rejected unread
MAX_N_IN = 1 << 20  # column_shift allocates n_in floats; no linear layer is wider
REL_KEYS = ("strength_rel", "residual_norm", "residual_gain")  # all or none
REL_OPTIONAL = ("residual_multiplier", "n_tokens", "dev_prompts_sha256")  # provenance
REL_WARN = 0.5  # G2b: text broke at 0.82 of the residual norm
NORM_STAT = "median token L2, pos>=1"


@dataclass(frozen=True)
class _Spec:
    fn: Callable[..., LowRankDelta]
    scalars: dict[str, type]  # name -> int or float
    arrays: tuple[str, ...]
    needs_w0: bool


# Names match the keyword arguments of the recipe functions.
_RECIPES: dict[str, _Spec] = {
    "rank1": _Spec(rank1, {}, ("b", "a"), False),
    "masked_rank1": _Spec(masked_rank1, {"alpha": float}, ("u", "mask"), True),
    "column_shift": _Spec(column_shift, {"n_in": int}, ("shift", "idx", "coef"), False),
    "project_out": _Spec(project_out, {"strength": float}, ("v",), True),
    "scale_column": _Spec(scale_column, {"j": int, "s": float}, (), True),
    "scale_head": _Spec(
        scale_head, {"head": int, "n_heads": int, "s": float}, (), True
    ),
    "zero_head": _Spec(zero_head, {"head": int, "n_heads": int}, (), True),
}


def _check_names(
    where: str, kind: str, got: object, want: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(got, dict):
        raise ValueError(f"{where}: {kind} must be an object")  # noqa: TRY004
    for name in got:
        if name not in want:
            raise ValueError(f"{where}: unknown {kind[:-1]} {name!r}")
    for name in want:
        if name not in got:
            raise ValueError(f"{where}: missing {kind[:-1]} {name!r}")
    return got


def _plain_name(name: str) -> bool:
    """True for a bare file name: no directories, no absolute path, no `.`/`..`."""
    return name not in ("", ".", "..") and Path(name).name == name and "\\" not in name


def _check_npy_header(data: bytes) -> None:
    """Validate the .npy header (shape, dtype, size) before numpy allocates anything."""
    fp = io.BytesIO(data)
    try:
        version = npformat.read_magic(fp)
        if version == (1, 0):
            shape, _, dtype = npformat.read_array_header_1_0(fp)
        elif version == (2, 0):
            shape, _, dtype = npformat.read_array_header_2_0(fp)
        else:
            raise ValueError(f"unsupported .npy version {version}")
    except ValueError:
        raise
    except Exception as exc:  # numpy's header parser leaks e.g. tokenize.TokenError
        raise ValueError(f"invalid .npy header: {exc!r}") from exc
    if dtype.hasobject:
        raise ValueError("object arrays need pickle, which is disabled")
    if len(shape) != 1:
        raise ValueError(f"expected a 1-D array, got shape {shape}")
    if dtype.kind not in "biuf":
        raise ValueError(f"unsupported dtype {dtype}")
    if shape[0] * dtype.itemsize > len(data) - fp.tell():
        raise ValueError("truncated .npy data")


def _read_capped(path: Path) -> bytes:
    """Read a regular file of at most MAX_NPY_BYTES; never blocks on a FIFO."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)  # O_BINARY: no CRLF/Ctrl-Z translation on Windows
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("not a regular file")
        if st.st_size > MAX_NPY_BYTES:
            raise ValueError(
                f"file is {st.st_size} bytes, over the {MAX_NPY_BYTES} limit"
            )
        data = fh.read(MAX_NPY_BYTES + 1)  # the file may have grown since fstat
    if len(data) > MAX_NPY_BYTES:
        raise ValueError(f"file is over the {MAX_NPY_BYTES} limit")
    return data


def _load_array(directory: Path, where: str, key: str, name: str) -> tuple[bytes, Any]:
    """Read one .npy file confined to `directory`; any failure is a ValueError."""
    path = directory / name
    label = f"{where}: array {key!r} ({name})"
    try:
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("escapes the recipe directory")
        data = _read_capped(path)
        _check_npy_header(data)
        arr = np.load(io.BytesIO(data), allow_pickle=False)
        if not isinstance(arr, np.ndarray):
            raise ValueError("not a .npy array")  # noqa: TRY004
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise ValueError(f"{label}: {exc}") from exc
    return data, arr


def _finite(value: float) -> bool:
    """True when `value` converts to a finite float (huge ints do not)."""
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_step(i: int, step: object) -> None:
    if not isinstance(step, dict):
        raise ValueError(f"step {i}: must be an object")  # noqa: TRY004
    name = step.get("recipe")
    if not isinstance(name, str) or name not in _RECIPES:
        raise ValueError(f"step {i}: unknown recipe {name!r}")
    spec = _RECIPES[name]
    where = f"step {i} ({name})"
    module = step.get("module")
    if not isinstance(module, str) or not module:
        raise ValueError(f"{where}: module must be a non-empty string")
    params = _check_names(where, "params", step.get("params", {}), tuple(spec.scalars))
    for key, value in params.items():
        ok = (
            isinstance(value, int)
            if spec.scalars[key] is int
            else isinstance(value, int | float)
        )
        if not ok or isinstance(value, bool):
            raise ValueError(
                f"{where}: param {key!r} must be a {spec.scalars[key].__name__}"
            )
        if spec.scalars[key] is float and not _finite(value):
            raise ValueError(f"{where}: param {key!r} must be finite")
    if name == "column_shift" and params["n_in"] > MAX_N_IN:
        raise ValueError(f"{where}: n_in must be at most {MAX_N_IN}")
    _check_rel(where, name, step)
    arrays = _check_names(where, "arrays", step.get("arrays", {}), spec.arrays)
    for key, value in arrays.items():
        if not isinstance(value, str) or not _plain_name(value):
            raise ValueError(
                f"{where}: array {key!r} must be a plain file name in the recipe directory"
            )


def _check_rel(where: str, name: str, step: dict[str, Any]) -> None:
    """Validate the optional relative-strength keys of a column_shift step."""
    given = [k for k in (*REL_KEYS, *REL_OPTIONAL) if k in step]
    if not given:
        return
    if name != "column_shift":
        raise ValueError(f"{where}: {given[0]!r} is only allowed on column_shift")
    if any(k in step for k in REL_KEYS):
        for key in REL_KEYS:
            if key not in step:
                raise ValueError(f"{where}: missing {key!r} (give all of {REL_KEYS})")
    for key in (*REL_KEYS, "residual_multiplier"):
        value = step.get(key)
        if key in step and (
            not isinstance(value, int | float)
            or isinstance(value, bool)
            or not _finite(value)
        ):
            raise ValueError(f"{where}: {key!r} must be a finite number")
        if key in REL_KEYS and key in step and step[key] <= 0:
            raise ValueError(f"{where}: {key!r} must be > 0")
    if "n_tokens" in step and (
        not isinstance(step["n_tokens"], int)
        or isinstance(step["n_tokens"], bool)
        or step["n_tokens"] < 1
    ):
        raise ValueError(f"{where}: 'n_tokens' must be a positive int")
    if "dev_prompts_sha256" in step and not isinstance(step["dev_prompts_sha256"], str):
        raise ValueError(f"{where}: 'dev_prompts_sha256' must be a string")
    if given and not any(k in step for k in REL_KEYS):
        raise ValueError(f"{where}: {given[0]!r} needs {REL_KEYS}")


def _rel_shift(
    i: int, step: dict[str, Any], shift: np.ndarray
) -> tuple[np.ndarray, dict[str, object]]:
    """Scale `shift` to strength_rel x residual_norm / residual_gain, direction kept."""
    norm = float(np.linalg.norm(shift.astype(np.float64)))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError(f"step {i}: shift must be finite and non-zero")
    strength = float(step["strength_rel"])
    target = strength * float(step["residual_norm"]) / float(step["residual_gain"])
    warn = strength > REL_WARN
    if warn:
        print(
            f"warning: step {i}: strength_rel {strength:g} is above {REL_WARN} of the "
            "residual norm: G2b broke text at 0.82 on Granite Vision 5.0, edit and random alike",
            file=sys.stderr,
        )
    info: dict[str, object] = {
        **{k: step[k] for k in (*REL_KEYS, *REL_OPTIONAL) if k in step},
        "norm_stat": NORM_STAT,
        "shift_norm": target,
        "warn": warn,
    }
    return shift.astype(np.float64) * (target / norm), info


def load_recipe(path: Path | str) -> dict[str, Any]:
    """Read and validate a recipe file; arrays are not loaded."""
    try:
        recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"cannot read recipe {str(path)!r}: {exc}") from exc
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be a JSON object")  # noqa: TRY004
    if recipe.get("format") != FORMAT:
        raise ValueError(f"unsupported recipe format: {recipe.get('format')!r}")
    base = recipe.get("base_model")
    if not isinstance(base, str) or not base:
        raise ValueError("base_model must be a non-empty string")
    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a non-empty list")
    for i, step in enumerate(steps):
        _check_step(i, step)
    return recipe


def save_recipe(path: Path | str, recipe: dict[str, Any]) -> None:
    """Write a recipe as JSON with sorted keys and a trailing newline."""
    Path(path).write_text(
        json.dumps(recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def build_edit(
    recipe: dict[str, Any],
    weights: Callable[[str], np.ndarray],
    directory: Path | str,
) -> Edit:
    """Build the Edit a recipe describes; `weights(module)` returns that module's W0."""
    directory = Path(directory)
    hashes: dict[str, str] = {}
    deltas: list[LowRankDelta] = []
    seen: set[str] = set()
    rel: dict[str, object] = {}
    for i, step in enumerate(recipe["steps"]):
        _check_step(i, step)
        module = step["module"]
        if module in seen:
            raise ValueError(f"step {i}: module {module!r} already has a step")
        seen.add(module)
        spec = _RECIPES[step["recipe"]]
        kwargs: dict[str, Any] = dict(step.get("params", {}))
        for key, name in step.get("arrays", {}).items():
            data, kwargs[key] = _load_array(
                directory, f"step {i} ({step['recipe']})", key, name
            )
            hashes[name] = hashlib.sha256(data).hexdigest()
        if "strength_rel" in step:
            kwargs["shift"], rel[module] = _rel_shift(i, step, kwargs["shift"])
        if spec.needs_w0:
            kwargs["W0"] = weights(module)
        deltas.append(spec.fn(module, **kwargs))
    meta: dict[str, object] = {
        "recipe": {**copy.deepcopy(recipe), "arrays_sha256": hashes}
    }
    if rel:
        meta["rel_strength"] = rel
    return Edit.from_deltas(deltas, recipe["base_model"], meta=meta)
