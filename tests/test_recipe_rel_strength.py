from pathlib import Path
from typing import Any

import numpy as np
import pytest

from astro_weights.edits import build_edit, load_recipe, save_recipe

REL = {"strength_rel": 0.1, "residual_norm": 20.0, "residual_gain": 0.5}


def write(tmp_path: Path, **extra: Any) -> Path:
    shift = np.array([3.0, 4.0, 0.0, 12.0, 0.0, 0.0])  # not unit: direction is kept
    np.save(tmp_path / "shift.npy", shift)
    np.save(tmp_path / "idx.npy", np.array([0, 2]))
    np.save(tmp_path / "coef.npy", np.array([1.0, -1.0]))
    step = {
        "recipe": "column_shift",
        "module": "model.layers.1.mlp.down_proj",
        "params": {"n_in": 4},
        "arrays": {"shift": "shift.npy", "idx": "idx.npy", "coef": "coef.npy"},
        **extra,
    }
    path = tmp_path / "recipe.json"
    save_recipe(path, {"format": 1, "base_model": "tiny", "steps": [step]})
    return path


def build(path: Path) -> Any:
    return build_edit(load_recipe(path), lambda _m: np.zeros((6, 4)), path.parent)


def test_strength_sets_shift_norm_keeps_direction(tmp_path: Path) -> None:
    edit = build(write(tmp_path, **REL, residual_multiplier=0.22, n_tokens=7))
    b = edit.deltas[0].B[:, 0].astype(np.float64)
    assert np.linalg.norm(b) == pytest.approx(4.0)  # 0.1 x 20 / 0.5
    assert b / np.linalg.norm(b) == pytest.approx(
        np.array([3, 4, 0, 12, 0, 0]) / 13, abs=1e-6
    )
    info = edit.meta["rel_strength"]["model.layers.1.mlp.down_proj"]
    assert info["norm_stat"] == "median token L2, pos>=1"
    assert (info["strength_rel"], info["residual_multiplier"], info["n_tokens"]) == (
        0.1,
        0.22,
        7,
    )
    assert info["warn"] is False


def test_old_recipe_unchanged(tmp_path: Path) -> None:
    edit = build(write(tmp_path))
    assert "rel_strength" not in edit.meta
    assert edit.deltas[0].B[:, 0] == pytest.approx([3, 4, 0, 12, 0, 0])


@pytest.mark.parametrize("missing", list(REL))
def test_partial_keys_refused(tmp_path: Path, missing: str) -> None:
    part = {k: v for k, v in REL.items() if k != missing}
    with pytest.raises(ValueError, match=f"missing '{missing}'"):
        load_recipe(write(tmp_path, **part))


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"residual_gain": 0}, "must be > 0"),
        ({"strength_rel": -1}, "must be > 0"),
        ({"residual_norm": "20"}, "finite number"),
        ({"n_tokens": 0}, "positive int"),
        ({"residual_multiplier": 0.22}, "needs"),
    ],
)
def test_bad_values(tmp_path: Path, extra: dict[str, Any], match: str) -> None:
    keys = {} if "residual_multiplier" in extra else REL
    with pytest.raises(ValueError, match=match):
        load_recipe(write(tmp_path, **{**keys, **extra}))


def test_only_column_shift(tmp_path: Path) -> None:
    step = {"recipe": "rank1", "module": "m", "arrays": {"b": "b.npy", "a": "a.npy"}}
    save_recipe(
        tmp_path / "r.json",
        {"format": 1, "base_model": "t", "steps": [{**step, **REL}]},
    )
    with pytest.raises(ValueError, match="only allowed on column_shift"):
        load_recipe(tmp_path / "r.json")


def test_above_half_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    build(write(tmp_path, **{**REL, "strength_rel": 0.6}))
    assert "above 0.5 of the residual norm" in capsys.readouterr().err
    capsys.readouterr()
    edit = build(write(tmp_path, **{**REL, "strength_rel": 0.6}))
    assert edit.meta["rel_strength"]["model.layers.1.mlp.down_proj"]["warn"] is True
    capsys.readouterr()
    build(write(tmp_path, **REL))
    assert capsys.readouterr().err == ""
