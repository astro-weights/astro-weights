from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gguf")

from astro_weights.cli import main
from astro_weights.edits import Edit, LowRankDelta
from astro_weights.export import save_peft
from astro_weights.export.gguf import read_lora_gguf

rng = np.random.default_rng(3)


@pytest.fixture
def adapter(tmp_path: Path) -> Path:
    d = LowRankDelta(
        "model.layers.0.self_attn.k_proj",
        rng.standard_normal((8, 1)).astype(np.float32),
        rng.standard_normal((1, 16)).astype(np.float32),
    )
    save_peft(Edit((d,), "org/tiny"), tmp_path / "ad")
    return tmp_path / "ad"


def test_heads_flag(adapter: Path, tmp_path: Path) -> None:
    out = tmp_path / "a.gguf"
    base = ["export", str(adapter), "--gguf", str(out), "--arch", "granite"]
    assert main(base) == 2  # q/k on granite needs --heads
    assert not out.exists()
    assert main([*base, "--heads", "4,2"]) == 0
    assert "blk.0.attn_k.weight" in read_lora_gguf(out)[0]
    assert main([*base, "--heads", "4,3", "--force"]) == 2  # rows not divisible
    assert main(["export", str(adapter), "--card", "mit", "--heads", "4,2"]) == 2


@pytest.mark.parametrize("bad", ["4", "a,b", "0,2", "4,2,1"])
def test_heads_flag_rejects_bad_value(adapter: Path, tmp_path: Path, bad: str) -> None:
    with pytest.raises(SystemExit) as e:
        main(
            ["export", str(adapter), "--gguf", str(tmp_path / "a.gguf"), "--heads", bad]
        )
    assert e.value.code == 2
