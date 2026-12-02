"""q/k row permutation for llama-family GGUF export (llama.cpp LlamaModel.permute)."""

from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from astro_weights.edits import Edit, LowRankDelta
from astro_weights.export.gguf import (
    _permute_rows,
    read_lora_gguf,
    save_lora_gguf,
    splice_gguf,
    verify_splice,
)

rng = np.random.default_rng(7)
N_HEAD, N_KV, HD, HIDDEN = 8, 2, 4, 32  # GQA


def llama_cpp_permute(weights: np.ndarray, n_head: int, n_head_kv: int | None):  # type: ignore[no-untyped-def]
    """Verbatim copy of LlamaModel.permute (conversion/llama.py), numpy for torch."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (
        weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
        .swapaxes(1, 2)
        .reshape(weights.shape)
    )


def _qk(rank: int = 2) -> tuple[LowRankDelta, LowRankDelta]:
    q = LowRankDelta(
        "model.layers.0.self_attn.q_proj",
        rng.standard_normal((N_HEAD * HD, rank)).astype(np.float32),
        rng.standard_normal((rank, HIDDEN)).astype(np.float32),
    )
    k = LowRankDelta(
        "model.layers.0.self_attn.k_proj",
        rng.standard_normal((N_KV * HD, rank)).astype(np.float32),
        rng.standard_normal((rank, HIDDEN)).astype(np.float32),
    )
    return q, k


def test_permute_matches_llama_cpp() -> None:
    q = rng.standard_normal((N_HEAD * HD, HIDDEN))
    k = rng.standard_normal((N_KV * HD, HIDDEN))
    b = rng.standard_normal((N_KV * HD,))  # 1-D, like a bias
    heads = (N_HEAD, N_KV)
    np.testing.assert_array_equal(
        _permute_rows("blk.0.attn_q.weight", q, heads),
        llama_cpp_permute(q, N_HEAD, N_HEAD),
    )
    np.testing.assert_array_equal(
        _permute_rows("blk.0.attn_k.weight", k, heads),
        llama_cpp_permute(k, N_HEAD, N_KV),
    )
    np.testing.assert_array_equal(
        _permute_rows("blk.0.attn_k.weight", b, heads),
        llama_cpp_permute(b, N_HEAD, N_KV),
    )
    assert not np.array_equal(_permute_rows("blk.0.attn_q.weight", q, heads), q)
    v = rng.standard_normal((N_KV * HD, HIDDEN))
    assert _permute_rows("blk.0.attn_v.weight", v, heads) is v  # not q/k: untouched


def test_permute_is_linear_in_the_delta() -> None:
    w = rng.standard_normal((N_KV * HD, HIDDEN))
    b = rng.standard_normal((N_KV * HD, 3))
    a = rng.standard_normal((3, HIDDEN))
    name, heads = "blk.0.attn_k.weight", (N_HEAD, N_KV)
    np.testing.assert_allclose(
        _permute_rows(name, w + b @ a, heads),
        _permute_rows(name, w, heads) + _permute_rows(name, b, heads) @ a,
    )


@pytest.mark.parametrize("arch", ["granite", "llama", "smollm3"])
def test_save_lora_permutes_b_only(tmp_path: Path, arch: str) -> None:
    q, k = _qk()
    out = tmp_path / "a.gguf"
    save_lora_gguf(Edit((q, k), "org/m"), out, arch, heads=(N_HEAD, N_KV))
    got, meta = read_lora_gguf(out)
    assert meta["architecture"] == arch
    for d, n_kv in ((q, N_HEAD), (k, N_KV)):
        base = "blk.0.attn_" + d.module[-6] + ".weight"
        b, a = got[base]
        np.testing.assert_array_equal(b, llama_cpp_permute(d.B, N_HEAD, n_kv))
        np.testing.assert_array_equal(a, d.A)


def test_save_lora_needs_heads_and_even_rows(tmp_path: Path) -> None:
    edit = Edit(_qk(), "org/m")
    with pytest.raises(ValueError, match="head counts"):
        save_lora_gguf(edit, tmp_path / "a.gguf", "granite")
    with pytest.raises(ValueError, match="not divisible"):
        save_lora_gguf(edit, tmp_path / "a.gguf", "granite", heads=(N_HEAD, 3))
    assert not list(tmp_path.iterdir())


def test_unknown_arch_and_plain_archs(tmp_path: Path) -> None:
    edit = Edit(_qk(), "org/m")
    with pytest.raises(ValueError, match="llama, granite, smollm3"):
        # mistral3: native-format Mistral only; not exported (no HF converter path checked)
        save_lora_gguf(edit, tmp_path / "a.gguf", "mistral3", heads=(N_HEAD, N_KV))
    for arch in ("qwen3", "olmo2"):  # rows as they are
        out = tmp_path / f"{arch}.gguf"
        save_lora_gguf(edit, out, arch, heads=(N_HEAD, N_KV))
        got, _ = read_lora_gguf(out)
        np.testing.assert_array_equal(got["blk.0.attn_q.weight"][0], edit.deltas[0].B)
        np.testing.assert_array_equal(got["blk.0.attn_k.weight"][0], edit.deltas[1].B)


def _granite_base(path: Path, w: dict[str, np.ndarray], heads: bool = True) -> None:
    wr = gguf.GGUFWriter(path, "granite")
    wr.add_block_count(1)
    if heads:
        wr.add_uint32("granite.attention.head_count", N_HEAD)
        wr.add_uint32("granite.attention.head_count_kv", N_KV)
    for n, v in w.items():
        wr.add_tensor(n, v)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file(progress=False)
    wr.close()


def test_splice_permutes_replacement(tmp_path: Path) -> None:
    q = rng.standard_normal((N_HEAD * HD, HIDDEN)).astype(np.float32)
    k = rng.standard_normal((N_KV * HD, HIDDEN)).astype(np.float32)
    base = tmp_path / "base.gguf"
    _granite_base(base, {"blk.0.attn_q.weight": q, "blk.0.attn_k.weight": k})
    new_q, new_k = q + 1, k * 2  # HF order replacements
    out = tmp_path / "out.gguf"
    names = ["blk.0.attn_q.weight", "blk.0.attn_k.weight"]
    splice_gguf(
        base, out, {names[0]: new_q, names[1]: new_k.T}, "f16"
    )  # k transposed: accepted
    assert verify_splice(base, out, names) == []
    r = {t.name: t for t in gguf.GGUFReader(out).tensors}
    np.testing.assert_allclose(
        np.asarray(r[names[0]].data, np.float32),
        llama_cpp_permute(new_q, N_HEAD, N_HEAD),
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(r[names[1]].data, np.float32),
        llama_cpp_permute(new_k, N_HEAD, N_KV),
        rtol=1e-3,
        atol=1e-3,
    )


def test_splice_refusals(tmp_path: Path) -> None:
    q = rng.standard_normal((N_HEAD * HD, HIDDEN)).astype(np.float32)
    nohead = tmp_path / "nohead.gguf"
    _granite_base(nohead, {"blk.0.attn_q.weight": q}, heads=False)
    with pytest.raises(ValueError, match="head_count"):
        splice_gguf(nohead, tmp_path / "o.gguf", {"blk.0.attn_q.weight": q + 1})
    other = tmp_path / "other.gguf"
    wr = gguf.GGUFWriter(other, "mistral3")
    wr.add_tensor("blk.0.attn_q.weight", q)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file(progress=False)
    wr.close()
    with pytest.raises(ValueError, match="reordered"):
        splice_gguf(other, tmp_path / "o.gguf", {"blk.0.attn_q.weight": q + 1})
    assert not (tmp_path / "o.gguf").exists()
