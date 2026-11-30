"""The forward backend loads image-text-to-text models (Granite Vision) that
AutoModelForCausalLM does not map, and runs them on text alone."""

import secrets
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from astro_weights.mcp import forward
from astro_weights.mcp.edit_store import _EDITABLE, EditStore
from astro_weights.mcp.forward import ForwardBackend, _auto_class, check_request

pytest.importorskip("torch")
pytest.importorskip("transformers")

LLM = "model.language_model.layers.0.self_attn.q_proj.weight"
VISION = "model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"


@pytest.fixture(scope="module")
def granite(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import torch
    from mcp_tiny_hf import QWEN_TEXT, save_tiny_model

    transformers: Any = import_module("transformers")
    if not hasattr(transformers, "Granite4VisionConfig"):  # transformers < 5.8.1
        pytest.skip("transformers has no Granite4Vision")
    directory = save_tiny_model(tmp_path_factory.mktemp("granite"))  # tokenizer only
    for f in directory.glob("*.safetensors"):
        f.unlink()
    (directory / "config.json").unlink()
    text = {
        "vocab_size": QWEN_TEXT["vocab_size"],
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
    }
    vision = {
        "hidden_size": 64,  # the Q-Former takes hidden_size // 64 heads
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "image_size": 28,
        "patch_size": 14,
        "projection_dim": 16,
    }
    qformer = {"intermediate_size": 64, "vocab_size": 8}
    config = transformers.Granite4VisionConfig(
        text_config=text,
        vision_config=vision,
        qformer_config=qformer,
        deepstack_layer_map=[[0, 0], [1, 1]],
        spatial_target_layers=[0],
        image_grid_pinpoints=[[28, 28]],
        image_token_index=5,
        downsample_rate="1/2",
    )
    torch.manual_seed(0)
    model: Any = transformers.Granite4VisionForConditionalGeneration(config)
    model.save_pretrained(directory)
    return directory


def test_vision_tower_is_not_editable() -> None:
    assert _EDITABLE.fullmatch(LLM)
    assert not _EDITABLE.fullmatch(VISION)


def test_auto_class_falls_back_to_causal_lm() -> None:
    transformers: Any = import_module("transformers")
    qwen = transformers.Qwen3_5TextConfig()
    assert _auto_class(transformers, qwen) is transformers.AutoModelForCausalLM
    other = SimpleNamespace()  # in neither mapping: today's error comes from causal LM
    assert _auto_class(transformers, other) is transformers.AutoModelForCausalLM


def test_text_only_forward_through_the_image_text_model(
    granite: Path, tmp_path: Path
) -> None:
    transformers: Any = import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(granite)
    assert _auto_class(transformers, config) is transformers.AutoModelForImageTextToText

    b = ForwardBackend(granite, EditStore(tmp_path / "run", granite), device="cpu")
    n, _, heads = b.layers()
    assert (n, heads) == (2, 4)
    tf = {
        "kind": "teacher_forced",
        "texts": ["w1 w2 w3", "w4 w5"],
        "return": ["hidden", "logprobs"],
        "layers": [0, 1],
        "last_tokens": 2,
        "arm": "base",
    }
    gen = {"kind": "generate", "prompts": ["w1 w2"], "max_new_tokens": 4, "arm": "base"}
    for req in (tf, gen):
        clean = check_request(req, b, b.store, max_new_tokens=8)
        summary = b.run(clean, tmp_path / forward.RESULTS / secrets.token_hex(16))
        assert summary["kind"] == req["kind"]
    assert type(b._model).__name__ == "Granite4VisionForConditionalGeneration"
    assert LLM in b._params
