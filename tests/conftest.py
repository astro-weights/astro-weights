from typing import Any

import pytest


@pytest.fixture
def tiny_llama() -> Any:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return transformers.LlamaForCausalLM(config).eval()


@pytest.fixture
def input_ids() -> Any:
    torch = pytest.importorskip("torch")
    return torch.tensor([[1, 5, 9, 33, 100, 7, 64, 2]])


_QWEN_TEXT = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "max_position_embeddings": 64,
    "layer_types": ["linear_attention", "full_attention"],
}
_QWEN_VISION = {
    "depth": 1,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_heads": 2,
    "out_hidden_size": 32,
    "num_position_embeddings": 16,
}


@pytest.fixture
def tiny_qwen_text() -> Any:
    """Text-only Qwen3.5: layers at `model.layers.N`."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3_5TextConfig(**_QWEN_TEXT)
    return transformers.Qwen3_5ForCausalLM(config).eval()


@pytest.fixture
def tiny_qwen_vl() -> Any:
    """Multimodal Qwen3.5: layers at `model.language_model.layers.N`."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3_5Config(
        text_config=_QWEN_TEXT, vision_config=_QWEN_VISION
    )
    return transformers.Qwen3_5ForConditionalGeneration(config).eval()


@pytest.fixture
def tiny_gemma4() -> Any:
    """Gemma 4 text model, 4 layers; layers 2 and 3 reuse K/V (`num_kv_shared_layers`)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip(
            "transformers has no Gemma 4 (lowest supported version predates it)"
        )
    torch.manual_seed(0)
    config = transformers.Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention"] * 2,
        sliding_window=8,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=64,
        max_position_embeddings=64,
    )
    return transformers.Gemma4ForCausalLM(config).eval()


@pytest.fixture
def tiny_phi3() -> Any:
    """Phi-3: fused `self_attn.qkv_proj` [64, 32] and `mlp.gate_up_proj` [128, 32]."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Phi3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        original_max_position_embeddings=64,
        pad_token_id=0,
    )
    return transformers.Phi3ForCausalLM(config).eval()


@pytest.fixture
def tiny_qwen_moe() -> Any:
    """Text-only Qwen3.5 MoE: shared expert and linear-attention layers."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3_5MoeTextConfig(
        **{k: v for k, v in _QWEN_TEXT.items() if k != "intermediate_size"},
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=24,
    )
    return transformers.Qwen3_5MoeForCausalLM(config).eval()
