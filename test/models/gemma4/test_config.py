import json
import os

import pytest
from infinilm.processors.gemma4_processor import Gemma4Processor


def _make_gemma4_config(variant: str) -> dict:
    if variant == "e2b":
        layer_types = [
            "full_attention" if (i + 1) % 5 == 0 else "sliding_attention"
            for i in range(35)
        ]
        return {
            "model_type": "gemma4",
            "image_token_id": 258880,
            "audio_token_id": 258881,
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 1024},
            "vision_config": {"model_type": "gemma4_vision", "pooling_kernel_size": 3},
            "text_config": {
                "num_hidden_layers": 35,
                "hidden_size": 1536,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 512,
                "hidden_size_per_layer_input": 256,
                "num_kv_shared_layers": 20,
                "attention_k_eq_v": False,
                "max_position_embeddings": 131072,
                "layer_types": layer_types,
            },
        }
    if variant == "e4b":
        layer_types = [
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
            for i in range(42)
        ]
        return {
            "model_type": "gemma4",
            "image_token_id": 258880,
            "audio_token_id": 258881,
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 1024},
            "vision_config": {"model_type": "gemma4_vision", "pooling_kernel_size": 3},
            "text_config": {
                "num_hidden_layers": 42,
                "hidden_size": 2560,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 512,
                "hidden_size_per_layer_input": 256,
                "num_kv_shared_layers": 18,
                "attention_k_eq_v": False,
                "max_position_embeddings": 131072,
                "layer_types": layer_types,
            },
        }
    if variant == "31b":
        layer_types = [
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
            for i in range(60)
        ]
        return {
            "model_type": "gemma4",
            "image_token_id": 258880,
            "vision_config": {"model_type": "gemma4_vision", "pooling_kernel_size": 3},
            "text_config": {
                "num_hidden_layers": 60,
                "hidden_size": 5376,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "hidden_size_per_layer_input": 0,
                "num_kv_shared_layers": 0,
                "attention_k_eq_v": True,
                "max_position_embeddings": 262144,
                "layer_types": layer_types,
            },
        }
    raise ValueError(variant)


@pytest.mark.parametrize(
    "variant,layers,hidden,q_heads,kv_heads,sw,has_ple,has_audio,max_pos",
    [
        ("e2b", 35, 1536, 8, 1, 512, True, True, 131072),
        ("e4b", 42, 2560, 8, 2, 512, True, True, 131072),
        ("31b", 60, 5376, 32, 16, 1024, False, False, 262144),
    ],
)
def test_gemma4_family_config_specs(
    variant, layers, hidden, q_heads, kv_heads, sw, has_ple, has_audio, max_pos
):
    cfg = _make_gemma4_config(variant)
    tc = cfg["text_config"]
    assert cfg["model_type"] == "gemma4"
    assert tc["num_hidden_layers"] == layers
    assert tc["hidden_size"] == hidden
    assert tc["num_attention_heads"] == q_heads
    assert tc["num_key_value_heads"] == kv_heads
    assert tc["sliding_window"] == sw
    assert (tc["hidden_size_per_layer_input"] > 0) == has_ple
    assert bool(cfg.get("audio_config")) == has_audio
    assert tc["max_position_embeddings"] == max_pos
    assert len(tc["layer_types"]) == layers
    assert (
        "sliding_attention" in tc["layer_types"]
        and "full_attention" in tc["layer_types"]
    )


def test_31b_rejects_audio_tower_load():
    proc = object.__new__(Gemma4Processor)
    proc._audio_tower = None
    proc.has_audio_config = False
    with pytest.raises(ValueError, match="does not have audio_config"):
        proc._ensure_audio_loaded()


def test_local_e2b_config_if_present():
    cfg_path = "/data/models/google/gemma-4-E2B-it/config.json"
    if not os.path.exists(cfg_path):
        pytest.skip("Local E2B config not present")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["model_type"] == "gemma4"
    assert cfg["text_config"]["num_hidden_layers"] == 35
    assert cfg["text_config"]["hidden_size_per_layer_input"] > 0
    assert bool(cfg.get("audio_config"))
