import torch
from infinilm.modeling_utils import _remap_gemma4


def test_remap_gemma4_filters_multimodal_and_shared_kv_and_ties_lm_head():
    cfg = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 2,
            "tie_word_embeddings": True,
        },
    }
    dummy = torch.zeros(1)
    sd = {
        "model.language_model.embed_tokens.weight": dummy,
        "model.vision_tower.encoder.weight": dummy,
        "model.embed_vision.proj.weight": dummy,
        "model.audio_tower.encoder.weight": dummy,
        "model.embed_audio.proj.weight": dummy,
        "model.language_model.layers.0.self_attn.k_proj.weight": dummy,
        "model.language_model.layers.0.self_attn.v_proj.weight": dummy,
        "model.language_model.layers.2.self_attn.q_proj.weight": dummy,
        "model.language_model.layers.2.self_attn.k_proj.weight": dummy,
        "model.language_model.layers.2.self_attn.v_proj.weight": dummy,
        "model.language_model.layers.3.self_attn.k_norm.weight": dummy,
    }
    out = _remap_gemma4(sd, cfg)
    assert "lm_head.weight" in out
    assert out["lm_head.weight"] is dummy
    assert not any(
        k.startswith(
            (
                "model.vision_tower.",
                "model.embed_vision.",
                "model.audio_tower.",
                "model.embed_audio.",
            )
        )
        for k in out
    )
    # 非共享层保留 KV，共享层 (layer >= 2) 过滤 KV 权重但保留 q_proj
    assert "model.language_model.layers.0.self_attn.k_proj.weight" in out
    assert "model.language_model.layers.0.self_attn.v_proj.weight" in out
    assert "model.language_model.layers.2.self_attn.q_proj.weight" in out
    assert "model.language_model.layers.2.self_attn.k_proj.weight" not in out
    assert "model.language_model.layers.2.self_attn.v_proj.weight" not in out
    assert "model.language_model.layers.3.self_attn.k_norm.weight" not in out


def test_remap_gemma4_31b_no_shared_kv_no_ple_no_audio():
    cfg = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {
            "num_hidden_layers": 60,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "attention_k_eq_v": True,
            "tie_word_embeddings": True,
        },
    }
    dummy = torch.zeros(1)
    sd = {
        "model.language_model.embed_tokens.weight": dummy,
        "model.vision_tower.patch_embed.weight": dummy,
        "model.language_model.layers.0.self_attn.k_proj.weight": dummy,
        "model.language_model.layers.0.self_attn.v_proj.weight": dummy,
        "model.language_model.layers.5.self_attn.k_proj.weight": dummy,
        "model.language_model.layers.59.self_attn.k_proj.weight": dummy,
    }
    out = _remap_gemma4(sd, cfg)
    assert "lm_head.weight" in out
    assert "model.language_model.layers.0.self_attn.v_proj.weight" in out
    assert "model.language_model.layers.5.self_attn.k_proj.weight" in out
    assert "model.language_model.layers.59.self_attn.k_proj.weight" in out
    assert not any("per_layer" in k or "audio" in k or "vision_tower" in k for k in out)
