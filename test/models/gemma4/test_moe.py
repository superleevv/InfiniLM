import json
import os

import pytest
from infinilm.llm.llm import LLM, SamplingParams

from .conftest import extract_text, resolve_test_device

DEFAULT_MOE_MODEL = "/data/models/google/gemma-4-26B-A4B-it"


def _resolve_moe_model_path() -> str:
    return os.environ.get("GEMMA4_MOE_MODEL_PATH", DEFAULT_MOE_MODEL)


def test_moe_config_and_no_ple_or_audio():
    model_dir = _resolve_moe_model_path()
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(cfg_path):
        pytest.skip(f"26B-A4B config not found at {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    assert cfg.get("model_type") == "gemma4"
    tcfg = cfg.get("text_config", cfg)
    assert tcfg.get("enable_moe_block") is True
    assert tcfg.get("num_experts") == 128
    assert tcfg.get("top_k_experts") == 8
    assert (
        tcfg.get("moe_intermediate_size", tcfg.get("expert_intermediate_size")) == 704
    )
    assert tcfg.get("hidden_size_per_layer_input", 0) == 0
    assert "audio_config" not in cfg or cfg["audio_config"] is None


def test_moe_checkpoint_keys_present_and_separated_from_dense():
    model_dir = _resolve_moe_model_path()
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        pytest.skip(f"26B-A4B safetensors index not found at {idx_path}")

    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f).get("weight_map", {})

    required_layer0 = [
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.layers.0.router.proj.weight",
        "model.language_model.layers.0.router.scale",
        "model.language_model.layers.0.router.per_expert_scale",
        "model.language_model.layers.0.experts.gate_up_proj",
        "model.language_model.layers.0.experts.down_proj",
        "model.language_model.layers.0.pre_feedforward_layernorm_2.weight",
        "model.language_model.layers.0.post_feedforward_layernorm_1.weight",
        "model.language_model.layers.0.post_feedforward_layernorm_2.weight",
    ]
    for key in required_layer0:
        assert key in weight_map, f"Missing MoE checkpoint key: {key}"

    ple_keys = [k for k in weight_map if "per_layer" in k]
    assert not ple_keys, f"26B-A4B should not contain PLE keys: {ple_keys[:5]}"


@pytest.mark.skipif(
    os.environ.get("GEMMA4_RUN_MOE_LIVE", "0") != "1",
    reason="Set GEMMA4_RUN_MOE_LIVE=1 to run live TP=2 26B-A4B MoE inference test",
)
def test_moe_live_infer_and_device_residency():
    dev = resolve_test_device()
    assert dev != "cpu", "26B-A4B MoE must run on accelerator, not CPU"
    model_dir = _resolve_moe_model_path()
    tp = int(os.environ.get("GEMMA4_MOE_TP", "2"))

    llm = LLM(
        model_path=model_dir,
        device=dev,
        tp=tp,
        enable_paged_attn=True,
        num_blocks=128,
        block_size=32,
    )
    params = SamplingParams(temperature=0.0, max_tokens=16)
    outputs = llm.chat(
        [{"role": "user", "content": "只输出一个数字：2 的 10 次方等于多少？"}],
        sampling_params=params,
        use_tqdm=False,
    )
    text = extract_text(outputs[0]).strip()
    assert "1024" in text, f"Unexpected 26B-A4B MoE output: {text!r}"
