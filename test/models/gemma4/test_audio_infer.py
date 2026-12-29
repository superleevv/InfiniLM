import pytest

from .conftest import audio_to_data_url, extract_text

EVAL_AUDIO = "/data/workspace/gemma4_eval_package/assets/audio/Trump_WEF_2018_10s.mp3"


def test_single_audio_infer_and_audio_device(gemma4_llm, greedy_params):
    proc = gemma4_llm.engine.processor
    if not getattr(proc, "has_audio_config", False):
        pytest.skip("Model variant does not support audio (e.g., 31B)")

    audio_url = audio_to_data_url(EVAL_AUDIO)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": audio_url}},
                {"type": "text", "text": "Transcribe this audio briefly."},
            ],
        }
    ]
    outputs = gemma4_llm.chat(messages, sampling_params=greedy_params, use_tqdm=False)
    text = extract_text(outputs[0]).strip()
    assert len(text) > 0

    assert proc._audio_tower is not None
    audio_dev = next(proc._audio_tower.parameters()).device
    assert audio_dev.type != "cpu", f"Audio tower fell back to CPU: {audio_dev}"
