from .conftest import extract_text


def test_text_only_greedy_and_device_residency(
    gemma4_llm, gemma4_device, greedy_params
):
    assert gemma4_device != "cpu", "Text backbone must run on accelerator, not CPU"

    messages = [
        {
            "role": "user",
            "content": "What is the capital of France? Answer in one word.",
        }
    ]
    outputs = gemma4_llm.chat(messages, sampling_params=greedy_params, use_tqdm=False)
    assert len(outputs) == 1
    text = extract_text(outputs[0]).strip()
    assert len(text) > 0
    assert "paris" in text.lower(), f"Unexpected text output: {text!r}"
