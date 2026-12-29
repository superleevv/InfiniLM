from .conftest import extract_text, image_to_data_url

EVAL_IMG_1 = "/data/workspace/gemma4_eval_package/assets/images/pikachu.jpg"
EVAL_IMG_2 = "/data/workspace/gemma4_eval_package/assets/images/highway.png"


def test_single_image_infer_and_vision_device(gemma4_llm, greedy_params):
    img_url = image_to_data_url(EVAL_IMG_1)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_url}},
                {"type": "text", "text": "Briefly describe this image."},
            ],
        }
    ]
    outputs = gemma4_llm.chat(messages, sampling_params=greedy_params, use_tqdm=False)
    text = extract_text(outputs[0]).strip()
    assert len(text) > 0

    proc = gemma4_llm.engine.processor
    assert proc._vision_tower is not None
    vision_dev = next(proc._vision_tower.parameters()).device
    assert vision_dev.type != "cpu", f"Vision tower fell back to CPU: {vision_dev}"


def test_multi_image_infer_no_crash(gemma4_llm, greedy_params):
    img1 = image_to_data_url(EVAL_IMG_1, color=(255, 200, 0))
    img2 = image_to_data_url(EVAL_IMG_2, color=(0, 120, 255))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img1}},
                {"type": "image_url", "image_url": {"url": img2}},
                {"type": "text", "text": "Compare these two images briefly."},
            ],
        }
    ]
    outputs = gemma4_llm.chat(messages, sampling_params=greedy_params, use_tqdm=False)
    text = extract_text(outputs[0]).strip()
    assert len(text) > 0


def test_text_only_no_regression_after_image(gemma4_llm, greedy_params):
    messages = [{"role": "user", "content": "2 + 2 = ? Answer with a single digit."}]
    outputs = gemma4_llm.chat(messages, sampling_params=greedy_params, use_tqdm=False)
    text = extract_text(outputs[0]).strip()
    assert "4" in text, f"Unexpected text regression output: {text!r}"
