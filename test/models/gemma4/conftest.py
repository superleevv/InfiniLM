import base64
import io
import math
import os
import struct
import wave

import pytest
import torch
from PIL import Image

from infinilm.llm.llm import LLM, SamplingParams


def resolve_test_device() -> str:
    env_dev = os.environ.get("GEMMA4_TEST_DEVICE")
    if env_dev:
        return env_dev
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0).lower()
        if "mars" in name:
            return "mars"
        if "metax" in name or "c500" in name or "c550" in name:
            return "metax"
        return "cuda"
    return "cpu"


def extract_text(output) -> str:
    if hasattr(output, "outputs") and output.outputs:
        return output.outputs[0].text
    if hasattr(output, "generated_text"):
        return output.generated_text
    return str(output)


def image_to_data_url(path: str | None = None, color=(255, 200, 0)) -> str:
    if path and os.path.exists(path):
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else (ext or "png")
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/{mime};base64,{b64}"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def audio_to_data_url(path: str | None = None) -> str:
    if path and os.path.exists(path):
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        mime = "mpeg" if ext == "mp3" else (ext or "wav")
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:audio/{mime};base64,{b64}"
    buf = io.BytesIO()
    sr = 16000
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(sr):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


@pytest.fixture(scope="session")
def gemma4_model_path() -> str:
    path = os.environ.get("GEMMA4_MODEL_PATH", "/data/models/google/gemma-4-E2B-it")
    if not os.path.isdir(path):
        pytest.skip(f"Gemma 4 model directory not found: {path}")
    return path


@pytest.fixture(scope="session")
def gemma4_device() -> str:
    dev = resolve_test_device()
    if dev == "cpu":
        pytest.skip("No accelerator device available for Gemma 4 inference tests")
    return dev


@pytest.fixture(scope="session")
def gemma4_llm(gemma4_model_path, gemma4_device):
    llm = LLM(
        model_path=gemma4_model_path,
        device=gemma4_device,
        dtype="bfloat16",
        cache_type="paged",
        attn_backend="flash-attn",
        num_blocks=128,
        block_size=256,
        max_batch_size=4,
    )
    return llm


@pytest.fixture(scope="session")
def greedy_params():
    return SamplingParams(max_tokens=32, temperature=0.0, top_k=1)
