import glob
import json
import os

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4MultimodalEmbedder,
    Gemma4VisionModel,
)
from typing_extensions import override

from .. import _core as infinicore
from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


class Gemma4Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        self.model_dir_path = model_dir_path
        with open(os.path.join(model_dir_path, "config.json"), "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        self.image_token_id = int(raw_cfg.get("image_token_id", 258880))
        self.pad_token_id = int(raw_cfg.get("text_config", {}).get("pad_token_id", 0))
        dtype_name = raw_cfg.get("text_config", {}).get("dtype", raw_cfg.get("dtype", "bfloat16"))
        self.pixel_values_dtype = getattr(torch, str(dtype_name), torch.bfloat16)

        self.processor = AutoProcessor.from_pretrained(model_dir_path)
        self.tokenizer = getattr(self.processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
            model_dir_path
        )

        # 懒加载视觉编码器，纯文本请求零显存开销
        self._vision_tower = None
        self._embed_vision = None
        self._vision_pooling_kernel = None

    def _ensure_vision_loaded(self):
        if self._vision_tower is not None:
            return
        cfg = AutoConfig.from_pretrained(self.model_dir_path)
        cfg.vision_config._attn_implementation = "eager"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32

        vision_tower = Gemma4VisionModel(cfg.vision_config).to(device=device, dtype=dtype).eval()
        embed_vision = (
            Gemma4MultimodalEmbedder(cfg.vision_config, cfg.text_config)
            .to(device=device, dtype=dtype)
            .eval()
        )

        # 仅从 safetensors 加载 vision_tower 和 embed_vision 权重
        vt_sd, ev_sd = {}, {}
        for sf_path in sorted(glob.glob(os.path.join(self.model_dir_path, "*.safetensors"))):
            sd = load_file(sf_path, device="cpu")
            for k, v in sd.items():
                if k.startswith("model.vision_tower."):
                    vt_sd[k[len("model.vision_tower."):]] = v
                elif k.startswith("model.embed_vision."):
                    ev_sd[k[len("model.embed_vision."):]] = v
        vision_tower.load_state_dict(vt_sd, strict=True)
        embed_vision.load_state_dict(ev_sd, strict=True)

        self._vision_tower = vision_tower
        self._embed_vision = embed_vision
        self._vision_pooling_kernel = cfg.vision_config.pooling_kernel_size

    @torch.no_grad()
    def _encode_images(self, pixel_values: torch.Tensor, image_position_ids: torch.Tensor):
        self._ensure_vision_loaded()
        device = next(self._vision_tower.parameters()).device
        dtype = self.pixel_values_dtype

        pv = pixel_values.to(device=device, dtype=torch.float32)
        pos = image_position_ids.to(device=device)

        vision_outputs = self._vision_tower(pixel_values=pv, pixel_position_ids=pos)
        pooler_output = self._embed_vision(inputs_embeds=vision_outputs.last_hidden_state)

        output_length = pv.shape[-2] // (self._vision_pooling_kernel ** 2)
        k_squared = int((pos.shape[1] // output_length) ** 0.5) ** 2
        non_pad_mask = (pos != -1).all(dim=-1)
        split_sizes = (non_pad_mask.sum(dim=-1) // k_squared).tolist()
        # 返回 CPU contiguous tensor 列表，供 infinicore.from_torch 使用
        return [t.detach().to("cpu", dtype=dtype).contiguous() for t in torch.split(pooler_output, split_sizes)]

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        **kwargs,
    ) -> dict:
        if videos or audios:
            raise NotImplementedError("Gemma4Processor currently supports text and image inputs")
        if not images:
            return self.tokenizer(prompt, return_tensors=return_tensors, add_special_tokens=False)

        result = self.processor(
            text=prompt,
            images=images,
            return_tensors=return_tensors or "pt",
            **kwargs,
        )
        input_ids = result["input_ids"]
        ids_1d = input_ids[0] if input_ids.ndim == 2 else input_ids
        ids_list = ids_1d.tolist()

        # 找出所有连续 image_token_id 区间 [start, end)
        bounds = []
        i, n = 0, len(ids_list)
        while i < n:
            if ids_list[i] == self.image_token_id:
                start = i
                while i < n and ids_list[i] == self.image_token_id:
                    i += 1
                bounds.append([start, i])
            else:
                i += 1

        # 计算图像特征
        image_embeds_list = self._encode_images(
            result.pop("pixel_values"), result.pop("image_position_ids")
        )
        if len(image_embeds_list) != len(bounds):
            raise RuntimeError(
                f"Gemma4 image count mismatch: embeds={len(image_embeds_list)} vs bounds={len(bounds)}"
            )
        for idx, (emb, (s, e)) in enumerate(zip(image_embeds_list, bounds)):
            if emb.shape[0] != (e - s):
                raise RuntimeError(
                    f"Gemma4 image[{idx}] token mismatch: embeds={emb.shape[0]} vs span={e - s}"
                )

        # 将 image_token_id 替换为 pad_token_id，确保 C++ 侧 embed_tokens 和 PLE 与 HF 100% 一致
        masked_ids = [self.pad_token_id if t == self.image_token_id else t for t in ids_list]
        result["input_ids"] = torch.tensor([masked_ids], dtype=ids_1d.dtype)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        result["gemma4_image_embeds"] = image_embeds_list
        result["image_bound"] = torch.tensor(bounds, dtype=torch.int64)
        return result

    @override
    def apply_chat_template(self, conversation, **kwargs):
        normalized = []
        for msg in conversation:
            content = msg.get("content")
            if isinstance(content, list):
                new_content = []
                for item in content:
                    if isinstance(item, dict):
                        t = item.get("type")
                        if t == "image_url":
                            new_content.append({"type": "image"})
                        elif t == "text":
                            new_content.append({"type": "text", "text": item.get("text", "")})
                        else:
                            new_content.append(item)
                    else:
                        new_content.append({"type": "text", "text": str(item)})
                normalized.append({**msg, "content": new_content})
            else:
                normalized.append(msg)
        kwargs.setdefault("tokenize", False)
        return self.processor.apply_chat_template(normalized, **kwargs)

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        model_inputs = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        if isinstance(scheduler_output, SchedulerOutput):
            self._append_multimodal_inputs(model_inputs, scheduler_output)
        return model_inputs

    def _append_multimodal_inputs(
        self, model_inputs: dict, scheduler_output: SchedulerOutput
    ) -> None:
        if not scheduler_output.is_prefill:
            return
        pixel_values = []
        bounds = []
        request_ids = []

        for request_id, request in enumerate(scheduler_output.scheduled_requests):
            processed = request.processed_inputs
            if processed is None or "gemma4_image_embeds" not in processed:
                continue
            image_embeds_list = processed["gemma4_image_embeds"]
            image_bounds = torch.as_tensor(processed["image_bound"], dtype=torch.int64)
            num_cached = request.num_local_cached_tokens

            for img_emb, bound in zip(image_embeds_list, image_bounds):
                if int(bound[1]) <= num_cached:
                    continue
                if int(bound[0]) < num_cached:
                    raise RuntimeError("Gemma4 cannot partially cache an image span")
                pixel_values.append(infinicore.from_torch(img_emb))
                bounds.append(infinicore.from_torch(bound - num_cached))
                request_ids.append(request_id)

        if pixel_values:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["image_bound"] = bounds
            model_inputs["image_req_ids"] = request_ids
