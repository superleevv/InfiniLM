import glob
import json
import os

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4AudioModel,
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
        with open(
            os.path.join(model_dir_path, "config.json"), "r", encoding="utf-8"
        ) as f:
            raw_cfg = json.load(f)
        self.image_token_id = int(raw_cfg.get("image_token_id", 258880))
        self.audio_token_id = int(raw_cfg.get("audio_token_id", 258881))
        self.has_audio_config = bool(raw_cfg.get("audio_config"))
        self.pad_token_id = int(raw_cfg.get("text_config", {}).get("pad_token_id", 0))
        dtype_name = raw_cfg.get("text_config", {}).get(
            "dtype", raw_cfg.get("dtype", "bfloat16")
        )
        self.pixel_values_dtype = getattr(torch, str(dtype_name), torch.bfloat16)

        self.processor = AutoProcessor.from_pretrained(model_dir_path)
        self.tokenizer = getattr(
            self.processor, "tokenizer", None
        ) or AutoTokenizer.from_pretrained(model_dir_path)

        # 懒加载视觉与音频编码器，纯文本请求零显存开销
        self._vision_tower = None
        self._embed_vision = None
        self._vision_pooling_kernel = None
        self._audio_tower = None
        self._embed_audio = None

    @staticmethod
    def _detect_vendor_device_type() -> str:
        if not torch.cuda.is_available():
            return "cpu"
        name = torch.cuda.get_device_name(0).lower()
        if "mars" in name:
            return "mars"
        if "metax" in name or "c500" in name or "c550" in name:
            return "metax"
        return "cuda"

    def _to_infinicore_tensor(self, tensor: torch.Tensor):
        if tensor.device.type != "cpu":
            tensor = tensor.detach().cpu().contiguous()
        return infinicore.from_torch(tensor)

    def _ensure_vision_loaded(self):
        if self._vision_tower is not None:
            return
        cfg = AutoConfig.from_pretrained(self.model_dir_path)
        vendor = self._detect_vendor_device_type()
        if vendor == "mars":
            cfg.vision_config._attn_implementation = "eager"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32 if vendor == "mars" else self.pixel_values_dtype
        self._vision_compute_dtype = dtype

        vision_tower = (
            Gemma4VisionModel(cfg.vision_config).to(device=device, dtype=dtype).eval()
        )
        embed_vision = (
            Gemma4MultimodalEmbedder(cfg.vision_config, cfg.text_config)
            .to(device=device, dtype=dtype)
            .eval()
        )

        vt_sd, ev_sd = {}, {}
        for sf_path in sorted(
            glob.glob(os.path.join(self.model_dir_path, "*.safetensors"))
        ):
            sd = load_file(sf_path, device="cpu")
            for k, v in sd.items():
                if k.startswith("model.vision_tower."):
                    vt_sd[k[len("model.vision_tower.") :]] = v
                elif k.startswith("model.embed_vision."):
                    ev_sd[k[len("model.embed_vision.") :]] = v
        vision_tower.load_state_dict(vt_sd, strict=True)
        embed_vision.load_state_dict(ev_sd, strict=True)

        self._vision_tower = vision_tower
        self._embed_vision = embed_vision
        self._vision_pooling_kernel = cfg.vision_config.pooling_kernel_size

    def _ensure_audio_loaded(self):
        if self._audio_tower is not None:
            return
        if not self.has_audio_config:
            raise ValueError(
                "This Gemma4 model does not have audio_config and does not support audio inputs."
            )
        cfg = AutoConfig.from_pretrained(self.model_dir_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = self.pixel_values_dtype

        audio_tower = (
            Gemma4AudioModel(cfg.audio_config).to(device=device, dtype=dtype).eval()
        )
        embed_audio = (
            Gemma4MultimodalEmbedder(cfg.audio_config, cfg.text_config)
            .to(device=device, dtype=dtype)
            .eval()
        )

        at_sd, ea_sd = {}, {}
        for sf_path in sorted(
            glob.glob(os.path.join(self.model_dir_path, "*.safetensors"))
        ):
            sd = load_file(sf_path, device="cpu")
            for k, v in sd.items():
                if k.startswith("model.audio_tower."):
                    at_sd[k[len("model.audio_tower.") :]] = v
                elif k.startswith("model.embed_audio."):
                    ea_sd[k[len("model.embed_audio.") :]] = v
        audio_tower.load_state_dict(at_sd, strict=True)
        embed_audio.load_state_dict(ea_sd, strict=True)

        self._audio_tower = audio_tower
        self._embed_audio = embed_audio

    @torch.no_grad()
    def _encode_images(
        self, pixel_values: torch.Tensor, image_position_ids: torch.Tensor
    ):
        self._ensure_vision_loaded()
        device = next(self._vision_tower.parameters()).device
        dtype = self.pixel_values_dtype

        compute_dtype = getattr(self, "_vision_compute_dtype", dtype)
        pv = pixel_values.to(device=device, dtype=compute_dtype)
        pos = image_position_ids.to(device=device)

        vision_outputs = self._vision_tower(pixel_values=pv, pixel_position_ids=pos)
        pooler_output = self._embed_vision(
            inputs_embeds=vision_outputs.last_hidden_state
        )

        output_length = pv.shape[-2] // (self._vision_pooling_kernel**2)
        k_squared = int((pos.shape[1] // output_length) ** 0.5) ** 2
        non_pad_mask = (pos != -1).all(dim=-1)
        split_sizes = (non_pad_mask.sum(dim=-1) // k_squared).tolist()
        embeds = [
            t.detach().to(device=device, dtype=dtype).contiguous()
            for t in torch.split(pooler_output, split_sizes)
        ]
        if device.type != "cpu":
            torch.cuda.synchronize(device)
        return embeds

    @torch.no_grad()
    def _encode_audios(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        expected_lengths: list[int],
    ):
        self._ensure_audio_loaded()
        device = next(self._audio_tower.parameters()).device
        dtype = self.pixel_values_dtype

        feats = input_features.to(device=device, dtype=dtype)
        mask = input_features_mask.to(device=device)

        audio_outputs = self._audio_tower(feats, mask)
        pooler_output = self._embed_audio(inputs_embeds=audio_outputs.last_hidden_state)

        # pooler_output shape: [batch_audios, max_audio_tokens, hidden_size]
        embeds = []
        for idx, exp_len in enumerate(expected_lengths):
            emb = pooler_output[idx, :exp_len, :]
            embeds.append(emb.detach().to(device=device, dtype=dtype).contiguous())
        if device.type != "cpu":
            torch.cuda.synchronize(device)
        return embeds

    @staticmethod
    def _find_token_spans(ids_list: list[int], target_id: int) -> list[list[int]]:
        bounds = []
        i, n = 0, len(ids_list)
        while i < n:
            if ids_list[i] == target_id:
                start = i
                while i < n and ids_list[i] == target_id:
                    i += 1
                bounds.append([start, i])
            else:
                i += 1
        return bounds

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
        if videos:
            raise NotImplementedError("Gemma4Processor does not support video inputs")
        if not images and not audios:
            return self.tokenizer(
                prompt, return_tensors=return_tensors, add_special_tokens=False
            )

        proc_kwargs = {
            "text": prompt,
            "return_tensors": return_tensors or "pt",
            **kwargs,
        }
        if images:
            proc_kwargs["images"] = images
        if audios:
            proc_kwargs["audio"] = audios

        result = self.processor(**proc_kwargs)
        input_ids = result["input_ids"]
        ids_1d = input_ids[0] if input_ids.ndim == 2 else input_ids
        ids_list = ids_1d.tolist()

        mm_items = []  # list of (bound, embed_tensor)

        if images:
            img_bounds = self._find_token_spans(ids_list, self.image_token_id)
            img_embeds = self._encode_images(
                result.pop("pixel_values"), result.pop("image_position_ids")
            )
            if len(img_embeds) != len(img_bounds):
                raise RuntimeError(
                    f"Gemma4 image count mismatch: embeds={len(img_embeds)} vs bounds={len(img_bounds)}"
                )
            for idx, (emb, (s, e)) in enumerate(zip(img_embeds, img_bounds)):
                if emb.shape[0] != (e - s):
                    raise RuntimeError(
                        f"Gemma4 image[{idx}] token mismatch: embeds={emb.shape[0]} vs span={e - s}"
                    )
                mm_items.append(([s, e], emb))

        if audios:
            aud_bounds = self._find_token_spans(ids_list, self.audio_token_id)
            expected_lens = [e - s for s, e in aud_bounds]
            aud_embeds = self._encode_audios(
                result.pop("input_features"),
                result.pop("input_features_mask"),
                expected_lens,
            )
            if len(aud_embeds) != len(aud_bounds):
                raise RuntimeError(
                    f"Gemma4 audio count mismatch: embeds={len(aud_embeds)} vs bounds={len(aud_bounds)}"
                )
            for idx, (emb, (s, e)) in enumerate(zip(aud_embeds, aud_bounds)):
                if emb.shape[0] != (e - s):
                    raise RuntimeError(
                        f"Gemma4 audio[{idx}] token mismatch: embeds={emb.shape[0]} vs span={e - s}"
                    )
                mm_items.append(([s, e], emb))

        # 按 token 起始位置排序，保证图文音混排注入顺序确定
        mm_items.sort(key=lambda x: x[0][0])
        bounds = [b for b, _ in mm_items]
        embeds_list = [e for _, e in mm_items]

        # 将 image_token_id / audio_token_id 替换为 pad_token_id，确保 C++ 侧 embed_tokens 和 PLE 与 HF 一致
        mm_token_ids = {self.image_token_id, self.audio_token_id}
        masked_ids = [self.pad_token_id if t in mm_token_ids else t for t in ids_list]
        result["input_ids"] = torch.tensor([masked_ids], dtype=ids_1d.dtype)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        result["gemma4_image_embeds"] = embeds_list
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
                        elif t == "audio_url":
                            new_content.append({"type": "audio"})
                        elif t == "text":
                            new_content.append(
                                {"type": "text", "text": item.get("text", "")}
                            )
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
                    raise RuntimeError(
                        "Gemma4 cannot partially cache a multimodal span"
                    )
                pixel_values.append(self._to_infinicore_tensor(img_emb))
                bounds.append(infinicore.from_torch(bound - num_cached))
                request_ids.append(request_id)

        if pixel_values:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["image_bound"] = bounds
            model_inputs["image_req_ids"] = request_ids
