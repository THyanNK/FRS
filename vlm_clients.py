from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol


@dataclass
class VLMAction:
    reasoning: str
    fine: bool
    coords: list[int]
    motion_amount: str
    raw_text: str
    raw_json: dict[str, Any]

    def normalized_coords(self) -> list[int]:
        if self.fine:
            return [0, 0, 0]
        return [max(-1, min(1, int(v))) for v in self.coords]

    def motion_scale_key(self) -> str:
        return "less" if str(self.motion_amount).lower().strip() == "less" else "more"


class VLMClient(Protocol):
    def infer_action(self, *, task_language: str, image_path: Optional[str] = None) -> VLMAction:
        ...


def build_vlm_prompt(task_language: str) -> str:
    return f"""You are an expert giving commands to a robot gripper from a third-person view.
Focus on the gripper, not the base of the arm. The task is:

{task_language}

Return only one JSON object with these fields:
- "reasoning": brief one-sentence embodied reasoning.
- "fine": boolean. Use true if fine manipulation is needed now, e.g. grasping, placing, pushing, pulling, rotating, or small vertical adjustment.
- "coords": [x, y, z], each one of -1, 0, 1. If fine is true, use [0, 0, 0].
- "motion_amount": "less" or "more".

Coordinate convention:
x = farther from camera (-1) / none (0) / closer to camera (+1)
y = image left (-1) / none (0) / image right (+1)
z = world down (-1) / none (0) / world up (+1)

Prefer fine=true when close to grasping or placing an object. Use motion only for larger spatial adjustments.
"""


def parse_vlm_action(text: str) -> VLMAction:
    payload = _extract_json_object(text)
    reasoning = str(payload.get("reasoning", "")).strip()
    fine = bool(payload.get("fine", False))
    coords = payload.get("coords", [0, 0, 0])
    if not isinstance(coords, list) or len(coords) != 3:
        coords = [0, 0, 0]
    motion_amount = str(payload.get("motion_amount", "less")).strip().lower()
    if motion_amount not in {"less", "more"}:
        motion_amount = "less"
    return VLMAction(
        reasoning=reasoning,
        fine=fine,
        coords=[max(-1, min(1, int(float(v)))) for v in coords],
        motion_amount=motion_amount,
        raw_text=text,
        raw_json=payload,
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM output: {text[:500]}")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("VLM JSON output is not an object")
    return parsed


def encode_image_data_url(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


class ExternalAPIClient:
    """OpenAI-compatible external VLM API client."""

    def __init__(
        self,
        *,
        api_url: str,
        model: str,
        api_key_env: str,
        timeout_s: int = 60,
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        use_response_format: bool = True,
    ):
        self.api_url = api_url
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.use_response_format = use_response_format

    def infer_action(self, *, task_language: str, image_path: Optional[str] = None) -> VLMAction:
        import requests

        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"Missing API key env var {self.api_key_env}. "
                "Set it before using provider=external_api."
            )
        content: list[dict[str, Any]] = [{"type": "text", "text": build_vlm_prompt(task_language)}]
        if image_path:
            content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_new_tokens,
        }
        if self.use_response_format:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return parse_vlm_action(text)


class LocalQwen3VLClient:
    """Local Qwen3-VL style client using transformers and qwen-vl-utils."""

    def __init__(
        self,
        *,
        model_path: str,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        temperature: float = 0.0,
        max_new_tokens: int = 256,
    ):
        self.model_path = model_path
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoModel
        except ImportError:
            try:
                from transformers import AutoModelForVision2Seq as AutoModel
            except ImportError:
                from transformers import AutoModelForCausalLM as AutoModel

        dtype: Any
        if self.torch_dtype == "auto":
            dtype = "auto"
        elif self.torch_dtype in {"float16", "fp16"}:
            dtype = torch.float16
        elif self.torch_dtype in {"bfloat16", "bf16"}:
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        self._processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )
        self._model.eval()

    def infer_action(self, *, task_language: str, image_path: Optional[str] = None) -> VLMAction:
        self._load()
        assert self._model is not None
        assert self._processor is not None

        import torch

        content: list[dict[str, Any]] = []
        if image_path:
            content.append({"type": "image", "image": str(image_path)})
        content.append({"type": "text", "text": build_vlm_prompt(task_language)})
        messages = [{"role": "user", "content": content}]

        try:
            from qwen_vl_utils import process_vision_info

            text = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except Exception:
            text = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._processor(text=[text], padding=True, return_tensors="pt")

        inputs = {k: v.to(self._model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        do_sample = self.temperature > 0
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            generate_kwargs["temperature"] = self.temperature
        with torch.no_grad():
            generated = self._model.generate(**inputs, **generate_kwargs)
        input_len = inputs["input_ids"].shape[-1]
        new_tokens = generated[:, input_len:]
        text_out = self._processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return parse_vlm_action(text_out)


def build_vlm_client(cfg: dict[str, Any]) -> VLMClient:
    provider = cfg.get("provider", "external_api")
    max_new_tokens = int(cfg.get("max_new_tokens", 256))
    temperature = float(cfg.get("temperature", 0.0))
    if provider == "external_api":
        api_cfg = cfg.get("external_api", {})
        return ExternalAPIClient(
            api_url=api_cfg["api_url"],
            model=api_cfg["model"],
            api_key_env=api_cfg.get("api_key_env", "OPENAI_API_KEY"),
            timeout_s=int(api_cfg.get("timeout_s", 60)),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            use_response_format=bool(api_cfg.get("use_response_format", True)),
        )
    if provider == "local_qwen3_vl":
        local_cfg = cfg.get("local_qwen3_vl", {})
        return LocalQwen3VLClient(
            model_path=local_cfg["model_path"],
            device_map=local_cfg.get("device_map", "auto"),
            torch_dtype=local_cfg.get("torch_dtype", "auto"),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unknown VLM provider: {provider}")
