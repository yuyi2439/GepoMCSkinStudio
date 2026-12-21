"""Resident inference engine wrapping upstream Gepo-MCSkin-Pixel-EDM."""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import StudioConfig
from .hardware import HardwareRecommendation, probe_hardware
from .vendor_manager import ensure_vendor_on_sys_path


PROMPT_GUIDE_TEXT = """请把我接下来的角色描述，改写成适合 Gepo-MCSkin-Pixel-EDM（Minecraft 64×64 RGBA 皮肤像素扩散模型）的英文提示词。

只输出一行英文，用英文逗号分隔标签/短语，不要解释、不要引号、不要 Markdown。

必须遵守的项目规则：
1. 固定开头：`Minecraft skin, steve model,`（标准 4px 粗手臂）或 `Minecraft skin, alex model,`（3px 细手臂）。
2. 使用冻结的 CLIP ViT-L/14 文本编码器，总长度严格控制在 77 tokens 以内（建议 35–65 个词，短语紧凑清晰）。
3. 依次描述可见事实：角色/性别外观、发色与发型、瞳色、肤色、上衣/外套与颜色花纹、裤子/裙子、鞋靴、配饰、整体风格。
4. 重要：如果希望模型绘制第二层立体装饰（帽子、刘海/头发、头盔、外套、袖子、护甲、耳朵、角等），必须在末尾显式加上对应的 overlay 标签，例如：`head overlay, body overlay, arm overlay, leg overlay, hair overlay`（按需选用）。

示例：
Minecraft skin, alex model, female, witch, dark purple hair, long wavy hair, green eyes, pale skin, black dress with purple trim, black leggings, dark brown boots, pointed hat, fantasy, gothic, arm overlay, leg overlay, hair overlay, dress overlay

我的角色描述：
"""


ProgressCallback = Callable[[int, int, float], None]
StatusCallback = Callable[[str, str], None]


def load_presets(vendor_dir: Path, limit: int = 16) -> list[dict[str, str]]:
    """Read upstream evaluation prompts as quick-fill presets."""
    prompt_file = Path(vendor_dir) / "trainer" / "prompts" / "evaluation_prompts.jsonl"
    if not prompt_file.is_file():
        return []

    presets: list[dict[str, str]] = []
    for index, line in enumerate(prompt_file.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        model_type = str(row.get("model_type", "steve")).strip().lower()
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        # Build a concise human-readable label from the prompt tags.
        parts = [p.strip() for p in text.split(",") if p.strip()]
        label_parts = [
            p
            for p in parts
            if p.lower() not in {"minecraft skin", "steve model", "alex model"}
            and "overlay" not in p.lower()
        ][:4]
        label = " · ".join(label_parts) if label_parts else f"Preset {index + 1}"
        presets.append(
            {
                "id": f"preset-{index:02d}",
                "label": label,
                "model_type": model_type if model_type in ("alex", "steve") else "steve",
                "prompt": text,
            }
        )
        if len(presets) >= limit:
            break
    return presets


def _slugify(text: str, max_len: int = 32) -> str:
    lowered = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    lowered = re.sub(r"^(minecraft-skin-)?(steve-model-|alex-model-)?", "", lowered)
    return (lowered[:max_len].strip("-")) or "skin"


def _resolve_torch_dtype(dtype_name: str, torch_mod: Any) -> Any:
    mapping = {
        "bf16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "fp32": torch_mod.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported resolved dtype: {dtype_name!r}")
    return mapping[dtype_name]


@dataclass
class GenerateRequest:
    prompt: str
    model_type: str = "steve"
    seed: int = 0
    steps: int = 40
    guidance_scale: float = 5.0
    num_images: int = 1


class SkinStudioEngine:
    """Thread-safe resident wrapper around Gepo-MCSkin-Pixel-EDM."""

    def __init__(self, config: StudioConfig):
        self.config = config
        self._lock = threading.Lock()
        self._loaded = False
        self._hardware: HardwareRecommendation | None = None
        self._device: Any = None
        self._dtype: Any = None
        self._text_encoder_device: Any = None
        self._training_config: dict[str, Any] | None = None
        self._tokenizer: Any = None
        self._text_encoder: Any = None
        self._unet: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def hardware_info(self) -> HardwareRecommendation:
        if self._hardware is None:
            self._hardware = probe_hardware(
                device=self.config.device,
                dtype=self.config.dtype,
                text_encoder_device=self.config.text_encoder_device,
            )
        return self._hardware

    def load(self, on_status: StatusCallback | None = None) -> None:
        """Load CLIP text encoder and U-Net once and keep them resident."""
        with self._lock:
            if self._loaded:
                return
            self._load_unlocked(on_status=on_status)

    def _load_unlocked(self, on_status: StatusCallback | None = None) -> None:
        os.environ.setdefault("HF_HOME", str(self.config.hf_home))
        if self.config.offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        ensure_vendor_on_sys_path(self.config.vendor_dir)

        if on_status:
            on_status("loading", "正在探测硬件并加载依赖…")

        import torch
        from diffusers import UNet2DConditionModel
        from transformers import AutoTokenizer, CLIPTextModel
        from mcskin_diffusion.config import load_config

        rec = probe_hardware(
            device=self.config.device,
            dtype=self.config.dtype,
            text_encoder_device=self.config.text_encoder_device,
        )
        self._hardware = rec
        self._device = torch.device(rec.device)
        self._dtype = _resolve_torch_dtype(rec.dtype, torch)
        self._text_encoder_device = torch.device(rec.text_encoder_device)
        text_encoder_dtype = (
            torch.float32 if self._text_encoder_device.type == "cpu" else self._dtype
        )

        train_cfg_path = self.config.model_dir / "training_config.yaml"
        if not train_cfg_path.is_file():
            raise FileNotFoundError(
                f"training_config.yaml not found in {self.config.model_dir}. "
                "See AI_SETUP_AND_TUNING.md to download model weights."
            )
        train_cfg = load_config(train_cfg_path)
        self._training_config = train_cfg

        text_name = train_cfg["text_encoder"]["pretrained_model_name_or_path"]
        text_revision = train_cfg["text_encoder"].get("revision")
        text_revision = str(text_revision) if text_revision is not None else None
        tokenizer_source = self.config.model_dir / "tokenizer"

        if on_status:
            on_status("loading", f"正在加载 CLIP 文本编码器 ({self._text_encoder_device})…")
        self._tokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_source)
            if tokenizer_source.is_dir()
            else AutoTokenizer.from_pretrained(text_name, revision=text_revision)
        )
        self._text_encoder = (
            CLIPTextModel.from_pretrained(
                text_name, revision=text_revision, torch_dtype=text_encoder_dtype
            )
            .to(self._text_encoder_device)
            .eval()
        )

        if on_status:
            on_status("loading", f"正在加载 Gepo U-Net ({self._device}, {rec.dtype})…")
        self._unet = (
            UNet2DConditionModel.from_pretrained(
                self.config.model_dir / "ema_unet", torch_dtype=self._dtype
            )
            .to(self._device)
            .eval()
        )
        self._loaded = True

    def _encode(self, texts: list[str]) -> tuple[Any, Any]:
        assert self._training_config is not None
        tokens = self._tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=int(self._training_config["text_encoder"]["max_length"]),
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self._text_encoder_device)
        attention_mask = tokens["attention_mask"].to(self._text_encoder_device)
        hidden = self._text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        return (
            hidden.to(device=self._device, dtype=self._dtype),
            attention_mask.to(device=self._device),
        )

    def generate(
        self,
        request: GenerateRequest,
        *,
        on_status: StatusCallback | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Generate 1..4 skins with combined CFG forward and per-step callbacks."""
        model_type = request.model_type.strip().lower()
        if model_type not in ("alex", "steve"):
            raise ValueError(f"model_type must be 'alex' or 'steve', got {request.model_type!r}")
        if not (1 <= request.num_images <= 4):
            raise ValueError("num_images must be between 1 and 4")
        if not (1 <= request.steps <= 100):
            raise ValueError("steps must be between 1 and 100")

        with self._lock:
            if not self._loaded:
                self._load_unlocked(on_status=on_status)

            import torch
            from mcskin_diffusion.edm import denoise
            from mcskin_diffusion.images import tensor_to_image
            from mcskin_diffusion.inference import format_training_prompt
            from mcskin_diffusion.sampling import karras_sigmas
            from mcskin_diffusion.uv import (
                MODEL_TYPE_TO_ID,
                apply_minecraft_constraints,
                spatial_condition,
                structural_metrics,
            )

            assert self._training_config is not None
            assert self._hardware is not None

            formatted_prompt = format_training_prompt(request.prompt, model_type)
            start_time = time.perf_counter()

            if on_status:
                on_status("encoding", "正在编码提示词…")

            batch_size = request.num_images
            with torch.no_grad():
                cond_hidden, cond_mask = self._encode([formatted_prompt])
                uncond_hidden, uncond_mask = self._encode([""])
                if batch_size > 1:
                    cond_hidden = cond_hidden.expand(batch_size, -1, -1)
                    cond_mask = cond_mask.expand(batch_size, -1)
                    uncond_hidden = uncond_hidden.expand(batch_size, -1, -1)
                    uncond_mask = uncond_mask.expand(batch_size, -1)

                spatial = (
                    spatial_condition(model_type)
                    .unsqueeze(0)
                    .to(self._device)
                    .expand(batch_size, -1, -1, -1)
                )
                class_labels = torch.full(
                    (batch_size,),
                    MODEL_TYPE_TO_ID[model_type],
                    device=self._device,
                    dtype=torch.long,
                )
                if not self._training_config["model"].get("use_spatial_condition", True):
                    spatial = torch.zeros_like(spatial)
                if not self._training_config["model"].get("use_model_type_condition", True):
                    class_labels = torch.zeros_like(class_labels)

                edm = self._training_config["edm"]
                sigma_data = float(edm["sigma_data"])
                sigma_min = float(edm["sigma_min"])
                sigma_max = float(edm["sigma_max"])
                rho = float(edm["rho"])

                sigmas = karras_sigmas(
                    request.steps, sigma_min, sigma_max, rho, self._device
                )

                # Generate each image's initial noise with its own seed so
                # seed S in a batch matches seed S run solo.
                seeds = [request.seed + idx for idx in range(batch_size)]
                noise_slices = []
                for img_seed in seeds:
                    gen = torch.Generator(device=self._device).manual_seed(img_seed)
                    noise_slices.append(
                        torch.randn(
                            (1, 4, 64, 64),
                            generator=gen,
                            device=self._device,
                            dtype=torch.float32,
                        )
                    )
                images = torch.cat(noise_slices, dim=0) * sigmas[0]

                def guided(current: Any, sigma: Any) -> Any:
                    sigma_batch = sigma.expand(current.shape[0])
                    if request.guidance_scale == 1.0:
                        return denoise(
                            self._unet,
                            current,
                            sigma_batch,
                            spatial,
                            cond_hidden,
                            cond_mask,
                            class_labels,
                            sigma_data,
                        )
                    batched_images = torch.cat((current, current), dim=0)
                    batched_sigmas = torch.cat((sigma_batch, sigma_batch), dim=0)
                    batched_spatial = torch.cat((spatial, spatial), dim=0)
                    batched_hidden = torch.cat((uncond_hidden, cond_hidden), dim=0)
                    batched_mask = torch.cat((uncond_mask, cond_mask), dim=0)
                    batched_labels = torch.cat((class_labels, class_labels), dim=0)
                    pair = denoise(
                        self._unet,
                        batched_images,
                        batched_sigmas,
                        batched_spatial,
                        batched_hidden,
                        batched_mask,
                        batched_labels,
                        sigma_data,
                    )
                    unconditional, conditional = pair.chunk(2, dim=0)
                    return unconditional + request.guidance_scale * (
                        conditional - unconditional
                    )

                autocast_ctx = (
                    torch.autocast("cuda", dtype=self._dtype)
                    if (
                        self._device.type == "cuda"
                        and self._dtype in (torch.float16, torch.bfloat16)
                    )
                    else contextlib.nullcontext()
                )

                if on_status:
                    on_status("sampling", f"正在采样（0 / {request.steps}）…")

                with autocast_ctx:
                    total_steps = len(sigmas) - 1
                    for index in range(total_steps):
                        sigma = sigmas[index]
                        next_sigma = sigmas[index + 1]
                        denoised = guided(images, sigma)
                        derivative = (images - denoised) / sigma
                        candidate = images + (next_sigma - sigma) * derivative
                        if next_sigma > 0:
                            next_denoised = guided(candidate, next_sigma)
                            next_derivative = (candidate - next_denoised) / next_sigma
                            images = (
                                images
                                + (next_sigma - sigma)
                                * (derivative + next_derivative)
                                / 2
                            )
                        else:
                            images = candidate
                        if on_progress:
                            on_progress(
                                index + 1,
                                total_steps,
                                round(time.perf_counter() - start_time, 2),
                            )

                images = images.clamp(-1.0, 1.0)
                if not torch.isfinite(images).all():
                    raise RuntimeError(
                        "Non-finite values detected in generated output. "
                        "Retry with --dtype fp32 or --dtype bf16 (avoid fp16 on TU116/TU117 GPUs)."
                    )

            total_elapsed = round(time.perf_counter() - start_time, 2)
            avg_elapsed = round(total_elapsed / batch_size, 2)
            self.config.outputs_dir.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            slug = _slugify(request.prompt)
            created_at = time.strftime("%Y-%m-%dT%H:%M:%S")

            items: list[dict[str, Any]] = []
            if batch_size == 1:
                img_seed = seeds[0]
                raw_image = tensor_to_image(images[0])
                final_image = apply_minecraft_constraints(raw_image, model_type)
                final_metrics = structural_metrics(final_image, model_type)

                stem = f"{timestamp}-{slug}-s{img_seed}"
                suffix = 1
                while (self.config.outputs_dir / f"{stem}.png").exists():
                    stem = f"{timestamp}-{slug}-s{img_seed}-{suffix}"
                    suffix += 1
                final_name = f"{stem}.png"
                final_image.save(self.config.outputs_dir / final_name)

                items.append(
                    {
                        "id": stem,
                        "seed": img_seed,
                        "file": final_name,
                        "url": f"/api/skins/{final_name}",
                        "final_metrics": final_metrics,
                    }
                )
                batch_record: dict[str, Any] = {
                    "batch_id": stem,
                    "prompt": request.prompt,
                    "formatted_prompt": formatted_prompt,
                    "model_type": model_type,
                    "steps": request.steps,
                    "guidance_scale": request.guidance_scale,
                    "batch_size": 1,
                    "total_elapsed_seconds": total_elapsed,
                    "avg_seconds_per_image": avg_elapsed,
                    "device": self._hardware.device,
                    "dtype": self._hardware.dtype,
                    "text_encoder_device": self._hardware.text_encoder_device,
                    "created_at": created_at,
                    "items": items,
                }
                (self.config.outputs_dir / f"{stem}.json").write_text(
                    json.dumps(batch_record, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                return batch_record

            batch_id = f"{timestamp}-{slug}"
            batch_dir = self.config.outputs_dir / batch_id
            suffix = 1
            while batch_dir.exists():
                batch_id = f"{timestamp}-{slug}-{suffix}"
                batch_dir = self.config.outputs_dir / batch_id
                suffix += 1
            batch_dir.mkdir(parents=True, exist_ok=True)

            for idx, img_seed in enumerate(seeds):
                raw_image = tensor_to_image(images[idx])
                final_image = apply_minecraft_constraints(raw_image, model_type)
                final_metrics = structural_metrics(final_image, model_type)

                final_name = f"s{img_seed}.png"
                final_image.save(batch_dir / final_name)
                items.append(
                    {
                        "id": f"{batch_id}/s{img_seed}",
                        "seed": img_seed,
                        "file": final_name,
                        "url": f"/api/skins/{batch_id}/{final_name}",
                        "final_metrics": final_metrics,
                    }
                )

            batch_record = {
                "batch_id": batch_id,
                "prompt": request.prompt,
                "formatted_prompt": formatted_prompt,
                "model_type": model_type,
                "steps": request.steps,
                "guidance_scale": request.guidance_scale,
                "batch_size": batch_size,
                "total_elapsed_seconds": total_elapsed,
                "avg_seconds_per_image": avg_elapsed,
                "device": self._hardware.device,
                "dtype": self._hardware.dtype,
                "text_encoder_device": self._hardware.text_encoder_device,
                "created_at": created_at,
                "items": items,
            }
            (batch_dir / "batch.json").write_text(
                json.dumps(batch_record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return batch_record
