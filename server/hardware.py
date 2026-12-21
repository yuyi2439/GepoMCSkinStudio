"""Transparent hardware probing and safe default inference policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


VALID_DEVICES = ("auto", "cuda", "cpu")
VALID_DTYPES = ("auto", "bf16", "fp16", "fp32")
LOW_VRAM_THRESHOLD_BYTES = 4 * 1024**3  # 4 GiB


@dataclass(frozen=True)
class HardwareProfile:
    """Raw compute device facts (mockable for unit tests)."""

    cuda_available: bool
    device_name: str | None = None
    total_memory_bytes: int = 0
    compute_capability: tuple[int, int] | None = None
    bf16_supported: bool = False
    bf16_native: bool = False


@dataclass(frozen=True)
class HardwareRecommendation:
    """Resolved execution settings plus human-readable rationale."""

    device: str
    dtype: str
    text_encoder_device: str
    recommended_max_batch: int
    device_name: str
    vram_gib: float
    compute_capability: str | None
    bf16_supported: bool
    bf16_native: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware_profile() -> HardwareProfile:
    """Inspect PyTorch/CUDA without importing torch at module import time."""
    try:
        import torch
    except ImportError:
        return HardwareProfile(cuda_available=False)

    if not torch.cuda.is_available():
        return HardwareProfile(cuda_available=False)

    props = torch.cuda.get_device_properties(0)
    capability = (int(props.major), int(props.minor))
    bf16_any = bool(torch.cuda.is_bf16_supported())
    try:
        bf16_hw = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        bf16_hw = capability[0] >= 8
    return HardwareProfile(
        cuda_available=True,
        device_name=str(props.name),
        total_memory_bytes=int(props.total_memory),
        compute_capability=capability,
        bf16_supported=bf16_any,
        bf16_native=bf16_hw,
    )


def recommend_settings(
    profile: HardwareProfile,
    *,
    device: str = "auto",
    dtype: str = "auto",
    text_encoder_device: str = "auto",
) -> HardwareRecommendation:
    """Resolve safe defaults and apply any explicit user overrides."""
    req_device = device.strip().lower()
    req_dtype = dtype.strip().lower()
    req_text_dev = text_encoder_device.strip().lower()

    if req_device not in VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {VALID_DEVICES}")
    if req_dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {VALID_DTYPES}")
    if req_text_dev not in VALID_DEVICES:
        raise ValueError(
            f"Unsupported text_encoder_device {text_encoder_device!r}; "
            f"expected one of {VALID_DEVICES}"
        )

    notes: list[str] = []

    if req_device == "auto":
        resolved_device = "cuda" if profile.cuda_available else "cpu"
    else:
        resolved_device = req_device

    if resolved_device == "cuda" and not profile.cuda_available:
        notes.append("CUDA requested but unavailable; ensure PyTorch CUDA wheel is installed.")

    if req_dtype == "auto":
        if resolved_device == "cuda":
            if profile.bf16_supported:
                resolved_dtype = "bf16"
                if profile.bf16_native:
                    notes.append("Using native hardware BF16.")
                else:
                    notes.append(
                        "Using BF16 storage + FP32 compute (faster on low-bandwidth GPUs "
                        "and avoids TU116/TU117 cuDNN FP16 NaN issues)."
                    )
            else:
                resolved_dtype = "fp32"
                notes.append(
                    "BF16 unavailable on this GPU; defaulting to FP32 "
                    "(FP16 is avoided by default due to EDM sigma_max=80 and cuDNN issues)."
                )
        else:
            resolved_dtype = "fp32"
            notes.append("CPU mode defaults to FP32.")
    else:
        resolved_dtype = req_dtype
        if resolved_dtype == "fp16" and resolved_device == "cuda":
            notes.append(
                "Warning: FP16 may produce NaN on TU116/TU117 GPUs (GTX 16xx / MX450) "
                "or overflow at high EDM sigma values."
            )

    if req_text_dev == "auto":
        if resolved_device == "cpu":
            resolved_text_dev = "cpu"
        elif profile.total_memory_bytes and profile.total_memory_bytes < LOW_VRAM_THRESHOLD_BYTES:
            resolved_text_dev = "cpu"
            notes.append("VRAM < 4 GiB: offloading CLIP text encoder to CPU to save VRAM for U-Net.")
        else:
            resolved_text_dev = "cuda"
    else:
        resolved_text_dev = req_text_dev

    vram_gib = round(profile.total_memory_bytes / (1024**3), 2) if profile.total_memory_bytes else 0.0
    if resolved_device == "cpu":
        max_batch = 1
    elif profile.total_memory_bytes < 3 * 1024**3:
        max_batch = 2
    elif profile.total_memory_bytes < 8 * 1024**3:
        max_batch = 4
    else:
        max_batch = 4

    cap_str = (
        f"{profile.compute_capability[0]}.{profile.compute_capability[1]}"
        if profile.compute_capability is not None
        else None
    )
    return HardwareRecommendation(
        device=resolved_device,
        dtype=resolved_dtype,
        text_encoder_device=resolved_text_dev,
        recommended_max_batch=max_batch,
        device_name=profile.device_name or "CPU",
        vram_gib=vram_gib,
        compute_capability=cap_str,
        bf16_supported=profile.bf16_supported,
        bf16_native=profile.bf16_native,
        notes=tuple(notes),
    )


def probe_hardware(
    *,
    device: str = "auto",
    dtype: str = "auto",
    text_encoder_device: str = "auto",
) -> HardwareRecommendation:
    """Detect local hardware and compute safe runtime recommendations."""
    return recommend_settings(
        detect_hardware_profile(),
        device=device,
        dtype=dtype,
        text_encoder_device=text_encoder_device,
    )
