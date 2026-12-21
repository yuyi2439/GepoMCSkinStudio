"""Configuration contract for GepoMCSkinStudio."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _default_path(env_key: str, primary: Path) -> Path:
    raw = os.environ.get(env_key)
    if raw:
        return Path(raw).expanduser().resolve()
    return primary.resolve()


def _env_bool(env_key: str, default: bool = False) -> bool:
    raw = os.environ.get(env_key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class StudioConfig:
    """Resolved filesystem paths and runtime options."""

    project_root: Path
    vendor_dir: Path
    model_dir: Path
    hf_home: Path
    outputs_dir: Path
    web_dist_dir: Path
    host: str = "127.0.0.1"
    port: int = 7860
    device: str = "auto"
    dtype: str = "auto"
    text_encoder_device: str = "auto"
    offline: bool = True
    preload: bool = False

    @classmethod
    def from_env_and_args(
        cls,
        *,
        host: str | None = None,
        port: int | None = None,
        vendor_dir: Path | None = None,
        model_dir: Path | None = None,
        hf_home: Path | None = None,
        outputs_dir: Path | None = None,
        web_dist_dir: Path | None = None,
        device: str | None = None,
        dtype: str | None = None,
        text_encoder_device: str | None = None,
        offline: bool | None = None,
        preload: bool | None = None,
    ) -> "StudioConfig":
        root = PROJECT_ROOT

        resolved_vendor = (
            Path(vendor_dir).expanduser().resolve()
            if vendor_dir is not None
            else _default_path(
                "GEPO_VENDOR_DIR",
                root / "vendor" / "Gepo-MCSkin-Pixel-EDM",
            )
        )
        resolved_model = (
            Path(model_dir).expanduser().resolve()
            if model_dir is not None
            else _default_path(
                "GEPO_MODEL_DIR",
                root / "models" / "Gepo-MCSkin-Pixel-EDM",
            )
        )
        resolved_hf_home = (
            Path(hf_home).expanduser().resolve()
            if hf_home is not None
            else _default_path(
                "GEPO_HF_HOME",
                root / "models" / "hf_cache",
            )
        )
        resolved_outputs = (
            Path(outputs_dir).expanduser().resolve()
            if outputs_dir is not None
            else _default_path("GEPO_OUTPUTS_DIR", root / "outputs")
        )
        resolved_web_dist = (
            Path(web_dist_dir).expanduser().resolve()
            if web_dist_dir is not None
            else _default_path("GEPO_WEB_DIST_DIR", root / "web" / "dist")
        )

        return cls(
            project_root=root,
            vendor_dir=resolved_vendor,
            model_dir=resolved_model,
            hf_home=resolved_hf_home,
            outputs_dir=resolved_outputs,
            web_dist_dir=resolved_web_dist,
            host=host or os.environ.get("GEPO_HOST", "127.0.0.1"),
            port=port if port is not None else int(os.environ.get("GEPO_PORT", "7860")),
            device=device or os.environ.get("GEPO_DEVICE", "auto"),
            dtype=dtype or os.environ.get("GEPO_DTYPE", "auto"),
            text_encoder_device=(
                text_encoder_device
                or os.environ.get("GEPO_TEXT_ENCODER_DEVICE", "auto")
            ),
            offline=_env_bool("GEPO_OFFLINE", True) if offline is None else offline,
            preload=_env_bool("GEPO_PRELOAD", False) if preload is None else preload,
        )
