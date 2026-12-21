"""Pure-Python manager for the upstream Gepo-MCSkin-Pixel-EDM directory.

Avoids requiring git or git submodules on end-user machines.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, StudioConfig


DEFAULT_VENDOR_DIR = PROJECT_ROOT / "vendor" / "Gepo-MCSkin-Pixel-EDM"
UPSTREAM_REPO = "lopleec/Gepo-MCSkin-Pixel-EDM"
UPSTREAM_REF = "main"

REQUIRED_RELATIVE_FILES: tuple[str, ...] = (
    "trainer/mcskin_diffusion/__init__.py",
    "trainer/mcskin_diffusion/config.py",
    "trainer/mcskin_diffusion/edm.py",
    "trainer/mcskin_diffusion/images.py",
    "trainer/mcskin_diffusion/inference.py",
    "trainer/mcskin_diffusion/model.py",
    "trainer/mcskin_diffusion/sampling.py",
    "trainer/mcskin_diffusion/uv.py",
    "trainer/prompts/evaluation_prompts.jsonl",
)

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "outputs",
        "node_modules",
        "checkpoints",
        "runs",
        "wandb",
    }
)
IGNORED_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})

CLIP_MODEL_REPO = "models--openai--clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def ensure_vendor_on_sys_path(vendor_dir: Path) -> Path:
    """Add vendor/Gepo-MCSkin-Pixel-EDM/trainer to sys.path if present."""
    trainer_dir = Path(vendor_dir).resolve() / "trainer"
    if not trainer_dir.is_dir():
        raise FileNotFoundError(
            f"Upstream trainer directory not found: {trainer_dir}. "
            "Run `python -m server.vendor_manager sync --source <path>` or `download`."
        )
    trainer_str = str(trainer_dir)
    if trainer_str not in sys.path:
        sys.path.insert(0, trainer_str)
    return trainer_dir


def vendor_status(vendor_dir: Path) -> dict[str, Any]:
    """Inspect whether required upstream source files exist."""
    base = Path(vendor_dir)
    missing = [rel for rel in REQUIRED_RELATIVE_FILES if not (base / rel).is_file()]
    return {
        "path": str(base),
        "ready": base.is_dir() and len(missing) == 0,
        "missing": missing,
    }


def model_status(model_dir: Path, hf_home: Path) -> dict[str, Any]:
    """Check whether local Gepo U-Net weights and cached CLIP weights exist."""
    mdir = Path(model_dir)
    hdir = Path(hf_home)

    unet_weights = mdir / "ema_unet" / "diffusion_pytorch_model.safetensors"
    unet_config = mdir / "ema_unet" / "config.json"
    training_config = mdir / "training_config.yaml"
    tokenizer_dir = mdir / "tokenizer"

    clip_snapshot = hdir / "hub" / CLIP_MODEL_REPO / "snapshots" / CLIP_REVISION
    clip_weights = clip_snapshot / "model.safetensors"
    clip_config = clip_snapshot / "config.json"

    missing: list[str] = []
    for label, path in (
        ("ema_unet/config.json", unet_config),
        ("ema_unet/diffusion_pytorch_model.safetensors", unet_weights),
        ("training_config.yaml", training_config),
    ):
        if not path.is_file():
            missing.append(label)

    clip_missing = [p.name for p in (clip_weights, clip_config) if not p.is_file()]
    tokenizer_missing = [
        name for name in ("tokenizer.json", "tokenizer_config.json")
        if not (tokenizer_dir / name).is_file()
    ]
    return {
        "model_dir": str(mdir),
        "hf_home": str(hdir),
        "ready": len(missing) == 0,
        "missing": missing,
        "tokenizer_bundled": not tokenizer_missing,
        "tokenizer_missing": tokenizer_missing,
        "clip_cached": not clip_missing,
        "clip_missing": clip_missing,
        "clip_weights_path": str(clip_weights),
        "unet_size_bytes": unet_weights.stat().st_size if unet_weights.is_file() else 0,
        "clip_size_bytes": clip_weights.stat().st_size if clip_weights.is_file() else 0,
    }


def check_local_files(cfg: StudioConfig) -> dict[str, Any]:
    """Check the standard offline layout without importing inference dependencies."""
    model = model_status(cfg.model_dir, cfg.hf_home)
    missing = {
        "vendor": vendor_status(cfg.vendor_dir)["missing"],
        "model": model["missing"],
        "tokenizer": model["tokenizer_missing"],
        "clip": model["clip_missing"],
        "web": [] if (cfg.web_dist_dir / "index.html").is_file() else ["index.html"],
    }
    return {"files_present": not any(missing.values()), "missing": missing}


def _should_skip(rel_parts: tuple[str, ...], suffix: str) -> bool:
    if any(part in IGNORED_DIR_NAMES for part in rel_parts):
        return True
    return suffix.lower() in IGNORED_SUFFIXES


def sync_from_local(source_dir: Path, vendor_dir: Path = DEFAULT_VENDOR_DIR) -> dict[str, Any]:
    """Copy clean upstream source files from a local checkout into vendor_dir."""
    source = Path(source_dir).resolve()
    target = Path(vendor_dir).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    if source == target:
        raise ValueError("Source and target vendor directories must differ")

    copied = 0
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    for src_path in source.rglob("*"):
        rel = src_path.relative_to(source)
        if _should_skip(rel.parts, src_path.suffix):
            continue
        dst_path = target / rel
        if src_path.is_dir():
            dst_path.mkdir(parents=True, exist_ok=True)
        elif src_path.is_file():
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            copied += 1

    status = vendor_status(target)
    status["copied_files"] = copied
    return status


def download_from_github(
    vendor_dir: Path = DEFAULT_VENDOR_DIR,
    repo: str = UPSTREAM_REPO,
    ref: str = UPSTREAM_REF,
    timeout: int = 60,
) -> dict[str, Any]:
    """Download upstream GitHub zip archive and extract cleanly into vendor_dir."""
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{ref}"
    target = Path(vendor_dir).resolve()

    req = urllib.request.Request(url, headers={"User-Agent": "GepoMCSkinStudio"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    extracted = 0
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            if len(parts) <= 1:
                continue
            rel = Path(*parts[1:])
            if _should_skip(rel.parts, rel.suffix):
                continue
            dst_path = target / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, dst_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    status = vendor_status(target)
    status["downloaded_from"] = url
    status["extracted_files"] = extracted
    return status


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage vendor/Gepo-MCSkin-Pixel-EDM")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Inspect vendor directory readiness")
    p_status.add_argument("--vendor-dir", type=Path, default=DEFAULT_VENDOR_DIR)

    p_sync = sub.add_parser("sync", help="Copy clean files from a local checkout")
    p_sync.add_argument("--source", type=Path, required=True)
    p_sync.add_argument("--vendor-dir", type=Path, default=DEFAULT_VENDOR_DIR)

    p_dl = sub.add_parser("download", help="Download archive directly from GitHub")
    p_dl.add_argument("--repo", default=UPSTREAM_REPO)
    p_dl.add_argument("--ref", default=UPSTREAM_REF)
    p_dl.add_argument("--vendor-dir", type=Path, default=DEFAULT_VENDOR_DIR)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "status":
        result = vendor_status(args.vendor_dir)
    elif args.command == "sync":
        result = sync_from_local(args.source, args.vendor_dir)
    else:
        result = download_from_github(args.vendor_dir, repo=args.repo, ref=args.ref)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("ready", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
