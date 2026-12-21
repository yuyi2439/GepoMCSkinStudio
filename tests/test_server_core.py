"""Pure-Python unit tests for GepoMCSkinStudio core modules (no torch/fastapi required)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.config import StudioConfig
from server.engine import PROMPT_GUIDE_TEXT, load_presets
from server.hardware import HardwareProfile, recommend_settings
from server.vendor_manager import (
    CLIP_MODEL_REPO,
    CLIP_REVISION,
    REQUIRED_RELATIVE_FILES,
    check_local_files,
    model_status,
    sync_from_local,
)


class HardwareRecommendationTests(unittest.TestCase):
    def test_rtx_3060_uses_native_bf16_and_gpu_clip(self) -> None:
        profile = HardwareProfile(
            cuda_available=True,
            device_name="NVIDIA GeForce RTX 3060",
            total_memory_bytes=12 * 1024**3,
            compute_capability=(8, 6),
            bf16_supported=True,
            bf16_native=True,
        )
        rec = recommend_settings(profile)
        self.assertEqual(rec.device, "cuda")
        self.assertEqual(rec.dtype, "bf16")
        self.assertEqual(rec.text_encoder_device, "cuda")
        self.assertEqual(rec.recommended_max_batch, 4)

    def test_mx450_uses_emulated_bf16_and_cpu_clip(self) -> None:
        profile = HardwareProfile(
            cuda_available=True,
            device_name="NVIDIA GeForce MX450",
            total_memory_bytes=2 * 1024**3,
            compute_capability=(7, 5),
            bf16_supported=True,
            bf16_native=False,
        )
        rec = recommend_settings(profile)
        self.assertEqual(rec.device, "cuda")
        self.assertEqual(rec.dtype, "bf16")
        self.assertEqual(rec.text_encoder_device, "cpu")
        self.assertEqual(rec.recommended_max_batch, 2)
        self.assertTrue(any("TU116/TU117" in note for note in rec.notes))

    def test_legacy_cuda_without_bf16_falls_back_to_fp32(self) -> None:
        profile = HardwareProfile(
            cuda_available=True,
            device_name="NVIDIA GeForce GTX 1060",
            total_memory_bytes=6 * 1024**3,
            compute_capability=(6, 1),
            bf16_supported=False,
            bf16_native=False,
        )
        rec = recommend_settings(profile)
        self.assertEqual(rec.dtype, "fp32")
        self.assertEqual(rec.text_encoder_device, "cuda")

    def test_cpu_only_defaults_to_cpu_fp32(self) -> None:
        rec = recommend_settings(HardwareProfile(cuda_available=False))
        self.assertEqual(rec.device, "cpu")
        self.assertEqual(rec.dtype, "fp32")
        self.assertEqual(rec.text_encoder_device, "cpu")
        self.assertEqual(rec.recommended_max_batch, 1)

    def test_explicit_fp16_override_adds_warning(self) -> None:
        profile = HardwareProfile(
            cuda_available=True,
            device_name="NVIDIA GeForce MX450",
            total_memory_bytes=2 * 1024**3,
            compute_capability=(7, 5),
            bf16_supported=True,
            bf16_native=False,
        )
        rec = recommend_settings(profile, dtype="fp16", text_encoder_device="cpu")
        self.assertEqual(rec.dtype, "fp16")
        self.assertTrue(any("FP16" in note for note in rec.notes))


class VendorAndConfigTests(unittest.TestCase):
    def test_offline_check_reports_incomplete_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = StudioConfig.from_env_and_args(
                vendor_dir=root / "vendor", model_dir=root / "model",
                hf_home=root / "hf", web_dist_dir=root / "web",
            )
            clip = cfg.hf_home / "hub" / CLIP_MODEL_REPO / "snapshots" / CLIP_REVISION
            files = {
                cfg.vendor_dir: REQUIRED_RELATIVE_FILES,
                cfg.model_dir: ("training_config.yaml", "ema_unet/config.json",
                                "ema_unet/diffusion_pytorch_model.safetensors",
                                "tokenizer/tokenizer.json"),
                clip: ("model.safetensors", "config.json"),
                cfg.web_dist_dir: ("index.html",),
            }
            for base, names in files.items():
                for name in names:
                    path = base / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            report = check_local_files(cfg)
            self.assertFalse(report["files_present"])
            self.assertEqual(report["missing"]["tokenizer"], ["tokenizer_config.json"])
            (cfg.model_dir / "tokenizer/tokenizer_config.json").touch()
            self.assertTrue(check_local_files(cfg)["files_present"])

    def test_sync_from_local_skips_ignored_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            dst = root / "vendor" / "Gepo-MCSkin-Pixel-EDM"
            for rel in REQUIRED_RELATIVE_FILES:
                p = src / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# stub\n", encoding="utf-8")
            (src / ".git").mkdir()
            (src / ".git" / "config").write_text("x", encoding="utf-8")
            (src / ".venv").mkdir()
            (src / ".venv" / "pyvenv.cfg").write_text("x", encoding="utf-8")

            res = sync_from_local(src, dst)
            self.assertTrue(res["ready"])
            self.assertEqual(res["missing"], [])
            self.assertFalse((dst / ".git").exists())
            self.assertFalse((dst / ".venv").exists())

    def test_load_presets_from_vendor_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vendor_dir = Path(tmp) / "Gepo-MCSkin-Pixel-EDM"
            prompt_file = vendor_dir / "trainer" / "prompts" / "evaluation_prompts.jsonl"
            prompt_file.parent.mkdir(parents=True, exist_ok=True)
            prompt_file.write_text(
                '{"model_type":"steve","text":"Minecraft skin, steve model, knight, silver armor, head overlay"}\n'
                '{"model_type":"alex","text":"Minecraft skin, alex model, witch, purple hair, hair overlay"}\n',
                encoding="utf-8",
            )
            presets = load_presets(vendor_dir)
            self.assertEqual(len(presets), 2)
            self.assertEqual(presets[0]["model_type"], "steve")
            self.assertEqual(presets[1]["model_type"], "alex")
        self.assertIn("steve model", PROMPT_GUIDE_TEXT)
        self.assertIn("overlay", PROMPT_GUIDE_TEXT)

    def test_config_resolves_project_paths(self) -> None:
        cfg = StudioConfig.from_env_and_args()
        self.assertEqual(cfg.project_root, PROJECT_ROOT)
        self.assertEqual(cfg.web_dist_dir, PROJECT_ROOT / "web" / "dist")

    def test_gallery_lists_batch_folders_and_singles(self) -> None:
        try:
            from server.main import _list_gallery
        except ImportError:
            self.skipTest("fastapi is not installed in this Python environment")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # 1. Batch subfolder with single batch.json and 4 PNGs
            batch_dir = out / "20261221-173500-witch"
            batch_dir.mkdir()
            items = []
            for seed in (10, 11, 12, 13):
                fname = f"s{seed}.png"
                (batch_dir / fname).write_bytes(b"png")
                items.append(
                    {
                        "id": f"20261221-173500-witch/s{seed}",
                        "seed": seed,
                        "file": fname,
                        "url": f"/api/skins/20261221-173500-witch/{fname}",
                    }
                )
            (batch_dir / "batch.json").write_text(
                json.dumps(
                    {
                        "batch_id": "20261221-173500-witch",
                        "prompt": "witch",
                        "model_type": "alex",
                        "steps": 40,
                        "batch_size": 4,
                        "total_elapsed_seconds": 154.7,
                        "avg_seconds_per_image": 38.68,
                        "items": items,
                    }
                ),
                encoding="utf-8",
            )

            # 2. New flat single PNG + unified batch-schema JSON
            (out / "single-new.png").write_bytes(b"png")
            (out / "single-new.json").write_text(
                json.dumps(
                    {
                        "batch_id": "single-new",
                        "prompt": "knight",
                        "model_type": "steve",
                        "batch_size": 1,
                        "total_elapsed_seconds": 69.5,
                        "avg_seconds_per_image": 69.5,
                        "items": [{"id": "single-new", "seed": 7, "file": "single-new.png"}],
                    }
                ),
                encoding="utf-8",
            )

            # 3. Legacy flat single PNG + legacy JSON + ignored raw/preview files
            (out / "legacy.png").write_bytes(b"png")
            (out / "legacy.raw.png").write_bytes(b"png")
            (out / "legacy.preview.png").write_bytes(b"png")
            (out / "legacy.json").write_text(
                json.dumps(
                    {
                        "prompt": "explorer",
                        "model_type": "steve",
                        "seed": 3,
                        "elapsed_seconds": 50.0,
                    }
                ),
                encoding="utf-8",
            )

            batches = _list_gallery(out)
            by_id = {b["batch_id"]: b for b in batches}
            self.assertEqual(set(by_id), {"20261221-173500-witch", "single-new", "legacy"})
            self.assertEqual(len(by_id["20261221-173500-witch"]["items"]), 4)
            self.assertEqual(by_id["20261221-173500-witch"]["avg_seconds_per_image"], 38.68)
            self.assertEqual(by_id["single-new"]["items"][0]["seed"], 7)
            self.assertEqual(by_id["legacy"]["items"][0]["seed"], 3)
            self.assertEqual(by_id["legacy"]["total_elapsed_seconds"], 50.0)

    def test_model_status_detects_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mstat = model_status(Path(tmp) / "m", Path(tmp) / "hf")
            self.assertFalse(mstat["ready"])
            self.assertFalse(mstat["clip_cached"])
            self.assertEqual(len(mstat["missing"]), 3)


if __name__ == "__main__":
    unittest.main()
