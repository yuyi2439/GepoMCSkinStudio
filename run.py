#!/usr/bin/env python3
"""Launch the GepoMCSkinStudio local web server."""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from pathlib import Path

from server.config import StudioConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GepoMCSkinStudio local web UI")
    parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 7860)")
    parser.add_argument("--vendor-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--hf-home", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--web-dist-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default=None)
    parser.add_argument(
        "--text-encoder-device", choices=("auto", "cuda", "cpu"), default=None
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load CLIP and U-Net immediately at startup instead of on first generation",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Allow Hugging Face network requests instead of defaulting to offline mode",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the default browser",
    )
    parser.add_argument("--check", action="store_true", help="Check local offline files and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = StudioConfig.from_env_and_args(
        host=args.host,
        port=args.port,
        vendor_dir=args.vendor_dir,
        model_dir=args.model_dir,
        hf_home=args.hf_home,
        outputs_dir=args.outputs_dir,
        web_dist_dir=args.web_dist_dir,
        device=args.device,
        dtype=args.dtype,
        text_encoder_device=args.text_encoder_device,
        offline=False if args.online else None,
        preload=True if args.preload else None,
    )

    if args.check:
        from server.vendor_manager import check_local_files

        report = check_local_files(cfg)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["files_present"] else 1)

    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            "uvicorn/fastapi not installed yet. See AI_SETUP_AND_TUNING.md to install dependencies."
        ) from exc

    from server.main import create_app

    app = create_app(cfg)
    url = f"http://{cfg.host}:{cfg.port}"
    print(f"GepoMCSkinStudio listening on {url}", flush=True)
    if not args.no_browser:
        def _open_later() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open_later, daemon=True).start()

    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
