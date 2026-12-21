"""FastAPI local server for GepoMCSkinStudio."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import StudioConfig
from .engine import GenerateRequest, PROMPT_GUIDE_TEXT, SkinStudioEngine, load_presets
from .vendor_manager import model_status, vendor_status


class GenerateBody(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    model_type: str = Field("steve", pattern="^(alex|steve)$")
    seed: int = Field(0, ge=0, le=2**31 - 1)
    steps: int = Field(40, ge=10, le=60)
    guidance_scale: float = Field(5.0, ge=1.0, le=10.0)
    num_images: int = Field(1, ge=1, le=4)


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _list_gallery(outputs_dir: Path, limit: int = 60) -> list[dict[str, Any]]:
    """Return generation batches (newest first), supporting folders and flat singles."""
    if not outputs_dir.is_dir():
        return []

    entries: list[tuple[float, dict[str, Any]]] = []

    # 1. Batch subfolders containing batch.json
    for child in outputs_dir.iterdir():
        if not child.is_dir():
            continue
        batch_json = child / "batch.json"
        if not batch_json.is_file():
            continue
        meta = _load_json_dict(batch_json)
        raw_items = meta.get("items")
        if not isinstance(raw_items, list):
            continue
        valid_items: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("file", "")).strip()
            if not fname or "/" in fname or "\\" in fname or not fname.endswith(".png"):
                continue
            if not (child / fname).is_file():
                continue
            valid_items.append(
                {
                    "id": str(item.get("id") or f"{child.name}/{Path(fname).stem}"),
                    "seed": item.get("seed"),
                    "file": fname,
                    "url": f"/api/skins/{child.name}/{fname}",
                    "final_metrics": item.get("final_metrics"),
                }
            )
        if not valid_items:
            continue
        batch_size = int(meta.get("batch_size") or len(valid_items))
        total_elapsed = meta.get("total_elapsed_seconds")
        avg_elapsed = meta.get("avg_seconds_per_image")
        if avg_elapsed is None and isinstance(total_elapsed, (int, float)):
            avg_elapsed = round(total_elapsed / max(1, len(valid_items)), 2)
        entries.append(
            (
                batch_json.stat().st_mtime,
                {
                    "batch_id": str(meta.get("batch_id") or child.name),
                    "prompt": str(meta.get("prompt") or child.name),
                    "formatted_prompt": str(meta.get("formatted_prompt") or ""),
                    "model_type": str(meta.get("model_type") or "steve"),
                    "steps": meta.get("steps"),
                    "guidance_scale": meta.get("guidance_scale"),
                    "batch_size": batch_size,
                    "total_elapsed_seconds": total_elapsed,
                    "avg_seconds_per_image": avg_elapsed,
                    "dtype": meta.get("dtype"),
                    "created_at": meta.get("created_at"),
                    "items": valid_items,
                },
            )
        )

    # 2. Single flat PNG files in outputs_dir (supports both new and legacy JSON)
    for png in outputs_dir.glob("*.png"):
        if png.name.endswith(".raw.png") or png.name.endswith(".preview.png"):
            continue
        meta_path = png.with_suffix(".json")
        meta = _load_json_dict(meta_path) if meta_path.is_file() else {}
        if isinstance(meta.get("items"), list) and meta["items"]:
            first = meta["items"][0] if isinstance(meta["items"][0], dict) else {}
            item = {
                "id": str(first.get("id") or png.stem),
                "seed": first.get("seed"),
                "file": png.name,
                "url": f"/api/skins/{png.name}",
                "final_metrics": first.get("final_metrics"),
            }
            total_elapsed = meta.get("total_elapsed_seconds")
            avg_elapsed = meta.get("avg_seconds_per_image", total_elapsed)
        else:
            item = {
                "id": png.stem,
                "seed": meta.get("seed"),
                "file": png.name,
                "url": f"/api/skins/{png.name}",
                "final_metrics": meta.get("final_metrics"),
            }
            total_elapsed = meta.get("elapsed_seconds")
            avg_elapsed = total_elapsed

        entries.append(
            (
                png.stat().st_mtime,
                {
                    "batch_id": str(meta.get("batch_id") or png.stem),
                    "prompt": str(meta.get("prompt") or png.stem),
                    "formatted_prompt": str(meta.get("formatted_prompt") or ""),
                    "model_type": str(meta.get("model_type") or "steve"),
                    "steps": meta.get("steps"),
                    "guidance_scale": meta.get("guidance_scale"),
                    "batch_size": 1,
                    "total_elapsed_seconds": total_elapsed,
                    "avg_seconds_per_image": avg_elapsed,
                    "dtype": meta.get("dtype"),
                    "created_at": meta.get("created_at"),
                    "items": [item],
                },
            )
        )

    entries.sort(key=lambda pair: pair[0], reverse=True)
    return [batch for _, batch in entries[:limit]]


def create_app(config: StudioConfig | None = None) -> FastAPI:
    cfg = config or StudioConfig.from_env_and_args()
    engine = SkinStudioEngine(cfg)

    app = FastAPI(title="GepoMCSkinStudio", version="0.1.0")
    app.state.config = cfg
    app.state.engine = engine

    if cfg.preload:
        @app.on_event("startup")
        def _preload_model() -> None:
            engine.load()

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return {
            "vendor": vendor_status(cfg.vendor_dir),
            "model": model_status(cfg.model_dir, cfg.hf_home),
            "hardware": engine.hardware_info().to_dict(),
            "model_loaded": engine.is_loaded,
            "offline": cfg.offline,
            "outputs_dir": str(cfg.outputs_dir),
        }

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        return {
            "presets": load_presets(cfg.vendor_dir),
            "prompt_guide": PROMPT_GUIDE_TEXT,
        }

    @app.get("/api/gallery")
    def get_gallery() -> dict[str, Any]:
        return {"batches": _list_gallery(cfg.outputs_dir)}

    @app.get("/api/skins/{skin_path:path}")
    def get_skin(skin_path: str) -> FileResponse:
        if not skin_path or "\\" in skin_path or ".." in skin_path or not skin_path.endswith(".png"):
            raise HTTPException(status_code=400, detail="Invalid skin path")
        parts = Path(skin_path).parts
        if len(parts) not in (1, 2):
            raise HTTPException(status_code=400, detail="Invalid skin path depth")
        outputs_root = cfg.outputs_dir.resolve()
        candidate = (outputs_root / skin_path).resolve()
        if not candidate.is_relative_to(outputs_root) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Skin not found")
        return FileResponse(candidate, media_type="image/png")

    @app.post("/api/generate")
    async def generate_skin(body: GenerateBody) -> StreamingResponse:
        req = GenerateRequest(
            prompt=body.prompt,
            model_type=body.model_type,
            seed=body.seed,
            steps=body.steps,
            guidance_scale=body.guidance_scale,
            num_images=body.num_images,
        )
        events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def worker() -> None:
            try:
                def on_status(phase: str, message: str) -> None:
                    events.put(("status", {"phase": phase, "message": message}))

                def on_progress(step: int, total: int, elapsed_s: float) -> None:
                    pct = round(step * 100.0 / max(1, total), 1)
                    events.put(
                        (
                            "progress",
                            {
                                "step": step,
                                "total_steps": total,
                                "percent": pct,
                                "elapsed_seconds": elapsed_s,
                            },
                        )
                    )

                batch = engine.generate(req, on_status=on_status, on_progress=on_progress)
                events.put(("done", {"batch": batch}))
            except Exception as exc:
                events.put(("error", {"message": str(exc)}))
            finally:
                events.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        async def event_stream():
            while True:
                try:
                    item = await asyncio.to_thread(events.get, True, 0.25)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                ev_name, payload = item
                yield _sse_event(ev_name, payload)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    web_dist = cfg.web_dist_dir
    if web_dist.is_dir() and (web_dist / "index.html").is_file():
        assets_dir = web_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(web_dist / "index.html")
    else:
        @app.get("/")
        def missing_web_dist() -> HTMLResponse:
            return HTMLResponse(
                "<!doctype html><html><meta charset='utf-8'>"
                "<title>GepoMCSkinStudio</title>"
                "<body style='font-family:system-ui;padding:2rem'>"
                "<h1>web/dist 未构建</h1>"
                "<p>请在 <code>web/</code> 目录下运行 <code>pnpm install && pnpm build</code>。</p>"
                "</body></html>",
                status_code=503,
            )

    @app.get("/api/health")
    def health() -> JSONResponse:
        return JSONResponse({"ok": True})

    return app
