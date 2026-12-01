"""
app.py — Single-Command FastAPI Studio UI for Full_Pipeline_Babin.

Run with a single command from inside Full_Pipeline_Babin/:
    python app.py
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

from config import OUTPUTS_DIR, SUPPORTED_TARGET_LANGUAGES, TEMPLATES_DIR, WORK_DIR, PipelineConfig
from core.media_io import find_ffmpeg
from pipeline import run_pipeline
from setup_models import verify_setup


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _silence_windows_proactor_disconnects()
    yield


app = FastAPI(
    title="Nativox Full_Pipeline_Babin Studio",
    description="Standalone 1-5 Minute Movie Clip English -> Hindi/Bengali Dubbing & Lip-Sync Studio",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
MAX_UPLOAD_MB = 1500
JOBS: dict[str, dict[str, Any]] = {}


def _silence_windows_proactor_disconnects() -> None:
    """Suppress harmless Windows ProactorEventLoop WinError 10054 noise when browser seeks video."""
    if sys.platform != "win32":
        return
    try:
        import asyncio

        def _handler(loop: Any, context: dict[str, Any]) -> None:
            exc = context.get("exception")
            if isinstance(exc, ConnectionResetError):
                return
            loop.default_exception_handler(context)

        loop = asyncio.get_event_loop()
        loop.set_exception_handler(_handler)
    except Exception:
        pass


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    index_file = TEMPLATES_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Full_Pipeline_Babin UI template missing.</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> JSONResponse:
    import torch

    ffmpeg_ok = True
    try:
        find_ffmpeg()
    except FileNotFoundError:
        ffmpeg_ok = False

    models = verify_setup()
    return JSONResponse({
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "ffmpeg": ffmpeg_ok,
        "models": models,
        "languages": SUPPORTED_TARGET_LANGUAGES,
    })


def _job_worker(job_id: str, cfg: PipelineConfig) -> None:
    job = JOBS[job_id]
    job["status"] = "running"

    def _on_progress(step: int, pct: int, msg: str) -> None:
        job["current_step"] = step
        job["progress"] = pct
        job["logs"].append(msg)

    try:
        result = run_pipeline(cfg, progress_cb=_on_progress)
        job["status"] = "completed"
        job["progress"] = 100
        job["current_step"] = 7
        job["elapsed_sec"] = result.get("elapsed_sec", round(time.time() - job["created_at"], 1))
        job["output_video"] = str(cfg.output_video)
        job["qa"] = result.get("qa", {})
        job["speaker_profiles"] = result.get("speaker_profiles", {})
        job["utterances"] = result.get("utterances", [])
        job["lipsync_stats"] = result.get("lipsync_stats", {})
    except Exception as exc:
        import traceback

        job["status"] = "failed"
        job["error"] = str(exc)
        job["logs"].append(f"[ERROR] {exc}")
        job["logs"].append(traceback.format_exc()[-500:])


@app.post("/api/dub")
async def start_dub_job(
    file: UploadFile = File(...),
    target_lang: str = Form("hi"),
    source_lang: str = Form("en"),
    dubbing_style: str = Form("natural"),
    voice_mode: str = Form("auto"),
    multi_speaker: str = Form("auto"),
    whisper_model: str = Form("small"),
    lipsync_enabled: bool = Form(True),
    enhance_face: bool = Form(True),
    enhance_mode: str = Form("auto"),
    preserve_bgm: bool = Form(True),
) -> JSONResponse:
    ext = Path(file.filename or "clip.mp4").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXT))}",
        )

    lang = target_lang.strip().lower()
    if lang not in SUPPORTED_TARGET_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported target language '{lang}'. Choose 'hi' or 'bn'.")

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    job_work = WORK_DIR / job_id
    job_work.mkdir(parents=True, exist_ok=True)
    input_path = job_work / f"input{ext}"
    output_path = OUTPUTS_DIR / f"{job_id}_dubbed_{lang}.mp4"

    bytes_written = 0
    try:
        with input_path.open("wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB upload limit.")
                out_f.write(chunk)
    except HTTPException:
        input_path.unlink(missing_ok=True)
        raise

    eff_enhance = enhance_mode.strip().lower() if enhance_face else "off"
    if eff_enhance not in ("auto", "fast", "gfpgan", "off"):
        eff_enhance = "auto"

    cfg = PipelineConfig(
        input_video=input_path,
        target_lang=lang,
        source_lang=(source_lang or "en").strip().lower(),
        dubbing_style=(dubbing_style or "natural").strip().lower(),
        output_video=output_path,
        work_dir=job_work,
        voice_mode=voice_mode,
        multi_speaker=multi_speaker,
        whisper_model=whisper_model,
        lipsync_enabled=lipsync_enabled,
        enhance_face=(eff_enhance != "off"),
        enhance_mode=eff_enhance,
        preserve_bgm=preserve_bgm,
    )

    JOBS[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "target_lang": lang,
        "voice_mode": voice_mode,
        "status": "queued",
        "current_step": 0,
        "progress": 0,
        "created_at": time.time(),
        "input_video": str(input_path),
        "output_video": None,
        "logs": [f"[Upload] Saved {file.filename} ({bytes_written / 1_048_576:.2f} MB)"],
        "qa": {},
        "speaker_profiles": {},
        "utterances": [],
        "lipsync_stats": {},
        "error": None,
    }

    t = threading.Thread(target=_job_worker, args=(job_id, cfg), daemon=True)
    t.start()
    return JSONResponse({"job_id": job_id, "status": "queued"})


@app.get("/api/status/{job_id}")
def get_job_status(job_id: str) -> JSONResponse:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = JOBS[job_id]
    return JSONResponse({
        "job_id": j["job_id"],
        "filename": j["filename"],
        "target_lang": j["target_lang"],
        "voice_mode": j["voice_mode"],
        "status": j["status"],
        "current_step": j["current_step"],
        "progress": j["progress"],
        "elapsed_sec": j.get("elapsed_sec") or round(time.time() - j["created_at"], 1),
        "logs": j["logs"][-120:],
        "qa": j["qa"],
        "speaker_profiles": j["speaker_profiles"],
        "utterances": j["utterances"],
        "lipsync_stats": j["lipsync_stats"],
        "error": j["error"],
    })


@app.get("/api/video/{job_id}/{kind}")
def serve_job_video(job_id: str, kind: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = JOBS[job_id]
    if kind == "original":
        path = Path(j["input_video"])
        return FileResponse(str(path), media_type="video/mp4", filename=j["filename"])
    if kind == "output":
        if not j["output_video"] or not Path(j["output_video"]).exists():
            raise HTTPException(status_code=404, detail="Output video not ready yet.")
        path = Path(j["output_video"])
        return FileResponse(str(path), media_type="video/mp4", filename=path.name)
    raise HTTPException(status_code=400, detail="Invalid media type requested.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Full_Pipeline_Babin Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser tab")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=================================================================")
    print("   Nativox Full_Pipeline_Babin Studio — Movie Dubbing & LipSync  ")
    print(f"   Web UI -> {url}")
    print("=================================================================")

    if not args.no_browser:
        threading.Timer(1.4, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
