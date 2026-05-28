from __future__ import annotations
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from video_generator import AnimateDiffClipGenerator, default_config
from stitcher import stitch_and_interpolate


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
OUTPUTS_DIR = ROOT / "outputs"
CLIPS_DIR = OUTPUTS_DIR / "clips"
FINAL_MP4 = OUTPUTS_DIR / "final.mp4"


Style = Literal["cinematic", "anime", "realistic"]


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    style: Style


@dataclass
class JobState:
    job_id: str
    status: Literal["queued", "running", "done", "error"] = "queued"
    step: str = "Queued"
    percent: int = 0
    error: Optional[str] = None
    final_path: Optional[str] = None


JOBS: Dict[str, JobState] = {}
JOBS_LOCK = threading.Lock()


def _set_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        for k, v in kwargs.items():
            setattr(job, k, v)


def _get_job(job_id: str) -> JobState:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise KeyError(job_id)
        return job


def _cuda_summary() -> str:
    if not torch.cuda.is_available():
        return "CUDA NOT available"
    idx = torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx)
    props = torch.cuda.get_device_properties(idx)
    total_gb = props.total_memory / (1024**3)
    return f"CUDA available: {name} ({total_gb:.1f} GB VRAM)"


def _run_job(job_id: str, prompt: str, style: str) -> None:
    try:
        _set_job(job_id, status="running", step="Checking environment...", percent=1)

        # Basic checks early
        cuda_msg = _cuda_summary()
        if "NOT" in cuda_msg:
            raise RuntimeError(
                "CUDA is not available. Install CUDA-enabled PyTorch (cu121) and update NVIDIA drivers."
            )

        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg.exe not found on PATH. Install ffmpeg and add it to PATH.")

        cfg = default_config()
        generator = AnimateDiffClipGenerator(cfg)

        job_clip_dir = CLIPS_DIR / job_id
        job_clip_dir.mkdir(parents=True, exist_ok=True)

        _set_job(job_id, step=f"{cuda_msg}. Loading models...", percent=3)

        clip_paths = []
        base_seed = int(time.time()) % 1_000_000

        for i in range(cfg.clips):
            # Smooth percent across clip generation
            clip_phase_start = 5 + int((i / cfg.clips) * 70)
            _set_job(job_id, step=f"Generating clip {i+1}/{cfg.clips}...", percent=clip_phase_start)

            clip_path = job_clip_dir / f"clip_{i+1:02d}.mp4"
            scene_prompt = f"{prompt}. Scene {i+1} of {cfg.clips}."  # encourages variation

            generator.generate_clip(
                prompt=scene_prompt,
                style=style,
                seed=base_seed + i,
                out_mp4=clip_path,
                progress=lambda m, _i=i: _set_job(
                    job_id,
                    step=f"Clip {(_i+1)}/{cfg.clips}: {m}",
                    percent=min(85, clip_phase_start + 8),
                ),
            )

            clip_paths.append(clip_path)
            _set_job(job_id, step=f"Clip {i+1}/{cfg.clips} complete.", percent=clip_phase_start + 10)

        _set_job(job_id, step="Stitching clips...", percent=88)

        final_job_mp4 = OUTPUTS_DIR / f"final_{job_id}.mp4"
        stitch_and_interpolate(
            clip_paths,
            final_job_mp4,
            target_fps=cfg.target_fps,
            width=cfg.width,
            height=cfg.height,
        )

        _set_job(job_id, step="Saving /outputs/final.mp4 ...", percent=96)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(final_job_mp4, FINAL_MP4)

        _set_job(job_id, status="done", step="Done.", percent=100, final_path=str(final_job_mp4))

    except Exception as e:
        _set_job(job_id, status="error", step="Error", error=str(e), percent=100)


app = FastAPI(title="AI Video Generator (AnimateDiff)")

# Serve frontend
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=False), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = FRONTEND_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.post("/generate")
def generate(req: GenerateRequest):
    job_id = str(uuid.uuid4())
    state = JobState(job_id=job_id)

    with JOBS_LOCK:
        JOBS[job_id] = state

    t = threading.Thread(target=_run_job, args=(job_id, req.prompt, req.style), daemon=True)
    t.start()

    return {"job_id": job_id}


@app.get("/progress/{job_id}")
def progress(job_id: str):
    try:
        job = _get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown job_id")

    payload = asdict(job)
    if job.status == "done" and job.final_path:
        payload["download_url"] = f"/download/{job_id}"
    return payload


@app.get("/download/{job_id}")
def download(job_id: str):
    try:
        job = _get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown job_id")

    if job.status != "done" or not job.final_path:
        raise HTTPException(status_code=409, detail="Job not finished")

    path = Path(job.final_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file missing")

    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename="final.mp4",
    )


@app.get("/download")
def download_latest():
    if not FINAL_MP4.exists():
        raise HTTPException(status_code=404, detail="No final.mp4 yet")
    return FileResponse(str(FINAL_MP4), media_type="video/mp4", filename="final.mp4")
