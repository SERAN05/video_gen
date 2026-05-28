from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image


@dataclass(frozen=True)
class VideoGenConfig:
    base_model_id: str
    motion_adapter_id: str
    width: int = 512
    height: int = 512
    clips: int = 6
    clip_seconds: int = 5
    target_fps: int = 24

    # AnimateDiff typically generates far fewer frames than 120 (5s @ 24fps).
    # We generate a small number of frames and later use ffmpeg interpolation
    # to reach 24fps while preserving clip duration.
    # 30 frames @ 6fps == 5 seconds.
    frames_per_clip: int = 30
    encode_fps: int = 6

    num_inference_steps: int = 20
    guidance_scale: float = 7.0

    torch_dtype: torch.dtype = torch.float16

    enable_xformers: bool = True
    enable_attention_slicing: bool = True
    enable_cpu_offload: bool = True


STYLE_PRESETS = {
    "cinematic": {
        "prefix": "cinematic film still, dramatic lighting, shallow depth of field, high detail, 35mm, color graded",
        "negative": "lowres, blurry, bad anatomy, bad hands, watermark, text, logo, jpeg artifacts, noisy",
    },
    "anime": {
        "prefix": "anime key visual, clean lineart, vibrant colors, studio lighting, highly detailed",
        "negative": "lowres, blurry, bad anatomy, bad hands, watermark, text, logo, jpeg artifacts, noisy",
    },
    "realistic": {
        "prefix": "photorealistic, natural lighting, ultra detailed, sharp focus, high dynamic range",
        "negative": "lowres, blurry, bad anatomy, bad hands, watermark, text, logo, jpeg artifacts, noisy",
    },
}


def _run(cmd: list[str], *, cwd: Optional[Path] = None) -> None:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}")


def _which(exe: str) -> str:
    resolved = shutil.which(exe)
    if not resolved:
        raise RuntimeError(
            f"Required executable '{exe}' was not found on PATH. "
            "Install ffmpeg and ensure 'ffmpeg.exe' is available in your PATH."
        )
    return resolved


class AnimateDiffClipGenerator:
    def __init__(self, config: VideoGenConfig):
        self.config = config
        self._pipe = None

    def _load_pipeline(self, progress: Callable[[str], None]) -> None:
        if self._pipe is not None:
            return

        progress("Loading AnimateDiff pipeline (this may take a while on first run)...")

        from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Install a CUDA-enabled PyTorch build and NVIDIA drivers.")

        device = torch.device("cuda")

        adapter = MotionAdapter.from_pretrained(
            self.config.motion_adapter_id,
            torch_dtype=self.config.torch_dtype,
        )

        pipe = AnimateDiffPipeline.from_pretrained(
            self.config.base_model_id,
            motion_adapter=adapter,
            torch_dtype=self.config.torch_dtype,
            safety_checker=None,
            feature_extractor=None,
        )

        # Stable + low VRAM defaults
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        if self.config.enable_attention_slicing:
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()

        if self.config.enable_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                # xformers is optional; continue without it.
                pass

        # For 8GB cards, CPU offload can be the difference between OOM and success.
        if self.config.enable_cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)

        self._pipe = pipe
        progress("Models loaded.")

    def generate_clip(
        self,
        *,
        prompt: str,
        style: str,
        seed: int,
        out_mp4: Path,
        progress: Callable[[str], None],
    ) -> None:
        self._load_pipeline(progress)

        preset = STYLE_PRESETS.get(style)
        if not preset:
            raise ValueError(f"Unknown style: {style}")

        full_prompt = f"{preset['prefix']}, {prompt}"
        negative = preset["negative"]

        # Generate frames
        generator = torch.Generator(device="cuda").manual_seed(seed)

        progress("Generating frames with AnimateDiff...")
        t0 = time.time()

        result = self._pipe(
            prompt=full_prompt,
            negative_prompt=negative,
            num_frames=self.config.frames_per_clip,
            guidance_scale=self.config.guidance_scale,
            num_inference_steps=self.config.num_inference_steps,
            width=self.config.width,
            height=self.config.height,
            generator=generator,
        )

        frames = None
        # diffusers outputs vary slightly by version
        if hasattr(result, "frames"):
            frames = result.frames
        elif hasattr(result, "images"):
            frames = result.images

        if frames is None:
            raise RuntimeError("AnimateDiff pipeline returned no frames.")

        # Some versions return List[List[PIL]] (batch, frames)
        if len(frames) > 0 and isinstance(frames[0], list):
            frames = frames[0]

        if not frames:
            raise RuntimeError("No frames generated.")

        progress(f"Generated {len(frames)} frames in {time.time() - t0:.1f}s. Encoding MP4...")

        ffmpeg = _which("ffmpeg")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp)
            for idx, frame in enumerate(frames):
                if isinstance(frame, Image.Image):
                    img = frame
                else:
                    img = Image.fromarray(frame)
                img.save(frames_dir / f"frame_{idx:05d}.png")

            # We generate a small number of frames (VRAM-friendly) then use ffmpeg
            # to interpolate up to 24fps while keeping the 5s duration.
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                str(self.config.encode_fps),
                "-i",
                str(frames_dir / "frame_%05d.png"),
                "-vf",
                (
                    f"scale={self.config.width}:{self.config.height}:flags=lanczos,"
                    f"minterpolate=fps={self.config.target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
                    "format=yuv420p"
                ),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(self.config.target_fps),
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            _run(cmd)

        progress(f"Saved clip: {out_mp4.name}")


def default_config() -> VideoGenConfig:
    # You can override these without editing code:
    # - BASE_MODEL_ID
    # - MOTION_ADAPTER_ID
    base_model_id = os.getenv("BASE_MODEL_ID", "runwayml/stable-diffusion-v1-5")

    # Known AnimateDiff adapter ids vary by mirror/version.
    # Default to a commonly used v1.5 adapter.
    motion_adapter_id = os.getenv("MOTION_ADAPTER_ID", "guoyww/animatediff-motion-adapter-v1-5-2")

    return VideoGenConfig(
        base_model_id=base_model_id,
        motion_adapter_id=motion_adapter_id,
    )
