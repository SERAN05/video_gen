from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Optional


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


def concat_clips(clip_paths: Iterable[Path], out_path: Path) -> None:
    ffmpeg = _which("ffmpeg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    clip_paths = list(clip_paths)
    if not clip_paths:
        raise ValueError("No clips provided")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        concat_list = tmp_dir / "concat_list.txt"

        # concat demuxer expects:
        # file 'C:\path\to\clip.mp4'
        # Use forward slashes to avoid escaping issues.
        lines = []
        for p in clip_paths:
            lines.append(f"file '{p.as_posix()}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(out_path),
        ]

        # Stream-copy concat is fast but can fail if clips have slightly different
        # encoding params or timestamps. Fall back to a re-encode for robustness.
        try:
            _run(cmd)
        except RuntimeError:
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            _run(cmd)


def interpolate_to_fps(
    in_path: Path,
    out_path: Path,
    *,
    target_fps: int = 24,
    width: int = 512,
    height: int = 512,
) -> None:
    ffmpeg = _which("ffmpeg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # minterpolate can be expensive; we keep settings moderate.
    vf = (
        f"scale={width}:{height}:flags=lanczos,"
        f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
        "format=yuv420p"
    )

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(in_path),
        "-vf",
        vf,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    _run(cmd)


def stitch_and_interpolate(
    clip_paths: Iterable[Path],
    final_out: Path,
    *,
    target_fps: int = 24,
    width: int = 512,
    height: int = 512,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        concat_out = tmp_dir / "concat.mp4"
        concat_clips(list(clip_paths), concat_out)
        interpolate_to_fps(concat_out, final_out, target_fps=target_fps, width=width, height=height)
