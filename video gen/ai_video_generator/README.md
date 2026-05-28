# AI Video Generator (AnimateDiff + SD1.5) — Windows 10/11

Local web app that generates a ~30s MP4 by:
- generating **6 clips × 5 seconds** using **AnimateDiff v1.5 + SD 1.5**
- auto-stitching clips
- applying **ffmpeg minterpolate** to smooth motion at **24 fps**

**Output:** `ai_video_generator/outputs/final.mp4`

## Prereqs

1) **NVIDIA GPU** (RTX 4060 8GB supported) + latest drivers
2) **Python 3.10+** (recommended 3.10/3.11)
3) **ffmpeg** on PATH

### Install ffmpeg (one option)

```powershell
choco install ffmpeg -y
```

Verify:

```powershell
ffmpeg -version
```

### Verify CUDA PyTorch can see your GPU

After you install CUDA PyTorch (next section), run:

```powershell
python -c "import torch; print('cuda_available=', torch.cuda.is_available()); print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

## Install (CUDA + deps)

From the repo root (`ai_video_generator/`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install CUDA PyTorch (recommended for RTX 4060)
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Backend deps
python -m pip install -r .\backend\requirements.txt
```

### Optional: xformers (helps VRAM)

If a compatible wheel exists for your setup:

```powershell
python -m pip install xformers
```

The app will run without it, but will use it if available.

## Models (Hugging Face)

Defaults:
- Base model: `runwayml/stable-diffusion-v1-5`
- AnimateDiff motion adapter: `guoyww/animatediff-motion-adapter-v1-5-2`

Some models require you to accept terms on Hugging Face. If you get auth/permission errors, set an HF token:

```powershell
$env:HF_TOKEN = "YOUR_TOKEN"
```

You can override model ids without editing code:

```powershell
$env:BASE_MODEL_ID = "runwayml/stable-diffusion-v1-5"
$env:MOTION_ADAPTER_ID = "guoyww/animatediff-motion-adapter-v1-5-2"
```

## Run

```powershell
cd .\backend
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open:
- http://127.0.0.1:8000/

## API

- `POST /generate` JSON: `{ "prompt": "...", "style": "cinematic|anime|realistic" }`
- `GET /progress/{job_id}`
- `GET /download/{job_id}` (final MP4)
- `GET /download` (latest `outputs/final.mp4`)

## Notes on 30s generation

AnimateDiff typically generates a limited number of frames per pass. This project:
- generates a **VRAM-friendly** number of frames per 5s clip
- encodes each clip as a **true 5s / 24fps** MP4 via **ffmpeg minterpolate**
- stitches clips and applies an additional **minterpolate** pass during final export

This meets the requirement of 6×5s clips and a final 30s MP4 at 24 fps.

## ffmpeg commands used (for reference)

The backend uses these ffmpeg building blocks:

- Clip encoding (PNG frames → 5s / 24fps MP4 via interpolation):
	- `ffmpeg -framerate 6 -i frame_%05d.png -vf "scale=512:512:minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv420p" -c:v libx264 -pix_fmt yuv420p -r 24 clip.mp4`

- Stitching (concat demuxer):
	- `ffmpeg -f concat -safe 0 -i concat_list.txt -c copy concat.mp4`
	- fallback if copy fails: `ffmpeg -f concat -safe 0 -i concat_list.txt -c:v libx264 -pix_fmt yuv420p -preset veryfast -crf 20 concat.mp4`

- Final interpolation/export:
	- `ffmpeg -i concat.mp4 -vf "scale=512:512:minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv420p" -c:v libx264 -crf 18 final.mp4`
