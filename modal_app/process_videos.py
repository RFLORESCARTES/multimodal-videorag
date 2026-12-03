"""Serverless Modal GPU pipeline for zero-local-disk video transcription and dHash frame extraction.

Stages:
  A. download_video   (CPU, concurrent)     Google Drive -> Modal Volume
  B. Transcriber.run  (GPU T4, Whisper v3)  Video -> JSON segments with timestamps
  C. extract_frames   (CPU, ffmpeg + dHash) Video -> Scene-change JPEGs + frames_meta.json

Usage:
    MODAL_VOLUME_NAME=my-videorag-data modal run modal_app/process_videos.py --manifest-path data/my_project/index/manifest.json --language en
"""
from __future__ import annotations

import json
import os
import re
import modal

VOLUME_NAME = os.environ.get("MODAL_VOLUME_NAME", "multimodal-videorag-data")
app = modal.App("multimodal-videorag-worker")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

MODEL_SIZE = "large-v3"
SCENE_THRESHOLD = "0.35"
DHASH_MAX_DIST = 4
SHOWINFO_RE = re.compile(r"Parsed_showinfo[^\n]*?\bn:\s*(\d+)\b[^\n]*?\bpts_time:([0-9]+(?:\.[0-9]+)?)")

cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("gdown>=5.2.0")
ffmpeg_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("pillow>=10.0.0")
)


def _bake_whisper() -> None:
    from faster_whisper import WhisperModel
    WhisperModel(MODEL_SIZE, device="cpu")


gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "faster-whisper>=1.1.0",
        "requests",
        "huggingface_hub[hf_transfer]",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "LD_LIBRARY_PATH": (
            "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:"
            "/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"
        ),
    })
    .run_function(_bake_whisper)
)


@app.function(image=cpu_image, volumes={"/data": vol}, timeout=30 * 60, max_containers=20)
def download_video(file_id: str, rel_path: str) -> str:
    import subprocess

    raw_path = f"/data/raw/{rel_path}"
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if os.path.exists(raw_path) and os.path.getsize(raw_path) > 0:
        return rel_path
    subprocess.run(["gdown", file_id, "-O", raw_path], check=True, capture_output=True, text=True)
    vol.commit()
    return rel_path


@app.cls(image=gpu_image, gpu="T4", volumes={"/data": vol}, timeout=90 * 60, max_containers=8)
class Transcriber:
    @modal.enter()
    def load_model(self) -> None:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
        self.pipeline = BatchedInferencePipeline(model=model)

    @modal.method()
    def run(self, rel_path: str, language: str = "en") -> dict:
        raw_path = f"/data/raw/{rel_path}"
        out_path = f"/data/processed/transcripts/{rel_path}.json"
        if os.path.exists(out_path):
            return {"source": rel_path, "skipped": True}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        segments, info = self.pipeline.transcribe(
            raw_path, language=language, vad_filter=True, batch_size=16
        )
        result = {
            "source": rel_path,
            "language": info.language,
            "duration": info.duration,
            "segments": [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments],
        }
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        vol.commit()
        return {"source": rel_path, "duration": info.duration, "n_segments": len(result["segments"])}


def _dhash(image_path: str, hash_size: int = 8) -> int:
    from PIL import Image
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


@app.function(image=ffmpeg_image, volumes={"/data": vol}, timeout=30 * 60, max_containers=20)
def extract_frames(rel_path: str) -> str:
    import subprocess

    raw_path = f"/data/raw/{rel_path}"
    frames_dir = f"/data/processed/frames/{rel_path.rsplit('.', 1)[0]}"
    meta_path = f"{frames_dir}/frames_meta.json"
    os.makedirs(frames_dir, exist_ok=True)
    if os.path.exists(meta_path):
        return rel_path

    pattern = f"{frames_dir}/frame_%05d.jpg"
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-i", raw_path,
            "-vf", f"select='gt(scene,{SCENE_THRESHOLD})',showinfo",
            "-vsync", "vfr", "-qscale:v", "3", pattern,
        ],
        capture_output=True,
        text=True,
    )

    pts_by_idx = {
        int(m.group(1)): round(float(m.group(2)), 2)
        for m in SHOWINFO_RE.finditer(proc.stderr or "")
    }
    jpgs = sorted(f for f in os.listdir(frames_dir) if f.startswith("frame_") and f.endswith(".jpg"))

    kept = []
    prev_hash = None
    for idx, fname in enumerate(jpgs):
        fpath = os.path.join(frames_dir, fname)
        cur_hash = _dhash(fpath)
        if prev_hash is not None and (cur_hash ^ prev_hash).bit_count() <= DHASH_MAX_DIST:
            os.remove(fpath)
            continue
        prev_hash = cur_hash
        ts = pts_by_idx.get(idx, 0.0)
        kept.append({"filename": fname, "timestamp": ts, "dhash": f"{cur_hash:016x}"})

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(kept, fh, ensure_ascii=False, indent=2)
    vol.commit()
    return rel_path


@app.local_entrypoint()
def main(section: str = "", manifest_path: str = "data/demo/index/manifest.json", language: str = "en") -> None:
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    videos = [
        f for f in manifest
        if str(f.get("mimeType", "")).startswith("video/") and (not section or f.get("section") == section)
    ]
    if not videos:
        print("No videos to process.")
        return

    file_ids = [v["id"] for v in videos]
    rel_paths = [f"{v.get('section', 'General')}/{v['title']}" for v in videos]

    list(download_video.map(file_ids, rel_paths))
    transcriber = Transcriber()
    list(transcriber.run.map(rel_paths, [language] * len(rel_paths)))
    list(extract_frames.map(rel_paths))
