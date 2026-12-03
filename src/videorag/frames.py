"""Perceptual 64-bit dHash keyframe deduplication and deterministic ffmpeg pts_time binding."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from PIL import Image

SHOWINFO_RE = re.compile(r"Parsed_showinfo[^\n]*?\bn:\s*(\d+)\b[^\n]*?\bpts_time:([0-9]+(?:\.[0-9]+)?)")


def dhash_from_pixels(pixels: list[int], hash_size: int = 8) -> int:
    """Compute 64-bit horizontal gradient dHash from a (hash_size + 1) * hash_size grayscale list."""
    expected = (hash_size + 1) * hash_size
    if len(pixels) != expected:
        raise ValueError(f"Expected {expected} grayscale pixels, got {len(pixels)}")
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def compute_dhash(image_path: Path, hash_size: int = 8) -> int:
    """Compute 64-bit perceptual difference hash (dHash) of an image file."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    return dhash_from_pixels(pixels, hash_size=hash_size)


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


def parse_ffmpeg_showinfo_pts(stderr_text: str) -> dict[int, float]:
    """Bind 0-based output frame index `n` from ffmpeg `showinfo` filter to exact `pts_time`."""
    mapping: dict[int, float] = {}
    for match in SHOWINFO_RE.finditer(stderr_text or ""):
        frame_idx = int(match.group(1))
        pts_time = round(float(match.group(2)), 2)
        mapping[frame_idx] = pts_time
    return mapping


def deduplicate_extracted_frames(
    frames_dir: Path,
    pts_by_index: dict[int, float] | None = None,
    max_hamming: int = 4,
    remove_duplicates: bool = False,
) -> list[dict[str, Any]]:
    """Deduplicate sequential frame_*.jpg files using dHash and bind exact timestamps."""
    jpgs = sorted(frames_dir.glob("frame_*.jpg"))
    kept: list[dict[str, Any]] = []
    prev_hash: int | None = None
    pts_map = pts_by_index or {}

    for idx, fpath in enumerate(jpgs):
        cur_hash = compute_dhash(fpath)
        if prev_hash is not None and hamming_distance(cur_hash, prev_hash) <= max_hamming:
            if remove_duplicates:
                fpath.unlink(missing_ok=True)
            continue
        prev_hash = cur_hash
        ts = float(pts_map.get(idx, 0.0))
        kept.append({
            "filename": fpath.name,
            "timestamp": round(ts, 2),
            "dhash": f"{cur_hash:016x}",
            "path": fpath,
        })
    return kept


def collect_video_frames(video_frames_dir: Path, max_hamming: int = 4) -> list[dict[str, Any]]:
    """Load pre-computed frames_meta.json or deduplicate frame_*.jpg on the fly."""
    meta_path = video_frames_dir / "frames_meta.json"
    if meta_path.exists():
        entries = json.loads(meta_path.read_text(encoding="utf-8"))
        return [
            {
                "filename": e["filename"],
                "timestamp": float(e.get("timestamp", 0.0)),
                "dhash": str(e.get("dhash", "")),
                "path": video_frames_dir / e["filename"],
            }
            for e in entries
            if (video_frames_dir / e["filename"]).exists()
        ]
    return deduplicate_extracted_frames(video_frames_dir, max_hamming=max_hamming, remove_duplicates=False)
