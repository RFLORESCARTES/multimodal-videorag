"""VLM keyframe enrichment & screen OCR with perceptual deduplication."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import time
from typing import Any

from .config import ProjectConfig
from .frames import collect_video_frames
from .manifest import atomic_write_json

PROMPT_TEMPLATE = (
    "Analyze this technical lecture/presentation video frame (target language: {language}). "
    "Return strictly valid JSON with keys:\n"
    '- "tool_or_context": visible software, slide deck, terminal, or diagram context.\n'
    '- "ocr_text": exact verbatim text visible on screen (titles, code, commands, node labels, URLs). Empty string "" if none.\n'
    '- "visual_summary": concise 1-2 sentence factual description of what is shown on screen without speculation.'
)


def caption_single_frame(client: Any, model: str, frame: dict[str, Any], language: str) -> dict[str, Any]:
    from google.genai import types

    img_bytes = frame["path"].read_bytes()
    prompt = PROMPT_TEMPLATE.format(language=language)

    for attempt in range(4):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            parsed = json.loads(resp.text or "{}")
            return {
                "filename": frame["filename"],
                "timestamp": float(frame["timestamp"]),
                "tool_or_context": str(parsed.get("tool_or_context", "")).strip(),
                "ocr_text": str(parsed.get("ocr_text", "")).strip(),
                "visual_summary": str(parsed.get("visual_summary", "")).strip(),
            }
        except Exception as exc:
            if attempt == 3:
                return {
                    "filename": frame["filename"],
                    "timestamp": float(frame["timestamp"]),
                    "tool_or_context": "",
                    "ocr_text": "",
                    "visual_summary": "",
                    "error": str(exc),
                }
            time.sleep(2 ** attempt)
    return {}


def enrich_project_frames(cfg: ProjectConfig, limit: int = 0, max_workers: int = 4) -> dict[str, int]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if not cfg.frames_dir.exists():
        return {"videos": 0, "frames_captioned": 0}

    from google import genai

    client = genai.Client(api_key=api_key)
    video_dirs = sorted({p.parent for p in cfg.frames_dir.rglob("frame_*.jpg")})
    if limit > 0:
        video_dirs = video_dirs[:limit]

    total_captioned = 0
    for vdir in video_dirs:
        rel = vdir.relative_to(cfg.frames_dir)
        out_path = cfg.frame_captions_dir / f"{rel.as_posix()}.json"

        existing: dict[str, dict[str, Any]] = {}
        if out_path.exists():
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            existing = {c["filename"]: c for c in prev.get("captions", []) if not c.get("error")}

        frames = collect_video_frames(vdir, max_hamming=cfg.dhash_max_distance)
        pending = [f for f in frames if f["filename"] not in existing]
        if not pending:
            continue

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(caption_single_frame, client, cfg.vlm_model, f, cfg.language): f for f in pending}
            for fut in as_completed(futs):
                res = fut.result()
                if res:
                    existing[res["filename"]] = res
                    if not res.get("error"):
                        total_captioned += 1

        ordered = [existing[f["filename"]] for f in frames if f["filename"] in existing]
        atomic_write_json(out_path, {"source": rel.as_posix(), "captions": ordered})

    return {"videos": len(video_dirs), "frames_captioned": total_captioned}
