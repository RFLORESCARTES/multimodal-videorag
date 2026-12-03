"""Tri-modal temporal chunking: Whisper speech + VLM/OCR screen keyframes + PDF pages.

Guarantees zero silent drops of visual captions:
- Captions at t = 0.0s (opening title slide) are preserved.
- Captions occurring during short speaker silences between Whisper segments are
  attached to the nearest speech window (within max_gap_attach_s).
- Captions occurring in long silent stretches (> max_gap_attach_s) or in completely
  silent screen recordings (segments == []) are emitted as standalone timestamped chunks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    text: str
    source: str
    section: str
    kind: str  # "transcript" | "visual" | "pdf"
    start: float | None = None
    end: float | None = None
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def fmt_timestamp(seconds: float) -> str:
    sec_int = max(0, int(round(seconds)))
    m, s = divmod(sec_int, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _normalize_captions(captions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not captions:
        return []
    valid: list[dict[str, Any]] = []
    for cap in captions:
        raw_ts = cap.get("timestamp", 0.0)
        ts = max(0.0, float(0.0 if raw_ts is None else raw_ts))
        ctx = str(cap.get("tool_or_context", "")).strip()
        summary = str(cap.get("visual_summary", "")).strip()
        ocr = str(cap.get("ocr_text", "")).strip()
        if not (summary or ocr):
            continue
        parts = [p for p in (summary, f"OCR: {ocr}" if ocr else "") if p]
        header = f"[Screen @ {fmt_timestamp(ts)}" + (f" - {ctx}]" if ctx else "]")
        valid.append({
            "timestamp": ts,
            "formatted": f"{header}: {' | '.join(parts)}",
        })
    valid.sort(key=lambda x: x["timestamp"])
    return valid


def chunk_transcript(
    transcript: dict[str, Any],
    section: str,
    window_s: float = 45.0,
    overlap_s: float = 10.0,
    frame_captions: list[dict[str, Any]] | None = None,
    max_gap_attach_s: float = 15.0,
) -> list[Chunk]:
    """Group speech segments into sliding windows and fuse 100% of screen VLM/OCR captions."""
    source = str(transcript.get("source", "unknown.mp4"))
    raw_segments = transcript.get("segments", []) or []
    segments = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": str(s.get("text", "")).strip()}
        for s in raw_segments
        if str(s.get("text", "")).strip()
    ]
    valid_caps = _normalize_captions(frame_captions)

    # Case 1: Silent video (no speech) with visual captions
    if not segments:
        if not valid_caps:
            return []
        visual_chunks: list[Chunk] = []
        win_start = valid_caps[0]["timestamp"]
        buf_caps: list[dict[str, Any]] = []

        def _emit_visual_only(cur: list[dict[str, Any]]) -> None:
            c_start = cur[0]["timestamp"]
            c_end = cur[-1]["timestamp"]
            text = "\n".join(c["formatted"] for c in cur)
            visual_chunks.append(Chunk(
                text=text,
                source=source,
                section=section,
                kind="transcript",
                start=c_start,
                end=c_end,
                metadata={"has_visual": True, "speech_empty": True},
            ))

        for cap in valid_caps:
            if buf_caps and (cap["timestamp"] - win_start > window_s):
                _emit_visual_only(buf_caps)
                buf_caps = [cap]
                win_start = cap["timestamp"]
            else:
                buf_caps.append(cap)
        if buf_caps:
            _emit_visual_only(buf_caps)
        return visual_chunks

    # Case 2: Speech windows + full visual caption preservation
    windows: list[dict[str, Any]] = []
    win_start = segments[0]["start"]
    buf: list[dict[str, Any]] = []

    def _record_window(cur_buf: list[dict[str, Any]]) -> None:
        audio_text = " ".join(s["text"] for s in cur_buf).strip()
        if not audio_text:
            return
        windows.append({
            "start": float(cur_buf[0]["start"]),
            "end": float(cur_buf[-1]["end"]),
            "audio_text": audio_text,
            "cap_indices": [],
        })

    for seg in segments:
        if buf and (seg["start"] - buf[-1]["end"] > max_gap_attach_s):
            _record_window(buf)
            buf = []
            win_start = seg["start"]
        buf.append(seg)
        if seg["end"] - win_start >= window_s:
            _record_window(buf)
            cutoff = buf[-1]["end"] - overlap_s
            buf = [s for s in buf if s["end"] >= cutoff]
            win_start = buf[0]["start"] if buf else seg["end"]

    if buf:
        # Avoid emitting a duplicate trailing window if identical to last recorded window
        if not windows or buf[-1]["end"] > windows[-1]["end"]:
            _record_window(buf)

    if not windows:
        return []

    assigned: set[int] = set()
    for w in windows:
        for idx, cap in enumerate(valid_caps):
            if w["start"] <= cap["timestamp"] <= w["end"]:
                w["cap_indices"].append(idx)
                assigned.add(idx)

    standalone_visual: list[Chunk] = []
    for idx, cap in enumerate(valid_caps):
        if idx in assigned:
            continue
        ts = cap["timestamp"]
        # Measure distance to nearest speech window
        best_w = None
        best_dist = float("inf")
        for w in windows:
            dist = 0.0
            if ts < w["start"]:
                dist = w["start"] - ts
            elif ts > w["end"]:
                dist = ts - w["end"]
            if dist < best_dist:
                best_dist = dist
                best_w = w
        if best_w is not None and best_dist <= max_gap_attach_s:
            best_w["cap_indices"].append(idx)
            best_w["start"] = min(best_w["start"], ts)
            best_w["end"] = max(best_w["end"], ts)
            assigned.add(idx)
        else:
            standalone_visual.append(Chunk(
                text=cap["formatted"],
                source=source,
                section=section,
                kind="transcript",
                start=ts,
                end=ts,
                metadata={"has_visual": True, "standalone_visual": True},
            ))

    result: list[Chunk] = []
    for w in windows:
        c_indices = sorted(set(w["cap_indices"]), key=lambda i: valid_caps[i]["timestamp"])
        vis_lines = [valid_caps[i]["formatted"] for i in c_indices]
        full_text = w["audio_text"] + ("\n" + "\n".join(vis_lines) if vis_lines else "")
        result.append(Chunk(
            text=full_text,
            source=source,
            section=section,
            kind="transcript",
            start=w["start"],
            end=w["end"],
            metadata={"has_visual": bool(vis_lines)},
        ))

    result.extend(standalone_visual)
    result.sort(key=lambda c: (c.start if c.start is not None else 0.0, c.end if c.end is not None else 0.0))
    return result


def chunk_pdf(pdf_doc: dict[str, Any], section: str) -> list[Chunk]:
    """Emit one chunk per non-empty PDF page/slide with exact 1-based page number."""
    source = str(pdf_doc.get("source", "unknown.pdf"))
    chunks: list[Chunk] = []
    for page in pdf_doc.get("pages", []):
        text = str(page.get("text", "")).strip()
        if text:
            chunks.append(Chunk(
                text=text,
                source=source,
                section=section,
                kind="pdf",
                page=int(page["page"]),
            ))
    return chunks
