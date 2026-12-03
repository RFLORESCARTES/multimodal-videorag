"""Incremental tri-modal indexer supporting ChromaDB ('chroma') and zero-dep ('lite') backends."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .chunking import Chunk, chunk_pdf, chunk_transcript
from .config import ProjectConfig
from .lexical import DeterministicBM25, tokenize
from .manifest import atomic_write_json


def _section_from_path(p: Path, root: Path) -> str:
    rel = p.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else "General"


def _load_captions_for_transcript(cfg: ProjectConfig, transcript_rel: Path) -> list[dict[str, Any]]:
    stem_no_json = transcript_rel.with_suffix("")
    candidates = [
        cfg.frame_captions_dir / stem_no_json.with_suffix(".json"),
        cfg.frame_captions_dir / f"{stem_no_json}.json",
    ]
    base_name = transcript_rel.name
    for suffix in (".mp4.json", ".mkv.json", ".mov.json", ".json"):
        if base_name.endswith(suffix):
            candidates.append(cfg.frame_captions_dir / transcript_rel.parent / f"{base_name[:-len(suffix)]}.json")
            break
    for cand in candidates:
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            return data.get("captions", [])
    return []


def collect_project_chunks(cfg: ProjectConfig) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Collect all deterministic tri-modal chunks (speech + screen OCR/VLM + PDF slides)."""
    ids: list[str] = []
    docs: list[str] = []
    metadatas: list[dict[str, Any]] = []
    matched_caption_files: set[Path] = set()

    if cfg.transcripts_dir.exists():
        for jf in sorted(cfg.transcripts_dir.rglob("*.json")):
            transcript = json.loads(jf.read_text(encoding="utf-8"))
            rel = jf.relative_to(cfg.transcripts_dir)
            section = _section_from_path(jf, cfg.transcripts_dir)
            captions = _load_captions_for_transcript(cfg, rel)
            if captions:
                for suffix in (".mp4.json", ".mkv.json", ".mov.json", ".json"):
                    if jf.name.endswith(suffix):
                        cand = cfg.frame_captions_dir / rel.parent / f"{jf.name[:-len(suffix)]}.json"
                        if cand.exists():
                            matched_caption_files.add(cand.resolve())

            chunks: list[Chunk] = chunk_transcript(
                transcript,
                section=section,
                window_s=cfg.window_seconds,
                overlap_s=cfg.overlap_seconds,
                frame_captions=captions,
                max_gap_attach_s=cfg.max_gap_attach_seconds,
            )
            for i, c in enumerate(chunks):
                cid = f"{rel.as_posix()}::c{i}"
                ids.append(cid)
                docs.append(c.text)
                metadatas.append({
                    "source": c.source,
                    "section": c.section,
                    "kind": c.kind,
                    "start": float(c.start if c.start is not None else 0.0),
                    "end": float(c.end if c.end is not None else 0.0),
                    "has_visual": bool(c.metadata.get("has_visual", False)),
                })

    # Orphan frame_captions files without a matching transcript JSON (e.g. silent screen captures)
    if cfg.frame_captions_dir.exists():
        for cf in sorted(cfg.frame_captions_dir.rglob("*.json")):
            if cf.resolve() in matched_caption_files:
                continue
            data = json.loads(cf.read_text(encoding="utf-8"))
            section = _section_from_path(cf, cfg.frame_captions_dir)
            source = str(data.get("source", cf.stem))
            silent_chunks = chunk_transcript(
                {"source": source, "segments": []},
                section=section,
                window_s=cfg.window_seconds,
                overlap_s=cfg.overlap_seconds,
                frame_captions=data.get("captions", []),
            )
            for i, c in enumerate(silent_chunks):
                cid = f"vis::{cf.relative_to(cfg.frame_captions_dir).as_posix()}::c{i}"
                ids.append(cid)
                docs.append(c.text)
                metadatas.append({
                    "source": c.source,
                    "section": c.section,
                    "kind": "transcript",
                    "start": float(c.start if c.start is not None else 0.0),
                    "end": float(c.end if c.end is not None else 0.0),
                    "has_visual": True,
                })

    if cfg.pdf_text_dir.exists():
        for jf in sorted(cfg.pdf_text_dir.rglob("*.json")):
            pdf_doc = json.loads(jf.read_text(encoding="utf-8"))
            section = _section_from_path(jf, cfg.pdf_text_dir)
            rel_pdf = jf.relative_to(cfg.pdf_text_dir).as_posix()
            for c in chunk_pdf(pdf_doc, section=section):
                cid = f"pdf::{rel_pdf}::p{c.page}"
                ids.append(cid)
                docs.append(c.text)
                metadatas.append({
                    "source": c.source,
                    "section": c.section,
                    "kind": "pdf",
                    "page": int(c.page if c.page is not None else 1),
                })

    return ids, docs, metadatas


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic unit-norm feature-hashing vector (unigrams + char 4-grams) for offline 'lite' mode."""
    vec = [0.0] * dim
    toks = tokenize(text)
    features = list(toks)
    joined = " ".join(toks)
    for i in range(max(0, len(joined) - 3)):
        features.append(joined[i:i + 4])
    if not features:
        return vec
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [round(v / norm, 6) for v in vec] if norm > 0 else vec


def resolve_backend(requested: str = "auto") -> str:
    if requested in {"lite", "chroma"}:
        return requested
    try:
        import chromadb  # noqa: F401
        import sentence_transformers  # noqa: F401
        return "chroma"
    except ImportError:
        return "lite"


def build_project_index(cfg: ProjectConfig, backend: str = "auto", reindex_visual: bool = False) -> dict[str, Any]:
    """Build or incrementally update vector + JSON BM25 indices for a project."""
    mode = resolve_backend(backend)
    ids, docs, metadatas = collect_project_chunks(cfg)
    cfg.index_dir.mkdir(parents=True, exist_ok=True)

    bm25 = DeterministicBM25(ids=ids, documents=docs, metadatas=metadatas)
    bm25.save_json(cfg.bm25_path)

    if mode == "lite":
        vectors = [hash_embed(doc) for doc in docs]
        atomic_write_json(cfg.lite_vectors_path, {
            "schema_version": "1.0",
            "dim": 256,
            "ids": ids,
            "documents": docs,
            "metadatas": metadatas,
            "embeddings": vectors,
        })
        return {"backend": "lite", "text_chunks": len(ids), "image_frames": 0}

    import chromadb
    from sentence_transformers import SentenceTransformer

    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
    coll = client.get_or_create_collection("text")
    existing = coll.get(include=["metadatas"])
    existing_meta = dict(zip(existing["ids"], existing["metadatas"]))

    up_ids, up_docs, up_metas = [], [], []
    for cid, doc, meta in zip(ids, docs, metadatas):
        prev = existing_meta.get(cid)
        if prev is not None and not (reindex_visual and meta.get("has_visual") and not prev.get("has_visual")):
            continue
        up_ids.append(cid)
        up_docs.append(doc)
        up_metas.append(meta)

    if up_ids:
        text_model = SentenceTransformer(cfg.text_embedding_model)
        batch_size = 64
        for i in range(0, len(up_docs), batch_size):
            b_docs = up_docs[i:i + batch_size]
            b_embs = text_model.encode(b_docs, show_progress_bar=False, batch_size=32).tolist()
            coll.upsert(
                ids=up_ids[i:i + batch_size],
                embeddings=b_embs,
                documents=b_docs,
                metadatas=up_metas[i:i + batch_size],
            )

    n_images = _index_clip_frames(cfg, client)
    return {"backend": "chroma", "text_chunks": coll.count(), "image_frames": n_images}


def _index_clip_frames(cfg: ProjectConfig, client: Any) -> int:
    if not cfg.frames_dir.exists():
        return 0
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    coll = client.get_or_create_collection("images")
    existing_ids = set(coll.get(include=[])["ids"])
    frame_paths = [
        p for p in sorted(cfg.frames_dir.rglob("*.jpg"))
        if p.relative_to(cfg.frames_dir).as_posix().replace("/", "__") not in existing_ids
    ]
    if not frame_paths:
        return int(coll.count())

    clip_model = SentenceTransformer(cfg.clip_embedding_model)
    ids, metas, embs = [], [], []
    batch_size = 64
    for i in range(0, len(frame_paths), batch_size):
        batch = frame_paths[i:i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch]
        b_embs = clip_model.encode(imgs, batch_size=batch_size).tolist()
        for p, e in zip(batch, b_embs):
            rel = p.relative_to(cfg.frames_dir)
            ids.append(rel.as_posix().replace("/", "__"))
            metas.append({
                "source": rel.as_posix(),
                "section": _section_from_path(p, cfg.frames_dir),
                "path": str(p),
            })
            embs.append(e)
    coll.upsert(ids=ids, embeddings=embs, metadatas=metas, documents=[m["source"] for m in metas])
    return int(coll.count())
