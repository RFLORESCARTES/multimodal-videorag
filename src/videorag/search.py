"""Hybrid search (Vector + Deterministic BM25 via Reciprocal Rank Fusion) with exact citations."""
from __future__ import annotations

import json
import os
from typing import Any

from .chunking import fmt_timestamp
from .config import ProjectConfig
from .index import hash_embed, resolve_backend
from .lexical import DeterministicBM25


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists using Reciprocal Rank Fusion (RRF, k=60)."""
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        seen_in_list: set[str] = set()
        rank = 0
        for item_id in lst:
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def format_citation_location(meta: dict[str, Any]) -> str:
    kind = meta.get("kind")
    if kind == "pdf":
        return f"p.{meta.get('page', '?')}"
    return fmt_timestamp(float(meta.get("start", 0.0)))


def hybrid_search(
    cfg: ProjectConfig,
    query: str,
    top_k: int = 5,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Run hybrid vector + JSON BM25 search and return top_k RRF-scored chunks with locations."""
    mode = resolve_backend(backend)
    by_id: dict[str, dict[str, Any]] = {}
    ranked_lists: list[list[str]] = []
    fetch_n = max(top_k * 4, 20)

    if mode == "lite":
        if cfg.lite_vectors_path.exists():
            store = json.loads(cfg.lite_vectors_path.read_text(encoding="utf-8"))
            q_vec = hash_embed(query, dim=int(store.get("dim", 256)))
            scored: list[tuple[float, str]] = []
            for cid, doc, meta, emb in zip(
                store["ids"], store["documents"], store["metadatas"], store["embeddings"]
            ):
                dot = sum(a * b for a, b in zip(q_vec, emb))
                by_id[cid] = {"id": cid, "document": doc, "metadata": meta}
                if dot > 0.0:
                    scored.append((dot, cid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            vec_ids = [cid for _, cid in scored[:fetch_n]]
            if vec_ids:
                ranked_lists.append(vec_ids)
    else:
        import chromadb
        from sentence_transformers import SentenceTransformer

        if cfg.chroma_dir.exists():
            client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
            coll = client.get_or_create_collection("text")
            if coll.count() > 0:
                n_res = min(fetch_n, coll.count())
                model = SentenceTransformer(cfg.text_embedding_model)
                q_emb = model.encode([query]).tolist()
                vec_res = coll.query(query_embeddings=q_emb, n_results=n_res)
                vec_ids = vec_res["ids"][0]
                for cid, doc, meta in zip(vec_ids, vec_res["documents"][0], vec_res["metadatas"][0]):
                    by_id[cid] = {"id": cid, "document": doc, "metadata": meta}
                if vec_ids:
                    ranked_lists.append(vec_ids)

    if cfg.bm25_path.exists():
        bm25 = DeterministicBM25.load_json(cfg.bm25_path)
        lex_hits = bm25.top_k(query, k=fetch_n)
        bm25_ids: list[str] = []
        for h in lex_hits:
            cid = h["id"]
            bm25_ids.append(cid)
            if cid not in by_id:
                by_id[cid] = {"id": cid, "document": h["document"], "metadata": h["metadata"]}
        if bm25_ids:
            ranked_lists.append(bm25_ids)

    if not ranked_lists:
        return []

    fused = reciprocal_rank_fusion(ranked_lists)
    results: list[dict[str, Any]] = []
    for cid, rrf_score in fused[:top_k]:
        entry = by_id[cid]
        meta = entry["metadata"]
        results.append({
            "id": cid,
            "section": meta.get("section", "General"),
            "source": meta.get("source", ""),
            "kind": meta.get("kind", "transcript"),
            "location": format_citation_location(meta),
            "score": round(rrf_score, 6),
            "document": entry["document"],
            "metadata": meta,
        })
    return results


def synthesize_grounded_answer(cfg: ProjectConfig, query: str, hits: list[dict[str, Any]]) -> str:
    """Synthesize a cited answer strictly from retrieved chunks using Gemini VLM/LLM."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required when using --ask.")
    from google import genai

    blocks = [
        f"[{i}] Section: {h['section']} | Source: {h['source']} ({h['location']})\n{h['document']}"
        for i, h in enumerate(hits, 1)
    ]
    prompt = (
        f"Answer the question in language '{cfg.language}' using ONLY the retrieved excerpts below.\n"
        "Cite every claim as [Source, HH:MM:SS or p.N]. If the excerpts lack sufficient evidence, state that explicitly.\n\n"
        f"Question: {query}\n\nExcerpts:\n" + "\n\n".join(blocks)
    )
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=cfg.vlm_model, contents=prompt)
    return resp.text or ""
