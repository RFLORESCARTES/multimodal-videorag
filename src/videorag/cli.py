"""Unified CLI for multimodal-videorag."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .config import load_config
from .enrich import enrich_project_frames
from .index import build_project_index
from .manifest import sync_manifest
from .pdf_extract import extract_project_pdfs
from .search import hybrid_search, synthesize_grounded_answer


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="videorag",
        description="Tri-modal VideoRAG engine with perceptual dHash frame deduplication and exact timestamp citations.",
    )
    sub = root.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Scan local folder or Google Drive and compute incremental delta manifest")
    p_sync.add_argument("--project", default="demo")
    p_sync.add_argument("--auth", action="store_true", help="Run interactive Google Drive OAuth flow")

    p_pdf = sub.add_parser("extract-pdf", help="Extract page-level text from PDFs into processed JSON")
    p_pdf.add_argument("--project", default="demo")

    p_enr = sub.add_parser("enrich", help="Caption deduplicated keyframes with VLM + verbatim screen OCR")
    p_enr.add_argument("--project", default="demo")
    p_enr.add_argument("--limit", type=int, default=0)
    p_enr.add_argument("--max-workers", type=int, default=4)

    p_idx = sub.add_parser("index", help="Build hybrid vector + deterministic JSON BM25 index")
    p_idx.add_argument("--project", default="demo")
    p_idx.add_argument("--backend", choices=["auto", "chroma", "lite"], default="auto")
    p_idx.add_argument("--reindex-visual", action="store_true")

    p_qry = sub.add_parser("query", help="Run hybrid RRF search with exact HH:MM:SS and PDF page citations")
    p_qry.add_argument("query", help="Search query")
    p_qry.add_argument("--project", default="demo")
    p_qry.add_argument("--k", type=int, default=5)
    p_qry.add_argument("--backend", choices=["auto", "chroma", "lite"], default="auto")
    p_qry.add_argument("--ask", action="store_true", help="Synthesize grounded answer via GEMINI_API_KEY")
    p_qry.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    return root


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.project)
        repo_root = Path.cwd()

        if args.command == "sync":
            state = sync_manifest(cfg, repo_root=repo_root, interactive_auth=args.auth)
            print(json.dumps(state, ensure_ascii=False))
            return 0

        if args.command == "extract-pdf":
            count = extract_project_pdfs(cfg)
            print(json.dumps({"project": cfg.project_name, "pdfs_extracted": count}))
            return 0

        if args.command == "enrich":
            stats = enrich_project_frames(cfg, limit=args.limit, max_workers=args.max_workers)
            print(json.dumps({"project": cfg.project_name, **stats}))
            return 0

        if args.command == "index":
            stats = build_project_index(cfg, backend=args.backend, reindex_visual=args.reindex_visual)
            print(json.dumps({"status": "INDEXED", "project": cfg.project_name, **stats}))
            return 0

        hits = hybrid_search(cfg, args.query, top_k=args.k, backend=args.backend)
        answer = synthesize_grounded_answer(cfg, args.query, hits) if (args.ask and hits) else None

        if args.json:
            payload = {
                "project": cfg.project_name,
                "query": args.query,
                "hits": [
                    {
                        "id": h["id"],
                        "section": h["section"],
                        "source": h["source"],
                        "kind": h["kind"],
                        "location": h["location"],
                        "score": h["score"],
                        "text": h["document"],
                    }
                    for h in hits
                ],
                "answer": answer,
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 0

        print(f"\n=== Hybrid RRF Results [{cfg.project_name}] for: \"{args.query}\" ===\n")
        for h in hits:
            print(f"[{h['section']}] {h['source']} ({h['location']})  rrf={h['score']:.4f}")
            snippet = h["document"]
            print(f"  {snippet[:320]}{'...' if len(snippet) > 320 else ''}\n")
        if answer is not None:
            print("=== Grounded Synthesis ===\n")
            print(answer)
        return 0

    except Exception as exc:
        print(json.dumps({"status": "ERROR", "message": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
