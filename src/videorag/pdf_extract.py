"""Incremental PDF text extractor (one record per page)."""
from __future__ import annotations

from pathlib import Path

from .config import ProjectConfig
from .manifest import atomic_write_json


def extract_project_pdfs(cfg: ProjectConfig) -> int:
    src_root = cfg.local_source_dir if (cfg.source_type == "local" and cfg.local_source_dir) else cfg.raw_dir
    if not src_root or not src_root.exists():
        return 0

    import fitz  # PyMuPDF

    pdfs = sorted(p for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    extracted = 0
    for pdf_path in pdfs:
        rel: Path = pdf_path.relative_to(src_root)
        out_path = cfg.pdf_text_dir / rel.with_suffix(".json")
        if out_path.exists():
            continue
        with fitz.open(pdf_path) as doc:
            pages = [{"page": i + 1, "text": doc[i].get_text().strip()} for i in range(len(doc))]
            payload = {"source": rel.as_posix(), "n_pages": len(doc), "pages": pages}
        atomic_write_json(out_path, payload)
        extracted += 1
    return extracted
