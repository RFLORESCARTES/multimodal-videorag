"""Pure-Python deterministic Okapi BM25 with JSON persistence (zero pickle)."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

from .manifest import atomic_write_json

TOKEN_RE = re.compile(r"[a-zA-Z0-9áéíóúüñÁÉÍÓÚÜÑ_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize multilingual technical text preserving snake_case identifiers and accents."""
    return TOKEN_RE.findall((text or "").lower())


class DeterministicBM25:
    """Self-contained Okapi BM25 index serialized safely to JSON (no pickle)."""

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError("ids, documents, and metadatas must have identical length")
        self.ids = list(ids)
        self.documents = list(documents)
        self.metadatas = list(metadatas)
        self.k1 = float(k1)
        self.b = float(b)

        self.doc_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        df_counts: Counter[str] = Counter()

        for doc in self.documents:
            toks = tokenize(doc)
            tf = dict(Counter(toks))
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df_counts[term] += 1

        n_docs = len(self.documents)
        self.avgdl = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 0.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df_counts.items()
        }

    def score_query(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        n_docs = len(self.documents)
        if not q_terms or n_docs == 0 or self.avgdl == 0.0:
            return [0.0] * n_docs

        scores = [0.0] * n_docs
        for i in range(n_docs):
            tf_map = self.doc_freqs[i]
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            total = 0.0
            for term in q_terms:
                freq = tf_map.get(term, 0)
                if freq <= 0:
                    continue
                idf_val = self.idf.get(term, 0.0)
                total += idf_val * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores[i] = total
        return scores

    def top_k(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        scores = self.score_query(query)
        ranked = sorted(
            (idx for idx, s in enumerate(scores) if s > 0.0),
            key=lambda idx: (-scores[idx], self.ids[idx]),
        )
        return [
            {
                "id": self.ids[idx],
                "document": self.documents[idx],
                "metadata": self.metadatas[idx],
                "bm25_score": scores[idx],
            }
            for idx in ranked[:k]
        ]

    def save_json(self, path: Path) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "k1": self.k1,
            "b": self.b,
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }
        atomic_write_json(path, payload)

    @classmethod
    def load_json(cls, path: Path) -> "DeterministicBM25":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError(f"Unsupported or corrupted BM25 JSON schema in {path}")
        return cls(
            ids=raw["ids"],
            documents=raw["documents"],
            metadatas=raw["metadatas"],
            k1=float(raw.get("k1", 1.5)),
            b=float(raw.get("b", 0.75)),
        )
