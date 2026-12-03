# Multimodal VideoRAG

[![CI](https://github.com/RFLORESCARTES/multimodal-videorag/actions/workflows/ci.yml/badge.svg)](https://github.com/RFLORESCARTES/multimodal-videorag/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-black)](LICENSE)

**Tri-modal Retrieval-Augmented Generation over long-form videos and slide decks—returning exact `HH:MM:SS` video timestamps and PDF page citations.**

Transcripts alone miss code, diagrams, and formulas shown silently on screen. Feeding raw multi-hour video files directly into vision LLMs wastes millions of tokens and blurs temporal localization.

`multimodal-videorag` fuses **speech transcripts** (Whisper `large-v3`), **perceptually deduplicated screen keyframes** (`dHash` + VLM OCR), and **companion PDFs** into a hybrid dense + lexical (`BM25` + `RRF`) index with zero `pickle` files and optional **zero-local-disk serverless GPU execution** on Modal.

---

## Key Features

- **Tri-Modal Temporal Alignment (Zero Silent Drops):** Sliding speech windows fuse verbatim VLM screen OCR—preserving opening title slides (`00:00:00`), slides shown during speaker pauses, and silent screen-recording demos.
- **Perceptual `dHash` Keyframe Filtering (`>80%` VLM Cost Reduction):** Scene-change frames extracted by `ffmpeg` (`showinfo` exact `pts_time` binding) are filtered via 64-bit Hamming distance (`<= 4` bits) before calling a VLM.
- **Hybrid Retrieval (`Vector + JSON BM25` via `RRF`):** Reciprocal Rank Fusion (`k=60`) combines semantic similarity with exact lexical matching on code symbols, CLI flags, and technical identifiers—persisted as safe JSON (`0` `pickle` artifacts).
- **Local Folder or Zero-Disk Serverless Cloud:** Run locally in seconds (`--backend lite` or `chroma`), or process tens of gigabytes of video directly from Google Drive onto Modal T4 GPUs without filling local storage.

---

## 30-Second Quickstart (Offline Demo)

Requires **Python 3.10+**. No API keys or GPU setup needed for the included fixture:

```bash
git clone https://github.com/RFLORESCARTES/multimodal-videorag.git
cd multimodal-videorag
python3 -m venv .venv
.venv/bin/pip install -e .

# 1. Build the hybrid tri-modal index on the included demo fixture
.venv/bin/videorag index --project demo --backend lite

# 2. Query across speech, screen OCR (including silent pauses), and PDF slides
.venv/bin/videorag query "How does perceptual dHash reduce VLM token costs?" --project demo --backend lite

# 3. Emit structured JSON for agents or MCP servers
.venv/bin/videorag query "Reciprocal Rank Fusion formula" --project demo --backend lite --json
```

---

## Full Production Install (ChromaDB, PDFs, Gemini VLM & Modal GPU)

Install only the extras your workflow needs:

```bash
# Dense multilingual + CLIP embeddings (ChromaDB + SentenceTransformers) and PyMuPDF
.venv/bin/pip install -e ".[embeddings,pdf]"

# Full cloud stack (+ Gemini Flash VLM, Google Drive delta sync, and Modal GPU worker)
.venv/bin/pip install -e ".[full]"
```

### End-to-End Cloud Workflow

1. Copy `projects/_template.yaml` to `projects/my_course.yaml` (`source_type: local` or `drive`).
2. Compute incremental manifest delta (`CLEAN_NO_OP` when unchanged):
   ```bash
   .venv/bin/videorag sync --project my_course
   ```
3. *(Optional — Zero-Disk GPU)* Transcribe videos with `faster-whisper` (`large-v3`) and extract `dHash`-deduplicated keyframes on Modal:
   ```bash
   MODAL_VOLUME_NAME=my-course-videorag-data .venv/bin/modal run modal_app/process_videos.py \
     --manifest-path data/my_course/index/manifest.json --language en
   ```
4. Extract PDF pages, caption unique keyframes with VLM + OCR, and update the hybrid index:
   ```bash
   .venv/bin/videorag extract-pdf --project my_course
   GEMINI_API_KEY=... .venv/bin/videorag enrich --project my_course
   .venv/bin/videorag index --project my_course
   ```
5. Search or synthesize a strictly cited answer:
   ```bash
   .venv/bin/videorag query "webhook retry configuration" --project my_course --k 5 --ask
   ```

---

## JSON Output Contract (`--json`)

```json
{
  "project": "demo",
  "query": "Reciprocal Rank Fusion formula",
  "hits": [
    {
      "id": "Module_01/intro_videorag.mp4.json::c0",
      "section": "Module_01",
      "source": "Module_01/intro_videorag.mp4",
      "kind": "transcript",
      "location": "00:00:00",
      "score": 0.032787,
      "text": "... [Screen @ 00:00:48 - Code Slide]: Formula slide shown during speaker pause... | OCR: rrf_score = sum(1.0 / (60 + rank))"
    }
  ],
  "answer": null
}
```

---

## Running Tests

```bash
.venv/bin/pip install pytest
.venv/bin/pytest -v
```

## License

MIT © [Raúl Flores Cartes](https://github.com/RFLORESCARTES) — see [`LICENSE`](LICENSE).
