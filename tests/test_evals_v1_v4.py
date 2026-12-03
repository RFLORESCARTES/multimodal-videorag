"""Adversarial Eval Suite V1-V4 (28 Cases) for multimodal-videorag."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
import pytest

from videorag.chunking import chunk_pdf, chunk_transcript, fmt_timestamp
from videorag.cli import main as cli_main
from videorag.config import list_projects, load_config
from videorag.frames import (
    collect_video_frames,
    compute_dhash,
    deduplicate_extracted_frames,
    dhash_from_pixels,
    hamming_distance,
    parse_ffmpeg_showinfo_pts,
)
from videorag.index import build_project_index, collect_project_chunks
from videorag.lexical import DeterministicBM25, tokenize
from videorag.manifest import diff_manifests, scan_local_folder, sync_manifest
from videorag.search import format_citation_location, hybrid_search, reciprocal_rank_fusion

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# BLOCK V1: Tri-Modal Temporal Alignment & Zero Silent Caption Loss (8 Cases)
# ==============================================================================


def test_v1_01_fuses_speech_and_in_window_screen_ocr():
    transcript = {
        "source": "Mod1/lec1.mp4",
        "segments": [
            {"start": 0.0, "end": 20.0, "text": "Today we configure HTTP webhooks."},
            {"start": 20.0, "end": 44.0, "text": "Set the timeout header carefully."},
        ],
    }
    captions = [
        {
            "timestamp": 25.0,
            "tool_or_context": "Terminal",
            "ocr_text": "curl -X POST https://api.example.org/hook",
            "visual_summary": "Terminal command executing webhook test.",
        }
    ]
    chunks = chunk_transcript(transcript, "Mod1", window_s=45.0, overlap_s=10.0, frame_captions=captions)
    assert len(chunks) == 1
    assert "curl -X POST" in chunks[0].text
    assert chunks[0].metadata["has_visual"] is True


def test_v1_02_preserves_caption_during_speaker_silence_gap():
    """Regression test: slide shown at t=48.5s while speaker is silent [45.0..52.0] MUST NOT be dropped."""
    transcript = {
        "source": "Mod1/lec2.mp4",
        "segments": [
            {"start": 0.0, "end": 45.0, "text": "First part of the derivation."},
            {"start": 52.0, "end": 85.0, "text": "Now let us apply the formula we just saw."},
        ],
    }
    captions = [
        {
            "timestamp": 48.5,
            "tool_or_context": "Slide",
            "ocr_text": "KEY_SILENT_FORMULA: alpha = 0.95",
            "visual_summary": "Slide displayed silently during 7s pause.",
        }
    ]
    chunks = chunk_transcript(transcript, "Mod1", window_s=45.0, overlap_s=10.0, frame_captions=captions)
    combined = "\n".join(c.text for c in chunks)
    assert "KEY_SILENT_FORMULA: alpha = 0.95" in combined


def test_v1_03_preserves_opening_slide_at_timestamp_zero_before_speech():
    transcript = {
        "source": "Mod1/lec3.mp4",
        "segments": [{"start": 5.5, "end": 30.0, "text": "Good morning everyone."}],
    }
    captions = [
        {
            "timestamp": 0.0,
            "tool_or_context": "Title Slide",
            "ocr_text": "Course Title: Distributed Systems",
            "visual_summary": "Opening title card at t=0.0s.",
        }
    ]
    chunks = chunk_transcript(transcript, "Mod1", frame_captions=captions)
    assert len(chunks) == 1
    assert "Course Title: Distributed Systems" in chunks[0].text
    assert chunks[0].start == 0.0


def test_v1_04_preserves_post_speech_closing_slide():
    transcript = {
        "source": "Mod1/lec4.mp4",
        "segments": [{"start": 0.0, "end": 40.0, "text": "Thank you for watching."}],
    }
    captions = [
        {
            "timestamp": 49.0,
            "tool_or_context": "Outro Slide",
            "ocr_text": "References: DOI 10.1000/xyz",
            "visual_summary": "Closing bibliography card after speech ended.",
        }
    ]
    chunks = chunk_transcript(transcript, "Mod1", max_gap_attach_s=15.0, frame_captions=captions)
    assert any("DOI 10.1000/xyz" in c.text for c in chunks)


def test_v1_05_long_silent_stretch_emits_standalone_timestamped_chunk():
    transcript = {
        "source": "Mod1/lec5.mp4",
        "segments": [
            {"start": 0.0, "end": 20.0, "text": "Watch this silent live-coding demo."},
            {"start": 140.0, "end": 160.0, "text": "As you saw, the build succeeded."},
        ],
    }
    captions = [
        {
            "timestamp": 80.0,
            "tool_or_context": "IDE",
            "ocr_text": "docker compose up --build",
            "visual_summary": "Live terminal build at 00:01:20.",
        }
    ]
    chunks = chunk_transcript(transcript, "Mod1", window_s=45.0, max_gap_attach_s=15.0, frame_captions=captions)
    standalone = [c for c in chunks if c.metadata.get("standalone_visual")]
    assert len(standalone) == 1
    assert standalone[0].start == 80.0
    assert "docker compose up --build" in standalone[0].text


def test_v1_06_completely_silent_screen_recording_indexes_visual_captions():
    transcript = {"source": "Mod1/silent_demo.mp4", "segments": []}
    captions = [
        {"timestamp": 10.0, "tool_or_context": "UI", "ocr_text": "Step 1", "visual_summary": "Open settings."},
        {"timestamp": 70.0, "tool_or_context": "UI", "ocr_text": "Step 2", "visual_summary": "Save token."},
    ]
    chunks = chunk_transcript(transcript, "Mod1", window_s=45.0, frame_captions=captions)
    assert len(chunks) == 2
    assert chunks[0].start == 10.0
    assert chunks[1].start == 70.0


def test_v1_07_empty_transcript_and_empty_captions_returns_empty():
    assert chunk_transcript({"source": "empty.mp4", "segments": []}, "Mod1", frame_captions=[]) == []


def test_v1_08_chunk_pdf_skips_blank_pages_and_preserves_1based_page_numbers():
    doc = {
        "source": "deck.pdf",
        "pages": [
            {"page": 1, "text": "   \n  "},
            {"page": 2, "text": " Theorem 1: Convergence bound "},
        ],
    }
    chunks = chunk_pdf(doc, "Mod1")
    assert len(chunks) == 1
    assert chunks[0].page == 2
    assert chunks[0].kind == "pdf"


# ==============================================================================
# BLOCK V2: Perceptual dHash Deduplication, pts_time & Delta Sync (7 Cases)
# ==============================================================================


def test_v2_01_dhash_identical_and_near_identical_frames_have_low_hamming():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        img1 = Image.new("RGB", (64, 64), color=(25, 40, 60))
        img2 = Image.new("RGB", (64, 64), color=(26, 40, 60))  # tiny compression noise
        img1.save(d / "a.jpg")
        img2.save(d / "b.jpg")
        assert hamming_distance(compute_dhash(d / "a.jpg"), compute_dhash(d / "b.jpg")) <= 2


def test_v2_02_dhash_distinct_slides_exceed_hamming_threshold():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        img1 = Image.new("L", (64, 64))
        img2 = Image.new("L", (64, 64))
        for x in range(64):
            for y in range(64):
                img1.putpixel((x, y), 240 if x < 32 else 15)
                img2.putpixel((x, y), 240 if ((x // 8 + y // 8) % 2 == 0) else 15)
        img1.save(d / "slide1.jpg")
        img2.save(d / "slide2.jpg")
        assert hamming_distance(compute_dhash(d / "slide1.jpg"), compute_dhash(d / "slide2.jpg")) > 10


def test_v2_03_dhash_pixel_grid_validation_rejects_wrong_length():
    with pytest.raises(ValueError):
        dhash_from_pixels([0] * 10, hash_size=8)


def test_v2_04_parse_ffmpeg_showinfo_binds_exact_frame_index_ignoring_noise():
    stderr_sample = "\n".join([
        "Input #0, mov,mp4, from 'raw.mp4': pts_time:999.99 should be ignored",
        "[Parsed_showinfo_1 @ 0x123] n:   0 pts:  12000 pts_time:12.50 pos: 100 fmt:yuv420p",
        "[Parsed_showinfo_1 @ 0x123] n:   1 pts:  45800 pts_time:45.804 pos: 200 fmt:yuv420p",
    ])
    pts = parse_ffmpeg_showinfo_pts(stderr_sample)
    assert pts == {0: 12.5, 1: 45.8}


def test_v2_05_deduplicate_extracted_frames_preserves_timestamps_of_kept_slides():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        s1 = Image.new("L", (64, 64), color=20)
        s2 = Image.new("L", (64, 64), color=20)  # duplicate of s1
        s3 = Image.new("L", (64, 64))
        for x in range(64):
            for y in range(64):
                s3.putpixel((x, y), 250 if x % 16 < 8 else 10)
        s1.save(d / "frame_00001.jpg")
        s2.save(d / "frame_00002.jpg")
        s3.save(d / "frame_00003.jpg")

        kept = deduplicate_extracted_frames(d, pts_by_index={0: 5.0, 1: 9.0, 2: 34.2}, remove_duplicates=True)
        assert [k["filename"] for k in kept] == ["frame_00001.jpg", "frame_00003.jpg"]
        assert [k["timestamp"] for k in kept] == [5.0, 34.2]
        assert not (d / "frame_00002.jpg").exists()


def test_v2_06_diff_manifests_detects_added_modified_removed_and_clean_noop():
    old = [
        {"id": "1", "title": "a.pdf", "sha256": "h1", "fileSize": 10},
        {"id": "2", "title": "b.mp4", "sha256": "h2", "fileSize": 20},
        {"id": "3", "title": "c.pdf", "sha256": "h3", "fileSize": 30},
    ]
    new = [
        {"id": "1", "title": "a.pdf", "sha256": "h1", "fileSize": 10},
        {"id": "2", "title": "b.mp4", "sha256": "h2_updated", "fileSize": 25},
        {"id": "4", "title": "d.mp4", "sha256": "h4", "fileSize": 40},
    ]
    diff = diff_manifests(old, new)
    assert diff["status"] == "DELTA_DETECTED"
    assert [x["id"] for x in diff["added"]] == ["4"]
    assert [x["id"] for x in diff["modified"]] == ["2"]
    assert [x["id"] for x in diff["removed"]] == ["3"]

    noop = diff_manifests(new, new)
    assert noop["status"] == "CLEAN_NO_OP"
    assert noop["has_changes"] is False


def test_v2_07_local_folder_sync_creates_manifest_and_returns_clean_noop_on_rerun():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "projects").mkdir()
        raw_src = root / "lectures" / "Week_01"
        raw_src.mkdir(parents=True)
        (raw_src / "intro.mp4").write_bytes(b"fake-mp4-bytes")
        (raw_src / "slides.pdf").write_bytes(b"%PDF-1.4 fake")
        (raw_src / "notes.txt").write_text("ignored non-media file", encoding="utf-8")

        (root / "projects" / "local_test.yaml").write_text(
            "project_name: local_test\nsource_type: local\nlocal_source_dir: lectures\ndata_dir: data/local_test\n",
            encoding="utf-8",
        )
        cfg = load_config("local_test", root=root)
        st1 = sync_manifest(cfg, repo_root=root)
        assert st1["status"] == "DELTA_DETECTED"
        assert st1["total_files"] == 2
        assert len(st1["new_video_ids"]) == 1

        st2 = sync_manifest(cfg, repo_root=root)
        assert st2["status"] == "CLEAN_NO_OP"
        assert st2["has_changes"] is False


# ==============================================================================
# BLOCK V3: Hybrid RRF Search, JSON BM25 (Zero Pickle) & Citations (8 Cases)
# ==============================================================================


def test_v3_01_bilingual_and_snake_case_tokenization():
    toks = tokenize("Configuración de dhash_max_distance en módulo_óptico v2")
    assert "configuración" in toks
    assert "dhash_max_distance" in toks
    assert "módulo_óptico" in toks


def test_v3_02_deterministic_bm25_json_roundtrip_without_pickle():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bm25_index.json"
        bm25 = DeterministicBM25(
            ids=["c1", "c2"],
            documents=["faster_whisper GPU transcription", "ChromaDB reciprocal rank fusion"],
            metadatas=[{"kind": "transcript", "start": 12.0}, {"kind": "pdf", "page": 3}],
        )
        bm25.save_json(p)
        loaded = DeterministicBM25.load_json(p)
        hits = loaded.top_k("faster_whisper", k=2)
        assert len(hits) == 1
        assert hits[0]["id"] == "c1"


def test_v3_03_corrupted_bm25_json_schema_fails_safely():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.json"
        p.write_text('{"schema_version": "999.0"}', encoding="utf-8")
        with pytest.raises(ValueError):
            DeterministicBM25.load_json(p)


def test_v3_04_reciprocal_rank_fusion_deduplicates_and_rewards_consensus():
    fused = reciprocal_rank_fusion([["doc_a", "doc_b", "doc_c"], ["doc_b", "doc_d", "doc_a"]], k=60)
    top2_ids = [cid for cid, _ in fused[:2]]
    assert set(top2_ids) == {"doc_a", "doc_b"}
    # doc_b is rank 2 + rank 1 (1/62 + 1/61) > doc_a rank 1 + rank 3 (1/61 + 1/63)
    assert top2_ids[0] == "doc_b"


def test_v3_05_citation_formatting_for_timestamps_and_pdf_pages():
    assert fmt_timestamp(0.0) == "00:00:00"
    assert fmt_timestamp(754.6) == "00:12:35"
    assert fmt_timestamp(3661.0) == "01:01:01"
    assert format_citation_location({"kind": "pdf", "page": 7}) == "p.7"
    assert format_citation_location({"kind": "transcript", "start": 65.0}) == "00:01:05"


def test_v3_06_demo_project_indexes_and_retrieves_silent_pause_slide_via_rrf():
    with tempfile.TemporaryDirectory() as td:
        # Isolate index output into temp dir via env override
        cfg = load_config("demo", root=REPO_ROOT)
        temp_cfg = cfg.__class__(**{**cfg.__dict__, "data_dir": Path(td) / "demo_copy"})
        # Copy processed demo fixtures
        import shutil
        shutil.copytree(cfg.processed_dir, temp_cfg.processed_dir)

        stats = build_project_index(temp_cfg, backend="lite")
        assert stats["text_chunks"] >= 3
        assert temp_cfg.bm25_path.exists()
        assert not list(temp_cfg.data_dir.rglob("*.pkl"))

        hits = hybrid_search(temp_cfg, "rrf_score = sum(1.0 / (60 + rank))", top_k=3, backend="lite")
        assert len(hits) >= 1
        assert "rrf_score = sum" in hits[0]["document"]


def test_v3_07_orphan_visual_captions_without_transcript_file_are_indexed():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "projects").mkdir()
        cap_dir = root / "data" / "p1" / "processed" / "frame_captions" / "Sec1"
        cap_dir.mkdir(parents=True)
        (cap_dir / "screen_only.json").write_text(json.dumps({
            "source": "Sec1/screen_only.mp4",
            "captions": [{"filename": "f1.jpg", "timestamp": 14.0, "ocr_text": "ORPHAN_SCREEN_TOKEN", "visual_summary": "Diagram"}],
        }), encoding="utf-8")
        (root / "projects" / "p1.yaml").write_text("project_name: p1\nsource_type: local\ndata_dir: data/p1\n", encoding="utf-8")

        cfg = load_config("p1", root=root)
        ids, docs, _ = collect_project_chunks(cfg)
        assert len(ids) == 1
        assert "ORPHAN_SCREEN_TOKEN" in docs[0]


def test_v3_08_unmatched_query_on_empty_index_returns_clean_empty_list():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "projects").mkdir()
        (root / "projects" / "empty.yaml").write_text("project_name: empty\nsource_type: local\ndata_dir: data/empty\n", encoding="utf-8")
        cfg = load_config("empty", root=root)
        build_project_index(cfg, backend="lite")
        assert hybrid_search(cfg, "anything", backend="lite") == []


# ==============================================================================
# BLOCK V4: Packaging, Unified CLI & Anti-Leak Hygiene (5 Cases)
# ==============================================================================


def test_v4_01_config_validation_rejects_invalid_window_or_missing_drive_id():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "projects").mkdir()
        (root / "projects" / "bad_drive.yaml").write_text("source_type: drive\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_config("bad_drive", root=root)

        (root / "projects" / "bad_win.yaml").write_text(
            "source_type: local\nwindow_seconds: 10\noverlap_seconds: 15\n", encoding="utf-8"
        )
        with pytest.raises(ValueError):
            load_config("bad_win", root=root)


def test_v4_02_list_projects_ignores_underscore_templates():
    projs = list_projects(root=REPO_ROOT)
    assert "demo" in projs
    assert "_template" not in projs


def test_v4_03_cli_index_and_json_query_end_to_end(capsys, monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        import shutil
        work_data = Path(td) / "demo"
        shutil.copytree(REPO_ROOT / "data" / "demo" / "processed", work_data / "processed")
        monkeypatch.setenv("VIDEORAG_ROOT", str(REPO_ROOT))
        monkeypatch.setenv("VIDEORAG_DATA_DIR", str(work_data))

        rc_idx = cli_main(["index", "--project", "demo", "--backend", "lite"])
        assert rc_idx == 0
        capsys.readouterr()

        rc_qry = cli_main(["query", "perceptual dHash", "--project", "demo", "--backend", "lite", "--json"])
        assert rc_qry == 0
        out = json.loads(capsys.readouterr().out)
        assert out["project"] == "demo"
        assert len(out["hits"]) >= 1
        assert out["hits"][0]["location"] in {"00:00:00", "p.2"}


def test_v4_04_collect_video_frames_reads_meta_json_only_for_existing_files():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        Image.new("RGB", (32, 32), color=(1, 2, 3)).save(d / "frame_00001.jpg")
        (d / "frames_meta.json").write_text(json.dumps([
            {"filename": "frame_00001.jpg", "timestamp": 11.2, "dhash": "0000000000000000"},
            {"filename": "missing_frame.jpg", "timestamp": 22.0, "dhash": "ffffffffffffffff"},
        ]), encoding="utf-8")
        frames = collect_video_frames(d)
        assert len(frames) == 1
        assert frames[0]["timestamp"] == 11.2


def test_v4_05_repository_contains_zero_private_identifiers_drive_ids_or_pickles():
    """Ensure zero leakage of personal emails, keychain/LMS scrapers, hardcoded Drive IDs, or pickle."""
    import re
    forbidden_regexes = [
        r"@gmail\.com",
        r"@uc\.cl",
        r"Keychain",
        r"MoodleSession",
        r"pickle\.load",
        r"pickle\.dump",
        r"\b1[A-Za-z0-9_-]{32}\b",  # 33-char Google Drive folder/file IDs
    ]
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith((".git/", ".venv/", ".pytest_cache/")) or "__pycache__" in rel:
            continue
        assert path.suffix != ".pkl", f"Forbidden pickle artifact found: {rel}"
        if rel == "tests/test_evals_v1_v4.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_regexes:
            assert not re.search(pat, text), f"Forbidden pattern '{pat}' matched in {rel}"
