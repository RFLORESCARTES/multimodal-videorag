"""OS-agnostic multi-project configuration loader for multimodal-videorag."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import yaml


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectConfig:
    project_name: str
    source_type: str  # "local" | "drive"
    local_source_dir: Path | None
    drive_folder_id: str | None
    language: str
    data_dir: Path
    modal_volume: str
    text_embedding_model: str
    clip_embedding_model: str
    vlm_model: str
    window_seconds: float
    overlap_seconds: float
    max_gap_attach_seconds: float
    dhash_max_distance: int

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def transcripts_dir(self) -> Path:
        return self.processed_dir / "transcripts"

    @property
    def frames_dir(self) -> Path:
        return self.processed_dir / "frames"

    @property
    def frame_captions_dir(self) -> Path:
        return self.processed_dir / "frame_captions"

    @property
    def pdf_text_dir(self) -> Path:
        return self.processed_dir / "pdf_text"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / "manifest.json"

    @property
    def sync_state_path(self) -> Path:
        return self.index_dir / "sync_state.json"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma"

    @property
    def bm25_path(self) -> Path:
        return self.index_dir / "bm25_index.json"

    @property
    def lite_vectors_path(self) -> Path:
        return self.index_dir / "vectors_local.json"


def load_config(project: str = "demo", root: Path | None = None) -> ProjectConfig:
    """Load projects/<project>.yaml and resolve paths relative to root."""
    base = root or Path(os.environ.get("VIDEORAG_ROOT", _repo_root()))
    cfg_path = base / "projects" / f"{project}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Project configuration not found for '{project}': {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML mapping in {cfg_path}")

    source_type = str(raw.get("source_type", "drive" if raw.get("drive_folder_id") else "local")).lower()
    if source_type not in {"local", "drive"}:
        raise ValueError(f"source_type must be 'local' or 'drive', got '{source_type}'")

    drive_id = str(raw["drive_folder_id"]).strip() if raw.get("drive_folder_id") else None
    if source_type == "drive" and not drive_id:
        raise ValueError(f"Project '{project}' has source_type='drive' without drive_folder_id")

    local_src_raw = raw.get("local_source_dir")
    local_src: Path | None = None
    if local_src_raw:
        p = Path(str(local_src_raw))
        local_src = p if p.is_absolute() else (base / p)

    data_rel = Path(os.environ.get("VIDEORAG_DATA_DIR", raw.get("data_dir", f"data/{project}")))
    data_dir = data_rel if data_rel.is_absolute() else (base / data_rel)

    window_s = float(raw.get("window_seconds", 45.0))
    overlap_s = float(raw.get("overlap_seconds", 10.0))
    if window_s <= 0 or overlap_s < 0 or overlap_s >= window_s:
        raise ValueError("Require window_seconds > 0 and 0 <= overlap_seconds < window_seconds")

    return ProjectConfig(
        project_name=str(raw.get("project_name", project)),
        source_type=source_type,
        local_source_dir=local_src,
        drive_folder_id=drive_id,
        language=str(raw.get("language", "en")),
        data_dir=data_dir,
        modal_volume=str(raw.get("modal_volume", f"{project}-videorag-data")),
        text_embedding_model=str(raw.get("text_embedding_model", "paraphrase-multilingual-mpnet-base-v2")),
        clip_embedding_model=str(raw.get("clip_embedding_model", "clip-ViT-B-32")),
        vlm_model=str(raw.get("vlm_model", "gemini-2.5-flash")),
        window_seconds=window_s,
        overlap_seconds=overlap_s,
        max_gap_attach_seconds=float(raw.get("max_gap_attach_seconds", 15.0)),
        dhash_max_distance=int(raw.get("dhash_max_distance", 4)),
    )


def list_projects(root: Path | None = None) -> list[str]:
    """List configured projects under projects/*.yaml (excluding _template*)."""
    base = root or Path(os.environ.get("VIDEORAG_ROOT", _repo_root()))
    projects_dir = base / "projects"
    if not projects_dir.exists():
        return []
    return sorted(p.stem for p in projects_dir.glob("*.yaml") if not p.name.startswith("_"))
