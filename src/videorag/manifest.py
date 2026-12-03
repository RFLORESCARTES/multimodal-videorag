"""Incremental manifest scanner & delta detector for local folders and Google Drive."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from .config import ProjectConfig

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
SUPPORTED_EXTS = {".mp4": "video/mp4", ".mkv": "video/x-matroska", ".mov": "video/quicktime", ".pdf": "application/pdf"}


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scan_local_folder(root_dir: Path) -> list[dict[str, Any]]:
    """Scan a local directory of videos/PDFs into a deterministic manifest."""
    if not root_dir.exists():
        raise FileNotFoundError(f"Local source directory does not exist: {root_dir}")

    items: list[dict[str, Any]] = []
    for fpath in sorted(p for p in root_dir.rglob("*") if p.is_file() and not p.name.startswith(".")):
        ext = fpath.suffix.lower()
        mime = SUPPORTED_EXTS.get(ext) or (mimetypes.guess_type(fpath.name)[0] or "application/octet-stream")
        if ext not in SUPPORTED_EXTS:
            continue
        rel = fpath.relative_to(root_dir)
        section = rel.parts[0] if len(rel.parts) > 1 else "General"
        stat = fpath.stat()
        rel_posix = rel.as_posix()
        stable_id = hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:24]
        items.append({
            "id": stable_id,
            "title": fpath.name,
            "relPath": rel_posix,
            "mimeType": mime,
            "fileSize": int(stat.st_size),
            "section": section,
            "modifiedTime": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "sha256": sha256_file(fpath),
        })
    items.sort(key=lambda x: (x["section"], x["title"], x["id"]))
    return items


def diff_manifests(old_items: list[dict[str, Any]], new_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute added, modified, and removed items between two manifests."""
    old_by_id = {item["id"]: item for item in old_items if "id" in item}
    new_by_id = {item["id"]: item for item in new_items if "id" in item}

    added = [item for fid, item in new_by_id.items() if fid not in old_by_id]
    removed = [item for fid, item in old_by_id.items() if fid not in new_by_id]
    modified: list[dict[str, Any]] = []

    for fid, new_item in new_by_id.items():
        if fid not in old_by_id:
            continue
        old_item = old_by_id[fid]
        if new_item.get("sha256") and old_item.get("sha256"):
            changed = new_item["sha256"] != old_item["sha256"]
        elif new_item.get("md5Checksum") and old_item.get("md5Checksum"):
            changed = new_item["md5Checksum"] != old_item["md5Checksum"]
        elif new_item.get("modifiedTime") and old_item.get("modifiedTime"):
            changed = new_item["modifiedTime"] != old_item["modifiedTime"]
        else:
            changed = (
                new_item.get("title") != old_item.get("title")
                or int(new_item.get("fileSize", 0)) != int(old_item.get("fileSize", 0))
            )
        if changed:
            modified.append(new_item)

    has_changes = bool(added or modified or removed)
    return {
        "status": "DELTA_DETECTED" if has_changes else "CLEAN_NO_OP",
        "added": added,
        "modified": modified,
        "removed": removed,
        "has_changes": has_changes,
    }


def _get_drive_service(root_dir: Path, interactive_auth: bool = False) -> Any:
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    sa_path = Path(os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE", root_dir / "credentials" / "service_account.json"))
    if sa_path.exists():
        creds = service_account.Credentials.from_service_account_file(str(sa_path), scopes=SCOPES)
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    token_path = Path(os.environ.get("GOOGLE_OAUTH_TOKEN_FILE", root_dir / "credentials" / "drive_token.json"))
    secrets_path = Path(os.environ.get("GOOGLE_CLIENT_SECRETS_FILE", root_dir / "credentials" / "client_secrets.json"))

    creds = Credentials.from_authorized_user_file(str(token_path), SCOPES) if token_path.exists() else None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
    elif not creds or not creds.valid:
        if not interactive_auth:
            raise RuntimeError("Valid Google Drive credentials not found. Configure service_account.json or run with --auth.")
        if not secrets_path.exists():
            raise FileNotFoundError(f"Missing OAuth client_secrets.json at {secrets_path}")
        flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
        creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def list_drive_folder_recursive(service: Any, root_folder_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    def _walk(folder_id: str, section: str | None) -> None:
        page_token: str | None = None
        while True:
            resp = service.files().list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name, mimeType, size, modifiedTime, md5Checksum, shortcutDetails)",
                pageSize=200,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                pageToken=page_token,
            ).execute()
            for f in resp.get("files", []):
                mime = f.get("mimeType", "")
                if mime == SHORTCUT_MIME:
                    details = f.get("shortcutDetails", {})
                    if details.get("targetMimeType") == FOLDER_MIME and details.get("targetId"):
                        _walk(details["targetId"], section or f["name"])
                    continue
                if mime == FOLDER_MIME:
                    _walk(f["id"], section or f["name"])
                    continue
                items.append({
                    "id": f["id"],
                    "title": f["name"],
                    "mimeType": mime,
                    "fileSize": int(f.get("size", 0) or 0),
                    "parentId": folder_id,
                    "section": section or "General",
                    "modifiedTime": f.get("modifiedTime", ""),
                    "md5Checksum": f.get("md5Checksum", ""),
                })
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    _walk(root_folder_id, None)
    items.sort(key=lambda x: (x["section"], x["title"], x["id"]))
    return items


def sync_manifest(cfg: ProjectConfig, repo_root: Path, interactive_auth: bool = False) -> dict[str, Any]:
    """Synchronize local folder or Google Drive folder into manifest.json & sync_state.json."""
    if cfg.source_type == "local":
        src_dir = cfg.local_source_dir or cfg.raw_dir
        new_items = scan_local_folder(src_dir)
    else:
        assert cfg.drive_folder_id is not None
        service = _get_drive_service(repo_root, interactive_auth=interactive_auth)
        new_items = list_drive_folder_recursive(service, cfg.drive_folder_id)

    old_items: list[dict[str, Any]] = []
    if cfg.manifest_path.exists():
        old_items = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))

    diff = diff_manifests(old_items, new_items)
    atomic_write_json(cfg.manifest_path, new_items)

    state = {
        "project": cfg.project_name,
        "source_type": cfg.source_type,
        "status": diff["status"],
        "last_sync": datetime.now(timezone.utc).isoformat(),
        "total_files": len(new_items),
        "added": len(diff["added"]),
        "modified": len(diff["modified"]),
        "removed": len(diff["removed"]),
        "has_changes": diff["has_changes"],
        "new_video_ids": [
            x["id"] for x in (diff["added"] + diff["modified"])
            if str(x.get("mimeType", "")).startswith("video/")
        ],
    }
    atomic_write_json(cfg.sync_state_path, state)
    return state
