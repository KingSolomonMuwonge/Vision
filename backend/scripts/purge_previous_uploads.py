#!/usr/bin/env python3
"""One-shot, guarded cleanup of old Vision video uploads and their analysis artifacts.

This command is intended to run once from the Railway service container with
its persistent volume mounted. It deliberately preserves the SQLite database
file/schema, camera/application data, and model caches.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]


def configured_path(name: str, default: str | Path) -> Path:
    raw = Path(os.getenv(name, str(default)))
    if not raw.is_absolute():
        raw = APP_ROOT / raw
    return raw.resolve()


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def folder_size(path: Path) -> tuple[int, int]:
    file_count = 0
    byte_count = 0
    if not path.exists():
        return file_count, byte_count
    for current, directories, files in os.walk(path, followlinks=False):
        directories[:] = [
            name for name in directories
            if not (Path(current) / name).is_symlink()
        ]
        for name in files:
            item = Path(current) / name
            try:
                if item.is_symlink():
                    continue
                if item.is_file():
                    file_count += 1
                    byte_count += item.stat().st_size
            except OSError:
                continue
    return file_count, byte_count


def remove_folder_contents(path: Path) -> tuple[int, int]:
    files, size = folder_size(path)
    if path.is_symlink():
        raise RuntimeError(f"Refusing to follow a symlink at cleanup target: {path}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return files, size


def main() -> int:
    volume = Path(os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "/app/data")).resolve()
    data_dir = configured_path("VISION_DATA_DIR", "data")
    upload_dir = configured_path("VISION_UPLOAD_DIR", "data/uploads")
    upload_temp_dir = configured_path(
        "VISION_UPLOAD_TEMP_DIR", data_dir / "upload_sessions"
    )
    analysis_dir = (data_dir / "analysis").resolve()
    database_path = data_dir / "vision.db"

    if not volume.is_dir():
        raise RuntimeError("Railway persistent-volume mount is not available; nothing was deleted.")
    if not is_within(data_dir, volume):
        raise RuntimeError("VISION_DATA_DIR is outside the Railway volume; refusing cleanup.")
    if not database_path.is_file() or not is_within(database_path.resolve(), volume):
        raise RuntimeError("Vision database was not found inside the Railway volume; refusing cleanup.")

    targets = [upload_dir, upload_temp_dir, analysis_dir]
    for target in targets:
        if target == volume or target == data_dir or not is_within(target, volume):
            raise RuntimeError(f"Unsafe cleanup target outside the expected volume folders: {target}")
        if target.is_symlink():
            raise RuntimeError(f"Refusing to follow a symlink at cleanup target: {target}")
    for index, left in enumerate(targets):
        for right in targets[index + 1:]:
            if left == right or is_within(left, right) or is_within(right, left):
                raise RuntimeError("Cleanup folders overlap; refusing to delete ambiguous paths.")

    with sqlite3.connect(database_path, timeout=30) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        required = {"videos", "analysis_jobs", "object_detections", "upload_sessions", "upload_chunks"}
        if not required.issubset(tables):
            raise RuntimeError("Vision database schema is incomplete; refusing cleanup.")

        video_rows = connection.execute(
            "SELECT storage_path FROM videos"
        ).fetchall()
        # All database-referenced originals must resolve inside the configured
        # uploads folder. A mismatch is treated as a safety failure.
        for row in video_rows:
            candidate = Path(row["storage_path"])
            if not candidate.is_absolute():
                candidate = APP_ROOT / candidate
            candidate = candidate.resolve()
            if not is_within(candidate, upload_dir):
                raise RuntimeError(
                    "A stored video path is outside VISION_UPLOAD_DIR; refusing cleanup."
                )

        counts = {
            "videos": connection.execute("SELECT COUNT(*) FROM videos").fetchone()[0],
            "analysis_jobs": connection.execute("SELECT COUNT(*) FROM analysis_jobs").fetchone()[0],
            "object_detections": connection.execute("SELECT COUNT(*) FROM object_detections").fetchone()[0],
            "upload_sessions": connection.execute("SELECT COUNT(*) FROM upload_sessions").fetchone()[0],
            "upload_chunks": connection.execute("SELECT COUNT(*) FROM upload_chunks").fetchone()[0],
        }

    removed_files = 0
    recovered_bytes = 0
    for target in targets:
        file_count, byte_count = remove_folder_contents(target)
        removed_files += file_count
        recovered_bytes += byte_count

    # Clear only video-related rows; keep the database file and its schema.
    with sqlite3.connect(database_path, timeout=30) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM object_detections")
        connection.execute("DELETE FROM analysis_jobs")
        connection.execute("DELETE FROM videos")
        connection.execute("DELETE FROM upload_chunks")
        connection.execute("DELETE FROM upload_sessions")
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("VACUUM")

    free_bytes = shutil.disk_usage(volume).free
    result = {
        "event": "vision_previous_uploads_purged",
        "volume_mount": str(volume),
        "removed_files": removed_files,
        "estimated_bytes_recovered_from_files": recovered_bytes,
        "cleared_database_rows": counts,
        "remaining_video_records": 0,
        "remaining_analysis_job_records": 0,
        "database_file_and_schema_preserved": True,
        "model_caches_touched": False,
        "free_bytes_after_cleanup": free_bytes,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({
            "event": "vision_previous_uploads_purge_failed",
            "error": str(error),
            "deleted_data_may_be_partial": True,
        }), file=sys.stderr, flush=True)
        raise SystemExit(1)
