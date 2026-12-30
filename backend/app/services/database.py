"""SQLite persistence, schema migrations and recovery for Vision."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

DATA_DIR = Path(os.getenv("VISION_DATA_DIR", "data"))
DB_PATH = DATA_DIR / "vision.db"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 20000")
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection() as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_jobs (
                id TEXT PRIMARY KEY,
                video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS object_detections (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES analysis_jobs(id) ON DELETE CASCADE,
                frame_number INTEGER NOT NULL,
                timestamp_seconds REAL NOT NULL,
                tracking_id INTEGER,
                class_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                frame_width INTEGER NOT NULL,
                frame_height INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_object_detections_job_time
                ON object_detections(job_id, timestamp_seconds);

            CREATE INDEX IF NOT EXISTS idx_analysis_jobs_status_created
                ON analysis_jobs(status, created_at);

            CREATE TABLE IF NOT EXISTS upload_sessions (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                chunk_size INTEGER NOT NULL,
                expected_chunks INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS upload_chunks (
                upload_id TEXT NOT NULL REFERENCES upload_sessions(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (upload_id, chunk_index)
            );
            """
        )

        detection_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(object_detections)").fetchall()
        }
        if "tracking_id" not in detection_columns:
            connection.execute("ALTER TABLE object_detections ADD COLUMN tracking_id INTEGER")

        existing_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(analysis_jobs)").fetchall()
        }
        migrations = {
            "progress": "REAL NOT NULL DEFAULT 0",
            "processed_frames": "INTEGER NOT NULL DEFAULT 0",
            "total_frames": "INTEGER NOT NULL DEFAULT 0",
            "detection_count": "INTEGER NOT NULL DEFAULT 0",
            "duration_seconds": "REAL",
            "summary_json": "TEXT",
            "preview_path": "TEXT",
            "annotated_video_path": "TEXT",
            "model_name": "TEXT",
            "message": "TEXT NOT NULL DEFAULT 'Queued for processing'",
            "error": "TEXT",
            "started_at": "TEXT",
            "completed_at": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in existing_columns:
                connection.execute(
                    f"ALTER TABLE analysis_jobs ADD COLUMN {column} {definition}"
                )


def recover_interrupted_jobs() -> list[str]:
    """Requeue unfinished jobs after a process restart and discard partial output."""
    now = datetime.now(UTC).isoformat()
    preview_paths: list[str] = []
    annotated_video_paths: list[str] = []

    with get_connection() as connection:
        interrupted = connection.execute(
            """SELECT id, preview_path, annotated_video_path, summary_json
               FROM analysis_jobs
               WHERE status IN ('queued', 'processing')"""
        ).fetchall()

        job_ids = [row["id"] for row in interrupted]
        preview_paths = [row["preview_path"] for row in interrupted if row["preview_path"]]
        annotated_video_paths = [row["annotated_video_path"] for row in interrupted if row["annotated_video_path"]]
        recoverable_target_configs: list[tuple[str, str]] = []
        target_reference_root = (DATA_DIR / "analysis" / "target-references").resolve()
        for row in interrupted:
            try:
                saved_summary = json.loads(row["summary_json"] or "{}")
                target_config = saved_summary.get("target_search")
                reference_path = Path(str(target_config.get("reference_path", ""))).resolve()
                if (
                    isinstance(target_config, dict)
                    and reference_path.is_file()
                    and target_reference_root in reference_path.parents
                ):
                    recoverable_target_configs.append((
                        json.dumps({"target_search": target_config}),
                        str(row["id"]),
                    ))
            except (AttributeError, TypeError, ValueError, OSError):
                # A malformed or stale target config must not prevent recovery
                # of the underlying video-analysis queue.
                continue

        if job_ids:
            connection.executemany(
                "DELETE FROM object_detections WHERE job_id = ?",
                [(job_id,) for job_id in job_ids],
            )
            connection.execute(
                """UPDATE analysis_jobs
                   SET status = 'queued',
                       progress = 0,
                       processed_frames = 0,
                       total_frames = 0,
                       detection_count = 0,
                       duration_seconds = NULL,
                       summary_json = NULL,
                       preview_path = NULL,
                       annotated_video_path = NULL,
                       model_name = NULL,
                       error = NULL,
                       started_at = NULL,
                       completed_at = NULL,
                       message = 'Analysis requeued after an API restart.'
                   WHERE status IN ('queued', 'processing')"""
            )
            if recoverable_target_configs:
                connection.executemany(
                    "UPDATE analysis_jobs SET summary_json = ? WHERE id = ?",
                    recoverable_target_configs,
                )

        connection.execute(
            """UPDATE analysis_jobs
               SET status = 'failed',
                   progress = 0,
                   message = 'This job predates the object-detection worker. Please run analysis again.',
                   error = 'Legacy awaiting_engine job',
                   completed_at = ?
               WHERE status = 'awaiting_engine'""",
            (now,),
        )

        queued = connection.execute(
            "SELECT id FROM analysis_jobs WHERE status = 'queued' ORDER BY created_at ASC"
        ).fetchall()

    for raw_path in preview_paths + annotated_video_paths:
        try:
            Path(raw_path).unlink(missing_ok=True)
        except OSError:
            pass

    return [row["id"] for row in queued]


def count_active_analysis_jobs() -> int:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS count FROM analysis_jobs WHERE status IN ('queued', 'processing')"
        ).fetchone()
    return int(row["count"])


def list_queued_analysis_jobs(limit: int = 100) -> list[str]:
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id FROM analysis_jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT ?",
            (limit,),
        ).fetchall()
    return [row["id"] for row in rows]


def cleanup_stale_upload_sessions(max_age_hours: int = 24) -> list[str]:
    """Delete abandoned upload-session records older than the configured age."""
    from datetime import timedelta

    cutoff = (datetime.now(UTC) - timedelta(hours=max_age_hours)).isoformat()
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id FROM upload_sessions WHERE created_at < ?",
            (cutoff,),
        ).fetchall()
        upload_ids = [row["id"] for row in rows]
        if upload_ids:
            connection.executemany(
                "DELETE FROM upload_sessions WHERE id = ?",
                [(upload_id,) for upload_id in upload_ids],
            )
    return upload_ids


def _directory_size(path: Path) -> int:
    """Return the size of regular files in a directory without following symlinks."""
    total = 0
    if not path.is_dir():
        return 0
    for root, directories, files in os.walk(path, followlinks=False):
        directories[:] = [
            name for name in directories
            if not (Path(root) / name).is_symlink()
        ]
        for name in files:
            candidate = Path(root) / name
            try:
                if candidate.is_file() and not candidate.is_symlink():
                    total += candidate.stat().st_size
            except OSError:
                continue
    return total


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def cleanup_legacy_local_videos(
    video_ids: list[str],
    upload_dir: Path | None = None,
) -> dict:
    """Delete explicitly selected legacy local uploads and their derived analysis files.

    Appwrite-backed videos and active jobs are never removed by this routine. Local
    paths must resolve beneath VISION_UPLOAD_DIR, and analysis artifacts must resolve
    beneath DATA_DIR/analysis, so a bad database path cannot delete unrelated files.

    Local files are removed before SQLite rows so a nearly-full Railway volume gains
    space before the cascading database write is attempted.
    """
    requested_ids = list(dict.fromkeys(
        str(video_id).strip() for video_id in video_ids if str(video_id).strip()
    ))
    if not requested_ids:
        return {"deleted": [], "skipped": [], "bytes_freed": 0}

    data_root = DATA_DIR.resolve()
    configured_upload_root = upload_dir or Path(
        os.getenv("VISION_UPLOAD_DIR", str(data_root / "uploads"))
    )
    upload_root = configured_upload_root.resolve()
    analysis_root = (data_root / "analysis").resolve()
    target_reference_root = (analysis_root / "target-references").resolve()
    if not _is_within(upload_root, data_root) or upload_root == data_root:
        raise ValueError("The configured upload directory is not inside the Vision data volume.")

    candidates: list[dict] = []
    skipped: list[dict] = []
    source_paths: list[Path] = []
    job_directories: list[Path] = []
    target_reference_paths: list[Path] = []

    # Read and validate every candidate before removing any file.
    with get_connection() as connection:
        for video_id in requested_ids:
            video = connection.execute(
                "SELECT id, storage_path, size_bytes FROM videos WHERE id = ?",
                (video_id,),
            ).fetchone()
            if video is None:
                skipped.append({"video_id": video_id, "reason": "video record not found"})
                continue

            storage_path = str(video["storage_path"] or "")
            if storage_path.startswith("appwrite://"):
                skipped.append({"video_id": video_id, "reason": "video is stored in Appwrite, not on the Railway volume"})
                continue

            source_path = Path(storage_path).resolve()
            if not _is_within(source_path, upload_root) or source_path == upload_root:
                skipped.append({"video_id": video_id, "reason": "source path is outside the configured local uploads directory"})
                continue

            jobs = connection.execute(
                """SELECT id, status, summary_json
                   FROM analysis_jobs WHERE video_id = ?""",
                (video_id,),
            ).fetchall()
            active_jobs = [
                str(job["id"])
                for job in jobs
                if str(job["status"]).casefold() in {"queued", "processing"}
            ]
            if active_jobs:
                skipped.append({
                    "video_id": video_id,
                    "reason": "video has an active analysis job",
                    "active_jobs": active_jobs,
                })
                continue

            candidates.append({
                "video_id": video_id,
                "filename_bytes": int(video["size_bytes"] or 0),
                "analysis_jobs": len(jobs),
            })
            source_paths.append(source_path)

            for job in jobs:
                job_id = str(job["id"])
                job_directory = (analysis_root / job_id).resolve()
                if _is_within(job_directory, analysis_root) and job_directory != analysis_root:
                    job_directories.append(job_directory)

                try:
                    summary = json.loads(job["summary_json"] or "{}")
                    target_search = summary.get("target_search") or {}
                    raw_reference = target_search.get("reference_path")
                    if raw_reference:
                        reference_path = Path(str(raw_reference)).resolve()
                        if (
                            _is_within(reference_path, target_reference_root)
                            and reference_path != target_reference_root
                        ):
                            target_reference_paths.append(reference_path)
                except (AttributeError, TypeError, ValueError, OSError):
                    # Malformed historical summaries must not prevent a safe video cleanup.
                    pass

    # Free large source/media files first. If a later SQLite write still fails,
    # the routine can safely be retried: absent files are harmless and the DB rows
    # are left in place until their cascade succeeds.
    bytes_freed = 0
    for source_path in dict.fromkeys(source_paths):
        try:
            if source_path.is_file() and not source_path.is_symlink():
                bytes_freed += source_path.stat().st_size
                source_path.unlink(missing_ok=True)
        except OSError:
            continue

    for job_directory in dict.fromkeys(job_directories):
        bytes_freed += _directory_size(job_directory)
        shutil.rmtree(job_directory, ignore_errors=True)

    for reference_path in dict.fromkeys(target_reference_paths):
        try:
            if reference_path.is_file() and not reference_path.is_symlink():
                bytes_freed += reference_path.stat().st_size
                reference_path.unlink(missing_ok=True)
        except OSError:
            continue

    # Now that file space has been released, remove video metadata. ON DELETE
    # CASCADE removes their obsolete analysis jobs and object-detection rows.
    deleted_rows: list[dict] = []
    if candidates:
        with get_connection() as connection:
            for candidate in candidates:
                cursor = connection.execute(
                    "DELETE FROM videos WHERE id = ?",
                    (candidate["video_id"],),
                )
                if cursor.rowcount:
                    deleted_rows.append(candidate)

    # Truncate committed WAL pages after the cascading deletes. VACUUM is
    # intentionally not automatic because it can require another full copy
    # of a large SQLite database while the volume is low on free space.
    try:
        with get_connection() as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error:
        pass

    return {
        "deleted": deleted_rows,
        "skipped": skipped,
        "bytes_freed": bytes_freed,
        "files_processed": len(candidates),
    }


def cleanup_expired_analysis_jobs(
    retention_days: int = 30,
    *,
    remote_asset_deleter=None,
    now: datetime | None = None,
    limit: int = 100,
) -> dict:
    """Remove expired terminal analysis jobs and every job-owned media artifact.

    Source videos are deliberately retained. Local artifacts must live beneath
    DATA_DIR/analysis; Appwrite output assets are removed through the injected
    deleter before the job row is deleted, so a remote-storage failure is retryable.
    """
    from datetime import timedelta

    retention_days = max(1, int(retention_days))
    batch_limit = max(1, min(int(limit), 1000))
    cutoff = ((now or datetime.now(UTC)) - timedelta(days=retention_days)).isoformat()
    analysis_root = (DATA_DIR / "analysis").resolve()
    target_reference_root = (analysis_root / "target-references").resolve()

    with get_connection() as connection:
        expired_jobs = connection.execute(
            """SELECT id, status, created_at, preview_path,
                      annotated_video_path, summary_json
               FROM analysis_jobs
               WHERE status IN ('completed', 'partial', 'failed')
                 AND COALESCE(completed_at, created_at) < ?
               ORDER BY created_at ASC
               LIMIT ?""",
            (cutoff, batch_limit),
        ).fetchall()

    deleted: list[dict] = []
    skipped: list[dict] = []
    bytes_freed = 0
    remote_assets_deleted = 0

    for job in expired_jobs:
        job_id = str(job["id"])
        raw_job_directory = analysis_root / job_id
        if raw_job_directory.is_symlink():
            skipped.append({"job_id": job_id, "reason": "job artifact directory is a symbolic link"})
            continue
        job_directory = raw_job_directory.resolve()
        if (
            Path(job_id).name != job_id
            or not _is_within(job_directory, analysis_root)
            or job_directory == analysis_root
        ):
            skipped.append({"job_id": job_id, "reason": "job artifact directory is outside the analysis directory"})
            continue

        annotated_path = str(job["annotated_video_path"] or "")
        remote_file_id = None
        if annotated_path.startswith("appwrite://"):
            remote_file_id = annotated_path.removeprefix("appwrite://").strip()
            if not remote_file_id or remote_asset_deleter is None:
                skipped.append({
                    "job_id": job_id,
                    "reason": "Appwrite annotated output cannot be removed because remote storage cleanup is unavailable",
                })
                continue

        local_paths: list[Path] = []
        unsafe_path = None
        for raw_path in (job["preview_path"], annotated_path if not remote_file_id else None):
            if not raw_path:
                continue
            raw_candidate = Path(str(raw_path))
            if raw_candidate.is_symlink():
                unsafe_path = str(raw_path)
                break
            candidate = raw_candidate.resolve()
            if not _is_within(candidate, analysis_root) or candidate == analysis_root:
                unsafe_path = str(raw_path)
                break
            local_paths.append(candidate)
        if unsafe_path is not None:
            skipped.append({
                "job_id": job_id,
                "reason": f"job media path is outside the analysis directory: {unsafe_path}",
            })
            continue

        target_reference_paths: list[Path] = []
        try:
            summary = json.loads(job["summary_json"] or "{}")
            target_search = summary.get("target_search") or {}
            raw_reference = target_search.get("reference_path")
            if raw_reference:
                raw_reference_path = Path(str(raw_reference))
                reference_path = raw_reference_path.resolve()
                if (
                    not raw_reference_path.is_symlink()
                    and _is_within(reference_path, target_reference_root)
                    and reference_path != target_reference_root
                ):
                    target_reference_paths.append(reference_path)
        except (AttributeError, TypeError, ValueError, OSError):
            # Historical malformed summaries must not block safe cleanup.
            pass

        if remote_file_id:
            try:
                remote_asset_deleter(remote_file_id)
                remote_assets_deleted += 1
            except Exception as error:
                skipped.append({
                    "job_id": job_id,
                    "reason": f"Appwrite annotated output could not be deleted: {str(error)[:200]}",
                })
                continue

        # The job directory contains thumbnails and usually the preview. Remove
        # standalone paths too, but avoid counting files inside that directory twice.
        for path in dict.fromkeys(local_paths):
            try:
                if _is_within(path, job_directory):
                    continue
                if path.is_file() and not path.is_symlink():
                    bytes_freed += path.stat().st_size
                    path.unlink(missing_ok=True)
            except OSError:
                continue

        bytes_freed += _directory_size(job_directory)
        shutil.rmtree(job_directory, ignore_errors=True)

        for reference_path in dict.fromkeys(target_reference_paths):
            try:
                if reference_path.is_file() and not reference_path.is_symlink():
                    bytes_freed += reference_path.stat().st_size
                    reference_path.unlink(missing_ok=True)
            except OSError:
                continue

        # Recheck terminal status and age before deleting metadata. The source
        # video row is untouched; only the job and its detection rows cascade.
        with get_connection() as connection:
            cursor = connection.execute(
                """DELETE FROM analysis_jobs
                   WHERE id = ?
                     AND status IN ('completed', 'partial', 'failed')
                     AND COALESCE(completed_at, created_at) < ?""",
                (job_id, cutoff),
            )
            if cursor.rowcount:
                deleted.append({"job_id": job_id, "status": str(job["status"])})

    if deleted:
        try:
            with get_connection() as connection:
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass

    return {
        "deleted": deleted,
        "skipped": skipped,
        "bytes_freed": bytes_freed,
        "remote_assets_deleted": remote_assets_deleted,
    }
