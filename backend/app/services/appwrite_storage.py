"""Appwrite-backed durable video storage with temporary local processing copies."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from appwrite.client import Client
from appwrite.id import ID
from appwrite.input_file import InputFile
from appwrite.services.storage import Storage
from appwrite.services.tables_db import TablesDB

ENDPOINT = os.getenv("APPWRITE_ENDPOINT", "").strip()
PROJECT_ID = os.getenv("APPWRITE_PROJECT_ID", "").strip()
API_KEY = os.getenv("APPWRITE_API_KEY", "").strip()
DATABASE_ID = os.getenv("APPWRITE_DATABASE_ID", "").strip()
BUCKET_ID = os.getenv("APPWRITE_BUCKET_ID", "").strip()
TABLE_ID = os.getenv("APPWRITE_MEDIA_TABLE_ID", "media_assets").strip()
MAX_FILE_BYTES = int(os.getenv("APPWRITE_MAX_FILE_BYTES", "50000000"))
REMOTE_PREFIX = "appwrite://"


def is_configured() -> bool:
    return all((ENDPOINT, PROJECT_ID, API_KEY, DATABASE_ID, BUCKET_ID, TABLE_ID))


def _services():
    if not is_configured():
        raise RuntimeError("Appwrite storage is not configured.")
    client = Client().set_endpoint(ENDPOINT).set_project(PROJECT_ID).set_key(API_KEY)
    return Storage(client), TablesDB(client)


def upload_video(path: Path, *, video_id: str, filename: str, content_type: str, size_bytes: int, created_at: str) -> str:
    """Upload a complete video and its metadata; return the Appwrite file ID."""
    if size_bytes <= 0 or size_bytes > MAX_FILE_BYTES:
        raise ValueError(f"Appwrite accepts video files up to {MAX_FILE_BYTES // 1_000_000} MB.")
    storage, tables = _services()
    file_id = ID.unique()
    uploaded = False
    try:
        storage.create_file(bucket_id=BUCKET_ID, file_id=file_id, file=InputFile.from_path(str(path)))
        uploaded = True
        tables.create_row(
            database_id=DATABASE_ID,
            table_id=TABLE_ID,
            row_id=ID.unique(),
            data={
                "file_id": file_id,
                "file_name": filename[:255],
                "content_type": (content_type or "application/octet-stream")[:128],
                "size_bytes": int(size_bytes),
                "asset_type": "video",
                "video_id": video_id,
                "created_at": created_at,
            },
        )
        return file_id
    except Exception:
        if uploaded:
            try:
                storage.delete_file(bucket_id=BUCKET_ID, file_id=file_id)
            except Exception:
                pass
        raise


def download_video(file_id: str) -> bytes:
    storage, _ = _services()
    return storage.get_file_download(bucket_id=BUCKET_ID, file_id=file_id)


@contextmanager
def materialize_video(storage_path: str):
    """Yield a local path for processing, downloading Appwrite objects on demand."""
    if not storage_path.startswith(REMOTE_PREFIX):
        yield Path(storage_path)
        return
    file_id = storage_path[len(REMOTE_PREFIX):]
    with tempfile.NamedTemporaryFile(prefix="vision-source-", suffix=".mp4", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        temporary_path.write_bytes(download_video(file_id))
        yield temporary_path
    finally:
        temporary_path.unlink(missing_ok=True)


def health_check() -> dict:
    if not is_configured():
        return {"configured": False, "connected": False, "reason": "Appwrite environment variables are missing."}
    try:
        storage, tables = _services()
        storage.list_files(bucket_id=BUCKET_ID, queries=[])
        tables.list_tables(database_id=DATABASE_ID, queries=[])
        return {"configured": True, "connected": True, "bucket": BUCKET_ID, "database": DATABASE_ID, "table": TABLE_ID}
    except Exception as error:
        return {"configured": True, "connected": False, "error": str(error)[:300]}
