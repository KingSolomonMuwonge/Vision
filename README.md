# Vision

Vision is an AI-assisted video intelligence platform for authorized CCTV and recorded-video workflows.

## Architecture
- Frontend: React + TypeScript + Vite, hosted on Netlify.
- Backend: Python 3.11+ and FastAPI in `backend/`.
- Current prototype persistence: SQLite metadata and local disk uploads.
- Planned production services: managed Postgres, object storage, and a separate background inference worker.

## Backend API
- `GET /health` — process health check.
- `GET /docs` — interactive OpenAPI documentation.
- Camera registration/list/detail/delete endpoints under `/api/v1/cameras`.
- `POST /api/v1/videos` — upload MP4, MOV, AVI or WEBM clips (500 MiB default cap).
- `GET /api/v1/videos` — list uploaded video metadata.
- `POST /api/v1/videos/{video_id}/analysis` — create a job record with `awaiting_engine` status.
- `GET /api/v1/videos/jobs/{job_id}` — read job status.

Important: uploads are stored on the API machine and SQLite stores metadata. This is for local development or a single-instance prototype with a persistent disk, not production storage. The analysis endpoint does not run AI inference yet. Authentication, managed database/object storage, a worker queue and monitoring must be added before handling sensitive CCTV data on a public API.

## Run locally (Windows PowerShell)
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs.

## Railway deployment (initial private staging)
1. Create a Railway project and add a service from this GitHub repository (`KingSolomonMuwonge/Vision`).
2. Set the service root directory to `/backend` so Railway uses `backend/Dockerfile` and `backend/railway.toml`.
3. Add a Railway Volume mounted at `/app/data`.
4. Set `VISION_DATA_DIR=/app/data` and `VISION_UPLOAD_DIR=/app/data/uploads`.
5. Set `VISION_CORS_ORIGINS` to the exact Netlify production origin, plus any preview origins you explicitly use.
6. Generate a Railway public domain only for private staging after access protection is configured. Railway health checks use `/health`.

The service listens on Railway's injected `PORT`. Keep this API private until authentication and authorization are implemented; a public URL alone is not access control.

## Container
Build from the repository root with `docker build -f backend/Dockerfile -t vision-api ./backend`.
Run with a persistent volume mounted at `/app/data`; otherwise SQLite data and uploaded files will be lost when the container is replaced.

## Environment variables
- `VISION_DATA_DIR` — SQLite database directory (default `data`).
- `VISION_UPLOAD_DIR` — uploaded video directory (default `data/uploads`).
- `VISION_MAX_UPLOAD_BYTES` — upload cap in bytes (default 500 MiB).
- `VISION_CORS_ORIGINS` — comma-separated allowed browser origins.

## Principles
- Require authorization for every camera and recording source.
- Use human review for consequential security decisions.
- Do not infer criminal intent or identity from detections.
- Minimize collection and retention; protect streams and event data.
- Measure accuracy, latency and false alarms before making performance claims.

No software license has been selected; all rights reserved unless and until a license is added.