# Vision

**Vision** is an AI-assisted video intelligence platform intended to help authorized teams understand activity across existing CCTV and IP-camera systems.

This repository is under active development. It clearly separates implemented functionality from planned work; planned capabilities are not operational features.

## Initial goals

- Ingest authorized video streams and recorded clips.
- Detect and track people and common objects.
- Turn detections into reviewable events with timestamps and camera context.
- Provide an operator interface for reviewing video and alerts.
- Support practical on-premises and edge deployments, with privacy and security controls.

## Initial architecture

```text
IP cameras / recorded clips
          |
          v
Video ingestion (RTSP / file)
          |
          v
Frame sampling and processing
          |
          v
Detection and tracking
          |
          v
Event API and persistence
          |
          v
Operator dashboard and alerts
```

## Development status

**Implemented:** FastAPI scaffold, health endpoint, and camera registration/list/detail/delete endpoints. Camera records are currently held in memory for local development and are lost when the API restarts.

**Planned:** video ingestion, inference, tracking, event management, dashboard, authentication, audit logging, deployment packaging, and integration testing.

## Principles

- Require authorization for every camera and recording source.
- Use human review for consequential security decisions.
- Do not treat detections as identities; identity recognition is not part of the initial scope.
- Minimize collection and retention; document retention settings.
- Protect streams, credentials, event data, and operator accounts.
- Measure accuracy, latency, and resource use on representative footage before making performance claims.

## Getting started

Requirements: Python 3.11+

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/health. Interactive API documentation is available at http://127.0.0.1:8000/docs. Camera endpoints are under `/api/v1/cameras`.

## Project layout

```text
backend/
  app/
    __init__.py
    main.py
  requirements.txt
docs/
  ROADMAP.md
```

## License

No license has been selected. All rights reserved unless and until a license is added.
