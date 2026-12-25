# Vision object detection (first inference milestone)

## What is included

- YOLO26n object detection, executed on CPU through ONNX Runtime.
- A lightweight detector model is downloaded lazily on the first analysis job and cached under the persistent data directory.
- Video sampling defaults to one frame per second, with a maximum of 120 sampled frames per job.
- Results include class names, confidence scores, frame numbers, timestamps and bounding boxes normalised to the frame dimensions.
- The first sampled frame containing detections is saved as an annotated JPEG preview.
- Jobs run as FastAPI background tasks and expose queued, processing, completed and failed states.

## Model and runtime

The default detector is the YOLO26n ONNX model listed in the Hugging Face repository josazar/yolo26n-onnx. That repository declares Apache-2.0 for the model artifact. The file is pinned to revision 1c5ae3d and checked against SHA-256:

5627079e1a5be5aa47a20b8c42bb0350831ea32d51cb38b729744dbeefe5548d

Model artifact page: https://huggingface.co/josazar/yolo26n-onnx

The model is a general COCO detector, not a Vision-specific trained model. It is a useful first pass for common classes such as people, bicycles, cars, buses, dogs and bags. It does not perform identity recognition, tracking, weapon identification, suspiciousness classification or threat assessment.

## API

1. Upload a clip: POST /api/v1/videos (multipart form field: file).
2. Queue detection: POST /api/v1/videos/{video_id}/analysis.
3. Poll the job: GET /api/v1/videos/jobs/{job_id}.
4. Fetch the annotated first-detection frame: GET /api/v1/videos/jobs/{job_id}/preview.

The job response returns progress, status, frame counts, detection count, per-class summary, sampled-frame detections and an optional preview URL.

## Railway configuration

The service should have a persistent volume mounted at /app/data. The model, SQLite database, uploaded videos and annotated previews are stored under this directory.

Optional environment variables:

- VISION_MODEL_URL
- VISION_MODEL_SHA256
- VISION_MODEL_PATH
- VISION_DETECTION_CONFIDENCE (default 0.35)
- VISION_DETECTION_IMAGE_SIZE (default 640)
- VISION_FRAME_INTERVAL_SECONDS (default 1.0)
- VISION_MAX_ANALYSIS_FRAMES (default 120)
- VISION_MAX_DETECTIONS_PER_FRAME (default 50)
- VISION_INFERENCE_THREADS (default 2)

This prototype uses one API replica and a single in-process inference lock. Before adding replicas or multiple worker processes, move job execution to a dedicated queue/worker and use shared relational storage. Long-running jobs should be monitored for timeout, memory and concurrency behaviour on the selected Railway plan.
