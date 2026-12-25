"""CPU object detection with the Apache-2.0 SSD MobileNet V2 COCO ONNX model."""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime as ort

from app.services.database import DATA_DIR

logger = logging.getLogger(__name__)

MODEL_NAME = "SSD MobileNet V2 (COCO)"
MODEL_REVISION = "25a67532e30418eb68d1f49888374c16e8abfa73"
MODEL_URL = os.getenv(
    "VISION_MODEL_URL",
    f"https://huggingface.co/Kalray/ssd-mobilenet-v2/resolve/{MODEL_REVISION}/ssd-mobilenet-v2.onnx?download=true",
)
MODEL_SHA256 = os.getenv(
    "VISION_MODEL_SHA256",
    "f0d9458cd8ae5c0cde8eadf22b75c6451059f4d9dd46df266e996dcbec417a8f",
)
MODEL_PATH = Path(os.getenv("VISION_MODEL_PATH", str(DATA_DIR / "models" / "ssd_mobilenet_v2.onnx")))
DEFAULT_IMAGE_SIZE = int(os.getenv("VISION_DETECTION_IMAGE_SIZE", "300"))
DEFAULT_CONFIDENCE = float(os.getenv("VISION_DETECTION_CONFIDENCE", "0.35"))
MAX_DETECTIONS_PER_FRAME = int(os.getenv("VISION_MAX_DETECTIONS_PER_FRAME", "50"))

# TensorFlow Object Detection API / COCO category IDs (not a compact 0-based list).
COCO_NAMES: dict[int, str] = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie",
    33: "suitcase", 34: "frisbee", 35: "skis", 36: "snowboard",
    37: "sports ball", 38: "kite", 39: "baseball bat",
    40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup",
    48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana",
    53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut", 61: "cake",
    62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop",
    74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase",
    87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}

_SESSION: ort.InferenceSession | None = None
_SESSION_LOCK = threading.Lock()
_INPUT_NAME = "image_tensor:0"
_INPUT_SIZE = DEFAULT_IMAGE_SIZE
_INPUT_TYPE = "tensor(uint8)"
_OUTPUT_NAMES: dict[str, str] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_model() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    expected = MODEL_SHA256.strip().lower()

    # Remove the retired YOLO26 cache so it does not consume the limited
    # persistent Railway volume after the switch to the Apache-licensed model.
    legacy_model = DATA_DIR / "models" / "yolo26n.onnx"
    if legacy_model != MODEL_PATH:
        legacy_model.unlink(missing_ok=True)
        legacy_model.with_suffix(legacy_model.suffix + ".part").unlink(missing_ok=True)

    if MODEL_PATH.exists() and _sha256(MODEL_PATH).lower() == expected:
        return MODEL_PATH

    temporary_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")
    temporary_path.unlink(missing_ok=True)
    request = Request(MODEL_URL, headers={"User-Agent": "Vision-Object-Detection/1.0"})

    logger.info("Downloading %s model into %s", MODEL_NAME, MODEL_PATH)
    try:
        with urlopen(request, timeout=180) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)

        actual_sha256 = _sha256(temporary_path).lower()
        if actual_sha256 != expected:
            raise RuntimeError(
                "Downloaded detector model failed its SHA-256 integrity check "
                f"(expected {expected}, got {actual_sha256})."
            )
        temporary_path.replace(MODEL_PATH)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return MODEL_PATH


def _normalise_output_name(name: str) -> str:
    return name.lower().split(":")[0].split("/")[-1]


def _get_session() -> tuple[ort.InferenceSession, str]:
    global _SESSION, _INPUT_NAME, _INPUT_SIZE, _INPUT_TYPE, _OUTPUT_NAMES
    if _SESSION is not None:
        return _SESSION, MODEL_NAME

    with _SESSION_LOCK:
        if _SESSION is None:
            model_path = _ensure_model()
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, int(os.getenv("VISION_INFERENCE_THREADS", "2")))
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            _SESSION = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            model_input = _SESSION.get_inputs()[0]
            _INPUT_NAME = model_input.name
            _INPUT_TYPE = model_input.type
            shape = model_input.shape

            if len(shape) == 4 and isinstance(shape[1], int) and isinstance(shape[2], int):
                _INPUT_SIZE = int(min(shape[1], shape[2]))
            else:
                _INPUT_SIZE = DEFAULT_IMAGE_SIZE

            _OUTPUT_NAMES = {
                _normalise_output_name(item.name): item.name
                for item in _SESSION.get_outputs()
            }
            required = {"num_detections", "detection_boxes", "detection_scores", "detection_classes"}
            if not required.issubset(_OUTPUT_NAMES):
                actual_outputs = [
                    {
                        "name": item.name,
                        "type": item.type,
                        "shape": item.shape,
                    }
                    for item in _SESSION.get_outputs()
                ]
                raise RuntimeError(
                    "The configured SSD MobileNet model is missing expected outputs: "
                    + ", ".join(sorted(required - set(_OUTPUT_NAMES)))
                    + f". Actual ONNX outputs: {actual_outputs}"
                )

            logger.info(
                "Loaded %s on CPU (input=%s %s, image_size=%s, outputs=%s)",
                MODEL_NAME,
                _INPUT_NAME,
                _INPUT_TYPE,
                _INPUT_SIZE,
                sorted(_OUTPUT_NAMES),
            )

    return _SESSION, MODEL_NAME


def detect_objects(
    frame: np.ndarray,
    confidence_threshold: float | None = None,
) -> tuple[list[dict], str]:
    """Return frame-space boxes, COCO category IDs/names and confidence values."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot run object detection on an empty video frame.")

    session, model_name = _get_session()
    threshold = DEFAULT_CONFIDENCE if confidence_threshold is None else confidence_threshold
    frame_height, frame_width = frame.shape[:2]

    resized = cv2.resize(frame, (_INPUT_SIZE, _INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    if _INPUT_TYPE == "tensor(uint8)":
        tensor = np.ascontiguousarray(rgb[None, ...], dtype=np.uint8)
    elif _INPUT_TYPE == "tensor(float)":
        tensor = np.ascontiguousarray(rgb[None, ...], dtype=np.float32) / 255.0
    else:
        raise RuntimeError(f"Unsupported SSD MobileNet input type: {_INPUT_TYPE}")

    raw = session.run(None, {_INPUT_NAME: tensor})
    values = {
        _normalise_output_name(output.name): value
        for output, value in zip(session.get_outputs(), raw)
    }

    number = int(np.asarray(values["num_detections"]).reshape(-1)[0])
    boxes = np.asarray(values["detection_boxes"]).reshape(-1, 4)
    scores = np.asarray(values["detection_scores"]).reshape(-1)
    classes = np.asarray(values["detection_classes"]).reshape(-1)
    limit = min(number, len(boxes), len(scores), len(classes))
    candidates: list[tuple[float, int, tuple[float, float, float, float]]] = []

    for index in range(limit):
        score = float(scores[index])
        class_id = int(round(float(classes[index])))
        if not np.isfinite(score) or score < threshold or class_id not in COCO_NAMES:
            continue

        # TensorFlow SSD output boxes are normalised [top, left, bottom, right].
        top, left, bottom, right = [float(value) for value in boxes[index]]
        x1 = min(max(left, 0.0), 1.0) * frame_width
        y1 = min(max(top, 0.0), 1.0) * frame_height
        x2 = min(max(right, 0.0), 1.0) * frame_width
        y2 = min(max(bottom, 0.0), 1.0) * frame_height

        if x2 <= x1 or y2 <= y1:
            continue
        candidates.append((score, class_id, (x1, y1, x2, y2)))

    detections: list[dict] = []
    for score, class_id, box in sorted(candidates, key=lambda item: item[0], reverse=True):
        x1, y1, x2, y2 = box
        detections.append(
            {
                "class_id": class_id,
                "class_name": COCO_NAMES[class_id],
                "confidence": round(score, 5),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
            }
        )
        if len(detections) >= MAX_DETECTIONS_PER_FRAME:
            break

    return detections, model_name
