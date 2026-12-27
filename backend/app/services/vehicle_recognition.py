"""Vehicle-specialist recognition using the pinned VehicleDINO INT8 ONNX export.

The model is deliberately an attribute/Re-ID specialist only: YOLOX + ByteTrack
remain the authoritative detector and tracker. Downloads are checksum-verified
and cached outside the persistent video volume.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

from app.services.onnx_contracts import onnx_shape_matches

MODEL_URL = "https://huggingface.co/wms2537/VehicleDINO/resolve/main/vehicledino_dinov2_int8.onnx"
MODEL_SHA256 = "c8ad401d0fe1f319ab59a12ad0033ac932741823dc732ab461c73d614467870c"
REPO_BASE = "https://huggingface.co/wms2537/VehicleDINO/resolve/main/"
MODEL_DIR = Path(os.getenv("VISION_VEHICLE_DINO_CACHE_DIR", "/tmp/vision-models"))
MODEL_PATH = MODEL_DIR / "vehicledino_dinov2_int8.onnx"
MAKE_PATH = MODEL_DIR / "vehicledino_makes.json"
MODEL_LABEL_PATH = MODEL_DIR / "vehicledino_models.json"
_THREADS = max(1, int(os.getenv("VISION_VEHICLE_DINO_THREADS", "1")))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path, expected_size: int | None = None) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if expected_size is None or destination.stat().st_size == expected_size:
            return destination
        destination.unlink(missing_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    request = Request(url, headers={"User-Agent": "BlackSpace-Vision/vehicle-recognition"})
    try:
        with urlopen(request, timeout=300) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if expected_size is not None and temporary.stat().st_size != expected_size:
            raise RuntimeError(
                f"VehicleDINO download size mismatch: expected {expected_size}, got {temporary.stat().st_size}"
            )
        temporary.replace(destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _top_label(logits: np.ndarray, labels: list[str], minimum_confidence: float) -> dict:
    values = np.asarray(logits, dtype=np.float32).reshape(-1)
    if values.size != len(labels) or not np.all(np.isfinite(values)):
        return {"label": None, "confidence": 0.0}
    shifted = values - float(np.max(values))
    probabilities = np.exp(shifted)
    total = float(probabilities.sum())
    if not np.isfinite(total) or total <= 0:
        return {"label": None, "confidence": 0.0}
    probabilities /= total
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = str(labels[index]).strip()
    if not label or label.casefold() == "unknown" or confidence < minimum_confidence:
        return {"label": None, "confidence": round(confidence, 4)}
    return {"label": label, "confidence": round(confidence, 4)}


class VehicleDINORecognizer:
    """Lazy, CPU-only VehicleDINO inference with strict output-contract checks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled = os.getenv("VISION_ENABLE_VEHICLE_DINO", "false").strip().casefold() in {
            "1", "true", "yes", "on"
        }
        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None
        self._outputs: dict[str, int] = {}
        self._output_shapes: dict[str, list[int]] = {}
        self._makes: list[str] = []
        self._models: list[str] = []
        self._error: str | None = None
        self._inferences = 0
        self._inference_failures = 0
        self._last_inference_error: str | None = None
        self._load_attempted = False
        self._download_verified = False

    @property
    def enabled(self) -> bool:
        """Whether the high-memory VehicleDINO specialist has been opted in."""
        return self._enabled

    def _load(self) -> bool:
        if not self._enabled:
            return False
        if self._session is not None:
            return True
        self._load_attempted = True
        if self._error:
            return False
        with self._lock:
            if self._session is not None:
                return True
            if self._error:
                return False
            try:
                logger.info("Preparing VehicleDINO INT8 specialist model (146 MB)")
                _download(MODEL_URL, MODEL_PATH)
                if not (100 * 1024 * 1024 <= MODEL_PATH.stat().st_size <= 160 * 1024 * 1024):
                    MODEL_PATH.unlink(missing_ok=True)
                    raise RuntimeError("VehicleDINO INT8 model file size is outside the expected 100–160 MB range.")
                if _sha256(MODEL_PATH) != MODEL_SHA256:
                    MODEL_PATH.unlink(missing_ok=True)
                    raise RuntimeError("VehicleDINO model SHA-256 verification failed.")
                self._download_verified = True
                _download(REPO_BASE + "vehicledino_makes.json", MAKE_PATH)
                _download(REPO_BASE + "vehicledino_models.json", MODEL_LABEL_PATH)
                self._makes = json.loads(MAKE_PATH.read_text(encoding="utf-8"))
                self._models = json.loads(MODEL_LABEL_PATH.read_text(encoding="utf-8"))
                if len(self._makes) != 164 or len(self._models) != 2005:
                    raise RuntimeError("VehicleDINO label-map dimensions do not match the published ONNX outputs.")

                options = ort.SessionOptions()
                options.intra_op_num_threads = _THREADS
                options.inter_op_num_threads = 1
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(
                    str(MODEL_PATH),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                inputs = session.get_inputs()
                outputs = session.get_outputs()
                if len(inputs) != 1 or inputs[0].name != "images":
                    raise RuntimeError("Unexpected VehicleDINO ONNX input contract.")
                expected_input_shape = [1, 3, 560, 560]
                if not onnx_shape_matches(inputs[0].shape, expected_input_shape) or inputs[0].type != "tensor(float)":
                    raise RuntimeError(
                        f"Unexpected VehicleDINO input shape/type: {inputs[0].shape}/{inputs[0].type}; "
                        f"expected runtime shape {expected_input_shape}."
                    )
                names = [item.name for item in outputs]
                required = {"makes", "models", "reid_embeds"}
                if not required.issubset(names):
                    raise RuntimeError(f"VehicleDINO is missing required outputs: {sorted(required - set(names))}")
                expected_output_shapes = {
                    "makes": [1, 1, len(self._makes)],
                    "models": [1, 1, len(self._models)],
                    "reid_embeds": [1, 1, 256],
                }
                output_metadata = {item.name: item for item in outputs}
                for output_name, expected_shape in expected_output_shapes.items():
                    metadata = output_metadata[output_name]
                    if metadata.type != "tensor(float)" or not onnx_shape_matches(metadata.shape, expected_shape):
                        raise RuntimeError(
                            f"Unexpected VehicleDINO {output_name} output: "
                            f"{metadata.shape}/{metadata.type}; expected runtime shape {expected_shape}."
                        )
                self._input_name = inputs[0].name
                self._outputs = {name: index for index, name in enumerate(names)}
                self._output_shapes = expected_output_shapes
                self._session = session
                logger.info("VehicleDINO INT8 model loaded and ONNX contract validated")
                return True
            except Exception as error:
                self._error = str(error)[:500]
                logger.exception("VehicleDINO unavailable; Vision will use its existing OSNet fallback")
                return False

    def extract(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> dict:
        empty = {
            "make": None, "make_confidence": 0.0,
            "model": None, "model_confidence": 0.0,
            "reid_embedding": None, "model_name": "VehicleDINO INT8",
        }
        if not self._enabled or not self._load():
            return empty
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < 28:
            return empty
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (560, 560), interpolation=cv2.INTER_AREA if max(crop.shape[:2]) > 560 else cv2.INTER_LINEAR)
            tensor = resized.astype(np.float32) / 255.0
            tensor = (tensor - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None], dtype=np.float32)
            names = list(self._outputs)
            raw = self._session.run(names, {self._input_name: tensor})
            by_name = {name: np.asarray(raw[index]) for name, index in self._outputs.items()}
            make = _top_label(by_name["makes"], self._makes, 0.35)
            model = _top_label(by_name["models"], self._models, 0.25)
            embedding_output = np.asarray(by_name["reid_embeds"])
            embedding = np.asarray(embedding_output, dtype=np.float32).reshape(-1)
            finite_mask = np.isfinite(embedding)
            finite_values = embedding[finite_mask]
            value_range = (
                f"[{float(finite_values.min()):.6g}, {float(finite_values.max()):.6g}]"
                if finite_values.size else "unavailable"
            )
            norm = float(np.linalg.norm(finite_values)) if finite_values.size else float("nan")
            if (
                embedding_output.shape != (1, 1, 256)
                or embedding.size != 256
                or not np.all(finite_mask)
                or not np.isfinite(norm)
                or norm <= 1e-8
            ):
                raise RuntimeError(
                    "VehicleDINO returned an invalid Re-ID tensor: "
                    f"shape={embedding_output.shape}, dtype={embedding_output.dtype}, "
                    f"size={embedding.size}, finite={int(finite_mask.sum())}/{embedding.size}, "
                    f"range={value_range}, finite_l2={norm:.6g}; expected (1, 1, 256)."
                )
            self._inferences += 1
            return {
                "make": make["label"],
                "make_confidence": make["confidence"],
                "model": model["label"],
                "model_confidence": model["confidence"],
                "reid_embedding": (embedding / norm).round(6).tolist(),
                "model_name": "VehicleDINO INT8",
            }
        except Exception as error:
            self._inference_failures += 1
            self._last_inference_error = str(error)[:500]
            logger.warning("VehicleDINO inference failed for one crop; using existing features: %s", error)
            return empty

    def status(self) -> dict:
        return {
            "name": "VehicleDINO INT8",
            "enabled": self._enabled,
            "status": (
                "loaded" if self._session is not None else
                "disabled" if not self._enabled else
                "unavailable" if self._error else
                "not_loaded"
            ),
            "disabled_reason": (
                None if self._enabled else
                "Opt-in model disabled by default to keep the 1 GB Railway worker within its memory budget. "
                "Enable only after allocating adequate RAM and validating peak inference memory."
            ),
            "load_attempted": self._load_attempted,
            "download_checksum_verified": self._download_verified,
            "model_loaded": self._session is not None,
            "inferences": self._inferences,
            "inference_success_rate": round(
                self._inferences / max(1, self._inferences + self._inference_failures), 3
            ),
            "inference_failures": self._inference_failures,
            "last_inference_error": self._last_inference_error,
            "validated_output_shapes": self._output_shapes,
            "error": self._error,
            "cache_directory": str(MODEL_DIR),
            "plate_ocr_enabled": False,
            "note": "Plate OCR is intentionally disabled: this export was trained on Chinese CCPD-Green plates and no Uganda-specific validation has been completed.",
        }
