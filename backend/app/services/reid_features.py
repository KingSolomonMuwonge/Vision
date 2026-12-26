"""CPU appearance embeddings and compact colour descriptors for video re-identification."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime as ort

from app.services.database import DATA_DIR

logger = logging.getLogger(__name__)

VEHICLE_CLASSES = {"car", "bus", "truck"}
PERSON_CLASSES = {"person"}

# Open Model Zoo model files. SHA-384 and byte sizes are pinned so a partial or
# substituted download is never loaded as an identity model.
_MODEL_SPECS = {
    "vehicle": {
        "url": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx",
        "sha384": "0515ce72f653c39780d5b87dfed7255d396dd2b1e8b6e91fbaacdfad1da189166343157273c02f3b0fede3050ef7abb7",
        "size": 8836743,
        "filename": "vehicle_reid_osnet.onnx",
        "width": 208,
        "height": 208,
        "minimum_side": 24,
        "embedding_dimensions": 512,
    },
    "person": {
        "url": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-reidentification-retail-0287/person-reidentification-retail-0267.onnx",
        "sha384": "c650c97722d597efd65fe041d67e17658d776c45d56736b817264ec544d8a9b5a5e8cdc1a0920cc2aada61151c1a9191",
        "size": 3571437,
        "filename": "person_reid_osnet.onnx",
        "width": 128,
        "height": 256,
        "minimum_side": 20,
        "embedding_dimensions": 256,
    },
}
MODEL_THREADS = max(1, int(os.getenv("VISION_REID_THREADS", "1")))


def _sha384(path: Path) -> str:
    digest = hashlib.sha384()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_model(model_name: str) -> Path:
    spec = _MODEL_SPECS[model_name]
    model_dir = DATA_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    destination = model_dir / spec["filename"]
    if destination.is_file():
        try:
            if destination.stat().st_size == spec["size"] and _sha384(destination) == spec["sha384"]:
                return destination
        except OSError:
            pass
        destination.unlink(missing_ok=True)

    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    request = Request(
        spec["url"],
        headers={"User-Agent": "BlackSpace-Vision-ReIdentification/1.0"},
    )
    logger.info("Downloading the %s re-identification model to the persistent model cache", model_name)
    try:
        with urlopen(request, timeout=180) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if temporary.stat().st_size != spec["size"]:
            raise RuntimeError(
                f"{model_name} ReID model size mismatch: expected {spec['size']} bytes, "
                f"received {temporary.stat().st_size}."
            )
        actual = _sha384(temporary)
        if actual != spec["sha384"]:
            raise RuntimeError(f"{model_name} ReID model failed SHA-384 verification.")
        temporary.replace(destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class ReIdFeatureExtractor:
    """Lazily loads small CPU ONNX models and returns L2-normalised embeddings."""

    def __init__(self) -> None:
        self._sessions: dict[str, tuple[ort.InferenceSession, str, str]] = {}
        self._failures: dict[str, str] = {}
        self._lock = threading.Lock()
        self._histogram_cache: dict[int, list[float]] = {}

    def _session(self, model_name: str) -> tuple[ort.InferenceSession, str, str] | None:
        if model_name in self._sessions:
            return self._sessions[model_name]
        if model_name in self._failures:
            return None
        with self._lock:
            if model_name in self._sessions:
                return self._sessions[model_name]
            if model_name in self._failures:
                return None
            try:
                model_path = _ensure_model(model_name)
                options = ort.SessionOptions()
                options.intra_op_num_threads = MODEL_THREADS
                options.inter_op_num_threads = 1
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                inputs, outputs = session.get_inputs(), session.get_outputs()
                if len(inputs) != 1 or not outputs:
                    raise RuntimeError(f"Unexpected {model_name} ReID ONNX input/output contract.")
                expected = (
                    [1, 3, _MODEL_SPECS[model_name]["height"], _MODEL_SPECS[model_name]["width"]]
                )
                if inputs[0].shape != expected or inputs[0].type != "tensor(float)":
                    raise RuntimeError(
                        f"Unexpected {model_name} ReID input: {inputs[0].shape} / {inputs[0].type}."
                    )
                expected_output = [1, int(_MODEL_SPECS[model_name]["embedding_dimensions"])]
                if outputs[0].shape != expected_output or outputs[0].type != "tensor(float)":
                    raise RuntimeError(
                        f"Unexpected {model_name} ReID output: {outputs[0].shape} / {outputs[0].type}."
                    )
                self._sessions[model_name] = (session, inputs[0].name, outputs[0].name)
                logger.info("Loaded %s ReID model on CPU", model_name)
                return self._sessions[model_name]
            except Exception as error:
                self._failures[model_name] = str(error)[:400]
                logger.warning("%s ReID model unavailable; conservative visual fallback will be used: %s", model_name, error)
                return None

    @staticmethod
    def colour_histogram(crop: np.ndarray) -> list[float]:
        """Compact HSV descriptor, normalised and deliberately kept separate from ReID."""
        if crop is None or crop.size == 0:
            return []
        height, width = crop.shape[:2]
        if min(height, width) < 3:
            return []
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256])
        vector = histogram.reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            return []
        vector /= norm
        return vector.round(6).tolist()

    def extract(
        self,
        frame: np.ndarray,
        box: tuple[float, float, float, float],
        class_name: str,
    ) -> dict:
        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_width, x2), min(frame_height, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return {"embedding": None, "embedding_model": None, "colour_histogram": []}

        colour_histogram = self.colour_histogram(crop)
        class_key = class_name.strip().casefold()
        if class_key in VEHICLE_CLASSES:
            model_name = "vehicle"
        elif class_key in PERSON_CLASSES:
            model_name = "person"
        else:
            return {
                "embedding": None,
                "embedding_model": None,
                "colour_histogram": colour_histogram,
            }

        spec = _MODEL_SPECS[model_name]
        crop_height, crop_width = crop.shape[:2]
        if min(crop_height, crop_width) < spec["minimum_side"]:
            return {
                "embedding": None,
                "embedding_model": None,
                "colour_histogram": colour_histogram,
            }

        session_info = self._session(model_name)
        if session_info is None:
            return {
                "embedding": None,
                "embedding_model": None,
                "colour_histogram": colour_histogram,
            }

        session, input_name, output_name = session_info
        try:
            resized = cv2.resize(
                crop,
                (spec["width"], spec["height"]),
                interpolation=cv2.INTER_AREA if crop_width > spec["width"] else cv2.INTER_LINEAR,
            )
            # Both Open Model Zoo exports use BGR, NCHW float input. The
            # converted ONNX graphs preserve their trained input preprocessing.
            tensor = np.ascontiguousarray(
                resized.transpose(2, 0, 1)[None],
                dtype=np.float32,
            )
            raw = np.asarray(session.run([output_name], {input_name: tensor})[0]).reshape(-1)
            if raw.size < 64 or not np.all(np.isfinite(raw)):
                raise RuntimeError(f"{model_name} ReID model returned an invalid embedding.")
            norm = float(np.linalg.norm(raw))
            if norm <= 1e-8:
                raise RuntimeError(f"{model_name} ReID model returned a zero embedding.")
            embedding = (raw / norm).astype(np.float32).round(6).tolist()
            return {
                "embedding": embedding,
                "embedding_model": model_name,
                "colour_histogram": colour_histogram,
            }
        except Exception as error:
            logger.warning("%s ReID inference failed; using colour and trajectory evidence: %s", model_name, error)
            return {
                "embedding": None,
                "embedding_model": None,
                "colour_histogram": colour_histogram,
            }

    def status(self) -> dict:
        return {
            "loaded_models": sorted(self._sessions),
            "unavailable_models": dict(self._failures),
            "model_descriptors": {
                name: "Open Model Zoo OSNet appearance embedding" for name in self._sessions
            },
        }
