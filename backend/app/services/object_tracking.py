"""Motion-gated two-stage multi-object tracker for sampled YOLOX detections."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

HIGH_SCORE_THRESHOLD = float(os.getenv("VISION_TRACK_HIGH_THRESHOLD", "0.35"))
LOW_SCORE_THRESHOLD = float(os.getenv("VISION_TRACK_LOW_THRESHOLD", "0.10"))
MATCH_IOU_THRESHOLD = float(os.getenv("VISION_TRACK_MATCH_IOU", "0.03"))
MAX_MISSED_SECONDS = max(0.5, float(os.getenv("VISION_TRACK_BUFFER_SECONDS", "3.0")))
MAHALANOBIS_GATE = max(3.0, float(os.getenv("VISION_TRACK_MAHALANOBIS_GATE", "7.0")))
MAX_SIZE_RATIO = max(1.2, float(os.getenv("VISION_TRACK_MAX_SIZE_RATIO", "2.5")))
MAX_PREDICTED_OUTPUT_SECONDS = max(0.0, float(os.getenv("VISION_TRACK_PREDICTION_SECONDS", "0.75")))
UNMATCHED_COST = 0.985
# The detector occasionally flips between these visually similar heavy-vehicle
# labels. Keep one motion track while temporal identity later refines the class.
HEAVY_VEHICLE_CLASS_IDS = {5, 7}


def _class_compatible(first: int, second: int) -> bool:
    return first == second or (first in HEAVY_VEHICLE_CLASS_IDS and second in HEAVY_VEHICLE_CLASS_IDS)


def _measurement(detection: dict) -> np.ndarray:
    x1, y1 = float(detection["x1"]), float(detection["y1"])
    x2, y2 = float(detection["x2"]), float(detection["y2"])
    width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return np.asarray([(x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height], dtype=np.float64)


def _box_from_state(state: np.ndarray) -> dict:
    cx, cy, width, height = state[:4]
    width, height = max(1.0, float(width)), max(1.0, float(height))
    return {"x1": float(cx-width/2), "y1": float(cy-height/2),
            "x2": float(cx+width/2), "y2": float(cy+height/2)}


def _iou(a: dict, b: dict) -> float:
    left, top = max(float(a["x1"]), float(b["x1"])), max(float(a["y1"]), float(b["y1"]))
    right, bottom = min(float(a["x2"]), float(b["x2"])), min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, right-left) * max(0.0, bottom-top)
    area_a = max(0.0, float(a["x2"])-float(a["x1"])) * max(0.0, float(a["y2"])-float(a["y1"]))
    area_b = max(0.0, float(b["x2"])-float(b["x1"])) * max(0.0, float(b["y2"])-float(b["y1"]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    class_id: int
    class_name: str
    state: np.ndarray
    covariance: np.ndarray
    confidence: float
    missed_seconds: float = 0.0
    last_observed_width: float = 1.0
    last_observed_height: float = 1.0

    @classmethod
    def start(cls, track_id: int, detection: dict) -> "_Track":
        measurement = _measurement(detection)
        state = np.zeros(8, dtype=np.float64)
        state[:4] = measurement
        covariance = np.diag([36.0, 36.0, 49.0, 49.0, 625.0, 625.0, 144.0, 144.0])
        return cls(track_id, int(detection["class_id"]), str(detection.get("class_name", "object")), state, covariance,
                   float(detection["confidence"]), 0.0, float(measurement[2]), float(measurement[3]))

    def apply_camera_motion(self, transform: np.ndarray) -> None:
        """Move the Kalman state into the current camera coordinate system."""
        matrix = np.asarray(transform, dtype=np.float64)
        if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
            return
        linear = matrix[:, :2]
        scale_x = max(0.1, float(np.linalg.norm(linear[:, 0])))
        scale_y = max(0.1, float(np.linalg.norm(linear[:, 1])))
        self.state[:2] = linear @ self.state[:2] + matrix[:, 2]
        self.state[2] = max(1.0, self.state[2] * scale_x)
        self.state[3] = max(1.0, self.state[3] * scale_y)
        self.state[4:6] = linear @ self.state[4:6]
        self.state[6] *= scale_x
        self.state[7] *= scale_y
        jacobian = np.eye(8, dtype=np.float64)
        jacobian[0:2, 0:2] = linear
        jacobian[2, 2] = scale_x
        jacobian[3, 3] = scale_y
        jacobian[4:6, 4:6] = linear
        jacobian[6, 6] = scale_x
        jacobian[7, 7] = scale_y
        self.covariance = jacobian @ self.covariance @ jacobian.T
        self.last_observed_width *= scale_x
        self.last_observed_height *= scale_y

    def predict(self, delta_seconds: float) -> None:
        dt = max(0.01, min(float(delta_seconds), 10.0))
        transition = np.eye(8, dtype=np.float64)
        for axis in range(4):
            transition[axis, axis+4] = dt
        process_noise = np.diag([3.0, 3.0, 4.0, 4.0, 45.0, 45.0, 20.0, 20.0]) * dt
        self.state = transition @ self.state
        self.state[2:4] = np.maximum(self.state[2:4], 1.0)
        elapsed = min(self.missed_seconds + dt, 2.0)
        growth = 1.0 + 0.45 * elapsed
        self.state[2] = np.clip(self.state[2], self.last_observed_width/growth, self.last_observed_width*growth)
        self.state[3] = np.clip(self.state[3], self.last_observed_height/growth, self.last_observed_height*growth)
        self.covariance = transition @ self.covariance @ transition.T + process_noise

    def update(self, detection: dict) -> None:
        observation = np.zeros((4, 8), dtype=np.float64)
        observation[:4, :4] = np.eye(4, dtype=np.float64)
        noise = np.diag([16.0, 16.0, 25.0, 25.0])
        innovation = _measurement(detection) - observation @ self.state
        innovation_covariance = observation @ self.covariance @ observation.T + noise
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        identity = np.eye(8, dtype=np.float64)
        self.covariance = (identity-gain@observation) @ self.covariance
        self.covariance = (self.covariance+self.covariance.T)/2.0
        measured = _measurement(detection)
        self.state[2:4] = np.maximum(self.state[2:4], 1.0)
        self.last_observed_width, self.last_observed_height = float(measured[2]), float(measured[3])
        self.class_id = int(detection.get("class_id", self.class_id))
        self.class_name = str(detection.get("class_name", self.class_name))
        self.confidence = float(detection["confidence"])
        self.missed_seconds = 0.0

    def predicted_box(self) -> dict:
        return _box_from_state(self.state)


class ByteTrack:
    """Kalman prediction with class/size/motion gating and two-stage association."""

    def __init__(
        self,
        high_threshold: float = HIGH_SCORE_THRESHOLD,
        low_threshold: float = LOW_SCORE_THRESHOLD,
        iou_threshold: float = MATCH_IOU_THRESHOLD,
        max_missed_seconds: float = MAX_MISSED_SECONDS,
        mahalanobis_gate: float = MAHALANOBIS_GATE,
        max_size_ratio: float = MAX_SIZE_RATIO,
    ) -> None:
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("Tracking thresholds must satisfy 0 <= low < high <= 1.")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.iou_threshold = iou_threshold
        self.max_missed_seconds = max_missed_seconds
        self.mahalanobis_gate = mahalanobis_gate
        self.max_size_ratio = max_size_ratio
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def _pair_cost(self, track: _Track, detection: dict, delta_seconds: float) -> float | None:
        if not _class_compatible(track.class_id, int(detection["class_id"])):
            return None
        predicted = track.predicted_box()
        measured = _measurement(detection)
        pw, ph = max(1.0, float(track.state[2])), max(1.0, float(track.state[3]))
        size_ratio = max(measured[2]/pw, pw/measured[2], measured[3]/ph, ph/measured[3])
        if size_ratio > self.max_size_ratio:
            return None

        residual = measured[:2] - track.state[:2]
        elapsed = max(0.01, track.missed_seconds + float(delta_seconds))
        predicted_diagonal = float(np.hypot(pw, ph))
        max_centre_displacement = max(
            2.5 * predicted_diagonal,
            min(400.0, 220.0 * elapsed),
        )
        if float(np.linalg.norm(residual)) > max_centre_displacement:
            return None

        innovation_covariance = track.covariance[:2, :2] + np.diag([16.0, 16.0])
        try:
            distance_squared = float(residual.T @ np.linalg.solve(innovation_covariance, residual))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(distance_squared) or distance_squared > self.mahalanobis_gate**2:
            return None

        overlap = _iou(predicted, detection)
        motion_cost = min(1.0, np.sqrt(max(0.0, distance_squared))/self.mahalanobis_gate)
        if overlap < self.iou_threshold and motion_cost > 0.85:
            return None
        return float(0.55*(1.0-overlap) + 0.45*motion_cost)

    def _associate(self, track_ids: list[int], detections: list[dict], indices: list[int], delta_seconds: float) -> list[tuple[int, int]]:
        if not track_ids or not indices:
            return []
        # Explicit per-track dummy columns let the solver leave implausible
        # detections unmatched instead of forcing an identity switch.
        costs = np.full((len(track_ids), len(indices)+len(track_ids)), UNMATCHED_COST+1.0)
        for row, track_id in enumerate(track_ids):
            costs[row, len(indices)+row] = UNMATCHED_COST
            for column, index in enumerate(indices):
                pair_cost = self._pair_cost(self._tracks[track_id], detections[index], delta_seconds)
                if pair_cost is not None and pair_cost < UNMATCHED_COST:
                    costs[row, column] = pair_cost
        rows, columns = linear_sum_assignment(costs)
        return [(track_ids[row], indices[column]) for row, column in zip(rows.tolist(), columns.tolist())
                if column < len(indices) and costs[row, column] < UNMATCHED_COST]

    def update(
        self,
        detections: list[dict],
        delta_seconds: float = 0.25,
        camera_motion: np.ndarray | None = None,
    ) -> list[dict]:
        output = [dict(item) for item in detections]
        delta = max(0.01, float(delta_seconds))
        for track in self._tracks.values():
            if camera_motion is not None:
                track.apply_camera_motion(camera_motion)
            track.predict(delta)

        high = [i for i, item in enumerate(detections) if float(item["confidence"]) >= self.high_threshold]
        low = [i for i, item in enumerate(detections)
               if self.low_threshold <= float(item["confidence"]) < self.high_threshold]
        existing_ids = sorted(self._tracks)
        high_matches = self._associate(existing_ids, detections, high, delta)
        matched_tracks = {track_id for track_id, _ in high_matches}
        matched_detections = {index for _, index in high_matches}

        for track_id, index in high_matches:
            self._tracks[track_id].update(detections[index])
            output[index]["tracking_id"] = track_id

        remaining_ids = [track_id for track_id in existing_ids if track_id not in matched_tracks]
        for track_id, index in self._associate(remaining_ids, detections, low, delta):
            matched_tracks.add(track_id)
            matched_detections.add(index)
            self._tracks[track_id].update(detections[index])
            output[index]["tracking_id"] = track_id

        # Low-score detections can maintain but never initiate a track.
        for index in high:
            if index in matched_detections:
                continue
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _Track.start(track_id, detections[index])
            output[index]["tracking_id"] = track_id
            matched_tracks.add(track_id)

        for track_id in list(self._tracks):
            if track_id not in matched_tracks:
                self._tracks[track_id].missed_seconds += delta
                if self._tracks[track_id].missed_seconds > self.max_missed_seconds:
                    del self._tracks[track_id]
        return [item for item in output if item.get("tracking_id") is not None]

    @property
    def tracked_entity_count(self) -> int:
        return self._next_id - 1

    def predicted_observations(self) -> list[dict]:
        """Return short-lived Kalman predictions to bridge brief detector dropouts."""
        if MAX_PREDICTED_OUTPUT_SECONDS <= 0:
            return []
        predicted: list[dict] = []
        for track in self._tracks.values():
            elapsed = track.missed_seconds
            if elapsed <= 0 or elapsed > MAX_PREDICTED_OUTPUT_SECONDS:
                continue
            decay = max(0.35, 1.0 - elapsed / max(MAX_PREDICTED_OUTPUT_SECONDS, 0.01))
            predicted.append({
                "tracking_id": track.track_id,
                "class_id": track.class_id,
                "class_name": track.class_name,
                "confidence": max(0.10, track.confidence * decay),
                **track.predicted_box(),
                "predicted": True,
            })
        return predicted

    @property
    def active_track_count(self) -> int:
        return len(self._tracks)


IoUTracker = ByteTrack
