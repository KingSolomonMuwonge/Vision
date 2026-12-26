"""ByteTrack-style multi-object tracker with Kalman motion prediction.

The tracker follows ByteTrack's two-stage association: confident detections are
matched first, then low-confidence detections may recover existing tracks.
Only high-confidence detections start new identities. Track IDs are local to
one analysis job and are not identity recognition.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

HIGH_SCORE_THRESHOLD = float(os.getenv("VISION_TRACK_HIGH_THRESHOLD", "0.35"))
LOW_SCORE_THRESHOLD = float(os.getenv("VISION_TRACK_LOW_THRESHOLD", "0.10"))
MATCH_IOU_THRESHOLD = float(os.getenv("VISION_TRACK_MATCH_IOU", "0.08"))
MAX_MISSED_SECONDS = max(0.5, float(os.getenv("VISION_TRACK_BUFFER_SECONDS", "2.0")))


def _measurement(detection: dict) -> np.ndarray:
    x1, y1 = float(detection["x1"]), float(detection["y1"])
    x2, y2 = float(detection["x2"]), float(detection["y2"])
    width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return np.asarray([(x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height], dtype=np.float64)


def _box_from_state(state: np.ndarray) -> dict:
    cx, cy, width, height = state[:4]
    width, height = max(1.0, float(width)), max(1.0, float(height))
    return {
        "x1": float(cx - width / 2.0), "y1": float(cy - height / 2.0),
        "x2": float(cx + width / 2.0), "y2": float(cy + height / 2.0),
    }


def _iou(a: dict, b: dict) -> float:
    left, top = max(float(a["x1"]), float(b["x1"])), max(float(a["y1"]), float(b["y1"]))
    right, bottom = min(float(a["x2"]), float(b["x2"])), min(float(a["y2"]), float(b["y2"]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(a["x2"]) - float(a["x1"])) * max(0.0, float(a["y2"]) - float(a["y1"]))
    area_b = max(0.0, float(b["x2"]) - float(b["x1"])) * max(0.0, float(b["y2"]) - float(b["y1"]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    class_id: int
    state: np.ndarray
    covariance: np.ndarray
    confidence: float
    missed_seconds: float = 0.0

    @classmethod
    def start(cls, track_id: int, detection: dict) -> "_Track":
        state = np.zeros(8, dtype=np.float64)
        state[:4] = _measurement(detection)
        covariance = np.diag([25.0, 25.0, 36.0, 36.0, 400.0, 400.0, 100.0, 100.0])
        return cls(track_id, int(detection["class_id"]), state, covariance, float(detection["confidence"]))

    def predict(self, delta_seconds: float) -> None:
        dt = max(0.01, min(float(delta_seconds), 10.0))
        transition = np.eye(8, dtype=np.float64)
        for axis in range(4):
            transition[axis, axis + 4] = dt
        process_noise = np.diag([2.0, 2.0, 3.0, 3.0, 30.0, 30.0, 15.0, 15.0]) * dt
        self.state = transition @ self.state
        self.state[2:4] = np.maximum(self.state[2:4], 1.0)
        self.covariance = transition @ self.covariance @ transition.T + process_noise

    def update(self, detection: dict) -> None:
        observation = np.zeros((4, 8), dtype=np.float64)
        observation[:4, :4] = np.eye(4, dtype=np.float64)
        measurement_noise = np.diag([16.0, 16.0, 25.0, 25.0])
        innovation = _measurement(detection) - observation @ self.state
        innovation_covariance = observation @ self.covariance @ observation.T + measurement_noise
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self.state = self.state + gain @ innovation
        identity = np.eye(8, dtype=np.float64)
        self.covariance = (identity - gain @ observation) @ self.covariance
        self.covariance = (self.covariance + self.covariance.T) / 2.0
        self.state[2:4] = np.maximum(self.state[2:4], 1.0)
        self.confidence = float(detection["confidence"])
        self.missed_seconds = 0.0

    def predicted_box(self) -> dict:
        return _box_from_state(self.state)


class ByteTrack:
    """Kalman-predicted, class-aware, two-stage (high/low score) tracker."""

    def __init__(
        self,
        high_threshold: float = HIGH_SCORE_THRESHOLD,
        low_threshold: float = LOW_SCORE_THRESHOLD,
        iou_threshold: float = MATCH_IOU_THRESHOLD,
        max_missed_seconds: float = MAX_MISSED_SECONDS,
    ) -> None:
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("Tracking thresholds must satisfy 0 <= low < high <= 1.")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.iou_threshold = iou_threshold
        self.max_missed_seconds = max_missed_seconds
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def _associate(self, track_ids: list[int], detections: list[dict], indices: list[int]) -> list[tuple[int, int]]:
        if not track_ids or not indices:
            return []
        costs = np.full((len(track_ids), len(indices)), 1_000_000.0)
        for row, track_id in enumerate(track_ids):
            track = self._tracks[track_id]
            predicted = track.predicted_box()
            for column, index in enumerate(indices):
                detection = detections[index]
                if track.class_id != int(detection["class_id"]):
                    continue
                overlap = _iou(predicted, detection)
                if overlap >= self.iou_threshold:
                    costs[row, column] = 1.0 - overlap
        rows, columns = linear_sum_assignment(costs)
        return [
            (track_ids[row], indices[column])
            for row, column in zip(rows.tolist(), columns.tolist())
            if costs[row, column] < 1_000_000.0
        ]

    def update(self, detections: list[dict], delta_seconds: float = 0.5) -> list[dict]:
        """Return matched detections with stable tracking_id fields.

        Low-confidence detections can maintain an existing track but cannot
        create a new one. Unmatched low-confidence detections are discarded.
        """
        output = [dict(item) for item in detections]
        delta = max(0.01, float(delta_seconds))
        for track in self._tracks.values():
            track.predict(delta)

        high = [i for i, item in enumerate(detections) if float(item["confidence"]) >= self.high_threshold]
        low = [
            i for i, item in enumerate(detections)
            if self.low_threshold <= float(item["confidence"]) < self.high_threshold
        ]
        existing_ids = sorted(self._tracks)
        high_matches = self._associate(existing_ids, detections, high)
        matched_tracks = {track_id for track_id, _ in high_matches}
        matched_detections = {index for _, index in high_matches}

        for track_id, index in high_matches:
            self._tracks[track_id].update(detections[index])
            output[index]["tracking_id"] = track_id

        remaining_ids = [track_id for track_id in existing_ids if track_id not in matched_tracks]
        low_matches = self._associate(remaining_ids, detections, low)
        for track_id, index in low_matches:
            matched_tracks.add(track_id)
            matched_detections.add(index)
            self._tracks[track_id].update(detections[index])
            output[index]["tracking_id"] = track_id

        # New tracks are created only from high-confidence detections.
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
        """Number of distinct track IDs created during this analysis job."""
        return self._next_id - 1

    @property
    def active_track_count(self) -> int:
        return len(self._tracks)


IoUTracker = ByteTrack
