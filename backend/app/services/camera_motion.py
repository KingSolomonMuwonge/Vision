"""Global camera-motion estimation for stabilising object tracking."""
from __future__ import annotations

import cv2
import numpy as np


def _mask_box(mask: np.ndarray, item: dict, padding: float = 1.15) -> None:
    height, width = mask.shape[:2]
    x1, y1, x2, y2 = (float(item["x1"]), float(item["y1"]), float(item["x2"]), float(item["y2"]))
    pad_x = (x2 - x1) * (padding - 1.0) / 2.0
    pad_y = (y2 - y1) * (padding - 1.0) / 2.0
    x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    x2, y2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 0


def estimate_camera_motion(
    previous_frame: np.ndarray | None,
    current_frame: np.ndarray,
    previous_detections: list[dict] | None = None,
    current_detections: list[dict] | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate previous-to-current affine camera motion from static background flow.

    Object boxes are masked in both frames so moving cars and people are less
    likely to dominate the camera estimate. Returns identity when evidence is weak.
    """
    identity = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if previous_frame is None or current_frame is None:
        return identity, 0.0
    if previous_frame.shape[:2] != current_frame.shape[:2]:
        return identity, 0.0

    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    height, width = previous_gray.shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    for item in previous_detections or []:
        _mask_box(mask, item, 1.20)

    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=500,
        qualityLevel=0.012,
        minDistance=8,
        blockSize=7,
        mask=mask,
        useHarrisDetector=False,
    )
    if points is None or len(points) < 12:
        return identity, 0.0

    next_points, status, errors = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if next_points is None or status is None:
        return identity, 0.0

    previous_xy = points.reshape(-1, 2)
    current_xy = next_points.reshape(-1, 2)
    valid = status.reshape(-1).astype(bool)
    if errors is not None:
        valid &= errors.reshape(-1) < 24.0
    displacement = np.linalg.norm(current_xy - previous_xy, axis=1)
    valid &= np.isfinite(displacement) & (displacement < max(width, height) * 0.30)

    # Remove flow points that land on detected moving objects in the new frame.
    current_mask = np.ones(len(current_xy), dtype=bool)
    for item in current_detections or []:
        x1, y1, x2, y2 = (float(item[k]) for k in ("x1", "y1", "x2", "y2"))
        pad_x, pad_y = (x2 - x1) * 0.08, (y2 - y1) * 0.08
        inside = (
            (current_xy[:, 0] >= x1 - pad_x)
            & (current_xy[:, 0] <= x2 + pad_x)
            & (current_xy[:, 1] >= y1 - pad_y)
            & (current_xy[:, 1] <= y2 + pad_y)
        )
        current_mask &= ~inside
    valid &= current_mask

    source = previous_xy[valid]
    target = current_xy[valid]
    if len(source) < 12:
        return identity, 0.0

    transform, inliers = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=1200,
        confidence=0.99,
        refineIters=10,
    )
    if transform is None or inliers is None:
        return identity, 0.0

    inlier_ratio = float(np.mean(inliers.reshape(-1)))
    matrix = np.asarray(transform, dtype=np.float32)
    scale_x = float(np.linalg.norm(matrix[:, 0]))
    scale_y = float(np.linalg.norm(matrix[:, 1]))
    translation = float(np.linalg.norm(matrix[:, 2]))
    if (
        not np.all(np.isfinite(matrix))
        or inlier_ratio < 0.28
        or len(source[inliers.reshape(-1).astype(bool)]) < 10
        or not 0.72 <= scale_x <= 1.38
        or not 0.72 <= scale_y <= 1.38
        or translation > max(width, height) * 0.30
    ):
        return identity, 0.0
    return matrix, inlier_ratio


class CameraMotionCompensator:
    """Maintain a mapping from the current camera frame to the first-frame view."""

    def __init__(self) -> None:
        self.frame_to_reference = np.eye(3, dtype=np.float64)
        self.last_transform_quality = 0.0
        self.accepted_transforms = 0

    def update(self, previous_to_current: np.ndarray, quality: float) -> None:
        self.last_transform_quality = float(quality)
        if quality <= 0.0:
            return
        forward = np.eye(3, dtype=np.float64)
        forward[:2, :] = np.asarray(previous_to_current, dtype=np.float64)
        try:
            current_to_previous = np.linalg.inv(forward)
        except np.linalg.LinAlgError:
            return
        self.frame_to_reference = self.frame_to_reference @ current_to_previous
        self.accepted_transforms += 1

    def stabilise_point(self, x: float, y: float) -> tuple[float, float]:
        point = self.frame_to_reference @ np.asarray([x, y, 1.0], dtype=np.float64)
        if abs(float(point[2])) < 1e-8:
            return float(x), float(y)
        return float(point[0] / point[2]), float(point[1] / point[2])
