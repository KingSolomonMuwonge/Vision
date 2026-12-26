from __future__ import annotations

import unittest

from app.services.object_detection import COCO_NAMES, MODEL_NAME, _build_grid


class DetectorMetadataTests(unittest.TestCase):
    def test_detector_uses_coco80_zero_based_class_order(self) -> None:
        self.assertEqual(MODEL_NAME, "YOLOX-Nano (COCO)")
        self.assertEqual(len(COCO_NAMES), 80)
        self.assertEqual(COCO_NAMES[0], "person")
        self.assertEqual(COCO_NAMES[2], "car")
        self.assertEqual(COCO_NAMES[79], "toothbrush")

    def test_yolox_grid_has_expected_416px_anchor_point_count(self) -> None:
        grid, strides = _build_grid()
        self.assertEqual(grid.shape, (1, 3549, 2))
        self.assertEqual(strides.shape, (1, 3549, 1))
        self.assertEqual(int((strides == 8).sum()), 2704)
        self.assertEqual(int((strides == 16).sum()), 676)
        self.assertEqual(int((strides == 32).sum()), 169)


if __name__ == "__main__":
    unittest.main()
