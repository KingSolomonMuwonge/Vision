from __future__ import annotations

import unittest

from app.services.object_detection import COCO_NAMES, MODEL_NAME


class DetectorMetadataTests(unittest.TestCase):
    def test_detector_uses_named_coco_category_ids(self) -> None:
        self.assertEqual(MODEL_NAME, "SSD MobileNet V2 (COCO)")
        self.assertEqual(COCO_NAMES[1], "person")
        self.assertEqual(COCO_NAMES[3], "car")
        self.assertEqual(COCO_NAMES[90], "toothbrush")
        self.assertNotIn(12, COCO_NAMES)


if __name__ == "__main__":
    unittest.main()
