"""Contract tests for VehicleDINO postprocessing; no weights are downloaded."""
from __future__ import annotations
import os
import unittest
from unittest.mock import patch
import numpy as np
from app.services.vehicle_recognition import _top_label, VehicleDINORecognizer
from app.services.onnx_contracts import onnx_shape_matches

class VehicleDINOOutputTests(unittest.TestCase):
    def test_label_decoding_returns_confident_label(self):
        result = _top_label(np.array([0.0, 4.0, 1.0]), ["Unknown", "Toyota", "Honda"], 0.35)
        self.assertEqual(result["label"], "Toyota")
        self.assertGreater(result["confidence"], 0.8)

    def test_unknown_or_low_confidence_is_not_guessed(self):
        result = _top_label(np.array([4.0, 0.0]), ["Unknown", "Toyota"], 0.35)
        self.assertIsNone(result["label"])
        uncertain = _top_label(np.array([0.0, 0.0]), ["Toyota", "Honda"], 0.7)
        self.assertIsNone(uncertain["label"])

    def test_dynamic_batch_vehicle_dino_output_shapes_are_accepted(self):
        self.assertTrue(onnx_shape_matches(["batch_size", 1, 164], [1, 1, 164]))
        self.assertTrue(onnx_shape_matches(["batch_size", 1, 2005], [1, 1, 2005]))
        self.assertTrue(onnx_shape_matches(["batch_size", 1, 256], [1, 1, 256]))

    def test_vehicle_dino_is_disabled_by_default_without_loading_weights(self):
        with patch.dict(os.environ, {"VISION_ENABLE_VEHICLE_DINO": "false"}):
            recognizer = VehicleDINORecognizer()
            status = recognizer.status()
            self.assertFalse(recognizer.enabled)
            self.assertEqual(status["status"], "disabled")
            self.assertFalse(status["load_attempted"])
            result = recognizer.extract(
                np.zeros((80, 80, 3), dtype=np.uint8),
                (5, 5, 70, 70),
            )
            self.assertIsNone(result["reid_embedding"])
            self.assertFalse(recognizer.status()["model_loaded"])

    def test_invalid_dimensions_are_rejected(self):
        result = _top_label(np.array([1.0, 2.0]), ["Toyota"], 0.1)
        self.assertIsNone(result["label"])
        self.assertEqual(result["confidence"], 0.0)

if __name__ == "__main__":
    unittest.main()
