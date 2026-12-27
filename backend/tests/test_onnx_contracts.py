"""Regression tests for dynamic ONNX dimensions."""
from __future__ import annotations

import unittest

from app.services.onnx_contracts import onnx_shape_matches


class ONNXShapeContractTests(unittest.TestCase):
    def test_symbolic_batch_dimension_accepts_batch_one_runtime_tensor(self) -> None:
        self.assertTrue(onnx_shape_matches(["batch_size", 3, 256, 128], [1, 3, 256, 128]))

    def test_symbolic_and_unknown_axes_are_allowed_but_fixed_axes_are_enforced(self) -> None:
        self.assertTrue(onnx_shape_matches([None, 3, "height", "width"], [1, 3, 256, 128]))
        self.assertFalse(onnx_shape_matches(["batch_size", 3, 255, 128], [1, 3, 256, 128]))

    def test_rank_and_fixed_batch_mismatches_are_rejected(self) -> None:
        self.assertFalse(onnx_shape_matches(["batch_size", 3, 256], [1, 3, 256, 128]))
        self.assertFalse(onnx_shape_matches([2, 3, 256, 128], [1, 3, 256, 128]))

    def test_vehicle_dino_output_contract_accepts_dynamic_batch(self) -> None:
        self.assertTrue(onnx_shape_matches(["batch_size", 1, 256], [1, 1, 256]))
        self.assertFalse(onnx_shape_matches(["batch_size", 1, 255], [1, 1, 256]))


if __name__ == "__main__":
    unittest.main()
