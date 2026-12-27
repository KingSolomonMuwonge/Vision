"""Small helpers for validating ONNX metadata with static or dynamic axes."""
from __future__ import annotations
from numbers import Integral
from typing import Sequence

def onnx_shape_matches(actual_shape: Sequence[object], expected_shape: Sequence[int]) -> bool:
    """Symbolic/unknown axes are dynamic; all static axes must match."""
    try:
        actual = tuple(actual_shape)
        expected = tuple(int(value) for value in expected_shape)
    except (TypeError, ValueError):
        return False
    if len(actual) != len(expected):
        return False
    for actual_dimension, expected_dimension in zip(actual, expected):
        if isinstance(actual_dimension, Integral):
            if int(actual_dimension) != expected_dimension:
                return False
        elif actual_dimension is None:
            continue
        elif isinstance(actual_dimension, str) and actual_dimension.strip():
            continue
        else:
            return False
    return True
