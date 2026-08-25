"""
Converts numpy results into JSON-safe Python values, with a finiteness guard:
Flask's jsonify permits NaN/Infinity by default, which is invalid JSON and
breaks fetch().json() in the browser (e.g. projection onto a zero vector).
"""

import math
from typing import Any

import numpy as np


class NonFiniteResultError(ValueError):
    """Raised when a computed result contains NaN or +/-Infinity."""


def _check_finite(value: Any) -> None:
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_finite(item)
    elif isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, bool):
        return
    elif isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise NonFiniteResultError(
                "Result is undefined (division by zero or similar) — "
                "check for a zero vector/matrix in your input."
            )


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy types to plain Python, checking finiteness."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, dict):
        value = {k: to_jsonable(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        value = [to_jsonable(v) for v in value]

    _check_finite(value)
    return value
