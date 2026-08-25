"""
Generates the numpy code snippet shown in the app's right-hand pane, using
the same literal expressions as the underlying main.py/rref.py functions.
"""

from typing import Any, Dict, Optional

import numpy as np


def _literal(value: Any) -> str:
    """Render a Python/numpy value as a numpy-array-literal-friendly repr."""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return repr(arr.item())
    return repr(arr.tolist())


CODE_TEMPLATES: Dict[str, str] = {
    "add_matrix": "result = np.add(A, B)",
    "add_scalar": "result = np.add(A, c)",
    "subtract_matrix": "result = np.subtract(A, B)",
    "subtract_scalar": "result = np.subtract(A, c)",
    "transpose": "result = np.transpose(A)",
    "scalar_multiply": "result = c * np.asarray(A)",
    "hadamard_product": "result = np.multiply(A, B)",
    "dot_product": "result = np.dot(np.ravel(A), np.ravel(B))",
    "inner_product": "result = np.inner(np.ravel(A), np.ravel(B))",
    "outer_product": "result = np.outer(np.asarray(A), np.asarray(B))",
    "matrix_multiply": "result = np.matmul(A, B)",
    "diagonal": "result = np.diag(A)",
    "trace": "result = np.trace(A)",
    "determinant": "result = np.linalg.det(A)",
    "inverse": "result = np.linalg.inv(A)",
    "norm_l1": "result = np.linalg.norm(A, ord=1)",
    "norm_l2": "result = np.linalg.norm(A, ord=2)",
    "norm_l2_squared": "result = np.linalg.norm(A, ord=2) ** 2",
    "norm_linf": "result = np.linalg.norm(A, ord=np.inf)",
    "unit_vector": "result = A / np.linalg.norm(A)",
    "projection": "result = (np.dot(A, B) / np.dot(B, B)) * B",
    "reflection": "result = 2 * ((np.dot(A, B) / np.dot(B, B)) * B) - A",
    "triangle_inequality_check": (
        "lhs = np.linalg.norm(A + B, ord={ord})\n"
        "rhs = np.linalg.norm(A, ord={ord}) + np.linalg.norm(B, ord={ord})\n"
        "holds = lhs <= rhs"
    ),
    "ref": (
        "# numpy has no built-in row-echelon-form method.\n"
        "# Closest numpy-only diagnostic: np.linalg.matrix_rank(A).\n"
        "# See \"Show helper code\" for the actual REF implementation used."
    ),
    "rref": (
        "# numpy has no built-in reduced-row-echelon-form method.\n"
        "# Closest numpy-only diagnostic: np.linalg.matrix_rank(A).\n"
        "# See \"Show helper code\" for the actual RREF implementation used."
    ),
    "solve_classify": (
        "rank_A = np.linalg.matrix_rank(A)\n"
        "rank_Ab = np.linalg.matrix_rank(np.hstack([A, b.reshape(-1, 1)]))\n"
        "num_vars = A.shape[1]\n\n"
        "if rank_A < rank_Ab:\n"
        "    ...  # no solution (inconsistent)\n"
        "elif rank_A == rank_Ab == num_vars:\n"
        "    x = np.linalg.lstsq(A, b, rcond=None)[0]  # unique solution\n"
        "else:\n"
        "    ...  # infinitely many solutions\n"
        "    # numpy alone doesn't give the free-variable parametrization —\n"
        "    # see \"Show helper code\" for how the general solution is built."
    ),
    "frobenius_norm": "result = np.linalg.norm(A, ord='fro')",
    "rotate_2d": (
        "theta = np.radians({angle})\n"
        "R = np.array([[np.cos(theta), np.sin(theta)],\n"
        "              [-np.sin(theta), np.cos(theta)]])\n"
        "result = R @ A"
    ),
    "rotate_3d_x": (
        "theta = np.radians({angle})\n"
        "c, s = np.cos(theta), np.sin(theta)\n"
        "R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])\n"
        "result = R @ A"
    ),
    "rotate_3d_y": (
        "theta = np.radians({angle})\n"
        "c, s = np.cos(theta), np.sin(theta)\n"
        "R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])\n"
        "result = R @ A"
    ),
    "rotate_3d_z": (
        "theta = np.radians({angle})\n"
        "c, s = np.cos(theta), np.sin(theta)\n"
        "R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])\n"
        "result = R @ A"
    ),
    "center_matrix": (
        "n = A.shape[0]\n"
        "C = np.eye(n) - np.ones((n, n)) / n\n"
        "result = C @ A"
    ),
}


def render_code(
    template_id: str,
    a: Any,
    b: Optional[Any] = None,
    b_is_scalar: bool = False,
    ord_: Optional[float] = None,
    b_var_name: str = "B",
    angle: Optional[float] = None,
) -> str:
    lines = ["import numpy as np", f"A = np.array({_literal(a)})"]
    if b is not None:
        if b_is_scalar:
            lines.append(f"c = {_literal(b)}")
        else:
            lines.append(f"{b_var_name} = np.array({_literal(b)})")

    body = CODE_TEMPLATES[template_id]
    fmt_kwargs = {}
    if ord_ is not None:
        fmt_kwargs["ord"] = "np.inf" if ord_ == float("inf") else repr(ord_)
    if angle is not None:
        fmt_kwargs["angle"] = repr(angle)
    if fmt_kwargs:
        body = body.format(**fmt_kwargs)
    lines.append(body)
    return "\n".join(lines)
