"""
Bootstraps access to the existing DS3000 numpy toolkit (../main.py, ../rref.py)
and exposes every operation as a single dispatch table the Flask server can
drive from the frontend's operation selector.

main.py and rref.py are never modified or reimplemented here — every wrapper
below just validates shapes (numpy would otherwise silently broadcast, e.g.
adding a (3,1) column to a (1,3) row into an unintended (3,3) matrix) and then
calls straight through to the tested functions in those two files.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

if getattr(sys, "frozen", False):
    _ROOT = Path(sys._MEIPASS)  # type: ignore[attr-defined]
else:
    _ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import main as legacy_ops  # noqa: E402
import rref as legacy_rref  # noqa: E402

__all__ = [
    "legacy_ops",
    "legacy_rref",
    "OperationSpec",
    "OPERATIONS",
    "compute",
    "operations_metadata",
]

ComputeFn = Callable[[Any, Optional[Any], Dict[str, Any]], Any]


@dataclass(frozen=True)
class OperationSpec:
    id: str
    label: str
    group: str
    operand_b: str  # "none" | "vector" | "matrix" | "scalar" | "matrix_or_scalar"
    compute: ComputeFn = field(repr=False)
    code_template: str
    allow_augmented: bool = False
    force_augmented: bool = False
    needs_ord: bool = False
    needs_angle: bool = False
    needs_axis: bool = False
    supports_symbolic_sqrt: bool = False
    formula: str = ""


def _require_same_shape(a: np.ndarray, b: np.ndarray, op_name: str) -> None:
    if a.shape != b.shape:
        raise ValueError(
            f"Shapes must match exactly for {op_name} (got {a.shape} and {b.shape})."
        )


def _add(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr = np.asarray(a, dtype=float)
    if params.get("b_kind") == "scalar":
        return legacy_ops.add(a_arr, float(b))
    b_arr = np.asarray(b, dtype=float)
    _require_same_shape(a_arr, b_arr, "addition")
    return legacy_ops.add(a_arr, b_arr)


def _subtract(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr = np.asarray(a, dtype=float)
    if params.get("b_kind") == "scalar":
        return legacy_ops.subtract(a_arr, float(b))
    b_arr = np.asarray(b, dtype=float)
    _require_same_shape(a_arr, b_arr, "subtraction")
    return legacy_ops.subtract(a_arr, b_arr)


def _transpose(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.transpose(np.asarray(a, dtype=float))


def _scalar_multiply(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.scalar_multiply(np.asarray(a, dtype=float), float(b))


def _hadamard(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    _require_same_shape(a_arr, b_arr, "the Hadamard product")
    return legacy_ops.hadamard_product(a_arr, b_arr)


def _dot(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.dot_product(a, b)


def _inner(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.inner_product(a, b)


def _outer(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.outer_product(a, b)


def _matmul(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a_arr.shape[-1] != b_arr.shape[0]:
        raise ValueError(
            f"Cannot multiply a {a_arr.shape} matrix by a {b_arr.shape} matrix "
            "— inner dimensions must match."
        )
    return legacy_ops.matrix_multiply(a_arr, b_arr)


def _diagonal(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.diagonal(np.asarray(a, dtype=float))


def _trace(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.trace(np.asarray(a, dtype=float))


def _determinant(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr = np.asarray(a, dtype=float)
    if a_arr.shape[0] != a_arr.shape[1]:
        raise ValueError(f"Determinant requires a square matrix (got {a_arr.shape}).")
    return legacy_ops.determinant(a_arr)


def _inverse(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr = np.asarray(a, dtype=float)
    if a_arr.shape[0] != a_arr.shape[1]:
        raise ValueError(f"Inverse requires a square matrix (got {a_arr.shape}).")
    return legacy_ops.inverse(a_arr)


def _norm_l1(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.norm_l1(a)


def _frobenius_norm(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.frobenius_norm(a)


def _rotate_2d(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    angle = float(params.get("angle") or 0)
    a_arr = np.asarray(a, dtype=float).ravel()
    if a_arr.shape[0] != 2:
        raise ValueError(f"2D rotation requires a 2-element vector (got {a_arr.shape[0]}).")
    return legacy_ops.rotate_2d(a_arr, angle)


def _rotate_3d(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    angle = float(params.get("angle") or 0)
    axis = params.get("axis") or "z"
    a_arr = np.asarray(a, dtype=float).ravel()
    if a_arr.shape[0] != 3:
        raise ValueError(f"3D rotation requires a 3-element vector (got {a_arr.shape[0]}).")
    return legacy_ops.rotate_3d(a_arr, axis, angle)


def _center_matrix(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    a_arr = np.asarray(a, dtype=float)
    if a_arr.ndim != 2 or a_arr.shape[0] < 2:
        raise ValueError("Centering requires at least 2 points (rows).")
    return legacy_ops.center_matrix(a_arr)


def _norm_l2(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.norm_l2(a)


def _norm_l2_squared(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.norm_l2_squared(a)


def _norm_linf(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.norm_linf(a)


def _unit_vector(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.unit_vector(a)


def _projection(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.projection(a, b)


def _reflection(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_ops.reflection(a, b)


def _parse_ord(value: Any) -> float:
    if value is None:
        return 2.0
    if isinstance(value, str) and value.lower() in ("inf", "infinity"):
        return float("inf")
    return float(value)


def _triangle(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    ord_val = _parse_ord(params.get("ord"))
    lhs, rhs, holds = legacy_ops.triangle_inequality_check(a, b, ord=ord_val)
    return {"lhs": lhs, "rhs": rhs, "holds": holds}


def _ref(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_rref.ref(a)


def _rref(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    return legacy_rref.rref(a)


def _solve_classify(a: Any, b: Any, params: Dict[str, Any]) -> Any:
    from . import solve as solve_module

    a_arr = np.asarray(a, dtype=float)
    if a_arr.ndim != 2 or a_arr.shape[1] < 2:
        raise ValueError(
            "Enter the augmented matrix [A | b]: coefficient columns plus one "
            "final column for b (need at least 2 columns total)."
        )
    coeffs, target = a_arr[:, :-1], a_arr[:, -1]
    return solve_module.classify_and_solve(coeffs, target)


OPERATIONS: Dict[str, OperationSpec] = {
    spec.id: spec
    for spec in [
        OperationSpec("add", "Add", "Add / Subtract", "matrix_or_scalar", _add, "add", supports_symbolic_sqrt=True, formula="A + B"),
        OperationSpec("subtract", "Subtract", "Add / Subtract", "matrix_or_scalar", _subtract, "subtract", supports_symbolic_sqrt=True, formula="A − B"),
        OperationSpec("transpose", "Transpose", "Transpose", "none", _transpose, "transpose", supports_symbolic_sqrt=True, formula="Aᵀ"),
        OperationSpec("scalar_multiply", "Scalar multiply", "Products", "scalar", _scalar_multiply, "scalar_multiply", supports_symbolic_sqrt=True, formula="c·A"),
        OperationSpec("hadamard_product", "Hadamard product", "Products", "matrix", _hadamard, "hadamard_product", supports_symbolic_sqrt=True, formula="(A ∘ B)ᵢⱼ = AᵢⱼBᵢⱼ"),
        OperationSpec("dot_product", "Dot product", "Products", "vector", _dot, "dot_product", supports_symbolic_sqrt=True, formula="a · b = Σ aᵢbᵢ"),
        OperationSpec("inner_product", "Inner product", "Products", "vector", _inner, "inner_product", supports_symbolic_sqrt=True, formula="⟨a, b⟩ = Σ aᵢbᵢ"),
        OperationSpec("outer_product", "Outer product", "Products", "vector", _outer, "outer_product", supports_symbolic_sqrt=True, formula="a ⊗ b = abᵀ"),
        OperationSpec("matrix_multiply", "Matrix multiply", "Products", "matrix", _matmul, "matrix_multiply", supports_symbolic_sqrt=True, formula="(AB)ᵢⱼ = Σₖ AᵢₖBₖⱼ"),
        OperationSpec("diagonal", "Diagonal", "Diagonal / Trace", "none", _diagonal, "diagonal", supports_symbolic_sqrt=True, formula="diag(A) = (A₁₁, A₂₂, …)"),
        OperationSpec("trace", "Trace", "Diagonal / Trace", "none", _trace, "trace", supports_symbolic_sqrt=True, formula="tr(A) = Σ Aᵢᵢ"),
        OperationSpec("determinant", "Determinant", "Determinant / Inverse", "none", _determinant, "determinant", formula="det(A) = |A|"),
        OperationSpec("inverse", "Inverse", "Determinant / Inverse", "none", _inverse, "inverse", supports_symbolic_sqrt=True, formula="A⁻¹, where AA⁻¹ = I"),
        OperationSpec("norm_l1", "L1 norm", "Norms", "none", _norm_l1, "norm_l1", formula="‖v‖₁ = Σ |vᵢ|"),
        OperationSpec("norm_l2", "L2 norm", "Norms", "none", _norm_l2, "norm_l2", supports_symbolic_sqrt=True, formula="‖v‖₂ = √(Σ vᵢ²)"),
        OperationSpec("norm_l2_squared", "L2 norm squared", "Norms", "none", _norm_l2_squared, "norm_l2_squared", formula="‖v‖₂² = Σ vᵢ²"),
        OperationSpec("norm_linf", "L-infinity norm", "Norms", "none", _norm_linf, "norm_linf", formula="‖v‖∞ = maxᵢ |vᵢ|"),
        OperationSpec("frobenius_norm", "Frobenius norm", "Norms", "none", _frobenius_norm, "frobenius_norm", supports_symbolic_sqrt=True, formula="‖A‖_F = √(Σᵢⱼ Aᵢⱼ²)"),
        OperationSpec("unit_vector", "Unit vector", "Unit vectors", "none", _unit_vector, "unit_vector", supports_symbolic_sqrt=True, formula="v̂ = v / ‖v‖"),
        OperationSpec("projection", "Projection (a onto b)", "Projection / Reflection", "vector", _projection, "projection", supports_symbolic_sqrt=True, formula="projᵦ(a) = (a · b / b · b) b"),
        OperationSpec("reflection", "Reflection (a across b)", "Projection / Reflection", "vector", _reflection, "reflection", supports_symbolic_sqrt=True, formula="reflᵦ(a) = 2·projᵦ(a) − a"),
        OperationSpec("triangle_inequality_check", "Triangle inequality check", "Norms", "vector", _triangle, "triangle_inequality_check", needs_ord=True, formula="‖a + b‖ ≤ ‖a‖ + ‖b‖"),
        OperationSpec("ref", "Row Echelon Form (REF)", "Systems", "none", _ref, "ref", allow_augmented=True, supports_symbolic_sqrt=True, formula="forward-eliminate to zeros below each pivot"),
        OperationSpec("rref", "Reduced Row Echelon Form (RREF)", "Systems", "none", _rref, "rref", allow_augmented=True, supports_symbolic_sqrt=True, formula="ref(A), then normalize pivots to 1 and eliminate above them"),
        OperationSpec("solve_classify", "Solve & classify system", "Systems", "none", _solve_classify, "solve_classify", allow_augmented=True, force_augmented=True, supports_symbolic_sqrt=True, formula="Ax = b"),
        OperationSpec("rotate_2d", "Rotate 2D vector", "Rotations", "none", _rotate_2d, "rotate_2d", needs_angle=True, supports_symbolic_sqrt=True, formula="y = Rx, R = [[cosθ sinθ]; [-sinθ cosθ]] (clockwise)"),
        OperationSpec("rotate_3d", "Rotate 3D vector", "Rotations", "none", _rotate_3d, "rotate_3d", needs_angle=True, needs_axis=True, supports_symbolic_sqrt=True, formula="y = Rₐₓᵢₛ(θ)x, right-hand rule about the chosen axis"),
        OperationSpec("center_matrix", "Center point cloud", "Specialty matrices", "none", _center_matrix, "center_matrix", formula="X̂ = CX, C = I − (1/n)·11ᵀ"),
    ]
}


def compute(operation_id: str, a: Any, b: Optional[Any], params: Dict[str, Any]) -> Any:
    spec = OPERATIONS.get(operation_id)
    if spec is None:
        raise ValueError(f"Unknown operation: {operation_id}")
    return spec.compute(a, b, params)


def operations_metadata() -> List[Dict[str, Any]]:
    return [
        {
            "id": spec.id,
            "label": spec.label,
            "group": spec.group,
            "operand_b": spec.operand_b,
            "allow_augmented": spec.allow_augmented,
            "force_augmented": spec.force_augmented,
            "needs_ord": spec.needs_ord,
            "needs_angle": spec.needs_angle,
            "needs_axis": spec.needs_axis,
            "supports_symbolic_sqrt": spec.supports_symbolic_sqrt,
            "formula": spec.formula,
        }
        for spec in OPERATIONS.values()
    ]
