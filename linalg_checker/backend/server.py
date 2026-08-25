"""
Flask app factory + the two API routes the frontend drives:
GET /api/operations, POST /api/compute.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
from flask import Flask, jsonify, render_template, request

from . import codegen, solve as solve_module
from .ops import OPERATIONS, compute, legacy_ops, legacy_rref, operations_metadata
from .serialize import to_jsonable


def _safe_getsource(func: Callable[..., Any]) -> str:
    """
    inspect.getsource() needs the original .py file on disk. That's true in
    dev mode, but PyInstaller compiles backend/*.py into its own archive, so
    this can raise OSError in a packaged .app — fall back to a plain note
    instead of crashing the whole app on startup.
    """
    try:
        return inspect.getsource(func)
    except OSError:
        return f"# source unavailable in this packaged build: {func.__module__}.{func.__qualname__}"


# numpy has no built-in REF/RREF or general-linear-system-classification
# method; when the generated code panel can't be pure numpy, this is the
# actual hand-written implementation shown behind the "Show helper code"
# toggle, pulled straight from source so it can never drift out of sync.
_HELPER_SOURCE: Dict[str, str] = {
    "ref": _safe_getsource(legacy_rref.ref),
    "rref": _safe_getsource(legacy_rref.rref),
    "solve_classify": _safe_getsource(solve_module.classify_and_solve),
}


def _frontend_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "frontend"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[1] / "frontend"


def _format_augmented(matrix: Any, symbolic: bool) -> str:
    """Render a matrix with a '|' before the last column, e.g. [1 0 | 3; 0 1 | 2]."""
    arr = np.asarray(matrix, dtype=float)
    fmt = legacy_ops._rationalize_sqrt if symbolic else legacy_ops._format_num
    rows = []
    for row in arr:
        if row.shape[0] <= 1:
            rows.append(fmt(row[-1]))
            continue
        left = " ".join(fmt(v) for v in row[:-1])
        right = fmt(row[-1])
        rows.append(f"{left} | {right}")
    return "[" + "; ".join(rows) + "]"


def _format_solve_result(raw: Dict[str, Any], symbolic: bool) -> str:
    classification = raw["classification"]
    fmt_vec = legacy_ops.to_matlab_sqrt if symbolic else legacy_ops.to_matlab

    rref_line = ""
    if "rref" in raw:
        rref_line = f"RREF [A | b] = {_format_augmented(raw['rref'], symbolic)}\n"

    if classification == "no_solution":
        return rref_line + "No solution — the system is inconsistent."
    if classification == "unique":
        return rref_line + f"Unique solution: x = {fmt_vec(raw['x'])}"
    if classification == "infinite":
        parts = [f"x = {fmt_vec(raw['x_particular'])}"]
        for i, v in enumerate(raw["null_basis"], start=1):
            parts.append(f"t{i}*{fmt_vec(v)}")
        return rref_line + "Infinitely many solutions: " + " + ".join(parts)
    if classification == "ref_rref_only":
        return f"rank(A) = {raw['rank_A']} of {raw['num_vars']} variable(s)"
    return str(raw)


def create_app() -> Flask:
    root = _frontend_root()
    app = Flask(
        __name__,
        template_folder=str(root / "templates"),
        static_folder=str(root / "static"),
    )

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/operations")
    def list_operations() -> Any:
        return jsonify(operations_metadata())

    @app.post("/api/compute")
    def api_compute() -> Any:
        body: Dict[str, Any] = request.get_json(force=True) or {}
        operation_id = body.get("operation")
        a = body.get("a")
        b = body.get("b")
        params: Dict[str, Any] = body.get("params") or {}
        augmented = bool(body.get("augmented", False))
        symbolic = bool(params.get("symbolic_sqrt", False))

        if not isinstance(operation_id, str) or a is None:
            return jsonify({"ok": False, "error": "Missing or unknown operation/matrix."}), 400
        spec = OPERATIONS.get(operation_id)
        if spec is None:
            return jsonify({"ok": False, "error": "Missing or unknown operation/matrix."}), 400

        try:
            raw = compute(operation_id, a, b, params)
            # Check finiteness (and pre-convert to JSON-safe form) *before* any
            # display formatting: to_matlab()/to_matlab_sqrt() crash outright
            # on NaN (e.g. from a zero-vector projection), so this must run
            # first rather than being caught only around the formatting step.
            checked_raw = to_jsonable(raw)
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        b_is_scalar = params.get("b_kind") == "scalar"
        template_id = spec.code_template
        if operation_id in ("add", "subtract"):
            template_id = f"{operation_id}_{'scalar' if b_is_scalar else 'matrix'}"
        elif operation_id == "rotate_3d":
            template_id = f"rotate_3d_{params.get('axis') or 'z'}"
        b_var_name = "b" if operation_id == "solve_classify" else "B"

        ord_val = None
        if spec.needs_ord:
            ord_raw = params.get("ord")
            ord_val = (
                float("inf")
                if isinstance(ord_raw, str) and ord_raw.lower() in ("inf", "infinity")
                else float(ord_raw if ord_raw is not None else 2)
            )

        angle_val = float(params.get("angle") or 0) if spec.needs_angle else None

        code_a, code_b = a, b if spec.operand_b != "none" else None
        if operation_id == "solve_classify":
            a_arr = np.asarray(a, dtype=float)
            code_a, code_b = a_arr[:, :-1].tolist(), a_arr[:, -1].tolist()

        code = codegen.render_code(
            template_id,
            code_a,
            code_b,
            b_is_scalar=b_is_scalar,
            ord_=ord_val,
            b_var_name=b_var_name,
            angle=angle_val,
        )

        if operation_id == "solve_classify":
            result_display = _format_solve_result(raw, symbolic)
            extra = checked_raw
            result_raw = extra
            result_kind = "classification"
        elif operation_id == "triangle_inequality_check":
            result_display = (
                f"||a+b|| = {raw['lhs']:.4f}   "
                f"||a||+||b|| = {raw['rhs']:.4f}   "
                f"holds: {raw['holds']}"
            )
            extra = checked_raw
            result_raw = extra
            result_kind = "triangle"
        elif operation_id in ("ref", "rref") and augmented:
            result_display = _format_augmented(raw, symbolic)
            result_raw = checked_raw
            extra = {}
            result_kind = "matrix"
        elif operation_id == "unit_vector" and symbolic:
            # unit_vector_sqrt derives one shared denominator from the
            # original vector's sum of squares; formatting the already
            # -normalized result entry-by-entry (to_matlab_sqrt) can lose
            # that shared factor when an individual component's fraction
            # happens to reduce differently (e.g. 2/sqrt(14) -> 2/7).
            result_display = legacy_ops.unit_vector_sqrt(a)
            result_raw = checked_raw
            extra = {}
            result_kind = "matrix"
        else:
            result_display = (
                legacy_ops.to_matlab_sqrt(raw) if symbolic else legacy_ops.to_matlab(raw)
            )
            result_raw = checked_raw
            extra = {}
            result_kind = "scalar" if np.asarray(raw).ndim == 0 else "matrix"

        return jsonify(
            {
                "ok": True,
                "result_kind": result_kind,
                "result_matlab": result_display,
                "result_raw": result_raw,
                "code": code,
                "helper_code": _HELPER_SOURCE.get(operation_id),
                "extra": extra,
            }
        )

    return app
