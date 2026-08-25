"""
Classifies a linear system Ax=b as having no solution, a unique solution, or
infinitely many, and — for the infinite case — computes the full parametric
general solution (particular solution + null-space basis vectors).

Reuses rref() from ../rref.py as the single source of truth for row
reduction; everything else here just reads pivot/free-column structure off
that result.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from .ops import legacy_rref

_TOL = 1e-9
_PIVOT_TOL = 1e-6


def classify_and_solve(a: Any, b: Optional[Any]) -> Dict[str, Any]:
    A = np.array(a, dtype=float)
    m, n = A.shape
    has_b = b is not None

    if has_b:
        b_arr = np.array(b, dtype=float).reshape(-1)
        M = np.hstack([A, b_arr.reshape(-1, 1)])
    else:
        M = A.copy()

    R = np.asarray(legacy_rref.rref(M), dtype=float)
    aug_col = n if has_b else None
    rows_total = R.shape[0]

    pivot_cols: List[int] = []
    pivot_row_for_col: Dict[int, int] = {}
    row_ptr = 0
    for col in range(n):
        if row_ptr >= rows_total:
            break
        if abs(R[row_ptr, col] - 1.0) < _PIVOT_TOL and all(
            abs(R[r, col]) < _TOL for r in range(rows_total) if r != row_ptr
        ):
            pivot_cols.append(col)
            pivot_row_for_col[col] = row_ptr
            row_ptr += 1

    rank = len(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_cols]

    if not has_b:
        return {
            "classification": "ref_rref_only",
            "rank_A": rank,
            "num_vars": n,
            "pivot_cols": pivot_cols,
            "free_cols": free_cols,
            "rref": R,
        }

    assert aug_col is not None
    inconsistent = any(
        all(abs(R[r, c]) < _TOL for c in range(n)) and abs(R[r, aug_col]) > _TOL
        for r in range(rows_total)
    )
    if inconsistent:
        return {
            "classification": "no_solution",
            "rank_A": rank,
            "num_vars": n,
            "rref": R,
        }

    if rank == n:
        x = np.zeros(n)
        for col in pivot_cols:
            x[col] = R[pivot_row_for_col[col], aug_col]
        return {
            "classification": "unique",
            "x": x,
            "rank_A": rank,
            "num_vars": n,
            "rref": R,
        }

    x_particular = np.zeros(n)
    for col in pivot_cols:
        x_particular[col] = R[pivot_row_for_col[col], aug_col]

    null_basis = []
    for f in free_cols:
        v = np.zeros(n)
        v[f] = 1.0
        for col in pivot_cols:
            v[col] = -R[pivot_row_for_col[col], f]
        null_basis.append(v)

    return {
        "classification": "infinite",
        "x_particular": x_particular,
        "null_basis": null_basis,
        "rank_A": rank,
        "num_vars": n,
        "pivot_cols": pivot_cols,
        "free_cols": free_cols,
        "rref": R,
    }
