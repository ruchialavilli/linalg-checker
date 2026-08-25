"""
DS3000 REF / RREF checker.

Edit the `matrix` variable in `main()`, then run:

    python3 rref.py

Computes Row Echelon Form (REF) and Reduced Row Echelon Form (RREF) via
Gaussian elimination with partial pivoting (numpy), and prints results in
Octave-style bracket notation, e.g. [1 0 0; 0 1 0; 0 0 1].
"""

from typing import Any

import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike

_TOL = 1e-10


def ref(matrix: ArrayLike) -> Any:
    """
    Row Echelon Form via forward Gaussian elimination with partial pivoting.
    Pivots are not normalized to 1; only zeros below each pivot are required.
    """
    m = np.array(matrix, dtype=float)
    rows, cols = m.shape
    pivot_row = 0
    for col in range(cols):
        if pivot_row >= rows:
            break
        candidates = np.abs(m[pivot_row:, col])
        best = int(np.argmax(candidates))
        if candidates[best] < _TOL:
            continue
        best_row = pivot_row + best
        m[[pivot_row, best_row]] = m[[best_row, pivot_row]]
        for r in range(pivot_row + 1, rows):
            if abs(m[r, col]) > _TOL:
                factor = m[r, col] / m[pivot_row, col]
                m[r, :] -= factor * m[pivot_row, :]
        pivot_row += 1
    return m


def rref(matrix: ArrayLike) -> Any:
    """
    Reduced Row Echelon Form: pivots normalized to 1, with zeros above and
    below each pivot.
    """
    m = ref(matrix)
    rows, cols = m.shape
    pivot_row = 0
    for col in range(cols):
        if pivot_row >= rows:
            break
        if abs(m[pivot_row, col]) < _TOL:
            continue
        m[pivot_row, :] = m[pivot_row, :] / m[pivot_row, col]
        for r in range(rows):
            if r != pivot_row and abs(m[r, col]) > _TOL:
                m[r, :] -= m[r, col] * m[pivot_row, :]
        pivot_row += 1
    return m


# ---------------------------------------------------------------------------
# MATLAB / Octave-style formatting
# ---------------------------------------------------------------------------

def _format_num(x: Any) -> str:
    """Render a single number the way Octave would: no trailing .0, no float noise."""
    val = float(x)
    if abs(val) < _TOL:
        val = 0.0
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def to_matlab(x: ArrayLike) -> str:
    """
    Format a matrix as an Octave/MATLAB literal: rows separated by ';',
    entries by spaces, e.g. [1 3 2 0; 0 1 2 -1].
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        return "[" + " ".join(_format_num(v) for v in arr) + "]"
    rows = [" ".join(_format_num(v) for v in row) for row in arr]
    return "[" + "; ".join(rows) + "]"


# ---------------------------------------------------------------------------
# Main: edit the matrix to check your assignment answers
# ---------------------------------------------------------------------------

def main() -> None:
    matrix = [
        [-1, -1, 2, -4],
        [2, -1, 0, 4],
        [1, -1, 2, 4],
    ]

    y = [
        [-4],
        [4],
        [4]
    ]

    print("REF  =", (ref(matrix)))
    print("RREF =", (rref(matrix)))
    # print("sol=", (np.linalg.solve(matrix,y)))


if __name__ == "__main__":
    main()
