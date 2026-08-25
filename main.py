"""
DS3000 linear algebra checker.

Edit the variables in the `if __name__ == "__main__":` block at the bottom
to match whatever assignment problem you're checking, then run:

    python3 main.py

Each helper below wraps a numpy operation and prints its result so you can
verify hand calculations. Add / comment out calls in main() as needed.
"""

import math
from fractions import Fraction
from typing import Any, Tuple, Union

import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike
Scalar = Union[int, float]


# ---------------------------------------------------------------------------
# Addition / subtraction (vectors, matrices, and constants)
# ---------------------------------------------------------------------------

def add(a: ArrayLike, b: ArrayLike) -> Any:
    """a + b, elementwise. Works for vector+vector, matrix+matrix, or +constant."""
    return np.add(a, b)


def subtract(a: ArrayLike, b: ArrayLike) -> Any:
    """a - b, elementwise."""
    return np.subtract(a, b)


# ---------------------------------------------------------------------------
# Transpose
# ---------------------------------------------------------------------------

def transpose(a: ArrayLike) -> Any:
    return np.transpose(a)


# ---------------------------------------------------------------------------
# Vector / matrix products
# ---------------------------------------------------------------------------

def scalar_multiply(a: ArrayLike, c: Scalar) -> Any:
    """Multiply a vector or matrix by a constant c."""
    return c * np.asarray(a)


def hadamard_product(a: ArrayLike, b: ArrayLike) -> Any:
    """Elementwise product (same shape required)."""
    return np.multiply(a, b)


def dot_product(a: ArrayLike, b: ArrayLike) -> Any:
    """
    Standard dot product of two vectors (a scalar). Inputs are flattened
    first, so this works whether a vector is stored as 1-D or as a column.
    """
    return np.dot(np.ravel(a), np.ravel(b))


def inner_product(a: ArrayLike, b: ArrayLike) -> Any:
    """
    Inner product of two vectors; matches dot_product(). Inputs are
    flattened first — np.inner alone treats column vectors as matrices
    and returns the wrong shape.
    """
    return np.inner(np.ravel(a), np.ravel(b))


def outer_product(a: ArrayLike, b: ArrayLike) -> Any:
    """Outer product of two vectors -> matrix."""
    return np.outer(np.asarray(a), np.asarray(b))


def matrix_multiply(a: ArrayLike, b: ArrayLike) -> Any:
    """Matrix (or matrix-vector) multiplication, a @ b."""
    return np.matmul(a, b)


# ---------------------------------------------------------------------------
# Diagonals and traces
# ---------------------------------------------------------------------------

def diagonal(matrix: ArrayLike) -> Any:
    return np.diag(matrix)


def trace(matrix: ArrayLike) -> Any:
    """Sum of the main diagonal."""
    return np.trace(matrix)


# ---------------------------------------------------------------------------
# Determinant and inverse
# ---------------------------------------------------------------------------

def determinant(matrix: ArrayLike) -> Any:
    """Determinant of a square matrix."""
    return np.linalg.det(np.asarray(matrix))


def inverse(matrix: ArrayLike) -> Any:
    """Inverse of a square, non-singular matrix."""
    return np.linalg.inv(np.asarray(matrix))


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------

def norm_l1(v: ArrayLike) -> Any:
    return np.linalg.norm(v, ord=1)


def norm_l2(v: ArrayLike) -> Any:
    """Euclidean norm: sqrt(sum of squares)."""
    return np.linalg.norm(v, ord=2)


def norm_l2_squared(v: ArrayLike) -> Any:
    """Squared Euclidean norm: sum of squares, i.e. ||v||_2 ** 2 (no square root)."""
    return np.linalg.norm(v, ord=2) ** 2


def norm_linf(v: ArrayLike) -> Any:
    return np.linalg.norm(v, ord=np.inf)


def frobenius_norm(matrix: ArrayLike) -> Any:
    """
    Frobenius norm: sqrt(sum of squares of every entry) — the matrix analog
    of the L2 norm. Note this differs from norm_l2(A) for a genuine matrix,
    since np.linalg.norm(A, ord=2) computes the spectral norm instead.
    """
    return np.linalg.norm(np.asarray(matrix, dtype=float), ord="fro")


def format_sqrt(n: Scalar) -> str:
    """
    Render sqrt(n) symbolically instead of as a decimal: returns the plain
    integer if n is a perfect square, otherwise 'sqrt(n)', e.g. sqrt(14).
    """
    n_val = float(n)
    root = math.sqrt(n_val)
    if abs(root - round(root)) < 1e-9:
        return str(int(round(root)))
    return f"sqrt({_format_num(n_val)})"


def norm_l2_sqrt(v: ArrayLike) -> str:
    """L2 norm left in symbolic sqrt form, e.g. 'sqrt(14)' instead of 3.7417."""
    v_arr = np.asarray(v, dtype=float)
    return format_sqrt(float(np.sum(v_arr ** 2)))


def _rationalize_sqrt(val: float, max_denominator: int = 1000) -> str:
    """
    Express val as p/sqrt(q) in lowest terms when val**2 is (close to) a
    ratio of integers with a perfect-square numerator, e.g. -2.2135944...
    -> '-7/sqrt(10)'. When val is a pure irrational square root (val**2 is a
    whole number that isn't itself a perfect square), returns 'sqrt(n)',
    e.g. 3.7416574... -> 'sqrt(14)'. Falls back to a plain decimal if no such
    form is found.
    """
    if abs(val) < 1e-9:
        return "0"
    frac = Fraction(val ** 2).limit_denominator(max_denominator)
    p_squared, q = frac.numerator, frac.denominator
    p = math.isqrt(p_squared)
    is_perfect_square = p * p == p_squared
    sign = "-" if val < 0 else ""
    if q == 1:
        return f"{sign}{p}" if is_perfect_square else f"{sign}sqrt({p_squared})"
    if not is_perfect_square:
        return _format_num(val)
    sqrt_q = math.isqrt(q)
    if sqrt_q * sqrt_q == q:
        # q is also a perfect square, so val is actually plain rational: p/sqrt_q.
        reduced = Fraction(p, sqrt_q)
        if reduced.denominator == 1:
            return f"{sign}{reduced.numerator}"
        return f"{sign}{reduced.numerator}/{reduced.denominator}"
    return f"{sign}{p}/sqrt({q})"


def to_sqrt_form(value: Any) -> str:
    """
    Express an already-computed scalar (or single-element array, e.g. the
    result of a dot product on column vectors) in symbolic sqrt form when it
    looks like the result of a square root, e.g. 1.41421356 -> 'sqrt(2)',
    or -2.2135944... -> '-7/sqrt(10)'.
    Use this on a final numeric result instead of feeding sqrt-returning
    helpers into further vector/matrix math (they return display strings).
    """
    val = float(np.asarray(value).item())
    return _rationalize_sqrt(val)


def to_matlab_sqrt(x: ArrayLike) -> str:
    """
    Format a vector/matrix result in Octave-style brackets, with each entry
    rationalized into symbolic sqrt form when possible (see to_sqrt_form),
    e.g. '[-7/sqrt(10) -7/sqrt(10)]' instead of decimal entries.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return _rationalize_sqrt(float(arr))
    if arr.ndim == 1:
        return "[" + " ".join(_rationalize_sqrt(float(v)) for v in arr) + "]"
    if arr.ndim == 2:
        rows = [" ".join(_rationalize_sqrt(float(v)) for v in row) for row in arr]
        return "[" + "; ".join(rows) + "]"
    raise ValueError(f"to_matlab_sqrt: unsupported array ndim {arr.ndim}")


def triangle_inequality_check(a: ArrayLike, b: ArrayLike, ord: Scalar = 2) -> Tuple[float, float, bool]:
    """
    Verifies ||a + b|| <= ||a|| + ||b|| for the given norm order.
    Returns (lhs, rhs, holds).
    """
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lhs = float(np.linalg.norm(a_arr + b_arr, ord=ord))
    rhs = float(np.linalg.norm(a_arr, ord=ord) + np.linalg.norm(b_arr, ord=ord))
    return lhs, rhs, lhs <= rhs + 1e-9  # small tolerance for float error


# ---------------------------------------------------------------------------
# Unit vectors
# ---------------------------------------------------------------------------

def unit_vector(v: ArrayLike) -> Any:
    """Normalize v to length 1 (using the L2 norm)."""
    v_arr = np.asarray(v, dtype=float)
    return v_arr / np.linalg.norm(v_arr)


def unit_vector_sqrt(v: ArrayLike) -> str:
    """
    Unit vector with each entry left as a fraction over the symbolic norm,
    e.g. '[1/sqrt(14) 2/sqrt(14) 3/sqrt(14)]' instead of decimal entries.
    Inputs are flattened first, so this works whether v is stored as a plain
    1-D vector or as a row/column (n,1)/(1,n) — iterating a 2-D array yields
    sub-arrays rather than scalars, which broke float() conversion below.
    """
    v_arr = np.asarray(v, dtype=float).ravel()
    denom = format_sqrt(float(np.sum(v_arr ** 2)))
    entries = [
        _format_num(val) if denom == "1" else f"{_format_num(val)}/{denom}"
        for val in v_arr
    ]
    return "[" + " ".join(entries) + "]"


# ---------------------------------------------------------------------------
# Projections and reflections
# ---------------------------------------------------------------------------

def projection(a: ArrayLike, b: ArrayLike) -> Any:
    """
    Vector projection of a onto b: proj_b(a).
    Result is a vector pointing along b.
    """
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return (np.dot(a_arr, b_arr) / np.dot(b_arr, b_arr)) * b_arr


def reflection(a: ArrayLike, b: ArrayLike) -> Any:
    """
    Reflection of vector a across the line spanned by vector b.
    reflect_b(a) = 2 * proj_b(a) - a
    """
    a_arr = np.asarray(a, dtype=float)
    return 2 * projection(a_arr, b) - a_arr


# ---------------------------------------------------------------------------
# MATLAB / Octave-style formatting
# ---------------------------------------------------------------------------

def _format_num(x: Any) -> str:
    """Render a single number the way Octave would: no trailing .0, no float noise."""
    val = float(x)
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def to_matlab(x: ArrayLike) -> str:
    """
    Format a scalar, vector, or matrix as an Octave/MATLAB literal:
    rows separated by ';', entries by spaces, e.g. [1 3 2 0; 0 1 2 -1].
    """
    arr = np.asarray(x)
    if arr.ndim == 0:
        return _format_num(arr)
    if arr.ndim == 1:
        return "[" + " ".join(_format_num(v) for v in arr) + "]"
    if arr.ndim == 2:
        rows = [" ".join(_format_num(v) for v in row) for row in arr]
        return "[" + "; ".join(rows) + "]"
    raise ValueError(f"to_matlab: unsupported array ndim {arr.ndim}")


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------

def rotate_2d(v: ArrayLike, theta_degrees: float) -> Any:
    """
    Rotate a 2-D vector by theta_degrees using R = [[cos, sin], [-sin, cos]]
    (the clockwise convention), i.e. result = R @ v.
    """
    theta = math.radians(theta_degrees)
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, s], [-s, c]])
    return R @ np.asarray(v, dtype=float).ravel()


def rotate_3d(v: ArrayLike, axis: str, theta_degrees: float) -> Any:
    """
    Rotate a 3-D vector about the x, y, or z axis by theta_degrees, using
    the standard right-hand-rule Rx/Ry/Rz rotation matrices.
    """
    theta = math.radians(theta_degrees)
    c, s = math.cos(theta), math.sin(theta)
    if axis == "x":
        R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == "y":
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == "z":
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    else:
        raise ValueError(f"axis must be 'x', 'y', or 'z' (got {axis!r})")
    return R @ np.asarray(v, dtype=float).ravel()


# ---------------------------------------------------------------------------
# Specialty matrices
# ---------------------------------------------------------------------------

def center_matrix(points: ArrayLike) -> Any:
    """
    Center a cloud of points (stacked as rows) so their average becomes the
    origin: X_hat = C @ X, where C = I - (1/n) * ones(n, n).
    """
    X = np.asarray(points, dtype=float)
    n = X.shape[0]
    C = np.eye(n) - np.ones((n, n)) / n
    return C @ X


# ---------------------------------------------------------------------------
# Main: edit these to check your assignment answers
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Define your vectors / matrices / constants here ---
    x = np.array([[-1], [-1]])
    y = np.array([[-1], [2]])
    z = np.array([[-1], [3]])
    u = np.array([[2], [1]])
    v = np.array([[1], [1]])
    c = 2

    X = np.array([[3, 2], [1, 1]])
    Y = np.array([[1, 1], [2, 2]])
    C = np.array([[1, 1, 2], [1, 1, 2]])

    # expression
    sol = transpose(matrix_multiply(X, Y))
    print(sol)

    # # --- Samples ---
    # # --- Addition / subtraction ---
    # print("v1 + v2 =", to_matlab(add(v1, v2)))
    # print("v1 - v2 =", to_matlab(subtract(v1, v2)))
    # print("v1 + c  =", to_matlab(add(v1, c)))
    # print("M1 + M2 =", to_matlab(add(M1, M2)))
    # print("M1 - M2 =", to_matlab(subtract(M1, M2)))

    # # --- Transpose ---
    # print("M1^T =", to_matlab(transpose(M1)))

    # # --- Products ---
    # print("c * v1        =", to_matlab(scalar_multiply(v1, c)))
    # print("v1 . v2 (dot) =", to_matlab(dot_product(v1, v2)))
    # print("inner(v1, v2) =", to_matlab(inner_product(v1, v2)))
    # print("outer(v1, v2) =", to_matlab(outer_product(v1, v2)))
    # print("hadamard(M1, M2) =", to_matlab(hadamard_product(M1, M2)))
    # print("M1 @ M2 =", to_matlab(matrix_multiply(M1, M2)))

    # # --- Diagonal / trace ---
    # print("diag(M1) =", to_matlab(diagonal(M1)))
    # print("trace(M1) =", to_matlab(trace(M1)))

    # # --- Determinant / inverse ---
    # print("det(M1) =", to_matlab(determinant(M1)))
    # print("inv(M1) =", to_matlab(inverse(M1)))

    # # --- Norms ---
    # print("||v1||_1   =", to_matlab(norm_l1(v1)))
    # print("||v1||_2   =", to_matlab(norm_l2(v1)))
    # print("||v1||_inf =", to_matlab(norm_linf(v1)))

    # # --- Unit vector ---
    # print("unit(v1) =", to_matlab(unit_vector(v1)))

    # # --- Projection / reflection ---
    # print("proj of v1 onto v2 =", to_matlab(projection(v1, v2)))
    # print("reflect v1 across v2 =", to_matlab(reflection(v1, v2)))

    # # --- Triangle inequality ---
    # lhs, rhs, holds = triangle_inequality_check(v1, v2, ord=2)
    # print(f"Triangle inequality (L2): ||v1+v2||={lhs:.4f} <= ||v1||+||v2||={rhs:.4f} -> {holds}")


if __name__ == "__main__":
    main()
