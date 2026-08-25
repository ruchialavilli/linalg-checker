"""
Spot-checks backend.ops wrappers against direct main.py/rref.py calls,
specifically re-exercising the np.ravel() column-vector fix for dot/inner
product, and the shape-strictness guards for add/subtract/hadamard/matmul.
"""

import numpy as np
import pytest

from backend.ops import compute


def test_dot_product_on_column_vectors():
    # main.py's dot_product/inner_product flatten inputs first; column-vector
    # shaped inputs (n,1) must still produce the correct scalar, not a matrix.
    a = [[1], [1]]
    b = [[3], [-1]]
    result = compute("dot_product", a, b, {})
    assert np.isclose(result, 2)


def test_inner_product_on_column_vectors():
    a = [[1], [1]]
    b = [[3], [-1]]
    result = compute("inner_product", a, b, {})
    assert np.isclose(result, 2)


def test_add_matrix():
    result = compute("add", [[1, 2], [3, 4]], [[5, 6], [7, 8]], {"b_kind": "matrix"})
    assert np.allclose(result, [[6, 8], [10, 12]])


def test_add_scalar():
    result = compute("add", [[1, 2], [3, 4]], 10, {"b_kind": "scalar"})
    assert np.allclose(result, [[11, 12], [13, 14]])


def test_add_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        compute("add", [[1, 2], [3, 4]], [[1, 2, 3]], {"b_kind": "matrix"})


def test_hadamard_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        compute("hadamard_product", [[1, 2]], [[1], [2]], {})


def test_matrix_multiply_dimension_mismatch_rejected():
    with pytest.raises(ValueError):
        compute("matrix_multiply", [[1, 2], [3, 4]], [[1, 2, 3]], {})


def test_matrix_multiply_sample_from_session():
    # (A+B) @ C = [6 6 12; 5 5 10], verified by hand earlier in this project.
    AB = compute("add", [[3, 2], [1, 3]], [[1, 0], [0, 1]], {"b_kind": "matrix"})
    result = compute("matrix_multiply", AB, [[1, 1, 2], [1, 1, 2]], {})
    assert np.allclose(result, [[6, 6, 12], [5, 5, 10]])


def test_ref_rref_rank_deficient():
    matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    rref_result = compute("rref", matrix, None, {})
    assert np.allclose(rref_result, [[1, 0, -1], [0, 1, 2], [0, 0, 0]])


def test_triangle_inequality_holds():
    result = compute("triangle_inequality_check", [1, 2, 3], [4, -5, 6], {"ord": "2"})
    assert result["holds"] is True


def test_determinant():
    result = compute("determinant", [[4, 7], [2, 6]], None, {})
    assert np.isclose(result, 10)


def test_determinant_non_square_rejected():
    with pytest.raises(ValueError):
        compute("determinant", [[1, 2, 3], [4, 5, 6]], None, {})


def test_inverse():
    result = compute("inverse", [[4, 7], [2, 6]], None, {})
    a = np.array([[4, 7], [2, 6]], dtype=float)
    assert np.allclose(a @ result, np.eye(2))


def test_inverse_singular_matrix_raises():
    with pytest.raises(np.linalg.LinAlgError):
        compute("inverse", [[1, 2], [2, 4]], None, {})


def test_solve_classify_treats_last_column_as_b():
    # Augmented matrix [A | b]: last column is split off as b, not entered separately.
    result = compute("solve_classify", [[2, 1, 5], [1, 3, 10]], None, {})
    assert result["classification"] == "unique"
    x = np.array(result["x"])
    A = np.array([[2, 1], [1, 3]], dtype=float)
    b = np.array([5, 10], dtype=float)
    assert np.allclose(A @ x, b)


def test_solve_classify_requires_at_least_two_columns():
    with pytest.raises(ValueError):
        compute("solve_classify", [[5], [10]], None, {})


def test_frobenius_norm():
    # Worked example from the determinant/inverse lecture: sqrt(61).
    result = compute("frobenius_norm", [[2, -3, 1], [2, 0, -1], [1, 4, 5]], None, {})
    assert np.isclose(result, 61 ** 0.5)


def test_rotate_2d_matches_lecture_example():
    # Lecture example: rotating [1,1] by 45 degrees gives [sqrt(2), 0].
    result = compute("rotate_2d", [[1], [1]], None, {"angle": 45})
    assert np.allclose(result, [2 ** 0.5, 0], atol=1e-9)


def test_rotate_2d_requires_two_elements():
    with pytest.raises(ValueError):
        compute("rotate_2d", [[1], [2], [3]], None, {"angle": 45})


def test_rotate_3d_about_x_axis():
    result = compute("rotate_3d", [[1], [1], [1]], None, {"angle": 90, "axis": "x"})
    assert np.allclose(result, [1, -1, 1], atol=1e-9)


def test_center_matrix_matches_lecture_example():
    # Lecture example: X = [[1,2],[0,1],[3,0]] centers to [[-1/3,1],[-4/3,0],[5/3,-1]].
    result = compute("center_matrix", [[1, 2], [0, 1], [3, 0]], None, {})
    expected = [[-1 / 3, 1], [-4 / 3, 0], [5 / 3, -1]]
    assert np.allclose(result, expected)
