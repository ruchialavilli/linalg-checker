"""
Regression tests for backend.solve.classify_and_solve, codifying the four
worked examples validated during design: one free variable, two free
variables, an inconsistent system, and a plain unique solve.
"""

import numpy as np
import pytest

from backend.solve import classify_and_solve


def test_one_free_variable():
    A = [[1, 2, 3], [2, 4, 8]]
    b = [6, 14]
    result = classify_and_solve(A, b)

    assert result["classification"] == "infinite"
    assert result["pivot_cols"] == [0, 2]
    assert result["free_cols"] == [1]

    x_p = np.array(result["x_particular"])
    v = np.array(result["null_basis"][0])
    A_arr, b_arr = np.array(A, dtype=float), np.array(b, dtype=float)

    assert np.allclose(A_arr @ x_p, b_arr)
    assert np.allclose(A_arr @ v, 0)
    for t in (0, 1, -2, 3.5):
        assert np.allclose(A_arr @ (x_p + t * v), b_arr)


def test_two_free_variables():
    A = [[1, 2, 0, 1], [0, 0, 1, 2], [0, 0, 0, 0]]
    b = [3, 4, 0]
    result = classify_and_solve(A, b)

    assert result["classification"] == "infinite"
    assert result["pivot_cols"] == [0, 2]
    assert result["free_cols"] == [1, 3]

    x_p = np.array(result["x_particular"])
    v1, v2 = (np.array(v) for v in result["null_basis"])
    A_arr, b_arr = np.array(A, dtype=float), np.array(b, dtype=float)

    assert np.allclose(A_arr @ v1, 0)
    assert np.allclose(A_arr @ v2, 0)
    for t1, t2 in [(0, 0), (1, 1), (-2, 3), (2.5, -1.5)]:
        assert np.allclose(A_arr @ (x_p + t1 * v1 + t2 * v2), b_arr)


def test_inconsistent_system():
    A = [[1, 1], [2, 2]]
    b = [1, 3]
    result = classify_and_solve(A, b)
    assert result["classification"] == "no_solution"


def test_unique_solution():
    A = [[2, 1], [1, 3]]
    b = [5, 10]
    result = classify_and_solve(A, b)
    assert result["classification"] == "unique"

    x = np.array(result["x"])
    assert np.allclose(np.array(A, dtype=float) @ x, np.array(b, dtype=float))


def test_ref_rref_only_no_b():
    A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    result = classify_and_solve(A, None)
    assert result["classification"] == "ref_rref_only"
    assert result["rank_A"] == 2
