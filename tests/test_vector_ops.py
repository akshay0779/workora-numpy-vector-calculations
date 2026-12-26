"""Unit tests for NumPy vector calculations, linear algebra, and tensor operations."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

import numpy as np

from src.vector_ops import (
    apply_linear_transform,
    batched_matmul_and_reduce,
    cosine_similarity,
    dot_product,
    matrix_diagnostics,
    normalize_vector,
    pairwise_euclidean_distances,
    rotation_matrix_2d,
    scale_shear_matrix_2d,
    solve_linear_system,
    standardize_features,
    vector_norms,
    vector_projection,
)

ROOT = Path(__file__).resolve().parents[1]


class TestVectorOps(unittest.TestCase):
    """Verify mathematical identities, shapes, and error guards."""

    def test_dot_product_and_norms(self) -> None:
        self.assertAlmostEqual(dot_product([1, 2, 3], [4, -5, 6]), 12.0)
        l1, l2 = vector_norms([3.0, -4.0])
        self.assertAlmostEqual(l1, 7.0)
        self.assertAlmostEqual(l2, 5.0)

    def test_normalize_and_cosine_similarity(self) -> None:
        unit = normalize_vector([3.0, 4.0])
        self.assertAlmostEqual(float(np.linalg.norm(unit)), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine_similarity([2, 2], [5, 5]), 1.0)
        with self.assertRaises(ValueError):
            normalize_vector([0.0, 0.0])

    def test_vector_projection(self) -> None:
        proj = vector_projection([3.0, 4.0], [1.0, 0.0])
        np.testing.assert_allclose(proj, [3.0, 0.0])

    def test_linear_transformations(self) -> None:
        rot = rotation_matrix_2d(90.0)
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0)
        out_single = apply_linear_transform(rot, [1.0, 0.0])
        np.testing.assert_allclose(out_single, [0.0, 1.0], atol=1e-9)

        ss = scale_shear_matrix_2d(sx=2.0, sy=3.0, kx=1.0, ky=0.0)
        out_batch = apply_linear_transform(ss, [[1.0, 2.0], [0.0, 1.0]])
        np.testing.assert_allclose(out_batch, [[4.0, 6.0], [1.0, 3.0]])

    def test_solve_linear_system_and_diagnostics(self) -> None:
        a = np.array([[4.0, 2.0], [1.0, 3.0]])
        b = np.array([10.0, 5.0])
        x = solve_linear_system(a, b)
        np.testing.assert_allclose(a @ x, b)
        det, eigvals, _ = matrix_diagnostics(a)
        self.assertAlmostEqual(det, 10.0)
        self.assertAlmostEqual(float(np.prod(eigvals.real)), 10.0)

    def test_multidimensional_operations(self) -> None:
        arr = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        z = standardize_features(arr)
        np.testing.assert_allclose(z.mean(axis=0), [0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(z.std(axis=0), [1.0, 1.0], atol=1e-9)

        dists = pairwise_euclidean_distances([[0.0, 0.0], [3.0, 4.0]], [[0.0, 0.0]])
        np.testing.assert_allclose(dists, [[0.0], [5.0]])

        ta = np.ones((2, 3, 4))
        tb = np.full((2, 4, 2), 2.0)
        prod, means = batched_matmul_and_reduce(ta, tb)
        self.assertEqual(prod.shape, (2, 3, 2))
        self.assertEqual(means.shape, (2, 3))
        np.testing.assert_allclose(means, 8.0)

    def test_notebook_syntax(self) -> None:
        nb = json.loads((ROOT / "notebooks" / "01_numpy_vector_calculations.ipynb").read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main()
