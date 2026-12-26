"""CLI demonstration script for Day 1 Task 2: NumPy Vector Calculations."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def main() -> int:
    """Run worked examples for dot products, linear algebra, and multi-dimensional arrays."""
    print("=== 1. Vector & Dot Product Operations ===")
    u = np.array([3.0, 4.0, 0.0])
    v = np.array([1.0, 2.0, 2.0])
    l1, l2 = vector_norms(u)
    print(f"u = {u}, v = {v}")
    print(f"Dot product (u . v)    : {dot_product(u, v):.4f}")
    print(f"Norms of u (L1, L2)    : ({l1:.4f}, {l2:.4f})")
    print(f"Normalized u           : {np.round(normalize_vector(u), 4)}")
    print(f"Cosine similarity(u,v) : {cosine_similarity(u, v):.4f}")
    print(f"Projection of u onto v : {np.round(vector_projection(u, v), 4)}")

    print("\n=== 2. Linear Algebra Transformations ===")
    rot_90 = rotation_matrix_2d(90.0)
    scale_shear = scale_shear_matrix_2d(sx=2.0, sy=0.5, kx=1.0, ky=0.0)
    combined = scale_shear @ rot_90
    points = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    rotated = apply_linear_transform(rot_90, points)
    transformed = apply_linear_transform(combined, points)
    print("Original points:\n", points)
    print("Rotated 90 deg:\n", np.round(rotated, 4))
    print("Rotated + Scaled/Sheared:\n", np.round(transformed, 4))

    a_sys = np.array([[4.0, 2.0], [1.0, 3.0]])
    b_sys = np.array([10.0, 5.0])
    solution = solve_linear_system(a_sys, b_sys)
    det, eigvals, _ = matrix_diagnostics(a_sys)
    print(f"Linear system Ax=b solution: {solution} (residual={np.linalg.norm(a_sys @ solution - b_sys):.2e})")
    print(f"det(A)={det:.4f}, eigenvalues={np.round(eigvals, 4)}")

    print("\n=== 3. Multi-Dimensional Array Operations ===")
    batch = np.array([[10.0, 100.0, 1.0], [20.0, 200.0, 2.0], [30.0, 300.0, 3.0]])
    z_batch = standardize_features(batch)
    print("Standardized features (mean=0, std=1):\n", np.round(z_batch, 4))

    centroids = np.array([[0.0, 0.0], [3.0, 4.0]])
    dist_matrix = pairwise_euclidean_distances(points, centroids)
    print("Pairwise Euclidean distance matrix (3x2):\n", np.round(dist_matrix, 4))

    ta = np.arange(1, 13, dtype=np.float64).reshape(2, 2, 3)
    tb = np.ones((2, 3, 2), dtype=np.float64)
    prod, row_means = batched_matmul_and_reduce(ta, tb)
    print(f"Batched matmul shape: {prod.shape}, axis-2 mean shape: {row_means.shape}")
    print("Batched row means:\n", row_means)

    assert np.allclose(rotated[0], [0.0, 1.0], atol=1e-9)
    assert np.allclose(a_sys @ solution, b_sys, atol=1e-9)
    assert np.allclose(z_batch.mean(axis=0), 0.0, atol=1e-9)
    print("\nALL CALCULATIONS AND ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
