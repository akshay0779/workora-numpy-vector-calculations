"""Core NumPy vector, linear algebra, and multi-dimensional array operations."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _to_float_array(values: ArrayLike) -> NDArray[np.float64]:
    """Convert input array-like values into a float64 NumPy ndarray."""
    return np.asarray(values, dtype=np.float64)


def dot_product(a: ArrayLike, b: ArrayLike) -> float:
    """Compute the scalar dot product of two 1D vectors."""
    va, vb = _to_float_array(a), _to_float_array(b)
    if va.ndim != 1 or vb.ndim != 1 or va.shape != vb.shape:
        raise ValueError(f"Expected 1D vectors of equal length, got {va.shape} and {vb.shape}.")
    return float(np.dot(va, vb))


def vector_norms(v: ArrayLike) -> Tuple[float, float]:
    """Return the (L1, L2) norms of a 1D vector."""
    vec = _to_float_array(v)
    if vec.ndim != 1:
        raise ValueError(f"Expected a 1D vector, got shape {vec.shape}.")
    return float(np.linalg.norm(vec, ord=1)), float(np.linalg.norm(vec, ord=2))


def normalize_vector(v: ArrayLike) -> NDArray[np.float64]:
    """Return the unit vector in the direction of v."""
    vec = _to_float_array(v)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vec / norm


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Compute cosine similarity between two non-zero 1D vectors."""
    va, vb = _to_float_array(a), _to_float_array(b)
    if va.ndim != 1 or vb.ndim != 1 or va.shape != vb.shape:
        raise ValueError(f"Expected 1D vectors of equal length, got {va.shape} and {vb.shape}.")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        raise ValueError("Cosine similarity is undefined for zero-length vectors.")
    return float(np.dot(va, vb) / denom)


def vector_projection(u: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    """Project vector u onto non-zero vector v."""
    vu, vv = _to_float_array(u), _to_float_array(v)
    denom = float(np.dot(vv, vv))
    if denom == 0.0:
        raise ValueError("Cannot project onto a zero-length vector.")
    return (float(np.dot(vu, vv)) / denom) * vv


def rotation_matrix_2d(angle_degrees: float) -> NDArray[np.float64]:
    """Construct a 2x2 counter-clockwise rotation matrix for angle_degrees."""
    theta = np.deg2rad(angle_degrees)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def scale_shear_matrix_2d(
    sx: float = 1.0, sy: float = 1.0, kx: float = 0.0, ky: float = 0.0
) -> NDArray[np.float64]:
    """Construct a 2x2 linear transformation combining scaling and shear."""
    return np.array([[sx, kx], [ky, sy]], dtype=np.float64)


def apply_linear_transform(matrix: ArrayLike, vectors: ArrayLike) -> NDArray[np.float64]:
    """Apply a linear transformation matrix (M, N) to a vector (N,) or batch (B, N)."""
    mat = _to_float_array(matrix)
    pts = _to_float_array(vectors)
    if pts.ndim == 1:
        return mat @ pts
    if pts.ndim == 2:
        return pts @ mat.T
    raise ValueError(f"Expected 1D or 2D vectors array, got shape {pts.shape}.")


def solve_linear_system(a_matrix: ArrayLike, b_vector: ArrayLike) -> NDArray[np.float64]:
    """Solve the linear system A x = b."""
    a = _to_float_array(a_matrix)
    b = _to_float_array(b_vector)
    return np.linalg.solve(a, b)


def matrix_diagnostics(matrix: ArrayLike) -> Tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Return (determinant, eigenvalues, eigenvectors) for a square matrix."""
    m = _to_float_array(matrix)
    det = float(np.linalg.det(m))
    eigenvalues, eigenvectors = np.linalg.eig(m)
    return det, eigenvalues, eigenvectors


def standardize_features(matrix: ArrayLike) -> NDArray[np.float64]:
    """Zero-center and unit-variance scale each column using NumPy broadcasting."""
    arr = _to_float_array(matrix)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape}.")
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    safe_std = np.where(std == 0.0, 1.0, std)
    return (arr - mean) / safe_std


def pairwise_euclidean_distances(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Compute pairwise Euclidean distance matrix between rows of A (M, D) and B (N, D)."""
    va, vb = _to_float_array(a), _to_float_array(b)
    if va.ndim != 2 or vb.ndim != 2 or va.shape[1] != vb.shape[1]:
        raise ValueError(f"Expected (M, D) and (N, D) arrays, got {va.shape} and {vb.shape}.")
    diff = va[:, np.newaxis, :] - vb[np.newaxis, :, :]
    return np.linalg.norm(diff, axis=-1)


def batched_matmul_and_reduce(tensor_a: ArrayLike, tensor_b: ArrayLike) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Perform batched matrix multiplication (B, M, K) @ (B, K, N) and axis-2 mean reduction."""
    ta, tb = _to_float_array(tensor_a), _to_float_array(tensor_b)
    product = ta @ tb
    row_means = product.mean(axis=-1)
    return product, row_means
