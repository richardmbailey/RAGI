"""Bounded validation for normalized learned-dense matrices."""

from __future__ import annotations

import numpy as np

_FLOAT64_VALIDATION_BATCH_BYTES = 32 * 1024 * 1024


def validate_normalized_dense_matrix(
    matrix: np.ndarray,
    *,
    dimensions: int,
    maximum_matrix_bytes: int,
    norm_tolerance: float,
) -> None:
    """Validate every matrix row without materialising a full float64 copy."""

    if matrix.shape[1:] != (dimensions,) or matrix.dtype != np.dtype("<f4"):
        raise ValueError("dense matrix shape or dtype differs")
    if matrix.nbytes > maximum_matrix_bytes:
        raise ValueError("dense matrix exceeds bounds")
    float64_row_bytes = dimensions * np.dtype(np.float64).itemsize
    batch_rows = max(1, _FLOAT64_VALIDATION_BATCH_BYTES // float64_row_bytes)
    for offset in range(0, matrix.shape[0], batch_rows):
        batch = matrix[offset : offset + batch_rows]
        if not bool(np.isfinite(batch).all()):
            raise ValueError("dense matrix contains non-finite values")
        norms = np.linalg.vector_norm(batch.astype(np.float64), axis=1)
        if not bool(np.all(np.abs(norms - 1.0) <= norm_tolerance)):
            raise ValueError("dense matrix row norm differs")


__all__ = ["validate_normalized_dense_matrix"]
