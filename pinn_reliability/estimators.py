"""Small a posteriori defect solvers with explicit operator assumptions."""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def solve_1d_poisson_defect(
    x: np.ndarray,
    residual: np.ndarray,
    boundary_error: tuple[float, float],
) -> np.ndarray:
    """Solve the discrete defect equation ``-e'' = residual`` on a uniform grid.

    Args:
        x: Strictly increasing, uniformly spaced grid including both endpoints.
        residual: Pointwise forcing for the error equation, one value per grid
            node. Endpoint entries are ignored by the centered interior stencil.
        boundary_error: ``(true_left - predicted_left, true_right -
            predicted_right)``. This allows soft Dirichlet mismatch to enter the
            defect estimate.

    Returns:
        Signed error correction at every grid point, including the supplied
        endpoint errors.

    The caller must use a residual sign consistent with ``-e'' = residual``.
    This routine assumes a one-dimensional constant-coefficient negative
    Laplacian, a uniform grid, and Dirichlet endpoints; it is not a generic
    nonlinear-PDE estimator or an uncertainty guarantee.
    """
    grid = np.asarray(x, dtype=float)
    forcing = np.asarray(residual, dtype=float)
    ends = np.asarray(boundary_error, dtype=float)
    if grid.ndim != 1 or grid.size < 3:
        raise ValueError("x must be a 1D grid with at least three nodes")
    if forcing.shape != grid.shape:
        raise ValueError("residual must have the same shape as x")
    if ends.shape != (2,):
        raise ValueError("boundary_error must contain left and right endpoint errors")
    if not (np.isfinite(grid).all() and np.isfinite(forcing).all() and np.isfinite(ends).all()):
        raise ValueError("x, residual, and boundary_error must be finite")
    spacings = np.diff(grid)
    if (spacings <= 0).any():
        raise ValueError("x must be strictly increasing")
    h = float(spacings[0])
    if not np.allclose(spacings, h, rtol=1e-8, atol=1e-12):
        raise ValueError("x must be uniformly spaced")

    interior_count = grid.size - 2
    main = np.full(interior_count, 2.0 / h**2)
    off = np.full(interior_count - 1, -1.0 / h**2)
    operator = diags((off, main, off), offsets=(-1, 0, 1), format="csc")
    rhs = forcing[1:-1].copy()
    rhs[0] += ends[0] / h**2
    rhs[-1] += ends[1] / h**2
    interior = np.asarray(spsolve(operator, rhs), dtype=float)
    return np.concatenate(([ends[0]], interior, [ends[1]]))
