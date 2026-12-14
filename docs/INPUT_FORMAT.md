# Offline evaluator input format

The `pinn-reliability evaluate` command accepts a NumPy `.npz` archive loaded with pickle disabled.

Required arrays:

- `error`: nonnegative absolute prediction error, shaped `(cases, *grid_shape)` or `(cells,)` for one case.
- One or more `score__<method>` arrays, each exactly the same shape as `error` and containing nonnegative score magnitudes.

Optional array:

- `case_ids`: one string identifier per case.

The first dimension is the independent case/run dimension. All remaining dimensions are flattened into spatial cells. With a flat one-dimensional `error`, the archive represents one case. Scores do not need to be on a regular grid; callers may flatten an irregular mesh before saving. Provide absolute error, not signed error.

Example:

```python
import numpy as np

np.savez_compressed(
    "fields.npz",
    case_ids=np.array(["run-01", "run-02"]),
    error=np.abs(reference - prediction),
    score__residual=np.abs(pde_residual),
    score__defect=np.abs(defect_map),
)
```

The command reports ranking and fixed-coverage retrospective rejection. Error values are required only to evaluate historical predictions and must not be supplied to an online action policy. NaNs, infinities, negative magnitudes, and mismatched shapes are rejected.

## `estimate-poisson` input

This command reads only a numerical residual and known boundary mismatch; it does not require a reference solution. The input NPZ contains:

- `x`: one shared, strictly increasing, uniformly spaced grid with at least three points.
- `residual`: shape `(nodes,)` for one case or `(cases, nodes)` for multiple cases. It is the forcing term for `-e'' = residual`; endpoint residual values are ignored.
- `boundary_error`: shape `(2,)` for one case or `(cases, 2)` for multiple cases. Values are true boundary value minus PINN boundary value at the left/right endpoint.
- Optional `case_ids`: one identifier per case.

The command rejects nonuniform grids and solves the centered finite-difference linear system independently for each case. The output is an NPZ with signed corrections and their absolute values. Check the residual sign convention for your PDE before use. This implementation is limited to the constant-coefficient 1D negative Laplacian with Dirichlet boundaries; it is not a general PINN certification tool.

For a requested coverage, the evaluator rejects the nearest integer number of cells to `(1 - coverage) * cell_count`; the report always includes the actual accepted/rejected counts. This matters for small grids where the achieved coverage may differ from the requested fraction.
