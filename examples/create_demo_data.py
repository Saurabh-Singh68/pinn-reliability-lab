"""Create a synthetic NPZ to demonstrate the offline evaluation CLI."""

from pathlib import Path

import numpy as np


def main() -> None:
    rng = np.random.default_rng(20261214)
    x = np.linspace(-1.0, 1.0, 160)
    errors = []
    residual_scores = []
    defect_scores = []
    for case in range(8):
        center = rng.uniform(-0.4, 0.4)
        error = 0.02 + np.exp(-((x - center) / 0.12) ** 2) + 0.03 * rng.random(x.size)
        residual = 0.3 * error + rng.random(x.size) * 0.8
        defect = error + 0.05 * rng.random(x.size)
        errors.append(error)
        residual_scores.append(residual)
        defect_scores.append(defect)
    output = Path(__file__).resolve().parent / "demo_scores.npz"
    np.savez_compressed(
        output,
        case_ids=np.array([f"synthetic-{i:02d}" for i in range(len(errors))]),
        x=x,
        error=np.asarray(errors),
        score__residual=np.asarray(residual_scores),
        score__boundary_aware_demo=np.asarray(defect_scores),
    )
    print(f"Wrote synthetic demonstration input: {output}")

    # A separate residual-only file demonstrates the estimate-poisson command.
    # The manufactured error itself is never placed in this estimator input.
    x_grid = np.linspace(0.0, 1.0, 101)
    h = x_grid[1] - x_grid[0]
    residuals = []
    boundary_errors = []
    for case in range(4):
        error = (0.02 + 0.01 * case) * (1.0 - x_grid) - 0.015 * x_grid
        error += (0.03 + 0.002 * case) * np.sin((case + 1) * np.pi * x_grid)
        residual = np.zeros_like(error)
        residual[1:-1] = -(error[2:] - 2.0 * error[1:-1] + error[:-2]) / h**2
        residuals.append(residual)
        boundary_errors.append([error[0], error[-1]])
    poisson_input = Path(__file__).resolve().parent / "poisson_residual_demo.npz"
    np.savez_compressed(poisson_input, x=x_grid, residual=residuals,
                        boundary_error=boundary_errors,
                        case_ids=np.array([f"manufactured-{i:02d}" for i in range(4)]))
    print(f"Wrote residual-only Poisson demo input: {poisson_input}")


if __name__ == "__main__":
    main()
