# Data and reference documentation

No external or public benchmark data have been used yet. Current experiments use manufactured one-dimensional solutions and synthetic randomized network initializations.

## Manufactured cases

- **E001:** randomized smooth error fields built from endpoint offsets and sine modes. The finite-difference residual is derived from the known error and mildly perturbed. The exact endpoint mismatch is supplied to the boundary-aware estimator. This is a solver sanity check only.
- **E002/E003:** stationary viscous Burgers operator `-nu*u_xx + u*u_x = f(x)` on `[0,1]`. The source `f` is analytically derived from a known solution. The reference solution is used to construct `f` and score prediction/error maps after fitting. It is not passed to the PINN objective or estimator. E002/E003 use `u=A sin(pi*x)`.
- **E004:** fully trainable shallow network pilot on `u=sin(pi*x)+0.35 sin(3 pi*x)`; training convergence was inadequate, so its estimator aggregates are excluded.
- **E005:** fixed random-feature PINN using the same multi-frequency solution `u=sin(pi*x)+0.35 sin(3 pi*x)` as a solution-shape holdout relative to E002/E003.
- **E006:** stationary Allen–Cahn `-0.05 u_xx + u^3-u=f`, exact `u=sin(pi*x)`, with seeds 400–429 and independent seed ranges 500–529 and 600–629. Analytical solution is used to derive forcing and score after fitting only. A condition-warning threshold is fitted on the first seed range and locked for both holdouts.
- **E007:** reuses E006 fitted predictions and evaluates the correction system at 101, 201, 401, and 801 grid points. Training seeds remain split 400–429 (threshold development), 500–529 and 600–629 (holdout). Grid evaluations are repeated measures on the same trained models, not independent samples.

## Splits and leakage

E003 uses feature initialization seeds 0–19 for development and 100–119 as a separate initialization holdout. The equation family and parameter grid are shared, so this tests seed transfer only, not unseen-PDE generalization. No public data split is claimed. All manufactured analytical values used in scoring are isolated from fitting and estimator construction except the source term needed to define the PDE.

## Limitations

Manufactured references remove numerical-reference error but do not provide external validity. The current random-feature PINNs have fixed hidden layers; the full trainable shallow network pilot did not converge reliably. No real-world trajectories, PINNacle tasks, or independent external solver data have been run.

- **E009:** Reuses converged Allen-Cahn penalty-1 model seeds 400-429, 500-529, 600-629 to compute a post-fit observable Taylor-remainder proxy; threshold calibration uses only 400-429. Transfer evaluation reuses Burgers E003 development and holdout outputs. See `EXPERIMENTS.md`; this is not external data.
