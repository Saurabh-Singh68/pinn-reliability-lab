# Forecast-to-Decision Reliability Lab — PINN research branch

This folder contains a discovery-stage investigation of localized error estimation for physics-informed neural networks (PINNs). The candidate direction is provisional. No novelty claim is established.

## Current status

Controlled random-feature PINN experiments now cover a linear sanity case, nonlinear Burgers solution shapes, and stationary Allen–Cahn with a fresh-seed replication. Burgers error-map ranking transfers within the same PDE family but magnitude calibration fails on the new shape. Allen–Cahn shows a replicated scale-underestimation failure at one boundary penalty, while ranking advantages vary. A fully trainable shallow-network pilot has low convergence and is excluded as estimator evidence. Adjacent literature on nonlinear VPINN posteriori estimation, PINN error certification, adaptive estimators, and Allen–Cahn low-loss/high-error failures is substantial.

## Reproduce

Requires Python 3.11+ (tested with the available Python), NumPy, SciPy, and a Windows PowerShell or compatible shell. PyTorch could not be installed because package-index DNS resolution failed.

```powershell
python experiments/boundary_defect_control.py
python experiments/nonlinear_soft_pinn.py
python experiments/nonlinearity_stress.py
python experiments/nonlinearity_stress.py 100
python experiments/analyze_stress_diagnostics.py
python experiments/random_feature_multimode.py
python experiments/allen_cahn_random_features.py
python experiments/allen_cahn_random_features.py 500
python experiments/allen_cahn_random_features.py 600
python experiments/analyze_allen_cahn_warning.py
python experiments/condition_grid_sweep.py
python experiments/analyze_condition_grid.py
python experiments/analyze_cross_operator_warning.py
python experiments/allen_cahn_remainder_proxy.py
python experiments/analyze_remainder_proxy_transfer.py
python experiments/make_figures.py
python -m unittest discover -s tests -v
```

See `configs/experiments.json` for key experiment settings, `data/README.md` for the manufactured data and split policy, `EXPERIMENTS.md` for protocols/failure records, and `RESULTS.md` for interpretation.

## Key result so far

The boundary-aware correction ranked pointwise error better than a zero-boundary local correction on a narrow manufactured 1-D Burgers family. However, an estimated nonlinear-remainder warning proxy did not improve over training residual RMS after within-regime stratification, and the sole severe false-reassurance initialization did not replicate in seed holdout. This supports further testing, not a contribution claim.

## Research logs

- `RESEARCH_LOG.md`
- `NEXT_STEPS.md`
- `EXPERIMENTS.md`
- `LITERATURE_REVIEW.md`
- `RESEARCH_GAPS.md`
- `RESULTS.md`
- `PROJECT_STATUS.md`


The warning analyses have now failed cross-PDE transfer: both the h-squared condition threshold and the nonlinear-remainder proxy are operator/setup dependent. E009's holdout warning metrics have very small negative classes; see `EXPERIMENTS.md` and the JSON artifact. No contribution or general safety claim is established.

The 2026-11 a posteriori analysis by F?hrer and Rojas further narrows the gap: their work studies computable residual decomposition and weak boundary treatment for neural PDE approximations (elliptic model problems). See the updated `LITERATURE_REVIEW.md` and `RESEARCH_GAPS.md`. No novelty claim is defensible at this stage.
