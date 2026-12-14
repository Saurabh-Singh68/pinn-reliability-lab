# Forecast-to-Decision Reliability Lab — PINN research branch

This folder contains a discovery-stage investigation of localized error estimation for physics-informed neural networks (PINNs). The candidate direction is provisional. No novelty claim is established.

## Current status

The project combines controlled studies, PINNacle Burgers1D COMSOL-reference trials, and an analytical Poisson1D control. Burgers 20x2/1,000-step holdout ranking improved, but default 100x5 correction maps were highly grid sensitive: on three fresh seeds, a fixed 2x2 refinement reduced norm ratios from 2.29/711.65/4,048.87 to 1.32/1.21/1.13. The refined estimates still overshoot magnitude. Poisson1D verifies an expected linear identity, not novelty. No decision utility or defensible contribution is established.

## Reproduce

The manufactured studies require Python 3.11+, NumPy and SciPy. PINNacle uses a project-local Python 3.9/PyTorch environment; see `benchmark/README.md` for setup and external benchmark reproduction.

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


## Latest public benchmark result (E013)

On PINNacle's COMSOL Burgers1D reference, a boundary-aware FDM defect map improved held-out seed error ranking over raw residual and a zero-mismatch correction (Spearman 0.930 vs 0.674/0.575; 15 independent holdout seeds). The map overestimated global error magnitude by about 48%. The run used only 1,000 steps and a reduced 20x2 network; no novelty, full-budget reproduction, second-PDE transfer, or decision benefit is established. Reproduce the setup described in `benchmark/README.md`; see `results/pinnacle_burgers_maps_holdout.json`.

E014 refined the FDM grid on the same holdout networks: Spearman rose to 0.947 and 0.956, but correction norm overestimation increased to 1.53x and 1.56x, and top-decile recall declined. See `results/pinnacle_burgers_grid_refinement.json` for the repeated-measures grid analysis.

E019-E020 tested whether two-grid disagreement might detect under-resolved correction maps. Four 100x5 cases showed massive disagreement and severe coarse scale errors; 15 20x2 controls had low disagreement, but refinement worsened pointwise map error and hotspot recall in all 15. This cross-architecture observation is exploratory and confounded; do not interpret it as a calibrated safety alarm. E019/E020 raw files are in `results/`, protocol and limitations in `EXPERIMENTS.md`, and integrity checks in `experiments/validate_pinnacle_grid_consistency.py`.
E021 reproduced the core residual-driven FDM error-equation implementation in a reduced independent heat-equation check, not a full reproduction of the paper's 10k-step/10k-collocation protocol. Mean relative error-map discrepancy at 16²/32²/64² was 0.0787/0.0180/0.00433 for the defect estimate and 0.1129/0.0262/0.00634 for direct FDM. Three seeds only; exact Wilcoxon p=.125 at every grid. The outcome reinforces that FDM defect error maps for hard-constrained linear PINNs are prior art and provides only an implementation sanity check. See `EXPERIMENTS.md`, `LITERATURE_REVIEW.md`, and results artifacts.


E022 reports a simulated fixed-coverage abstention trade-off on the E013 Burgers holdout: boundary-aware score rejection at 90/75/50% coverage retained cells with mean RMSE 0.812/0.511/0.140 times full-domain RMSE, outperforming residual and zero-constraint scores in this sample. The same holdout was reused; this is not independent confirmation or a deployment guarantee. See the experiment logs and CSV/JSON/SVG outputs.


E023 attempted trajectory-level conformal error bands. Raw residual/defect-based local scaling produced extreme mean widths and imperfect small-sample coverage, while a global constant band was much more compact. This negative result is documented with exact intervals and does not disprove conformal guarantees; it exposes the problem of local score maps approaching zero. The closest 2026 local conformal PINN work is now included in the literature review.


E024 selected a local-score floor using only development seeds, calibrated on a separate old seed block, and tested on 15 newly trained seeds. All three local-score floors collapsed to rho=1.0 in development; fresh-test local simultaneous bands covered well but were wider than a simple global constant band. This independently supports dropping the current local max-ratio interval branch for Burgers. See E024 in the logs.


E025 independently replicated E022's selective-risk pattern on 15 new Burgers PINNs (seeds 111–125): boundary-aware rejection retained cells with RMSE 0.795/0.472/0.125 times full-domain RMSE at 90/75/50% coverage, beating residual and zero-constraint scores in paired tests. This is a fresh seed block for the same PDE/architecture, not cross-case generalization.


## E028 second nonlinear reference check

A fresh ten-seed study on PINNacle Burgers2D extends the earlier Burgers1D tests. Under reduced 500-step training and a coarse 32x32 evaluation grid, a boundary-aware FDM defect score improved fixed-coverage spatial rejection versus residual and zero-initial-mismatch baselines. This supports further work but does not establish a useful online policy, deployment safety, or novelty. E026's soft-periodic pilot was invalidated due to a boundary-condition mismatch and is explicitly excluded. See `EXPERIMENTS.md`, `RESULTS.md`, and `benchmark/README.md`.
