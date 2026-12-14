# Results

## Current verified result

Experiment E001 is a manufactured linear-Poisson sanity control, not a PINN result.

| Score | Mean Spearman (SD) | Top-decile recall (SD) | Map MAE (SD) |
|---|---:|---:|---:|
| Raw residual magnitude | 0.0221 (0.2504) | 0.2410 (0.2552) | 1.8356 (0.5397) |
| Residual-only defect map | 0.1956 (0.5557) | 0.3520 (0.4197) | 0.02357 (0.01580) |
| Boundary-aware defect map | 0.9998 (0.00034) | 0.9935 (0.01736) | 0.000131 (0.000089) |

Paired one-sided Wilcoxon signed-rank test for per-seed Spearman, boundary-aware vs residual-only: statistic 1275, p = 8.88e-16, 50 paired seeds.

**What this supports:** The boundary values matter when solving the linear defect equation. If omitted, the estimated error map can miss a large component of the solution error.

**What this does not support:** It does not show that a trained PINN's error can be estimated this accurately, that nonlinear local linearization works, or that this is novel. The estimator was given the exact boundary error from the manufactured field, making this an implementation sanity check with an expected near-exact answer.

Machine-readable values and per-seed records are in `results/boundary_defect_control.json` and `results/boundary_defect_control.csv`.

## E002: nonlinear soft-boundary random-feature PINN

This is a 1-D stationary nonlinear viscous Burgers manufactured case, fitted using random tanh features and soft boundary penalties. It is not a deep PINN implementation or benchmark reproduction.

| Boundary penalty | Boundary-aware Spearman (SD) | Residual-only linearized Spearman (SD) | Paired mean difference (95% bootstrap CI) | Wilcoxon one-sided p | Mean solution relative L2 (SD) |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.939 (0.218) | -0.128 (0.351) | 1.067 [0.899, 1.219] | 1.86e-9 | 0.327 (0.548) |
| 1.0 | 0.940 (0.170) | -0.462 (0.280) | 1.402 [1.277, 1.516] | 9.31e-10 | 0.208 (0.383) |
| 10.0 | 0.9998 (0.00029) | -0.523 (0.316) | 1.523 [1.409, 1.625] | 9.31e-10 | 0.0121 (0.0055) |

All 90 nonlinear least-squares fits converged. The three penalty comparisons are exploratory; p-values were not adjusted for multiplicity. At weak penalties, seed-to-seed solution error is large and variable. High average error-map ranking must not be read as reliable solution accuracy. The boundary-aware correction uses the trained prediction, PDE residual/operator linearization, and known boundary targets; the true solution is used only to score the estimator after fitting.

The signal is consistent with including boundary mismatch, but the experiment covers one manufactured PDE and is close to classical defect correction. It does not establish novelty, external validity, or that acting on these maps improves solutions. See `EXPERIMENTS.md` and `results/nonlinear_soft_pinn.json` for full detail.

## E003: nonlinearity/conditioning stress and seed holdout

E003 varied viscosity and amplitude for the same single-sine manufactured Burgers family (20 seeds in a development range and 20 separate seeds in a holdout range). The boundary-aware correction continued to rank error better than the residual-only correction in all nine regimes, but all regimes use the same simple solution shape. It is not an unseen-equation generalization test.

The proposed observable nonlinear-remainder proxy correlated with true error on development seeds (Spearman 0.934), but its regime-stratified poor-solution AUC was **0.972** (cluster-bootstrap 95% CI **[0.917, 1.000]**) compared with **0.975** (**[0.875, 1.000]**) for training residual RMS. On held-out seeds only two regimes had both good and poor solutions under the descriptive `relative L2 > 0.5` threshold; proxy and training residual each had macro AUC **0.931**. The holdout is too sparse to establish equivalence, but there is no observed improvement for the proxy.

Development had four false-reassurance rows, all arising from the same random-feature initialization seed 15 across four regimes. That initialization produced relative solution errors 2.23–2.59 while correction norms were 0.29–0.42 times the true error norms. This did not recur in the second seed range. The event is a useful failure case but not replicated evidence. The discrete operator condition number did not provide a consistent one-direction warning.

**Current interpretation:** The data support only that a boundary-aware local correction can rank error for this narrow manufactured family. They do not support that the extra remainder proxy improves reliability beyond training residuals, or that the proposed contribution is novel. Machine-readable details are in `results/nonlinearity_stress*.json` and `results/stress_diagnostic_analysis.json`; reproduction scripts are in `experiments/`.

## E004: fully trainable shallow-network pilot — excluded

The analytic Jacobian passed a finite-difference check, but only 16/90 network fits met the optimizer stopping condition (penalty-specific rates 6.7%, 20.0%, 26.7%). The multi-frequency target produced substantial approximation error and highly variable results at weaker boundary penalties, while the high penalty again fit nearly exactly. Because training did not converge consistently, aggregate error-map metrics are retained for audit but excluded from evidence. Do not interpret the boundary-aware Spearman values from this file as validated performance. See `EXPERIMENTS.md` and `results/fully_trainable_soft_pinn.json`.

## E005: multi-frequency solution-shape holdout

On the same Burgers operator but a multi-frequency exact solution, boundary-aware maps ranked error better than zero-boundary corrections across penalties (Spearman 0.855/0.856/0.802 vs 0.127/0.159/0.311; paired p=9.31e-10 for each comparison). Paired mean differences were 0.728 [0.629,0.838], 0.697 [0.585,0.818], and 0.491 [0.408,0.581], 95% bootstrap CIs. However, the PINN solution itself was poor (relative L2 means 1.165/0.727/0.588) and the boundary-aware map overestimated true error norm by factors 1.79/2.72/5.10. Thus ranking transferred within the PDE family, but error magnitude was not calibrated. Fit convergence was 88/90. See `EXPERIMENTS.md` and `results/random_feature_multimode.json`.

## E006: Allen–Cahn failure reproduced on a fresh seed range

At boundary penalty 1, 29/30 fits converged in each 30-seed range. Relative solution error remained large (mean 1.553 and 1.497), while training residual RMS averaged about 0.038. The boundary-aware correction underestimated global error by at least 2x in 25/29 development and 22/29 holdout fits. Its error-ranking advantage over residual-only was not significant in development (mean Spearman 0.436 vs 0.347; paired p=0.147; CI for difference [-0.026,0.210]) but was significant in holdout (0.628 vs 0.424; p=0.00162; CI [0.091,0.321]). Thus ranking advantage is unstable, while scale failure replicated. The other penalties have poor optimizer convergence and are descriptive only. This is a result for one manufactured Allen–Cahn setup, not a general guarantee or novelty claim.

Using the development set only, a condition threshold `cond(L_hat)<296,497.74` was selected to flag correction underestimation. With that threshold locked, the two holdouts yielded 46/48 sensitivity (0.958; exact 95% CI [0.857,0.995]) and 11/11 specificity (1.00; exact CI [0.715,1.00]); AUC was 1.0 in each holdout. Training-residual thresholding selected on development gave weaker holdout performance (29/48 sensitivity, 3/11 specificity). This is promising within this fixed operator/grid/model setup, but n=11 non-failure cases is small and the raw condition threshold is not transferable without normalization and broader testing. Details are reproducible in `experiments/analyze_allen_cahn_warning.py` and `results/allen_cahn_warning_analysis.json`.

### E007: grid scaling of the condition warning

The locked raw condition threshold failed to transfer across evaluation resolutions: holdout sensitivity/specificity fell from 1.00/0.00 (101 points) to 0.125/1.00 (801 points). A threshold selected on development data for `h^2 * cond(L_hat)` transferred across all four grids: sensitivity 46/48 (exact 95% CI [0.857,0.995]), specificity 11/11 ([0.715,1.00]), AUC 1.00 at each resolution. This supports the need for mesh normalization on this operator. It does not establish that `h^2` scaling works across PDEs or architectures. Full grid-stratified counts and intervals are in `results/condition_grid_analysis.json`.

## E008: cross-PDE threshold transfer failed

The Allen–Cahn threshold 1.85311 on `h^2 * cond` was applied unchanged to converged Burgers results. In development it flagged 4/4 false-reassurance cases but also 176/176 non-events (specificity 0; AUC 0.892). In the separate Burgers seed range it flagged all 180 cases, despite zero observed false-reassurance events. This shows the threshold is operator-specific and unusable as a general warning. The seed-holdout has no positive events, so sensitivity/AUC are undefined. See `results/cross_operator_warning_analysis.json`.

![Error-map ranking and Allen–Cahn failure summary](results/estimator_reliability_summary.svg)


## E009: remainder-proxy direction reverses across operators

On Allen-Cahn, a development-selected low-proxy warning had AUC 0.981 and 0.990 on two seed holdouts, but each holdout contained only 7 or 4 non-failure cases. Transferred unchanged to Burgers, it missed all four development failures, flagged 144/176 non-failures, and had AUC 0.104; the opposite direction had development AUC 0.896. Burgers holdout had no positive cases and specificity was 0.172 (149/180 alarms). This is a negative transfer result with sparse classes, not evidence for a practical warning system. Detailed exact intervals and counts are in `results/remainder_proxy_transfer.json`.


## E013: public COMSOL Burgers trajectory ? held-out seed result

On the PINNacle Burgers1D COMSOL 6.0 reference, 15 untouched seeds (56?70) show mean error-map Spearman 0.930 for the boundary-aware local correction, versus 0.674 for raw residual and 0.575 for zero-mismatch correction. Paired seed-level gains were +0.256 [0.236,0.275] and +0.355 [0.326,0.383] (95% paired bootstrap CIs); exact one-sided Wilcoxon p=3.05e-5, Holm-adjusted p=6.10e-5 for both comparisons. The gain was positive in all 15 seeds. Top-decile recall was 0.596 vs 0.197 and 0.552. Yet correction norm was overestimated by 1.48x (95% bootstrap CI [1.459,1.497]); location ranking is not magnitude calibration. This is one external PDE case, reduced 20x2 network, and 1,000 steps (5% of default), so it is a promising pilot only. See paired development/holdout artifacts and figure.


## E014: error-map ranking survives FDM grid refinement; calibration worsens

On E013 holdout seeds, boundary-aware Spearman increased from 0.930 at 101x11 (dx=0.02, dt=0.1) to 0.947 at 201x21 (dx=0.01, dt=0.05) and 0.956 at 201x41 (dx=0.01, dt=0.025). It beat residual and zero-mismatch correction on all 15 seeds at every grid; Holm-adjusted p=1.83e-4 across six comparisons. But norm ratio rose from 1.480 to 1.526 and 1.560, and top-decile recall fell from 0.596 to 0.570 and 0.557. The spatial ranking gain is robust to this resolution change, while magnitude calibration remains poor and top-decile utility is not uniformly improved. Grid evaluations are repeated measures on the same trained seeds. Full per-grid intervals/counts are in `results/pinnacle_burgers_grid_refinement.json`.

## E015 architecture-transfer failure

One fresh seed using PINNacle's default 100x5 architecture at 1,000 Adam steps yielded boundary-aware Spearman 0.909 versus residual 0.800, but top-decile recall was lower (0.343 vs 0.657) and the correction norm was 13,553x the true error norm. This is descriptive n=1 and makes no statistical or generalization claim. Runtime was 566.6 seconds, implying about 3.15 hours per seed at 20,000 steps on this CPU. Full architecture benchmark, multi-seed comparison, and calibration remain incomplete. See `results/pinnacle_burgers_architecture_pilot.json`.

## E015 architecture-transfer failure

One fresh seed using PINNacle's default 100x5 architecture at 1,000 Adam steps yielded boundary-aware Spearman 0.909 versus residual 0.800, but top-decile recall was lower (0.343 vs 0.657) and correction norm was 13,553x the true error norm. This is descriptive n=1 and makes no statistical or generalization claim. Runtime was 566.6 seconds, implying about 3.15 hours per seed at 20,000 steps on this CPU. Full architecture benchmark, multi-seed comparison, and calibration remain incomplete. See `results/pinnacle_burgers_architecture_pilot.json`.

## E016 analytical linear-Poisson control

On an 8-seed development split and 7-seed locked holdout, the boundary-aware FDM correction recovered the analytical error field for PINNacle Poisson1D (mean Spearman about 1.000 and correction norm ratio about 1.000), outperforming raw residual and a zero-boundary correction. This verifies the expected linear defect identity with soft endpoint errors; it is not a novel result and does not address nonlinear Burgers, where E015 had a catastrophic scale failure. See `results/pinnacle_poisson1d_development.json` and `results/pinnacle_poisson1d_holdout.json`.

## E017 grid-resolution diagnosis

On the E015 default-width/depth seed, the coarse 101x11 correction mesh gave a 13,554x norm ratio. A 2x2 refined correction mesh reduced this to 1.066 and improved ranking/top-decile recall; the local time-slice matrix condition number stayed modest (max 190 at the coarse grid). This one-checkpoint refinement suggests unresolved residual/derivative structure, not a stable general rescue. Fresh seeds 72-74 are the locked exploratory follow-up. See `results/pinnacle_burgers_architecture_diagnosis.json`.

## E018 default-architecture mesh check

On three fresh PINNacle Burgers 100x5 models, the 2x2 correction-grid refinement selected on seed 71 reduced correction/error norm ratios from 2.29, 711.65, and 4,048.87 at 101x11 to 1.32, 1.21, and 1.13 at 201x21. Spearman and top-decile recall improved on each seed. These are descriptive n=3 results, not an inferential estimate or validated mesh rule; the refined grid still overestimates by 13-32%. Training required 10-14 minutes per seed for just 1,000 iterations. See `results/pinnacle_burgers_architecture_grid_holdout.json`.

## E019-E020 — Grid disagreement is promising as a diagnostic, not a guardrail

E019 found extremely large coarse/fine correction-map disagreement on four 100x5 Burgers models, alongside severe coarse-grid norm overestimation; the refined grid improved ranking and top-decile recall in all four. E020's 15 locked 20x2 holdout models had disagreement 0.0435–0.0537 (median 0.0506), coarse norm ratio median 1.487, and finer-grid norm ratio median 1.537. Fine-grid Spearman improved on all 15, but pointwise map error and top-decile recall worsened on all 15. This falsifies the simple rule that greater correction resolution always improves practical error localization. The observed disagreement separation is architecture-confounded, highly imbalanced (4 vs 15), and exploratory; it does not establish a usable alarm threshold or any safety/decision benefit. See E019/E020 in `EXPERIMENTS.md` and raw artifacts in `results/`.

## E021 — Closest-paper heat check

A reduced independent run of the closest published FDM estimator's heat setup found mean relative error-map L2 errors of 0.0787, 0.0180, and 0.00433 across 16², 32², and 64² grids, against 0.1129, 0.0262, and 0.00634 for direct-FDM-reference minus PINN. Each result averages only three seeds; exact one-sided Wilcoxon p=0.125, so this is descriptive. The implementation reproduces the reported method direction on a smaller 1,000-step/1,024-point regime, not the paper's 10,000-step/10,000-point, 10-seed setup. It is an implementation check only and sharpens prior art: residual-driven FDM error maps are already published for hard-constrained linear PDEs. See `EXPERIMENTS.md` and the CSV/JSON/SVG artifacts.

## E022 — Selective risk and coverage (exploratory follow-up)

On the 15 E013 Burgers holdout checkpoints, fixed score-based rejection improved the error among retained cells over random retention at all predeclared coverages. Boundary-aware accepted RMSE/full RMSE was 0.812 at 90% coverage (residual 0.914; zero-constraint 0.824), 0.511 at 75% (0.728; 0.540), and 0.140 at 50% (0.512; 0.427). It removed 40.7%, 80.4%, and 99.0% of squared error by rejecting 10%, 25%, and 50% of locations. Paired tests favored boundary-aware over both score baselines after Holm correction. This is post-hoc reuse of the original locked holdout, a single Burgers reference/architecture, and simulated abstention with no operational cost model; treat as practical signal, not an independent confirmation, a safety guarantee, or novelty evidence. See `EXPERIMENTS.md` and raw outputs under `results/`.

## E023 — Trajectory-level conformal calibration was inefficient

Calibrating local absolute residual/defect scores across development trajectories and evaluating full-field simultaneous bands on the disjoint E013 Burgers seed holdout did not produce useful local bands. At nominal 90% coverage, observed whole-trajectory coverage was 14/15 for a global constant band and 10/15 for boundary-aware local scaling (CI for the latter [0.384, 0.882]); local boundary-aware mean width was 359 times the reference-field RMS, compared with 3.05 for global. Residual and zero-constraint local bands were wider still. At nominal 75%, coverage was 8/15 for boundary-aware, with width 208 times field RMS. Extreme calibration multipliers arose from local scores near zero. This rejects the naive max-ratio local scaling as an efficient band method in this setup; small n and broad CIs mean the empirical coverage shortfall is not evidence against conformal's exchangeability-based guarantee. Local conformal PINN uncertainty is also already published, so it is not itself a novelty target. See E023 artifacts and failure analysis in `EXPERIMENTS.md`.

## E024 — Regularization did not rescue local simultaneous bands

A predeclared floor was selected by leave-one-seed-out development evaluation (41–55), conformal multipliers fitted on 56–70, and a fresh 15-seed test (96–110) was used once. The selected floor was rho=1.0 for all three local scores, strongly shrinking their spatial variation. At nominal 90% trajectory coverage all methods covered 15/15 new seeds; local band widths were still larger than global constant (normalized width: 3.68 boundary-aware vs 3.12 global). At nominal 75%, boundary-aware covered 13/15 vs global 12/15 but was again wider (3.57 vs 3.02). The boundary-aware width penalty over global was +0.560 and +0.553 field-RMS units at the two levels; Holm-adjusted p=.000366. This fresh test supports the negative feasibility conclusion for naive/floored local max-ratio bands on this case. It does not establish failure of conformal guarantees or transfer to other PDEs. See E024 artifacts and full uncertainty intervals in `EXPERIMENTS.md`.

## E025 — Independent-seed selective-risk replication

The E022 coverage-risk result replicated on 15 newly trained PINNacle Burgers seeds (111–125), with no tuning on those models. Boundary-aware accepted RMSE/full RMSE was 0.795, 0.472, and 0.125 at 90%, 75%, and 50% retained coverage, versus 0.921/0.730/0.449 for residual-only and 0.818/0.521/0.354 for zero-constraint defect. The boundary-aware score removed 43.1%, 83.2%, and 99.2% of squared error at those rejection rates. Paired tests favored it over both baselines at each coverage after Holm correction. This independently confirms selective localization on the same Burgers1D benchmark protocol; it is not an independent equation/architecture reproduction, calibration guarantee, or novelty claim. See E025 in `EXPERIMENTS.md` and CSV/JSON/SVG artifacts.


## E026-E028 — Second nonlinear reference case

E026 is invalid because it omitted learned periodic boundary mismatch; it is excluded. After exact periodicity was enforced by Fourier features in E027, the locked ten-seed Burgers2D holdout E028 showed lower retained-cell error for boundary-aware rejection at 90/75/50% coverage (accepted RMSE/full RMSE 0.907/0.862/0.823 vs residual 1.005/1.005/1.010 and zero-constraint 1.030/1.079/1.180). All six one-sided paired tests survived Holm correction (adjusted p=0.00586). Boundary-aware score time averaged 4.16x residual-only on this host (0.119 vs 0.0288 seconds per model, single-run timings; training excluded), so the evidence is not compute matched. This supports a second-case selective-localization signal under reduced training, but has no online feedback, operational cost or action reward, and does not establish robustness, generality, or novelty. See E026-E028 in `EXPERIMENTS.md`.

## Software package behavior

The alpha package exposes a narrow 1D Poisson defect solver and general offline score-map metrics. Its synthetic quick-start data are illustrative only. Numerical correctness for the solver is tested against a manufactured discrete error; no new scientific result follows from packaging this code. E028 remains the strongest public-benchmark evidence with its stated compute/grid limitations.
