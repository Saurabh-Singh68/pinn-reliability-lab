# Project status

## Current phase

Stage 25: Public benchmark, selective-risk replication, and calibration feasibility. E013 found a 15-seed 20x2 Burgers ranking gain with 1.48x norm overestimation. E015-E018 show strong mesh sensitivity on 100x5 Burgers models: a fixed 2x2 refinement reduced correction/error norm ratios on three fresh seeds, but still overestimated by 13-32%. This is one PDE and n=3; no calibrated mesh rule, decision utility, novelty, full benchmark reproduction, or systematic review is established.

## Completed

- Read the research mission and confirmed the designated folder.
- Inspected the folder twice; no source code, result files, or prior research logs were present.
- Began a verified-source review of established PINN failures, adaptive sampling, benchmarks, and error estimation.
- Compared six candidate problems with explicit scores and explanations.
- Drafted a provisional research statement and falsifiable hypotheses.
- Implemented `experiments/boundary_defect_control.py`, a reproducible manufactured 1-D Poisson sanity control with three scores and 50 seeds.
- Saved CSV/JSON outputs and independently verified 150 result rows across 50 seeds and 3 methods.
- The boundary-aware defect estimate ranked true error extremely well in this controlled setup (mean Spearman 0.9998 vs 0.1956 for residual-only defect; paired one-sided Wilcoxon p=8.88e-16). This is a sanity check whose setup supplies the exact boundary mismatch; it is not evidence on trained PINNs or nonlinear PDEs.
- Implemented E002, a nonlinear 1-D stationary viscous Burgers manufactured case with a random-feature PINN; 30 seeds, 3 soft-boundary penalties, 3 estimators. All 90 fits converged and 270 rows were independently validated.
- Boundary-aware local-linearized estimates ranked pointwise error better than zero-boundary linearized corrections in this single setup. Detailed statistics, paired bootstrap CIs, and caveats are in `EXPERIMENTS.md` and `RESULTS.md`.
- E003 varied amplitude and viscosity over nine regimes with 20 development and 20 separate holdout random-feature seeds per regime. All fits converged. A false-reassurance cluster occurred on one development initialization, but did not replicate. The observable nonlinear-remainder proxy did not outperform training residual in regime-stratified AUC (0.972 vs 0.975 development; sparse holdout 0.931 vs 0.931).
- E004 added a fully trainable shallow network and checked its analytic Jacobian numerically (max error 6.3e-12). Only 16/90 fits converged under the documented cap, so estimator metrics are explicitly excluded from evidence.
- E005 tested a new multi-frequency solution shape with the stable random-feature model. 88/90 fits converged. Boundary-aware error-map ranking remained better, but estimates overpredicted true error norm by factors 1.79–5.10 and solution relative L2 remained 0.588–1.165; evidence is exploratory and same-PDE only.
- E006 tested a new operator, stationary Allen–Cahn, with separate seed ranges. At boundary penalty 1, 29/30 fits converged in each range; a >2x error-underestimate failure replicated in 25/29 and 22/29 fits, while rank advantage varied (development p=0.147; holdout p=0.00162). Other penalty settings had low convergence and are not inferential evidence.
- The E006 condition threshold was selected on development and locked on two holdouts: sensitivity 46/48=0.958 (exact 95% CI [0.857,0.995]); specificity 11/11=1.00 (exact CI [0.715,1.00]). Promising but narrow, small negative class, grid-dependent raw threshold.
- E007 tested the locked raw threshold and an h²-scaled condition warning at 101/201/401/801 points using fixed fitted predictions. Raw threshold specificity collapsed at low grid and sensitivity at high grid; the normalized threshold retained the same 46/48 sensitivity and 11/11 specificity at every resolution. Scripts/results and caveats are logged.
- E008 applied the Allen–Cahn h² threshold unchanged to Burgers. It flagged all 180 converged holdout cases (zero observed false-reassurance events), specificity 0. This is a negative result: grid normalization did not normalize across operators.

## Current assessment

The broad localized-error-estimator direction is likely too weak as stated given adjacent posteriori/certification work. E003's proposed nonlinear-remainder proxy did not improve over residuals; E005 showed location ranking but poor magnitude calibration; E006 revealed a replicated Allen–Cahn scale-underestimation failure at one penalty, with ranking advantage inconsistent. A condition-number threshold selected on development seeds flagged 46/48 false-reassurance cases across two holdout seed ranges (0/11 false alarms), but this is one operator/grid/model and has few negative cases. A potentially defensible direction is condition-aware abstention for localized PINN error estimates, but novelty and cross-problem validity remain unestablished.

## Not completed

- Systematic review protocol/search across all relevant databases and full-paper screening.
- Audit of the earlier FDM-PINN implementation/results.
- Full audit of closest 2026 papers and classical nonlinear a posteriori error literature.
- Final selection/approval of the research statement.
- Reliable fully trainable network optimization, public benchmark and independent solver reproduction, condition-warning validation, matched-budget comparisons, and a defensible novel contribution.
- Full PINNacle benchmark/default-budget reproduction and independent external implementation reproduction; only the short-budget Burgers subset has been run.

## Next checkpoint

E023 is completed and documented. E022 suggests selective-risk value on Burgers, while E023 rejects naive local max-ratio conformal scaling due extreme widths. E024 completed that fresh-seed test: development selected near-global scaling and local bands remained wider. Stop iterating floors on this case. Next test selective-risk trade-offs on newly trained seeds, then prioritize a second nonlinear reference case with cost accounting and an established posteriori baseline. Obtain the closest paper source/full configuration when network access permits. The prior FDM-PINN source remains unavailable, and the review/gap assessment remain incomplete; do not present the work as novel or complete.


## E009 update (2026-12-12)

The nonlinear-remainder warning also failed cross-operator transfer: direction selected on Allen-Cahn missed all four Burgers development false-reassurance cases and flagged 144/176 non-events. Its Allen-Cahn holdout specificity is based on only 11 negatives combined. Both simple warning candidates now fail as general rules; novelty is unestablished. Continue with literature/benchmark audit or close this branch as a negative feasibility study rather than threshold tuning.

## E010 literature update (2026-12-12)

The 2026-11 Fuhrer/Rojas a posteriori analysis adds close methodological prior art: weak formulations, weak boundary imposition, residual projection plus bounded complement, and mesh adaptation for elliptic neural PDE approximations. PINNacle has now been executed for a short-budget Burgers1D subset; full default benchmark and multi-case replication remain incomplete. Review remains targeted and no novelty claim is established.

## E013 update (2026-12-12)

External benchmark work is now running on PINNacle's COMSOL Burgers1D trajectory. A boundary-aware linearized FDM correction improved pointwise error ranking against raw residual and zero-mismatch correction on 15 untouched seed holdouts, with paired intervals/tests; it still overestimates global error magnitude by about 48%. This is a promising one-case short-budget result, not completed baseline reproduction or contribution evidence. Need full-budget/default architecture, additional PINNacle cases, cost matching, full closest-work reproduction, and prior FDM project audit.

## E014 update (2026-12-12)

The boundary-aware ranking gain persists and slightly strengthens when the FDM correction grid is refined on the same holdout models. However, global scale overestimation worsens and top-decile recall falls. The method is promising for ranking on this trajectory, but decision utility and calibrated error estimates remain unproven.

## E015 update (2026-12-12)

Fresh seed 71 at PINNacle default 100x5 architecture / 1,000 steps produced mixed ranking and severe calibration failure: boundary-aware Spearman 0.909 vs residual 0.800, but top-decile recall 0.343 vs 0.657, correction norm 13,553x true error. n=1 descriptive only. Runtime 566.6 seconds per 1,000 steps; extrapolated 3.15h per seed at default 20,000 steps, so the multi-seed full budget is beyond the current CPU's practical capacity. This limits completion of the requested benchmark. Proceed with a new PDE under an explicitly cost-matched short budget; preserve the E013/Burgers checkpoint and do not tune this test seed.

## E015-E017 current status (2026-12-12)

E015 reveals the central unresolved issue is correction-grid resolution relative to the trained network: one official 100x5 Burgers checkpoint produced a 13,554x correction/error ratio at 101x11, but 1.066x at 201x21. Seed 71 is development; seeds 72-74 are an exploratory fixed-grid check. E016 is an expected-positive linear Poisson control and does not establish novelty. The estimator remains unvalidated across multiple nonlinear PDEs at adequate architecture/budget, and there is no demonstrated adaptive decision benefit.

## E018 update (2026-12-14)

Fresh seeds 72-74 at 100x5 / 1,000 steps confirmed that a fixed 2x2 correction-grid refinement lowers correction/error norm ratio and improves point ranking/top-decile recall relative to the 101x11 grid on each seed. Ratios changed 2.29->1.32, 711.65->1.21, and 4,048.87->1.13. This is a descriptive three-seed check on Burgers; the fine grid is still high by 13-32% and no general mesh rule or novelty claim is established.

## E019-E020 (2026-12-14): resolution-consistency diagnostic

An exploratory test on four 100x5 Burgers checkpoints showed large two-grid disagreement alongside extreme coarse-grid scale errors. Applying the same comparison to E013's 15 locked 20x2 holdouts produced much smaller disagreement, but the fine mesh worsened pointwise map error and hotspot recall for every seed even as rank correlation rose. The comparison suggests disagreement may expose architecture-resolution mismatch, but does not identify a safe alarm threshold: four positive-pattern cases, one architecture, one PDE, and no calibrated definition of “unsafe” are insufficient. The transfer control also shows that a better global rank statistic need not mean better decisions on the highest-risk cells. Artifacts and validations are listed in EXPERIMENTS.md. No novel contribution is established.

## E021 update (2026-12-14)

Reproduced the closest method's heat error-equation solve on a reduced independent setup. Defect-based map error was lower than direct-FDM baseline at all three evaluation grids across 3 seeds (mean relative L2 0.0787/0.0180/0.00433 vs 0.1129/0.0262/0.00634); exact one-sided Wilcoxon p=.125 throughout. This is only an implementation check at 1,000 steps/1,024 collocation samples, below the paper's 10,000/10,000 protocol. It does not show new contribution. Literature now clearly treats residual-driven linear FDM error maps as prior art; unresolved question is whether nonlinear/soft-boundary reliability and action utility add robust value over existing calibration/certification methods.


## E022 update (2026-12-14)

Fixed-coverage abstention on the same E013 holdout showed boundary-aware score rejection improves retained-cell RMSE over residual and zero-constraint score baselines at 90%, 75%, and 50% coverage; it removes 40.7%, 80.4%, and 99.0% of squared error by rejecting the corresponding 10%, 25%, and 50% of cells. Seed-level paired tests survive Holm correction. This is practical utility evidence for a single reused benchmark split, not an independent replication. Need new models/reference, matched computational costs, and explicit action costs before a contribution or deployment claim.


## E023 update (2026-12-14)

Trajectory-level split-conformal calibration of raw local scores (calibration seeds 41–55; test 56–70) was highly inefficient: at nominal 90%, boundary-aware simultaneous coverage 10/15 with mean width 359x reference-field RMS versus global 14/15 coverage at 3.05x; residual and zero-constraint local widths were even larger. At nominal 75%, boundary-aware coverage 8/15 and width 208x. Broad exact coverage intervals reflect only 15 test trajectories; empirical shortfall does not refute split conformal guarantees. Near-zero local scores cause huge max-ratio multipliers. Local conformal PINN UQ is prior art (Yu et al., JCP 2026); no novelty claim.


## E024 update (2026-12-14)

The fresh-seed regularized conformal check validated the E023 failure mode. Leave-one-seed-out floor selection on 41–55 chose rho=1.0 (highest candidate) for all local signals; calibration on 56–70 then test on fresh trained 96–110 gave 90% simultaneous coverage in 15/15 for all scores, but boundary-aware local width was 3.678 field-RMS units vs 3.118 global. At nominal 75%, boundary-aware covered 13/15 vs global 12/15 but remained wider (3.572 vs 3.019). No efficiency advantage; stop floor tuning on this case.


## E025 update (2026-12-14)

Fresh PINNs trained on seeds 111–125 replicated the E022 selective-risk result at all three fixed coverages. Boundary-aware accepted RMSE/full RMSE was 0.795/0.472/0.125 at 90/75/50% coverage, and squared-error removal was 43.1/83.2/99.2%. All paired seed-level comparisons against residual and zero-constraint scores survive Holm correction. This is a second seed block on the same Burgers1D setup, not cross-equation or architecture evidence. The next experiment must move to a second nonlinear public reference case and include estimator evaluation cost.


## Latest verified state — E028 (2026-12-14)

E026's soft-periodic pilot has been invalidated and labeled in artifacts. E027/E028 use exactly periodic Fourier-feature Burgers2D PINNs. Fresh ten-seed E028 results show boundary-aware fixed-coverage abstention beats residual and zero-constraint score baselines at 90/75/50% coverage; all six paired seed tests survive Holm correction. This adds a second nonlinear public reference case, but training is reduced (500 steps), evaluation uses a coarse 32x32 interpolated reference, the architecture is modified, and defect scoring takes about 4.16x the residual-only wall time in single-run host timing. The experiment evaluates retrospective spatial rejection, not online actions, safety, feedback delay/MNAR, or reward. No novelty is established; project remains active and incomplete.


The literature review was extended with a targeted December 14 scan, but remains explicitly non-systematic. Existing work preempts broad localized-estimation, certification, and physics-residual UQ claims. E028 also reveals a 4.16x residual-only evaluation-time cost for the defect estimator in single-run host measurements; no compute-matched decision benefit has been shown.


## Software delivery milestone (2026-12-14)

The research repository now also has an installable Python package (`pinn_reliability`) and CLI. It provides (1) a finite-difference 1D Poisson defect solver with explicit uniform-grid/Dirichlet/sign assumptions and boundary mismatch, and (2) retrospective ranking/selective-risk evaluation with case-level bootstrap intervals, paired Wilcoxon tests, and Holm correction. It includes a deterministic synthetic demo, NPZ schemas, contributor guidance, pyproject packaging, and GitHub Actions CI. The package wheel built successfully and the CLI was tested from an isolated project environment. The software remains alpha; no generic nonlinear-PDE claim is made.

Before public redistribution, the repository owner must choose a license; the repo currently has none. The project has not been pushed to a GitHub remote.
