# Next steps

1. Continue the exact audit of the unavailable earlier FDM-PINN source. Its absence prevents a direct comparison with the current defect equation.
2. Reproduce the closest published FDM estimator baseline (Krasowski et al.) on its linear benchmark before making any method comparison; E016 is not a paper reproduction.
3. Run a second nonlinear PINNacle reference case with a new locked seed split and an estimator that handles its geometry/operator; Poisson1D E016 is only an analytic mechanism control, not a second nonlinear benchmark.
4. Compare against an established posteriori/certification estimator and independent dense residual validation under matched operator-evaluation cost; investigate whether adaptive actions improve error per total evaluation.
5. Complete the systematic literature review: database-specific searches, counts, duplicate removal, and full-text/code screening remain outstanding. Close or narrow the gap only after screening local conformal calibration, adaptive FD refinement, and residual-overfit work.
6. If the multi-case, compute-matched study does not support useful gains, report a negative feasibility study. Do not calibrate to seed 71 or the same locked holdouts.

## Current gate

E001-E025 are logged. E013 provides a 15-seed Burgers ranking gain on 20x2/1,000-step models with 1.48x norm overestimation. E015-E018 show severe mesh sensitivity on default 100x5 Burgers; refinement lowered ratios on all three fresh seeds, but still leaves 13-32% overestimation. E016 is an expected linear control; E021 is a reduced closest-paper heat-method check (not full reproduction); E022 is selective-risk evidence on the reused E013 holdout; E023 found naive trajectory-level local conformal scaling grossly inefficient; E024 reproduced that limitation on new seeds despite development-selected floors; E025 replicated E022 selective-risk benefits in a separate new seed block. No adaptive decision benefit, novelty, full benchmark reproduction, or systematic review has been established.

E018 completed the three-seed fixed 2x2 mesh check; E019-E020 showed architecture-confounded disagreement and a rank-versus-hotspot trade-off; E021 directionally checked the closest FDM method on reduced heat; E022 showed selective risk/coverage value on reused Burgers holdout. No independent cross-case replication, operational cost validation, or novelty claim yet. Stop additional score/calibration tuning on Burgers. The fresh-seed selective-risk replication is done. Next implement a second nonlinear public reference case (preferably PINNacle Burgers2D or another available trajectory) with a locked seed split, matched posteriori baselines, and total residual/FDM evaluation costs.

## E019-E020 update (2026-12-14)

The cross-grid disagreement pilot found very high coarse/fine map disagreement in four 100x5 Burgers models, co-occurring with severe coarse-grid norm errors. A cross-architecture control on 15 locked 20x2 models had low disagreement, but refinement worsened pointwise map error and top-decile recall in all 15 while improving Spearman rank. This mixed pattern does not justify a threshold or guardrail. It identifies a concrete next test: a predeclared, compute-matched mesh-selection protocol on a new architecture/PDE with decision-relevant hotspot metrics and independent holdout models. Current project evidence remains one nonlinear benchmark case; no defensible novelty or decision benefit is established.

## E021 update (2026-12-14)

A reduced closest-paper heat reproduction check (3 seeds, 1,000 training steps, 1,024 collocation samples per step) found lower error-map discrepancy for residual-driven FDM defect integration than direct FDM reference-minus-PINN at 16²/32²/64² grids. Exact Wilcoxon p=.125 at each grid; the sample is exploratory. This is below the paper's 10,000-step/10,000-collocation protocol, so it is an implementation check, not a full reproduction. The literature review now records this and sharpens the gap: generic FDM defect estimation on hard-constrained linear PINNs is occupied prior art; only a narrowly framed soft/nonlinear/calibration/decision question remains plausible, pending systematic review.


## E028 update (2026-12-14)

A second nonlinear reference case now has a fresh ten-seed selective-risk result under a reduced exact-periodic Burgers2D architecture. The ranking/retained-risk signal replicated across this case, but mission requirements remain incomplete: systematic literature search counts and full texts, audit of missing earlier FDM-PINN source, full-budget and compute-matched baselines, action-cost/reward evaluation, delayed or selectively observed feedback, and unseen-environment tests. Next highest-value experiment: compare boundary-aware, residual-only, and established posteriori baselines under matched operator-evaluation cost, then evaluate a predeclared action/reward protocol with delayed and MNAR feedback on public trajectories. No novelty or completion claim until those gaps and systematic review are addressed.


## Literature follow-up (2026-12-14)

Targeted screening confirms strong neighboring work in VPINN a posteriori estimation, PINN ODE certification, local PINN conformal calibration, residual-aware neural-operator conformal prediction, and operator-budget adaptive sampling. Full systematic database search, deduplication, and screening remain open. The next experiment should be compute-matched against direct-FDM/certified bounds and evaluate a predeclared decision under delayed/selective labels; E028's retrospective results cannot answer that.
