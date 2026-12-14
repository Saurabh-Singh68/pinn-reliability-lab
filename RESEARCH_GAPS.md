# Research gaps — provisional

## What is already established

- PINNs can have gradient-flow stiffness, loss-term imbalance, spectral bias, and poor high-frequency/multiscale behavior.
- Adaptive collocation, residual-guided resampling, causal training, domain decomposition, and adaptive loss weighting each have multiple established methods and comparisons.
- Training residual and training loss are not universal certificates of solution accuracy. Error bounds exist for specified linear PDE classes; recent Allen–Cahn theory gives an explicit low-loss/high-error example.
- Adaptive-sampling comparisons must account for the residual calls needed to maintain the proposal, not only optimizer iterations.

## Candidate gap

**Localized a posteriori error estimates for soft-constrained nonlinear PINNs.** The closest 2026 FDM defect-equation estimator assumes hard constraints and linear PDEs; it reports soft constraints and nonlinear/high-dimensional transfer as open. Existing theoretical error estimates cover important classes but require problem-specific stability/coercivity assumptions and often provide global bounds rather than local error maps.

## Why the gap may matter

Soft boundary/initial penalties can leave mismatch at the boundary, while nonlinear operator error does not satisfy the original linear operator equation without a linearization and remainder. An estimator that ignores either effect may mislocalize error or appear confident in precisely the failure cases where adaptive refinement is most needed. This matters for deciding whether a solution is trustworthy and where additional collocation/refinement effort should go.

## Novelty risks

- Classical defect-correction and a posteriori FEM/PDE estimation may already imply the construction.
- Nonlinear PINN a posteriori estimates may have been published under terminology not found in the first search.
- Goal-oriented DWR sampling (2026) and finite-difference residual error maps (2026) are close.
- The “soft constraints/nonlinear” extension may be technically straightforward and too incremental unless the study establishes a useful validity criterion, failure boundary, or sharp cost-accuracy result.
- The older FDM-PINN project may already include relevant estimator ideas; it is not currently available for inspection.

## Evidence threshold before choosing

1. Find no equivalent pointwise estimator for the proposed soft/nonlinear class after a systematic search.
2. Derive the defect relation, including boundary/initial mismatch and nonlinear remainder; state assumptions and when it should fail.
3. Show the estimate is more useful than sampled residual magnitude, a high-resolution numerical reference, and available certified/global bounds under matched evaluation budgets.
4. Demonstrate both successful and failed regimes across at least two materially different PDE families, with repeated seeds.

## Updated assessment after expanded review and E003

The broad candidate above is now assessed as **preempted or too weak**. Adjacent work already covers posteriori error estimation for variational PINNs, nonlinear stationary Navier–Stokes, recovery-based adaptive PINNs, rigorous PDE-defined PINN bounds, and nonlinear ODE certificates. A strong-form pointwise FDM defect map under soft boundary penalties may still be a distinct niche, but its defect-correction construction is classical and must be compared directly before it can count as a gap.

E003 found no incremental value for the observable estimated-remainder proxy over training residual RMS in development or seed-range holdout. Four false-reassurance rows came from one development initialization and did not repeat in holdout. Current evidence therefore does not support the proposed new warning signal. The most honest next action is literature/code reproduction and testing on an unseen PDE/solution shape; if no distinct gap survives, pivot away from this estimator idea rather than extending it by parameter sweeps alone.

E005 found that error-location ranking transfers to a multi-frequency solution shape within Burgers, but estimated error magnitude was off by factors of 1.79–5.10. E006 found a replicated Allen–Cahn scale-underestimation failure at one soft-boundary penalty (25/29 and 22/29 converged fits across two seed ranges), but ranking gains were inconsistent. These are potentially useful reliability observations, yet the general Allen–Cahn low-loss/high-error phenomenon is already directly studied and the current model is a random-feature PINN. A contribution would need to establish a new predictive failure criterion or benchmark protocol beyond that literature, then validate it on distinct architectures and equations.

E006 now provides a candidate criterion: a development-selected threshold on the condition number of the local linearized correction system flagged 46/48 underestimation cases on two held-out seed ranges (0 false alarms among 11 non-failure cases). This appears more predictive than training residual for this one setup. However, the threshold was selected and tested only within one Allen–Cahn operator, grid, and fixed-feature model; the specificity interval is wide, and matrix conditioning is a classical warning for linear solves. Treat it as a falsifiable lead. A defensible gap would require normalized condition diagnostics, unseen grids/operators/architectures, comparison to known certificates and calibration methods, and proof that the warning improves decisions.

E007 showed the raw condition threshold does not transfer across evaluation grids, while an `h^2`-scaled condition statistic retained the same confusion counts at four grid resolutions on this one PDE. This strengthens the warning hypothesis slightly but also reveals a basic discretization-scaling issue. A possible research angle is not a new error estimator; it is a rigorously normalized abstention rule for post-hoc local defect maps. Its novelty is still unclear because condition-based reliability/conditioning bounds are standard numerical analysis. The decisive test is generalization to a different operator, coefficient scale, architecture, and reference estimator.

E008 falsified direct cross-PDE transfer: the Allen–Cahn threshold flagged every Burgers sample, yielding zero specificity. The warning's apparent success is therefore conditional on the operator, and `h^2` alone is not a sufficient normalization. The current candidate has no general predictive criterion yet. A useful contribution would need either a principled operator-scaled diagnostic with unseen-PDE validation or a carefully designed study documenting when local defect maps transfer and when they fail.



## Superseding assessment after E009-E010 (2026-12-12)

The previous candidate-gap language is outdated and should not be used as an established gap. E008 and E009 both show failure of warning-score transfer from Allen-Cahn to Burgers. The November 2026 F?hrer?Rojas analysis (arXiv:2507.06017v2) also covers computable posteriori decomposition, weak boundary treatment, and adaptive refinement for neural PDE approximations in elliptic settings. That work is not the same nonlinear strong-form localized defect correction, but it narrows the potential distinction substantially. At present there is **no defensible, demonstrated research gap**. The only honest path to a contribution is a direct method-equivalence audit plus external benchmark and matched-budget baselines; otherwise the result should be framed as a negative feasibility study.

## Updated gap assessment after E015-E017 and expanded search

No defensible gap has been demonstrated. E015 initially showed catastrophic correction-scale failure on one default-width/depth Burgers PINN; E017 showed strong correction-grid dependence and apparent recovery after a 2x2 refinement on that same model. This makes mesh adequacy a testable failure boundary but does not make it a contribution. E016 Poisson1D is an expected linear positive control, where the defect equation mathematically recovers error when endpoint mismatch is supplied.

The related-work field now includes (a) nonlinear/variational posteriori estimators and residual decomposition, (b) worst-case continuous-domain certificates, (c) local conformal calibration for spatially heterogeneous PINN uncertainty, (d) residual-guided adaptive FD mesh refinement, and (e) independent residual checks for collocation overfit. Therefore neither “localized PINN reliability” nor “PINN-guided adaptive allocation” is a defensible novelty statement as currently framed. A possible empirical contribution would require a carefully delimited study of mesh-resolution sufficiency for local defect maps against independent nonlinear PDE holdouts and established calibrated/certified baselines; still, this may be incremental and is not yet validated.


## E018 refinement evidence

The 2x2 correction-grid refinement fixed on seed 71 reduced correction/error norm ratios on seeds 72-74 and improved rank/top-decile recall in all three comparisons. This makes grid adequacy a replicated *within-case* failure factor, but the holdout size is only three and the scale remains high by 13-32%. A general resolution criterion, cross-PDE transfer, and cost benefit are unknown. Do not frame this as a validated estimator contribution.
