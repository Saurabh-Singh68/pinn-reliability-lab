# Provisional research statement

## Candidate statement (working hypothesis; not a contribution claim)

For PINNs trained with soft initial/boundary penalties on selected nonlinear PDEs, can an a posteriori localized correction that accounts for boundary/initial mismatch and local operator linearization estimate the spatial distribution of solution error more reliably than raw PDE-residual magnitude, under a matched operator-evaluation budget—and can we identify conditions (for example, strong local nonlinearity or ill-conditioning) under which this estimate must be treated as unreliable?

This is a candidate statement, not a novelty claim or a final method specification. It is motivated by the explicit scope limitations of the 2026 finite-difference defect-estimator preprint and by recent low-loss/high-error results. Initial experiments have tested portions of this hypothesis, but prior-project source recovery and systematic review remain incomplete. The question is still not a defensible novelty claim.

## Falsifiable hypotheses

1. **H1 — Linear control:** On hard-constrained linear PDEs covered by the published defect-equation estimator, its pointwise error-map accuracy and spatial ranking can be reproduced within a predeclared tolerance using the released method and references.
2. **H2 — Soft-constraint effect:** On otherwise matched PINNs with soft boundary/initial penalties, a residual-only defect solve will show larger boundary-localized error-estimation bias than an estimator that includes the measured boundary/initial mismatch.
3. **H3 — Nonlinear correction:** On selected nonlinear PDEs, a local linearized defect correction will improve pointwise error ranking/calibration over raw residual magnitude in a moderate-conditioning regime at matched residual/operator-call budget.
4. **H4 — Failure boundary:** As local Jacobian conditioning or nonlinear remainder grows, H3's gain will shrink or reverse; a condition indicator will predict those failures better than training loss alone.
5. **H5 — Allocation utility:** Using the proposed estimate to choose refinement points will lower held-out solution error per total operator evaluation than uniform refinement and residual-only refinement on at least two problem families.

All five remain hypotheses. If H2–H5 fail or an equivalent method is found, stop or reframe the contribution rather than tune until it appears positive.



## Current status after E009-E010

The candidate question above is superseded as an unvalidated exploration. The observed warning metrics do not transfer across the two manufactured PDE operators, and close 2026 posteriori work covers broader neural-PDE residual estimation and weak boundary handling. No novelty claim or proposed contribution is currently defensible. Next decision should follow a direct implementation/theory comparison and public benchmark trial, not additional threshold tuning.


## E013-E014 evidence update

The locked PINNacle Burgers seed holdout now gives evidence for a localized ranking benefit from including known soft IC/BC mismatch in a nonlinear FDM defect solve, relative to raw residual and a zero-mismatch correction. The signal persists on finer FDM grids. The correction magnitude is poorly calibrated and top-decile recall declines with grid refinement. This narrows the empirical observation to one benchmark PDE and does not settle novelty, cost-matched decision benefit, architecture transfer, or independent-PDE transfer. The candidate statement above remains unapproved and must not be presented as a contribution claim.


## E015-E017 revision

The most important unresolved hypothesis is now mesh adequacy for the local correction, especially relative to high-capacity PINN derivative structure. E015 initially appeared to show architectural failure (13,554x correction norm), but post-hoc refinement on that same checkpoint reduced the ratio to 1.066x at a 2x2 finer space-time grid. This was selected on seed 71, so fresh seeds 72-74 are being used as an exploratory locked check. The result weakens any claim of a simple architecture failure while showing that the estimator can be unusable on the benchmark grid. E016 Poisson1D is an expected-positive linear control, not contribution evidence. No novelty claim is established.


## E018 update

Three fresh 100x5 Burgers seeds support the E017 mesh-sensitivity observation: the fixed 2x2 correction grid improved ranking and reduced magnitude inflation on each seed, but correction norms still exceeded true-error norms by 13-32%. The sample is exploratory and the mesh was selected on seed 71. The remaining candidate is an empirical mesh-adequacy/failure-boundary study, not an estimator novelty claim; published FDM defect-map work and local calibration/adaptivity papers remain close prior art.


## E028 evidence update (2026-12-14)

The fresh Burgers2D E028 holdout provides initial support for H3's spatial-ranking component on a second nonlinear reference, but the experiment uses reduced training, a modified exactly-periodic architecture, a coarse interpolated truth grid, and retrospective fixed-coverage rejection. Estimator scoring costs about 4.16x the residual-only wall time in single-run measurements. H3 under matched total operator budget and H5 allocation utility remain untested; H2 has no systematic ablation, and H4 is not established. The review remains non-systematic, so the candidate statement does not represent a defensible research gap.
