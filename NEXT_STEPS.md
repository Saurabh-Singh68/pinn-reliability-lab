# Next steps

1. Continue the exact audit of the unavailable earlier FDM-PINN source. Its absence prevents a direct comparison with the current defect equation.
2. Reproduce the closest published FDM estimator baseline (Krasowski et al.) on its linear benchmark before making any method comparison; E016 is not a paper reproduction.
3. Run a second nonlinear PINNacle reference case with a new locked seed split and an estimator that handles its geometry/operator; Poisson1D E016 is only an analytic mechanism control, not a second nonlinear benchmark.
4. Compare against an established posteriori/certification estimator and independent dense residual validation under matched operator-evaluation cost; investigate whether adaptive actions improve error per total evaluation.
5. Complete the systematic literature review: database-specific searches, counts, duplicate removal, and full-text/code screening remain outstanding. Close or narrow the gap only after screening local conformal calibration, adaptive FD refinement, and residual-overfit work.
6. If the multi-case, compute-matched study does not support useful gains, report a negative feasibility study. Do not calibrate to seed 71 or the same locked holdouts.

## Current gate

E001-E018 are logged. E013 provides a 15-seed Burgers ranking gain on 20x2/1,000-step models with 1.48x norm overestimation. E015-E018 show severe mesh sensitivity on default 100x5 Burgers; refinement lowered ratios on all three fresh seeds, but still leaves 13-32% overestimation. E016 is an expected linear control. No adaptive decision benefit, novelty, full benchmark reproduction, or systematic review has been established.

E018 completed the three-seed fixed 2x2 mesh check on fresh 100x5 models. The observed resolution sensitivity merits a larger predeclared study, but the 2x2 setting is not a general mesh-selection rule.
