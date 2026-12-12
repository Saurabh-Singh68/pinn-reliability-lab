# Next steps

1. Continue the exact audit of the unavailable earlier FDM-PINN source. Its absence prevents a direct comparison with the current defect equation.
2. Finish the fixed 201x21 correction-grid check on fresh default 100x5 Burgers seeds 72-74. Seed 71 was used to choose this resolution, so these are an exploratory holdout only.
3. Run a second nonlinear PINNacle reference case with a new locked seed split and an estimator that handles its geometry/operator; Poisson1D E016 is only an analytic mechanism control, not a second nonlinear benchmark.
4. Compare against an established posteriori/certification estimator and independent dense residual validation under matched operator-evaluation cost; investigate whether adaptive actions improve error per total evaluation.
5. Complete the systematic literature review: database-specific searches, counts, duplicate removal, and full-text/code screening remain outstanding. Close or narrow the gap only after screening local conformal calibration, adaptive FD refinement, and residual-overfit work.
6. If the multi-case, compute-matched study does not support useful gains, report a negative feasibility study. Do not calibrate to seed 71 or the same locked holdouts.

## Current gate

E001-E017 are logged. E013 provides a 15-seed Burgers ranking gain on 20x2/1,000-step models with 1.48x correction-norm overestimation. E015/E017 show one 100x5 checkpoint moves from catastrophic coarse-grid scale error to near-correct scale after 2x2 refinement; fresh seed checks are underway. E016 is an expected linear control. No adaptive decision benefit, novelty, full benchmark reproduction, or systematic review has been established.

E014 and E017 show correction-grid resolution materially affects outputs, but E017 selected its 2x2 mesh on seed 71. Complete the independent check on seeds 72-74 before claiming a resolution effect.
