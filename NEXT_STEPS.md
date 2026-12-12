# Next steps

1. Audit the prior FDM-PINN project and compare the exact defect equation to Krasowski et al., F?hrer?Rojas (arXiv:2507.06017v2), nonlinear VPINN estimators, and certified bounds. The prior project is not currently present in this folder.
2. Measure the official 100x5 architecture's runtime on a fresh seed at the same 1,000-step budget; estimate full 20,000-step cost and document CPU feasibility before scheduling a longer run. E011?E013 used 20x2 and 1,000 steps (5% budget).
3. Validate the locked boundary-aware estimator on a second materially different PINNacle PDE, keeping a new seed/PDE holdout untouched. Compare residual, zero-mismatch correction, and established posteriori/certification baselines under matched operator-evaluation cost.
4. Evaluate whether error-map-guided decisions/refinement improve error per total operator call. Until then, this is estimator ranking evidence, not decision utility.
5. Complete a systematic literature search protocol and screen citations/implementations. The current review is targeted; no novelty claim is established.
6. If the effect does not survive full-budget/multi-case/baseline comparisons, report this as a negative feasibility study. Do not tune additional warnings on the same manufactured examples.

## Current gate

E001?E014 are logged. The E013 seed holdout provides encouraging external-reference ranking evidence on one public COMSOL Burgers trajectory, with a clear magnitude-calibration failure and strict scope limits. Cross-PDE condition and remainder warning candidates failed. E014 shows rank robustness to grid refinement but continued scale/top-decile failures. The project is not complete and has no defensible novel contribution yet. The public benchmark checkout and Python 3.9/PyTorch environment are project-local; full PINNacle execution remains incomplete.

E014 shows grid refinement (dx 0.02?0.01, dt 0.1?0.025) strengthens Spearman ranking but worsens correction norm calibration and top-decile recall. The next robustness tests are architecture/operator transfer and, only if justified, a normalization method fitted on development data and checked on a separate holdout.
