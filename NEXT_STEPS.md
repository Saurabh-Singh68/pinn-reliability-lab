# Next steps

1. Audit the prior FDM-PINN files if they are added to this folder; they are still missing at the current check.
2. Read and compare the closest implementations and full texts: Krasowski et al. FDM defect estimator; Hu et al. 2026 nonlinear VPINN estimator; R-PINN recovery-based estimator; Hillebrecht/Unger certification; and the Allen–Cahn low-loss/high-error paper.
3. Validate the E007 `h^2`-scaled condition warning on a different PDE/operator and a distinct Allen–Cahn branch/forcing. The current success is one equation and architecture.
4. Compare warning signals against training residual/loss using split seeds, calibration, confidence intervals, and false-negative rates. Avoid tuning thresholds on holdout.
5. Test at least one materially different PDE and an independent numerical reference/public benchmark. Audit method equivalence before describing a gap.
6. If no signal adds predictive value beyond existing loss/residual checks or known certification bounds, document the negative result and pivot the research question.
7. Complete systematic database and citation screening; the current web search is targeted, not systematic.

## Current gate

E001–E006 are logged. Results are exploratory and the novelty claim remains unproven. The Allen–Cahn scale-underestimation failure replicated at one penalty across two seed ranges, but it may overlap existing low-loss/high-error findings. The prior project is unavailable. PyTorch installation failed due package-index DNS, so experiments use SciPy random-feature networks; one fully trainable pilot had inadequate convergence and is excluded from estimator evidence.
