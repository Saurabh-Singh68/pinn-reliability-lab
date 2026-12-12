# Next steps

1. Audit the prior FDM-PINN files if they are added to this folder; they are still missing at the current check.
2. Read and compare the closest implementations and full texts: Krasowski et al. FDM defect estimator; Hu et al. 2026 nonlinear VPINN estimator; R-PINN recovery-based estimator; Hillebrecht/Unger certification; and the Allen–Cahn low-loss/high-error paper.
3. Investigate whether a dimensionless operator-scaled condition diagnostic can transfer across PDEs; the E008 raw `h^2` normalization failed on Burgers. Compare against established equilibration and posteriori stability bounds.
4. Compare warning signals against training residual/loss using split seeds, calibration, confidence intervals, and false-negative rates. Avoid tuning thresholds on holdout.
5. Test at least one materially different PDE and an independent numerical reference/public benchmark. Audit method equivalence before describing a gap.
6. If no signal adds predictive value beyond existing loss/residual checks or known certification bounds, document the negative result and pivot the research question.
7. Complete systematic database and citation screening; the current web search is targeted, not systematic.

## Current gate

E001–E008 are logged. The Allen–Cahn condition-warning signal generalized across evaluation grids after h² scaling but failed cross-PDE transfer to Burgers. This negative result prevents a general condition-aware abstention claim. Novelty remains unproven; the prior project is unavailable. PyTorch installation failed due package-index DNS, so experiments use SciPy random-feature networks; one fully trainable pilot had inadequate convergence and is excluded from estimator evidence.

8. E009 shows the remainder proxy also fails cross-PDE transfer (direction reverses); stop tuning the same manufactured warning family. Prioritize a systematic literature/implementation audit and public benchmark/reference. If those cannot reveal an unaddressed, testable gap, write up the negative feasibility study and explicitly leave the contribution unresolved.

9. E010 literature update: audit the full assumptions and definitions of F?hrer & Rojas (arXiv:2507.06017v2) against our correction estimator; update novelty/gap matrix. Then provision a project-local Python/PyTorch environment if package access works and run a predeclared PINNacle subset (at least one nonlinear case and one baseline) with an estimator comparison. If dependencies/network remain unavailable, record benchmark execution as blocked rather than substituting synthetic claims.
