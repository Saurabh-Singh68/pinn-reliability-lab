# Next steps

## Verified state

E001–E028 are documented. E026 was invalidated because a soft-periodic network was evaluated with exact-periodic closure; E027 fixed the boundary mismatch through Fourier features, and E028 evaluated ten fresh Burgers2D seeds. E028 supports a retrospective selective-localization signal on a second nonlinear PDE, but defect scoring took 4.16x the residual-only wall time in single-run host timing. There is no compute-matched action benefit, novelty claim, or mission completion.

## Ordered work remaining

1. **Recover and audit the earlier FDM-PINN source** inside the PINN research directory. Compare its equations, assumptions, and code path against the current defect operator; document any missing source material explicitly.
2. **Reproduce the closest published FDM baseline at matched work** on its linear benchmark: direct FDM error, residual-driven defect map, and semigroup/certified bound. E021 is an independent reduced implementation check, not a reproduction of the released source.
3. **Design a compute-matched second-case experiment** using new seeds and a predeclared total operator/derivative evaluation budget. Include residual-only, direct-FDM error estimate, boundary-aware defect, and an established posteriori/certification baseline. Count both score generation and policy/refinement actions; report wall time separately.
4. **Test an actual decision protocol** (for example local refinement or abstention) with task-specific reward/error and action costs. Simulate delayed labels and missing-not-at-random feedback with a locked mechanism, plus an unseen coefficient regime. Use no reference values for score tuning.
5. **Complete the systematic literature review.** Search bibliographic databases and preprint repositories with recorded date, exact query, export counts, duplicate removal, inclusion/exclusion rules, screened full text/code, and a coverage map across a posteriori error, calibration, residual-adaptive sampling, safe/goal-oriented decisions, and distribution shift. The current review is targeted and non-systematic.
6. Revisit the candidate gap only after these studies. If costs erase the selective-risk gain or prior methods cover the proposed mechanism, report a negative result and close/reframe the candidate.

## Literature follow-up (2026-12-14)

Targeted screening confirms strong neighboring work in VPINN a posteriori estimation, PINN ODE certification, local PINN conformal calibration, residual-aware neural-operator conformal prediction, recovery/goal-oriented error maps, and operator-budget adaptive sampling. Full systematic database search, deduplication, and screening remain open.
