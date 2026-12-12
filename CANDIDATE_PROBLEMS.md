# Candidate research problems

Scores: 1 (low) to 10 (high). Novelty potential is the chance of finding a defensible gap after a complete review, not a novelty assertion. Hardware compatibility assumes a single RTX 3050 6 GB plus 16 GB RAM, with CPU sparse solves where appropriate.

| Candidate | Importance | Novelty potential | Feasibility | Measurability | Publication potential | Hardware fit | Closest work and assessment |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. Localized error estimation for soft-constrained, nonlinear PINNs | 9 | 7 | 7 | 9 | 7 | 8 | Closest: Krasowski et al. (2026) FDM defect equation for hard-constrained linear PDEs; Zeinhofer et al. (2025) linear-PDE error theory; Ouled Said (2026) exact Allen–Cahn low-loss error. The explicit soft/nonlinear limitations create a testable opening, but broader defect-correction theory may already cover it. |
| 2. Trustworthiness of adaptive sampling signals under low-loss wrong-solution failures | 9 | 5 | 8 | 9 | 6 | 9 | Closest: Wu et al. 2023 RAD/RAR-D; Daw et al. 2023 R3; Florido et al. 2024 fixed-evaluation guidance; Long & Fan 2026 operator-budget study; PINNacle 2024. Strong need, but direct saturation makes a new benchmark-only paper weak. |
| 3. Early warning of propagation/collapse failures before terminal error rises | 8 | 5 | 8 | 8 | 6 | 9 | Closest: NTK/gradient pathology work, R3, causal PINNs, “When PINNs Go Wrong” (2026), and low-loss Allen–Cahn theorem. Could be useful if a signal predicts failure out of distribution and at a pre-registered lead time; many existing diagnostics/interventions. |
| 4. Adaptive allocation of compute across local solution complexity at a matched total operator-call budget | 8 | 3 | 8 | 9 | 5 | 9 | Closest: RAD/RAR-D, FBOAL (Nguyen et al., ICCS 2023), PINNacle, operator-budget evaluation (2026), DWR goal-oriented sampling (2026). The generic formulation is already crowded. |
| 5. Adaptive loss weighting/optimizer for stiff or multiscale PINNs | 9 | 2 | 7 | 8 | 4 | 7 | Closest: gradient pathology/annealing, NTK, SA-PINN, causal weighting, momentum, pseudo-time stepping, PINNacle. Very saturated; incremental methods are difficult to position. |
| 6. Replace AD with finite-difference derivatives for PINN training | 5 | 1 | 9 | 9 | 2 | 10 | This matches prior FDM-PINN work, but the reported results were inconclusive and replacing AD is not itself novel. FDM is better considered as an estimator/reference component than the central contribution. |

## Score interpretation

- Candidate 1 scores high on significance because PINN training loss and sampled residual can mislead, and a spatial error map could support trust or local refinement. Novelty is only provisional: error estimation is mature and the nearest 2026 preprint already supplies a defect-equation FDM estimator for linear hard-constrained cases. A narrow extension to soft constraints/nonlinearity is measurable, but requires careful mathematical validity and may outgrow the hardware budget for 2D nonlinear systems.
- Candidate 2 has high practical importance and excellent small-GPU feasibility, but literature now includes thousands of adaptive-sampling runs, a fixed-budget signal comparison, a 20+ PDE PINN benchmark, and an operator-budget protocol. A contribution would need a new failure model or formal reliability property.
- Candidate 3 is experimentally tractable on 1D time-dependent PDEs and can use train-time diagnostics, but causal weighting/R3/pseudo-time and known propagation failures are close. Its novelty would depend on early prediction under changed equation coefficients, schedules, or numerical precision without using reference-solution leakage.
- Candidate 4 is easy to measure with operator calls, wall time, memory, and error, but directly overlaps several adaptive sampling and compute-budget papers. Most likely a useful replication, not a new contribution.
- Candidate 5 addresses a central failure mode but the remedy space is extensive (gradient balancing, NTK, trainable attention, momentum, causality, pseudo-time, decomposition). A new algorithm needs a strong theoretical or cross-regime advantage.
- Candidate 6 is feasible but directly continues the weakly supported earlier direction. The 2026 FDM defect-estimation paper shows a different, potentially valuable role for FDM; it does not make FDM-based differentiation novel.

## Provisional selection

Candidate 1 is the strongest current lead, conditional on full prior-project inspection and a broader search of nonlinear a posteriori error estimators. It could be abandoned if an equivalent method is found or if the required estimator has no reliable regime under soft constraints. No implementation is authorized by this discovery-stage selection.

