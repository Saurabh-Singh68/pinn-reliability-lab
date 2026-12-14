# Research discovery report: PINNs

**Date:** 2026-12-12  
**Status:** Initial discovery plus two controlled experiments, including a nonlinear random-feature PINN. Deep-network and benchmark validation remain outstanding.

## 1. What currently limits PINNs?

The literature describes interacting limitations rather than one universal bottleneck:

- **Optimization and conditioning:** PDE, boundary, initial, and data losses can have sharply different gradient scales and convergence rates. Stiff operators and high frequencies create difficult gradient-flow dynamics.
- **Representation and spectral bias:** Standard networks learn low-frequency components more readily; boundary layers, shocks, singularities, and multiscale solutions can require specialized representations or localized models.
- **Sampling and empirical residuals:** Finite collocation points can miss localized error. Residual-driven selection can also spend additional operator evaluations and can overfit/alias the candidate pool.
- **Causality and propagation:** For evolution equations, global residual minimization can fit later times before initial information has propagated, allowing trivial or spurious solution branches.
- **Reliability and error estimation:** Low training loss or low sampled PDE residual does not universally imply a small solution error. The loss-to-error relationship depends on PDE stability, well-posedness, constraints, sampling, and optimization.
- **Computational comparison:** Iteration counts alone are not a fair efficiency measure when methods differ in residual calls, derivative order, sampling maintenance, wall time, memory, and hardware utilization.

## 2. Which limitations are extensively studied?

Gradient imbalance and NTK pathologies; residual-adaptive sampling; causal/time-marching methods; domain decomposition (XPINN/FBPINN and related methods); Fourier/multiscale representations; adaptive loss weighting; theoretical error bounds for selected PDE classes; and broad benchmark comparisons. PINNacle already provides 20+ PDEs and about 10 representative variants. A generic new sampler, loss-weighting rule, optimizer, or AD-vs-FDM speed comparison is a weak starting claim.

## 3. Which limitations have unresolved questions?

Uncertainty remains about when an estimator or sampler is trustworthy outside its assumptions, how soft boundary/initial penalties and nonlinear operators affect localized error maps, how conditioning predicts error-estimator failure, and whether an apparent accuracy gain persists after all operator/derivative/sampling-maintenance costs are charged. These are research questions, not established gaps.

Recent close work significantly narrows the opportunity. A September 2026 paper provides an operator-budget protocol for adaptive sampling. A March 2026 preprint estimates pointwise errors with an FDM defect equation for hard-constrained linear PDEs and explicitly leaves soft constraints/nonlinear/high-dimensional transfer open. A December 8, 2026 Allen–Cahn paper constructs an exact low-loss wrong solution and a loss-to-error amplification result for one datum/architecture. A 2026 DWR preprint uses goal-oriented estimates to guide sampling. The remaining scope must be more than adding another PDE to a benchmark.

## 4–6. Five promising directions and closest work

The scored comparison is in [CANDIDATE_PROBLEMS.md](CANDIDATE_PROBLEMS.md); detailed paper notes are in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md). Briefly:

1. **Localized error estimation for soft-constrained nonlinear PINNs** — closest: Krasowski et al. (2026), Zeinhofer et al. (2025), De Ryck et al. (2024), Ouled Said (2026). Most promising but not yet novel.
2. **Trustworthiness of adaptive sampling under low-loss failures** — closest: RAD/RAR-D, R3, Florido et al. (2024), PINNacle, operator-budget evaluation (2026). Important, but highly crowded.
3. **Early warning for propagation/collapse failures** — closest: R3, causal PINNs, NTK/gradient diagnostics, pseudo-time stepping (2026). Could matter if warning transfers across changed PDE regimes; signal/intervention space is crowded.
4. **Fixed-budget allocation by local solution complexity** — closest: RAD/RAR-D, FBOAL, PINNacle, operator-budget study, goal-oriented DWR sampling. Generic version is already covered.
5. **Adaptive optimization/loss balancing for stiff PDEs** — closest: gradient annealing, NTK, SA-PINNs, causal weighting, momentum and pseudo-time methods. This is the most saturated direction.

The older FDM-for-derivatives direction is assessed separately in the candidate comparison: low novelty potential and no presumption it will be revived.

## 7. Most promising provisional gap

Localized error estimation for **soft-constrained nonlinear PINNs**, with explicit treatment of boundary/initial mismatch and a quantified linearization/conditioning failure criterion. The direct 2026 FDM estimator is restricted to hard-constrained linear PDEs; theoretical PINN error estimates exist for several linear/variational settings, so the gap is not “PINNs lack error bounds.”

This lead could be rejected after reviewing nonlinear a posteriori error estimation and the previous project. A simple extension may be too incremental. A meaningful result would need to establish when the localized map is accurate, when it fails, and whether using it improves accuracy per complete operator-cost budget.

## 8–9. Candidate research statement and hypotheses

See [RESEARCH_STATEMENT.md](RESEARCH_STATEMENT.md). The candidate question is whether a boundary-mismatch-aware, locally linearized error correction can estimate spatial solution error more accurately than residual magnitude on soft-constrained nonlinear PDEs at matched operator cost, while detecting when conditioning invalidates the estimate.

The five falsifiable hypotheses cover: reproduction on known linear cases; boundary-localized estimator bias from omitted mismatch; improved error ranking in moderate nonlinear regimes; a measurable failure boundary as conditioning/remainder grows; and improved refinement utility per operator evaluation. They are provisional, not results.

## 10. Feasibility and limits

- **Hardware:** 1D problems and small 2D linear cases should fit the stated single RTX 3050 6 GB / 16 GB RAM setup; finite-difference correction solves can use CPU sparse solvers. Nonlinear 2D or large PINNacle cases may exceed practical time/memory budgets and are not assumed feasible.
- **Benchmarks:** analytic Poisson/heat controls, Burgers and Allen–Cahn for nonlinear/stiff failures, and selected PINNacle tasks. Use analytical solutions where possible and independently converged numerical references otherwise.
- **Comparators:** raw residual magnitude; published FDM defect estimator where assumptions match; residual-based adaptive refinement; a global or certified error bound where applicable; uniform refinement; and reference-solution error only as evaluation oracle.
- **Measures:** local absolute-error map L2/relative error, Spearman rank correlation, top-k error-region coverage, uncertainty calibration/false reassurance, accuracy after refinement, total residual/Jacobian/FDM operator calls, wall-clock, and peak memory.
- **Design:** repeated seeds and matched initializations; split model-selection and final evaluation PDEs/regimes; predefine tolerances and failure conditions; log all unsuccessful runs; include matched operator and matched wall-time views.
- **Main feasibility risk:** deriving a useful nonlinear defect equation with soft boundary mismatch and a meaningful reliability criterion may be harder than the hardware. A local linearization may fail exactly when the estimator is needed. This risk must be investigated mathematically before implementation.

## Stage gate and next action

Stage 1 remains incomplete: the designated folder still contains no prior FDM-PINN files. E001 validates only the boundary term in a linear manufactured defect equation. E002 tests one nonlinear stationary Burgers equation with a SciPy random-feature PINN: boundary-aware local-linearized error maps ranked pointwise error better than residual-only local corrections across three boundary penalties and 30 seeds. This is a useful controlled signal but does not establish novelty or generalization; the estimator is closely related to classical defect correction, and weak-penalty solution quality remains variable. See [EXPERIMENTS.md](EXPERIMENTS.md) and [RESULTS.md](RESULTS.md). Next investigate the nonlinear remainder and false reassurance, test other regimes/equations, and audit the prior project when available.

### Updated after E001–E006

The project now includes manufactured Poisson controls, Burgers parameter and solution-shape sweeps, and an Allen–Cahn stress test with separate seed-range replication. Burgers error-location ranking persisted on a multi-frequency solution, but error magnitudes were overestimated by several-fold. In Allen–Cahn, the correction understated global error by at least 2x in most converged penalty-1 runs across both seed ranges, while ranking advantages varied. These are narrow reliability findings from fixed random-feature networks, not a novel contribution or benchmark validation. Recent literature already covers nonlinear VPINN a posteriori estimators, PINN certification, adaptive error estimators, and Allen–Cahn low-loss/high-error failures. The broad novelty claim is weak; the next test must show a computable warning criterion that adds information beyond existing loss/residual checks and generalizes to different architectures and equations. See [EXPERIMENTS.md](EXPERIMENTS.md) and [RESULTS.md](RESULTS.md).

### E006 condition-warning update

A raw condition-number threshold selected only on development data (`cond(L_hat)<296497.74`) caught 46/48 false-reassurance cases across two held-out seed ranges (exact sensitivity CI [0.857, 0.995]) with 0/11 false alarms (specificity CI [0.715, 1.00]). Training-residual thresholding was weaker on these holdouts. This is a promising within-setup warning signal, but raw condition is grid/operator dependent, the negative class is small, and conditioning is a classical numerical warning. The next experiment tests normalization and transport to different grids and PDE settings; no novelty claim is justified yet.

E007 tested grid transfer. The raw threshold's holdout sensitivity/specificity changed from 1.00/0.00 at 101 evaluation points to 0.125/1.00 at 801 points. A development-selected `h^2 * cond(L_hat)` statistic preserved 46/48 sensitivity and 11/11 specificity on the two seed holdouts at all four tested grid sizes. This suggests a mesh-normalized condition-aware abstention rule may be worth testing. The result remains restricted to one Allen–Cahn operator, one random-feature architecture, one boundary penalty, and small negative-class counts; it is not a novel contribution until it survives cross-operator/architecture tests and comparison with established conditioning bounds.

E008 then applied the locked Allen–Cahn threshold to Burgers. It flagged every case, including all 176 development non-events and all 180 holdout cases; the holdout had no false-reassurance positives. Thus the h² scaling corrected grid dependence only within Allen–Cahn and did not transfer across PDE operators. A general condition-aware warning is not supported. Any continuation must derive operator-aware normalization and test it on further unseen PDEs, or pivot to documenting estimator non-transfer as a benchmark study.



### Public trajectory update (E011?E013)

A project-local Python 3.9/PyTorch environment enabled a restricted PINNacle Burgers1D run against its bundled COMSOL 6.0 reference trajectory. With a reduced 20x2 tanh network and only 1,000 Adam steps (5% of the default budget), the estimator comparison used 15 development seeds and 15 untouched seed holdouts. On holdout, a boundary-aware FDM solve of the local nonlinear defect equation achieved mean Spearman 0.930 (SD 0.016) against interior pointwise absolute error, versus 0.674 raw residual and 0.575 zero-boundary correction. Paired seed-level gains were +0.256 and +0.355, bootstrap 95% CIs [0.236,0.275] and [0.326,0.383], exact one-sided Wilcoxon p=3.05e-5 with Holm-adjusted p=6.10e-5. The correction norm was about 1.48x the actual error norm, so magnitude calibration failed. This is promising external-reference evidence for ranking only; one PDE, a coarse 11-time-level correction grid, reduced architecture/budget, and no adaptive decision utility prevent a general or novelty claim. Details: [EXPERIMENTS.md](EXPERIMENTS.md), [RESULTS.md](RESULTS.md), and the JSON/CSV artifacts.


### Grid-refinement result (E014)

On the same 15 holdout PINNs, refining the FDM solve from dx=0.02/dt=0.1 to dx=0.01/dt=0.05 and dx=0.01/dt=0.025 increased boundary-aware Spearman from 0.930 to 0.947 and 0.956. The gain over both baselines remained positive across all seeds (Holm-adjusted p=1.83e-4 across six comparisons). But norm ratio increased from 1.48x to 1.53x/1.56x, while top-decile recall fell from 0.596 to 0.570/0.557. This is repeated-grid analysis on the same models, not new samples. It supports ranking robustness to the correction mesh and underscores unresolved calibration and decision utility.

### Default-architecture resolution check (E015-E018)

One 100x5 PINNacle Burgers checkpoint produced a 13,554x correction/error norm ratio on the 101x11 grid. Decomposition showed that a fixed 2x2 grid reduced it to 1.066x on that development model. The 2x2 setting was then checked on three fresh 100x5 seeds: coarse ratios 2.29, 711.65, and 4,048.87 fell to 1.32, 1.21, and 1.13, with Spearman and top-decile recall increasing for each seed. This is strong within-case mesh sensitivity but only three holdout seeds; the refined correction still overestimates magnitude by 13-32%, and a general mesh-selection rule is unproven. Each 1,000-step full-width model took 622-844 seconds on CPU, so multi-seed 20,000-step PINNacle reproduction is impractical here. The Poisson1D control (E016) is an expected linear positive control, not a novelty result. Close literature already covers PINN FDM defect maps, posteriori estimators/certification, spatially adaptive conformal calibration, and residual-guided FD mesh refinement. No defensible contribution or adaptive decision utility has been established.
