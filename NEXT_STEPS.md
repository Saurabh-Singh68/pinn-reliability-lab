# Project roadmap

## Current state (2026-12-14)

The repository is now organized as a GitHub-ready alpha software project with an installable Python package, a CLI, a reproducible synthetic demo, tests, a wheel build, GitHub Actions CI, and benchmark/research documentation. The supported estimator is deliberately narrow: 1D constant-coefficient Poisson defect solve on a uniform grid with Dirichlet endpoint error. The generic evaluator scores offline error maps; it does not make live risk decisions.

## Before sharing publicly

1. Choose a project license. There is intentionally no license yet; do not imply redistribution rights until the owner selects one and checks upstream data/code terms.
2. Optionally create a GitHub repository and push after review. No remote is configured and no code has been published.
3. Validate CI on GitHub Actions after the first push; local equivalents pass.

## Product roadmap

1. Add a user guide showing how to calculate a PINN residual and boundary mismatch for the supported Poisson operator, with sign checks against a manufactured solution.
2. Add one supported end-to-end adapter for a popular PINN framework only after validating its derivative and boundary semantics; keep the numerical core framework-independent.
3. Expand to another PDE only with a tested discrete operator, boundary/initial mismatch handling, convergence checks, and explicit assumptions. Do not advertise a generic nonlinear-PDE estimator.
4. Preserve the research artifact trail and limitations. E028 is a reduced-budget second-PDE selective-risk result with about 4.16x residual-only scoring time; it is not compute matched and does not establish safety or novelty.
