# PINN Reliability Lab

A lightweight research toolkit for estimating and evaluating spatial error scores from physics-informed neural network (PINN) outputs. It provides a clearly scoped 1D Poisson defect solver that includes soft-boundary mismatch, reusable offline ranking/selective-risk metrics, command-line tools, deterministic examples, and benchmark scripts/results.

**Status: alpha research software.** The toolkit evaluates score maps against known error fields. It does not produce calibrated probabilities, certify a PINN, guarantee safety, or choose a production action. The current benchmark evidence is promising but narrow and not compute matched.

## Quick start

Requires Python 3.10 or later. The core evaluator uses NumPy and SciPy; the optional PINNacle benchmark workflow has additional PyTorch/DeepXDE dependencies.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
python examples/create_demo_data.py
pinn-reliability estimate-poisson --input examples/poisson_residual_demo.npz --output examples/poisson_estimates_demo.npz
pinn-reliability evaluate --input examples/demo_scores.npz --output examples/demo_report.json
python -m unittest discover -s tests -v
```

The demonstration data are synthetic and exist only to show the input format and report. They are not experimental evidence. If you do not install the console command, replace `pinn-reliability` with `python -m pinn_reliability` in either example.

## Estimate a 1D Poisson defect field

The package includes a working numerical estimator for the specific error equation `-e'' = r` on a uniform 1D grid with Dirichlet endpoint error. Supply residual samples and the known endpoint mismatch; it returns a signed correction and its magnitude. The residual sign convention and assumptions are documented in the API. This method does not support arbitrary coefficients, nonuniform grids, nonlinear PDEs, or provide a certified bound.

```python
import numpy as np
from pinn_reliability import solve_1d_poisson_defect

x = np.linspace(0.0, 1.0, 401)
residual = np.zeros_like(x)  # replace with f - L(u_PINN) for your operator
boundary_error = (0.02, -0.01)  # true boundary value minus PINN boundary value
signed_error_estimate = solve_1d_poisson_defect(x, residual, boundary_error)
score_map = np.abs(signed_error_estimate)
```

The same solver is available from the CLI. Its NPZ input must contain `x` (shared 1D grid), `residual` (shape `(nodes,)` or `(cases, nodes)`), and `boundary_error` (shape `(2,)` or `(cases, 2)`). Optional `case_ids` are allowed. The output NPZ contains `signed_correction` and `score__boundary_aware_defect`. See [the full input schema](docs/INPUT_FORMAT.md).

## Use your own field data

Save an NPZ file with an absolute error array and one or more nonnegative score arrays. The first axis represents independent cases (for example, trained seeds); remaining dimensions are spatial cells and are flattened for per-field metrics. Keep all arrays the same shape.

```python
import numpy as np
np.savez_compressed(
    "my_fields.npz",
    case_ids=np.array(["seed-1", "seed-2"]),
    error=np.abs(reference - prediction),          # shape: (cases, ...grid...)
    score__residual=np.abs(pde_residual),          # same shape
    score__my_estimator=np.abs(my_error_score),    # same shape
)
```

Then run:

```bash
pinn-reliability evaluate \
  --input my_fields.npz \
  --output my_report.json \
  --coverages 0.9,0.75,0.5 \
  --baseline residual \
  --bootstrap-samples 5000 \
  --random-seed 123
```

The JSON report includes per-case Spearman rank correlation, top-error-region recall, retained RMSE after rejecting the highest-score cells, paired bootstrap intervals, exact Wilcoxon tests, and Holm-adjusted comparisons against the selected baseline. Statistical resampling uses independent cases, not spatial cells. With fewer than two cases, comparisons remain descriptive and confidence intervals are omitted.

`error` is required only for retrospective evaluation. Never expose reference errors to a live scoring or action-selection policy. Scores are rankings, not calibrated risk probabilities. Tied scores are handled deterministically.

## What the current experiments show

The strongest result is E028: a fresh ten-seed evaluation on PINNacle Burgers2D found that boundary-aware defect scores reduced accepted-cell RMSE versus residual-only and zero-initial-mismatch score baselines at 90%, 75%, and 50% fixed coverage. All six paired comparisons survived Holm correction. The evaluator took about 4.16× the residual-only score time in single-run host measurements, so this is not a compute-matched result. Models used 500 training steps and a coarse 32×32 interpolated reference grid. The result supports further investigation, not a broad generalization or safety claim.

An earlier soft-periodic Burgers2D pilot (E026) is invalid and explicitly quarantined because its defect solver omitted the learned periodic boundary mismatch. The corrected exact-periodic development/holdout protocol is E027/E028.

## Reproducibility and benchmark data

- Install/test the reusable evaluator with `python -m pip install -e .` and `python -m unittest discover -s tests -v`.
- Run CI locally with the same commands; GitHub Actions checks Python 3.10–3.12.
- PINNacle training/evaluation instructions and reduced-budget caveats are in [benchmark/README.md](benchmark/README.md). The external checkout is excluded from Git; setup instructions describe how to obtain it.
- Experiment protocols and negative results: [EXPERIMENTS.md](EXPERIMENTS.md).
- Results and limitations: [RESULTS.md](RESULTS.md) and [PROJECT_STATUS.md](PROJECT_STATUS.md).
- Prior work and the still-incomplete targeted review: [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md).
- Reproducible settings: [configs/experiments.json](configs/experiments.json).

## Repository map

- `pinn_reliability/`: installable Poisson defect solver, score-map metrics, and CLI
- `docs/`: input schema and research README archive
- `experiments/`: controlled studies, PINNacle runners, and independent artifact validators
- `tests/`: numerical and package tests
- `results/`: tracked CSV, JSON, and SVG experiment artifacts
- `benchmark/`: environment/setup instructions; upstream PINNacle checkout is intentionally untracked
- `data/`: data provenance, interpolation, and split notes

## Project maturity and contribution

This project is a reproducible experimental toolkit, not a completed research contribution. The literature review is not yet systematic. Established work already covers finite-difference defect estimation, variational a posteriori PINN estimates, conformal PINN uncertainty, residual-informed neural-operator calibration, adaptive sampling, and cost accounting. The project has not established an incremental decision benefit under matched compute, delayed or selectively missing feedback, or unseen environments. See [NEXT_STEPS.md](NEXT_STEPS.md).

## License

No redistribution license has been selected yet. See [DISTRIBUTION_RIGHTS.md](DISTRIBUTION_RIGHTS.md); choose a license before accepting outside contributions or redistributing the code as a library. The upstream PINNacle benchmark has its own terms, which remain applicable to its files and outputs.
