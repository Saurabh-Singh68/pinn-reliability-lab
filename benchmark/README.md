# Public benchmark integration

External benchmark: [PINNacle](https://github.com/i207M/PINNacle), NeurIPS 2024 benchmark repository. The exact checkout used for the pilot is recorded in `configs/experiments.json`. Source checkout and project-local Python 3.9 environment are intentionally ignored by the parent Git repository; recreate with the commands below.

The repository pins Python 3.9-era packages in `benchmark/PINNacle/requirements.txt`, so use the local runtime manager (installed under `benchmark/tooling`) and `benchmark/.venv`. Set `DDEBACKEND=pytorch`, `MPLCONFIGDIR=benchmark/mpl-config`, and `PYTHONUTF8=1` before running on Windows. The last setting is needed because the bundled reference text contains UTF-8 comment bytes.

`E011` is a **smoke pilot only**: official PINNacle Burgers1D model/data/runner, one seed, 100 Adam iterations, 20x2 tanh network. It is not a reproduced benchmark result. Official paper settings use a far longer training budget and the full benchmark; this run only validates the environment and reference-data path. No method comparison, statistical inference, or research conclusion is drawn. Machine-readable extraction is in `results/pinnacle_burgers_smoke.*`.

The experiment-specific case list is derived from the unchanged official runner by replacing only its PDE list with `[Burgers1D]`; the generated copy is ignored with the external checkout. The command/config and source commit are in `configs/experiments.json`.


## Recreate the local environment

From the project root, in PowerShell, run `./benchmark/setup_pinnacle.ps1`. It clones/checks out the recorded commit, provisions the locked local Python 3.9 environment, and regenerates the case-limited runner. If Windows blocks uv's minor-version link creation, the setup script checks whether the explicit managed interpreter was extracted before proceeding.

```powershell
git clone --depth 1 https://github.com/i207M/PINNacle.git benchmark/PINNacle
git -C benchmark/PINNacle checkout 6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf
python -m pip install --target benchmark/tooling uv
$env:UV_CACHE_DIR=(Join-Path (Get-Location) 'benchmark/uv-cache')
& .\benchmark\tooling\bin\uv.exe python install 3.9 --install-dir benchmark/python --no-bin
& .\benchmark\tooling\bin\uv.exe venv benchmark/.venv --python benchmark/python/cpython-3.9.25-windows-x86_64-none/python.exe
& .\benchmark\tooling\bin\uv.exe pip install --python benchmark/.venv/Scripts/python.exe -r benchmark/PINNacle/requirements.txt
python benchmark/prepare_pinnacle_runner.py
```

`requirements-lock-py39.txt` records the exact installed transitive versions for this Windows/Python 3.9.25 run. The case-limited runner generator asserts that it found the original PDE-list block before modifying it.

## E013 research evaluation

The public trajectory pilot now has separate model seeds 41-55 (development) and 56-70 (holdout). Train each seed with the same case-limited runner, then run the analysis script from the PINNacle checkout so its relative reference paths resolve:

```powershell
$env:DDEBACKEND='pytorch'
$env:MPLCONFIGDIR=(Join-Path (Get-Location) '..\mpl-config')
$env:PYTHONUTF8='1'
foreach ($seed in 41..70) {
  ..\.venv\Scripts\python.exe benchmark_burgers_smoke.py --device cpu --seed $seed --iter 1000 --log-every 1000 --plot-every 2000 --hidden-layers 20*2 --name "research_1000_seed$seed"
}
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_burgers_maps.py --seeds 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 --output pinnacle_burgers_maps_development
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_burgers_maps.py --seeds 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 --output pinnacle_burgers_maps_holdout
```

`requirements-lock-py39.txt` captures the installed transitive versions from the local benchmark environment; the cloned repository is pinned by commit in `configs/experiments.json`. On a clean setup, recreate Python 3.9 locally with `uv`, install `benchmark/PINNacle/requirements.txt` (or the lock file), and keep all caches under `benchmark/`. The generated case-limited runner changes only `pde_list` in the official script. Training outputs/checkpoints remain local and ignored; their SHA-256 hashes are included in the tracked result CSVs so recreated checkpoints can be compared.

E013 initially inspected seeds 41?43 as an exploratory pilot; these were later included in the development pool 41?55. The independent holdout is seeds 56?70. E014 reuses these holdout checkpoints to assess correction-grid sensitivity; it does not train additional models.

## E015-E016 reproduction commands

All commands below run from `benchmark/PINNacle` in PowerShell. The generated Poisson1D runner removes only PINNacle's 2D Delaunay tester/plot callbacks, which error on a one-dimensional input; it retains the benchmark PDE, network, losses, data sampler, Adam optimizer and 1,000-step training budget.

```powershell
$env:DDEBACKEND='pytorch'
$env:MPLCONFIGDIR=(Join-Path (Get-Location) '..\mpl-config')
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
foreach ($seed in 81..95) {
  ..\.venv\Scripts\python.exe benchmark_poisson1d.py --device cpu --seed $seed --iter 1000 --log-every 1000 --plot-every 2000 --hidden-layers 20*2 --name "research_poisson_1000_seed$seed"
}
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_poisson1d.py --seeds 81 82 83 84 85 86 87 88 --split development
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_poisson1d.py --seeds 89 90 91 92 93 94 95 --split holdout
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_architecture_pilot.py
```

The first two analysis calls use disjoint development/holdout seeds. The E015 analyzer expects its separately trained seed-71 default-width/depth checkpoint. These are short-budget experiments; neither is a full PINNacle reproduction.

## E018 fresh-seed mesh check

From `benchmark/PINNacle`, after training seeds 72, 73, and 74 with the E015 command/architecture, reproduce the paired correction-grid check and plot:

```powershell
$env:DDEBACKEND='pytorch'
$env:MPLCONFIGDIR=(Join-Path (Get-Location) '..\mpl-config')
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_architecture_grid_holdout.py --seeds 72 73 74
```

The 2x2 correction-grid setting was selected using seed 71; seeds 72-74 are fresh descriptive checks, not a large-sample validation. CSV/JSON include checkpoint hashes, and the script emits the comparison figure.

## E021-E024 reproduction commands

From the project root, with PINNacle's project-local Python 3.9 environment, the closest-paper heat check is:

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
Push-Location benchmark/PINNacle
..\.venv\Scripts\python.exe ..\..\experiments\reproduce_fdm_paper_heat.py --seeds 901 902 903 --steps 1000 --train-n 1024 --grids 16 32 64
..\.venv\Scripts\python.exe ..\..\experiments\validate_fdm_paper_heat.py
Pop-Location
```

The E022 selective-risk, E023 trajectory-conformal, and E024 regularized-conformal analysis scripts run from `benchmark/PINNacle` with `DDEBACKEND=pytorch`, single-thread BLAS and `PYTHONUTF8=1`. E024's new evaluation checkpoints (seeds 96–110) are recreated by the E018 training command with `--name "research_1000_seed$seed"`, then the E024 analysis and validator. E024 uses development 41–55 to choose the score floor, calibration 56–70, and never uses 96–110 until final evaluation.

E025 fresh-seed selective-risk replication used seeds 111–125 trained with the E018 command (same 20x2, 1,000-step settings). Run `experiments/analyze_pinnacle_fresh_selective_abstention.py` from `benchmark/PINNacle`, then verify via `experiments/validate_pinnacle_fresh_selective_abstention.py`. Its fixed coverage fractions and score rules are identical to E022; no cutoffs were tuned on the new models.


## E026-E028: Burgers2D periodic-reference study

PINNacle supplies the Burgers2D COMSOL trajectory and initial-condition files under `PINNacle/ref/` (`burgers2d_0.dat`, `burgers2d_init_u_0.dat`, `burgers2d_init_v_0.dat`). The raw reference is an unstructured space-time point cloud; E027/E028 linearly interpolate each time slice and the initial condition to a periodic 32x32 grid. This grid/interpolation is part of the evaluation protocol, not the training data.

E026 is invalid and retained only as a failure record: its soft-periodic model was scored by an exact-periodic solver. E027/E028 replace this with Fourier-feature input coordinates that enforce exact periodic outputs. The reduced training budget (500 Adam iterations, 2048 domain, 256 boundary, 256 initial points) is a feasibility setting, not PINNacle's full benchmark budget.

From `benchmark/PINNacle`, with the environment variables used above, reproduce the E027 development models and E028 test models/evaluation as follows:

```powershell
..\.venv\Scripts\python.exe ..\..\experiments\train_burgers2d_periodic_pilot.py
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_burgers2d_periodic_pilot.py
..\.venv\Scripts\python.exe ..\..\experiments\train_burgers2d_periodic_holdout.py
..\.venv\Scripts\python.exe ..\..\experiments\analyze_pinnacle_burgers2d_periodic_holdout.py
..\.venv\Scripts\python.exe ..\..\experiments\validate_burgers2d_periodic_holdout.py
```

Training scripts save checkpoints under `PINNacle/runs/` and record SHA-256 hashes and training diagnostics in root `results/`. The validator checks the holdout hashes, CSV/JSON consistency, and inferential calculations. Do not use E026 metrics.
