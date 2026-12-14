"""Independent consistency checks for E028's locked Burgers2D holdout artifacts."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))

def main():
    analysis = load("pinnacle_burgers2d_periodic_holdout.json")
    training = load("pinnacle_burgers2d_periodic_training_holdout.json")
    seeds = list(range(142, 152))
    assert analysis["seeds"] == seeds
    trained = {r["seed"]: r for r in training["records"]}
    assert sorted(trained) == seeds
    for seed in seeds:
        ck = ROOT / "benchmark" / "PINNacle" / trained[seed]["checkpoint"]
        digest = hashlib.sha256(ck.read_bytes()).hexdigest()
        assert digest == trained[seed]["checkpoint_sha256"] == analysis["checkpoint_hashes"][str(seed)]
    with (RESULTS / "pinnacle_burgers2d_periodic_holdout.csv").open(newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    rows = analysis["records"]
    assert len(rows) == len(csv_rows) == 120
    assert {(r["seed"], r["coverage"], r["method"]) for r in rows} == {
        (int(r["seed"]), float(r["coverage"]), r["method"]) for r in csv_rows
    }
    for row in rows:
        match = next(r for r in csv_rows if int(r["seed"]) == row["seed"] and float(r["coverage"]) == row["coverage"] and r["method"] == row["method"])
        assert np.isclose(float(match["accepted_rmse_ratio_full"]), row["accepted_rmse_ratio_full"], rtol=1e-12)
    comparisons = []
    for summary in analysis["summaries"]:
        cov = summary["coverage"]
        group = [r for r in rows if r["coverage"] == cov]
        for baseline in ("residual", "zero_constraint"):
            paired = np.array([
                next(r["accepted_rmse_ratio_full"] for r in group if r["seed"] == s and r["method"] == "boundary_aware")
                - next(r["accepted_rmse_ratio_full"] for r in group if r["seed"] == s and r["method"] == baseline)
                for s in seeds
            ])
            p = float(wilcoxon(paired, alternative="less", method="exact").pvalue)
            stored = summary["boundary_aware_minus_" + baseline]
            assert np.isclose(p, stored["exact_one_sided_wilcoxon_p"])
            assert np.isclose(paired.mean(), stored["mean_paired_difference"])
            comparisons.append((cov, baseline, p))
    order = sorted(range(len(comparisons)), key=lambda i: comparisons[i][2])
    adjusted = {}; running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(order) - rank) * comparisons[i][2]))
        adjusted[i] = running
    for i, (cov, baseline, _) in enumerate(comparisons):
        stored = next(s for s in analysis["summaries"] if s["coverage"] == cov)["boundary_aware_minus_" + baseline]
        assert np.isclose(adjusted[i], stored["holm_adjusted_p"])
    assert all(r["boundary_aware_minus_" + b]["holm_adjusted_p"] < .05
               for r in analysis["summaries"] for b in ("residual", "zero_constraint"))
    costs = analysis["evaluation_costs"]
    assert len(costs["per_seed"]) == 10
    measured_ratio = np.mean([r["boundary_aware_total_seconds"] / r["residual_score_seconds"] for r in costs["per_seed"]])
    assert np.isclose(measured_ratio, costs["mean_boundary_aware_to_residual_ratio"])
    invalid = load("pinnacle_burgers2d_pilot.json")
    assert invalid["experiment"].startswith("E026 INVALIDATED") and "INVALID" in invalid["validity"]
    print("E028 PASS: 10 checkpoint hashes, 120 CSV/JSON records, exact paired tests, Holm correction, and E026 invalidation label verified.")

if __name__ == "__main__":
    main()
