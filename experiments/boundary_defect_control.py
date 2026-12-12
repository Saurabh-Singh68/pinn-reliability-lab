"""Manufactured 1-D Poisson control for boundary-aware defect estimates.

This is a numerical sanity check, not a trained-PINN experiment.  It tests
whether the boundary data must be included when reconstructing a known error.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a, b = rankdata(x), rankdata(y)
    return float(np.corrcoef(a, b)[0, 1])


def topk_recall(score: np.ndarray, truth: np.ndarray, fraction: float = 0.1) -> float:
    k = max(1, int(np.ceil(fraction * len(truth))))
    pred = np.argpartition(score, -k)[-k:]
    actual = np.argpartition(truth, -k)[-k:]
    return float(len(set(pred.tolist()) & set(actual.tolist())) / k)


def solve_defect(residual: np.ndarray, left: float, right: float, h: float) -> np.ndarray:
    """Solve -v''=residual on interior nodes with specified endpoint values."""
    n = len(residual) - 1
    mat = np.diag(np.full(n - 1, 2.0)) + np.diag(np.full(n - 2, -1.0), 1) + np.diag(np.full(n - 2, -1.0), -1)
    rhs = residual[1:-1] * h * h
    rhs[0] += left
    rhs[-1] += right
    return np.r_[left, np.linalg.solve(mat, rhs), right]


def main() -> None:
    n = 400
    x = np.linspace(0.0, 1.0, n + 1)
    h = x[1] - x[0]
    rows: list[dict[str, float | int]] = []
    seed_scores: dict[int, dict[str, float]] = {}
    for seed in range(50):
        rng = np.random.default_rng(seed)
        # Smooth error field: boundary mismatch plus random interior modes.
        coeff = rng.normal(0.0, 0.025, size=8) / np.arange(1, 9)
        e = (1 - x) * rng.normal(0, 0.04) + x * rng.normal(0, 0.04)
        for j, c in enumerate(coeff, 1):
            e += c * np.sin(j * np.pi * x)
        # Finite-difference residual for -e''; perturb it with mild observation noise.
        r = np.zeros_like(e)
        r[1:-1] = -(e[2:] - 2 * e[1:-1] + e[:-2]) / h**2
        noise_sd = 0.015 * max(float(np.std(r[1:-1])), 1e-9)
        r[1:-1] += rng.normal(0.0, noise_sd, size=n - 1)
        truth = np.abs(e)
        raw = np.abs(r)
        residual_only = np.abs(solve_defect(r, 0.0, 0.0, h))
        boundary_aware = np.abs(solve_defect(r, float(e[0]), float(e[-1]), h))
        for method, score in (("raw_residual", raw), ("residual_only_defect", residual_only), ("boundary_aware_defect", boundary_aware)):
            rows.append({"seed": seed, "method": method, "spearman": spearman(score[1:-1], truth[1:-1]), "top10_recall": topk_recall(score[1:-1], truth[1:-1]), "mae_map": float(np.mean(np.abs(score - truth)))})
        seed_scores[seed] = {"raw_residual": spearman(raw[1:-1], truth[1:-1]), "residual_only_defect": spearman(residual_only[1:-1], truth[1:-1]), "boundary_aware_defect": spearman(boundary_aware[1:-1], truth[1:-1])}

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "boundary_defect_control.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {}
    for method in ("raw_residual", "residual_only_defect", "boundary_aware_defect"):
        these = [r for r in rows if r["method"] == method]
        summary[method] = {metric: {"mean": float(np.mean([r[metric] for r in these])), "sd": float(np.std([r[metric] for r in these], ddof=1))} for metric in ("spearman", "top10_recall", "mae_map")}
    pairs = [(seed_scores[s]["boundary_aware_defect"], seed_scores[s]["residual_only_defect"]) for s in seed_scores]
    stat = wilcoxon([a for a, _ in pairs], [b for _, b in pairs], alternative="greater", method="auto")
    summary["paired_test_boundary_vs_residual_only_spearman"] = {"test": "Wilcoxon signed-rank, one-sided", "statistic": float(stat.statistic), "p_value": float(stat.pvalue), "n_seeds": len(pairs)}
    summary["design"] = {"seeds": 50, "grid_points": n + 1, "noise_sd": "1.5% of residual SD", "scope": "manufactured linear Poisson sanity control; not PINN training or nonlinear validation"}
    (OUT / "boundary_defect_control.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
