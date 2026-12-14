"""Offline metrics for spatial error indicators.

These routines evaluate a score against known errors. They do not predict error,
calibrate uncertainty, or provide a safety guarantee.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr, wilcoxon


def _as_cases(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        raise ValueError(f"{name} must contain at least one spatial cell")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    else:
        array = array.reshape(array.shape[0], -1)
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one spatial cell")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _top_indices(values: np.ndarray, count: int) -> np.ndarray:
    # Stable ordering makes tied scores deterministic and reproducible.
    return np.argsort(values, kind="stable")[-count:]


def ranking_metrics(error: np.ndarray, score: np.ndarray, top_fraction: float = 0.1) -> dict[str, float]:
    """Compare one nonnegative spatial score with absolute error.

    Args:
        error: Absolute error values for one field.
        score: Nonnegative predicted-risk values on the same grid.
        top_fraction: Fraction of highest-error cells used for recall.
    """
    e = _as_cases(error, "error").ravel()
    s = _as_cases(score, "score").ravel()
    if e.shape != s.shape:
        raise ValueError("error and score must have the same number of cells")
    if (e < 0).any() or (s < 0).any():
        raise ValueError("error and score must be nonnegative magnitudes")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    if np.ptp(e) == 0 or np.ptp(s) == 0:
        rho = float("nan")
    else:
        rho = float(spearmanr(e, s).statistic)
    count = max(1, int(np.ceil(top_fraction * e.size)))
    actual = set(_top_indices(e, count).tolist())
    predicted = set(_top_indices(s, count).tolist())
    return {
        "spearman": rho if np.isfinite(rho) else None,
        "top_error_recall": len(actual & predicted) / count,
        "top_fraction": float(top_fraction),
        "n_cells": int(e.size),
    }


def selective_risk(
    error: np.ndarray,
    score: np.ndarray,
    coverages: Iterable[float] = (0.9, 0.75, 0.5),
) -> list[dict]:
    """Measure retained-field error after abstaining on highest-score cells.

    This is a retrospective metric: the ``error`` array is required for scoring
    and must never be supplied to a live selection policy.
    """
    e = _as_cases(error, "error").ravel()
    s = _as_cases(score, "score").ravel()
    if e.shape != s.shape:
        raise ValueError("error and score must have the same number of cells")
    if (e < 0).any() or (s < 0).any():
        raise ValueError("error and score must be nonnegative magnitudes")
    full_rmse = float(np.sqrt(np.mean(e**2)))
    rows = []
    for coverage in coverages:
        coverage = float(coverage)
        if not 0 < coverage <= 1:
            raise ValueError("each coverage must be in (0, 1]")
        rejected_count = round((1.0 - coverage) * e.size)
        rejected = np.zeros(e.size, dtype=bool)
        if rejected_count:
            rejected[_top_indices(s, rejected_count)] = True
        accepted = ~rejected
        accepted_rmse = float(np.sqrt(np.mean(e[accepted] ** 2)))
        total_sq_error = float(np.sum(e**2))
        removed = float(np.sum(e[rejected] ** 2) / total_sq_error) if total_sq_error else 0.0
        rows.append({
            "coverage": coverage,
            "n_cells": int(e.size),
            "n_accepted": int(np.sum(accepted)),
            "n_rejected": rejected_count,
            "accepted_rmse": accepted_rmse,
            "full_rmse": full_rmse,
            "accepted_rmse_ratio_full": accepted_rmse / full_rmse if full_rmse else 0.0,
            "fraction_squared_error_removed": removed,
        })
    return rows


def evaluate_scores(
    error: np.ndarray,
    scores: Mapping[str, np.ndarray],
    coverages: Sequence[float] = (0.9, 0.75, 0.5),
    top_fraction: float = 0.1,
    baseline: str = "residual",
    bootstrap_samples: int = 5000,
    random_seed: int = 0,
) -> dict:
    """Evaluate multiple score maps across independent fields/cases.

    The first array dimension identifies independent fields (for example PINN
    seeds); all remaining dimensions are flattened as spatial cells.
    """
    errors = _as_cases(error, "error")
    if (errors < 0).any():
        raise ValueError("error must contain absolute error magnitudes")
    if not scores:
        raise ValueError("provide at least one score map")
    coverages = tuple(float(c) for c in coverages)
    if not coverages or any(not 0 < c <= 1 for c in coverages):
        raise ValueError("coverages must be a nonempty sequence in (0, 1]")
    if bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be at least 100")
    normalized = {name: _as_cases(values, f"score {name!r}") for name, values in scores.items()}
    for name, values in normalized.items():
        if values.shape != errors.shape:
            raise ValueError(f"score {name!r} shape {values.shape} does not match error shape {errors.shape}")
        if (values < 0).any():
            raise ValueError(f"score {name!r} must be nonnegative")

    per_case = []
    for case_index, error_case in enumerate(errors):
        methods = {}
        for name, score_cases in normalized.items():
            score_case = score_cases[case_index]
            methods[name] = {
                "ranking": ranking_metrics(error_case, score_case, top_fraction),
                "selective_risk": selective_risk(error_case, score_case, coverages),
            }
        per_case.append({"case_index": case_index, "methods": methods})

    summary = {}
    rng = np.random.default_rng(random_seed)
    for name in normalized:
        rho = np.array([row["methods"][name]["ranking"]["spearman"] for row in per_case], dtype=float)
        recall = np.array([row["methods"][name]["ranking"]["top_error_recall"] for row in per_case])
        summary[name] = {
            "mean_spearman": float(np.nanmean(rho)) if np.isfinite(rho).any() else None,
            "mean_top_error_recall": float(np.mean(recall)),
            "n_cases": len(per_case),
        }
        for coverage_index, coverage in enumerate(coverages):
            ratios = np.array([
                row["methods"][name]["selective_risk"][coverage_index]["accepted_rmse_ratio_full"]
                for row in per_case
            ])
            ci = None
            if ratios.size > 1:
                samples = rng.choice(ratios, size=(bootstrap_samples, ratios.size), replace=True).mean(axis=1)
                ci = [float(x) for x in np.quantile(samples, [0.025, 0.975])]
            summary[name].setdefault("selective_risk", []).append({
                "coverage": float(coverage),
                "mean_accepted_rmse_ratio_full": float(np.mean(ratios)),
                "sd_across_cases": float(np.std(ratios, ddof=1)) if ratios.size > 1 else 0.0,
                "bootstrap_95_ci": ci,
            })
    comparisons = []
    if baseline in normalized:
        for name in normalized:
            if name == baseline:
                continue
            for coverage_index, coverage in enumerate(coverages):
                paired = np.array([
                    row["methods"][name]["selective_risk"][coverage_index]["accepted_rmse_ratio_full"]
                    - row["methods"][baseline]["selective_risk"][coverage_index]["accepted_rmse_ratio_full"]
                    for row in per_case
                ])
                ci = None
                p_value = None
                if paired.size > 1:
                    samples = rng.choice(paired, size=(bootstrap_samples, paired.size), replace=True).mean(axis=1)
                    ci = [float(x) for x in np.quantile(samples, [0.025, 0.975])]
                    try:
                        p_value = float(wilcoxon(paired, alternative="two-sided", method="exact").pvalue)
                    except ValueError:
                        p_value = 1.0
                comparisons.append({
                    "method": name,
                    "baseline": baseline,
                    "coverage": float(coverage),
                    "mean_paired_difference": float(np.mean(paired)),
                    "paired_bootstrap_95_ci": ci,
                    "exact_two_sided_wilcoxon_p": p_value,
                    "n_cases": int(paired.size),
                })
        valid = [i for i, row in enumerate(comparisons) if row["exact_two_sided_wilcoxon_p"] is not None]
        ordered = sorted(valid, key=lambda i: comparisons[i]["exact_two_sided_wilcoxon_p"])
        running = 0.0
        for rank, index in enumerate(ordered):
            raw_p = comparisons[index]["exact_two_sided_wilcoxon_p"]
            running = max(running, min(1.0, (len(ordered) - rank) * raw_p))
            comparisons[index]["holm_adjusted_p"] = running
    return {
        "schema_version": 1,
        "n_cases": len(per_case),
        "n_cells_per_case": int(errors.shape[1]),
        "coverages": [float(c) for c in coverages],
        "top_fraction": float(top_fraction),
        "summary": summary,
        "comparisons_vs_baseline": comparisons,
        "baseline": baseline if baseline in normalized else None,
        "per_case": per_case,
        "interpretation": (
            "Offline retrospective evaluation only. Scores are not calibrated probabilities, "
            "risk guarantees, or deployment actions. Independent fields/cases are the "
            "aggregation unit; spatial cells are not treated as independent samples."
        ),
    }
