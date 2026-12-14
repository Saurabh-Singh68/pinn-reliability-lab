"""Command-line interface for PINN score-map evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .estimators import solve_1d_poisson_defect
from .metrics import evaluate_scores


def _coverage_list(value: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("coverages must be comma-separated numbers") from exc
    if not values or any(not 0 < item <= 1 for item in values):
        raise argparse.ArgumentTypeError("coverages must be in (0, 1]")
    return values


def _evaluate(input_path: Path, output_path: Path, coverages: list[float], top_fraction: float,
              baseline: str, bootstrap_samples: int, random_seed: int) -> dict:
    with np.load(input_path, allow_pickle=False) as data:
        if "error" not in data:
            raise ValueError("NPZ must contain an 'error' array")
        score_keys = sorted(key for key in data.files if key.startswith("score__"))
        if not score_keys:
            raise ValueError("NPZ must contain at least one 'score__<name>' array")
        errors = data["error"]
        scores = {key[len("score__"):]: data[key] for key in score_keys}
        case_ids = data["case_ids"].astype(str).tolist() if "case_ids" in data else None
    result = evaluate_scores(errors, scores, coverages, top_fraction, baseline, bootstrap_samples, random_seed)
    if case_ids is not None and len(case_ids) != result["n_cases"]:
        raise ValueError("case_ids length must match the first dimension of error")
    result["input_file"] = input_path.name
    result["case_ids"] = case_ids
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _estimate_poisson(input_path: Path, output_path: Path) -> dict:
    if output_path.suffix.lower() != ".npz":
        raise ValueError("output path must end with .npz")
    with np.load(input_path, allow_pickle=False) as data:
        required = {"x", "residual", "boundary_error"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"NPZ is missing required arrays: {', '.join(sorted(missing))}")
        x = np.asarray(data["x"], dtype=float)
        residuals = np.asarray(data["residual"], dtype=float)
        boundary_errors = np.asarray(data["boundary_error"], dtype=float)
        case_ids = data["case_ids"].astype(str).tolist() if "case_ids" in data else None
    if residuals.ndim == 1:
        residuals = residuals.reshape(1, -1)
    if residuals.ndim != 2:
        raise ValueError("residual must have shape (nodes,) or (cases, nodes)")
    if boundary_errors.shape == (2,) and residuals.shape[0] == 1:
        boundary_errors = boundary_errors.reshape(1, 2)
    if boundary_errors.shape != (residuals.shape[0], 2):
        raise ValueError("boundary_error must have shape (2,) or (cases, 2)")
    if residuals.shape[1] != x.size:
        raise ValueError("residual node count must match x")
    if case_ids is not None and len(case_ids) != residuals.shape[0]:
        raise ValueError("case_ids length must match the number of residual cases")
    corrections = np.stack([
        solve_1d_poisson_defect(x, residuals[index], tuple(boundary_errors[index]))
        for index in range(residuals.shape[0])
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "x": x,
        "signed_correction": corrections,
        "score__boundary_aware_defect": np.abs(corrections),
    }
    if case_ids is not None:
        payload["case_ids"] = np.asarray(case_ids, dtype=str)
    np.savez_compressed(output_path, **payload)
    return {"output": str(output_path), "n_cases": int(corrections.shape[0]), "n_nodes": int(corrections.shape[1])}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pinn-reliability", description="Evaluate spatial error scores offline.")
    parser.add_argument("--version", action="version", version=f"pinn-reliability {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="evaluate score maps stored in an NPZ file")
    evaluate.add_argument("--input", required=True, type=Path, help="NPZ with error and score__<name> arrays")
    evaluate.add_argument("--output", required=True, type=Path, help="JSON report path")
    evaluate.add_argument("--coverages", type=_coverage_list, default=[0.9, 0.75, 0.5])
    evaluate.add_argument("--top-fraction", type=float, default=0.1)
    evaluate.add_argument("--baseline", default="residual", help="method name for paired comparisons")
    evaluate.add_argument("--bootstrap-samples", type=int, default=5000)
    evaluate.add_argument("--random-seed", type=int, default=0)
    estimate = commands.add_parser("estimate-poisson", help="solve a 1D Poisson defect equation")
    estimate.add_argument("--input", required=True, type=Path, help="NPZ with x, residual, and boundary_error")
    estimate.add_argument("--output", required=True, type=Path, help="NPZ path for signed correction and score")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if not 0 < args.top_fraction <= 1:
            parser.error("--top-fraction must be in (0, 1]")
        if args.bootstrap_samples < 100:
            parser.error("--bootstrap-samples must be at least 100")
        try:
            result = _evaluate(args.input, args.output, args.coverages, args.top_fraction,
                               args.baseline, args.bootstrap_samples, args.random_seed)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"output": str(args.output), "n_cases": result["n_cases"], "methods": list(result["summary"])}, indent=2))
        return 0
    if args.command == "estimate-poisson":
        try:
            result = _estimate_poisson(args.input, args.output)
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
