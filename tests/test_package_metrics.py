import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pinn_reliability.cli import main
from pinn_reliability.estimators import solve_1d_poisson_defect
from pinn_reliability.metrics import evaluate_scores, ranking_metrics, selective_risk


class ReliabilityMetricsTests(unittest.TestCase):
    def test_selective_risk_known_answer(self):
        error = np.array([0.0, 1.0, 2.0, 3.0])
        rows = selective_risk(error, error, coverages=(0.5,))
        self.assertEqual(rows[0]["n_rejected"], 2)
        self.assertAlmostEqual(rows[0]["accepted_rmse"], np.sqrt(0.5))
        self.assertAlmostEqual(rows[0]["fraction_squared_error_removed"], 13.0 / 14.0)

    def test_poisson_defect_solver_recovers_manufactured_discrete_error(self):
        x = np.linspace(0.0, 1.0, 41)
        h = x[1] - x[0]
        error = 0.2 * (1.0 - x) - 0.1 * x + 0.03 * np.sin(3.0 * np.pi * x)
        residual = np.zeros_like(error)
        residual[1:-1] = -(error[2:] - 2.0 * error[1:-1] + error[:-2]) / h**2
        estimate = solve_1d_poisson_defect(x, residual, (error[0], error[-1]))
        np.testing.assert_allclose(estimate, error, atol=1e-10, rtol=1e-10)

    def test_poisson_solver_rejects_nonuniform_grid(self):
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            solve_1d_poisson_defect(np.array([0., 0.2, 0.6, 1.]), np.ones(4), (0., 0.))

    def test_ranking_identifies_perfect_and_reversed_maps(self):
        error = np.arange(1.0, 11.0)
        self.assertAlmostEqual(ranking_metrics(error, error)["spearman"], 1.0)
        self.assertAlmostEqual(ranking_metrics(error, error[::-1])["spearman"], -1.0)
        self.assertEqual(ranking_metrics(error, error)["top_error_recall"], 1.0)

    def test_constant_score_serializes_as_unranked_not_invalid_json(self):
        result = evaluate_scores(np.array([[1., 2., 3.]]), {"constant": np.ones((1, 3))})
        self.assertIsNone(result["per_case"][0]["methods"]["constant"]["ranking"]["spearman"])
        json.dumps(result, allow_nan=False)

    def test_evaluation_keeps_cases_as_units(self):
        error = np.array([[0., 1., 2., 3.], [3., 2., 1., 0.]])
        result = evaluate_scores(error, {"oracle": error}, coverages=(0.5,))
        self.assertEqual(result["n_cases"], 2)
        self.assertEqual(result["n_cells_per_case"], 4)
        self.assertEqual(result["summary"]["oracle"]["n_cases"], 2)
        self.assertEqual(len(result["per_case"]), 2)

    def test_paired_comparison_bootstraps_cases_not_cells(self):
        error = np.array([[0., 1., 2., 3.], [1., 3., 2., 0.]])
        residual = np.array([[0., 1., 2., 3.], [1., 3., 2., 0.]])
        aware = np.array([[0., 1., 2., 5.], [1., 3., 4., 0.]])
        result = evaluate_scores(error, {"residual": residual, "aware": aware},
                                 coverages=(0.5,), bootstrap_samples=500)
        comparison = result["comparisons_vs_baseline"][0]
        self.assertEqual(comparison["n_cases"], 2)
        self.assertEqual(len(comparison["paired_bootstrap_95_ci"]), 2)
        self.assertIsNotNone(comparison["holm_adjusted_p"])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same number of cells"):
            selective_risk(np.ones(4), np.ones(3))
        with self.assertRaisesRegex(ValueError, "finite"):
            ranking_metrics(np.array([1., np.nan]), np.ones(2))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            selective_risk(np.array([1., -1.]), np.ones(2))

    def test_cli_reads_npz_and_writes_json(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.npz"
            output = Path(temp) / "nested" / "report.json"
            np.savez(source, error=np.array([[0., 1., 2., 3.]]), score__residual=np.array([[0., 1., 2., 3.]]))
            status = main(["evaluate", "--input", str(source), "--output", str(output), "--coverages", "0.5"])
            self.assertEqual(status, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["n_cases"], 1)
            self.assertIn("residual", report["summary"])

    def test_estimate_cli_writes_signed_correction_and_magnitude(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "residual.npz"
            output = Path(temp) / "estimate.npz"
            x = np.linspace(0., 1., 9)
            error = 0.1 + x
            h = x[1] - x[0]
            residual = np.zeros_like(x)
            residual[1:-1] = -(error[2:] - 2. * error[1:-1] + error[:-2]) / h**2
            np.savez(source, x=x, residual=residual, boundary_error=np.array([error[0], error[-1]]))
            status = main(["estimate-poisson", "--input", str(source), "--output", str(output)])
            self.assertEqual(status, 0)
            with np.load(output, allow_pickle=False) as result:
                np.testing.assert_allclose(result["signed_correction"][0], error)
                np.testing.assert_allclose(result["score__boundary_aware_defect"][0], np.abs(error))


if __name__ == "__main__":
    unittest.main()
