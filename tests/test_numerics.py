import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import fully_trainable_soft_pinn as full
import nonlinear_soft_pinn as random_net
import boundary_defect_control as linear_control


class NumericalTests(unittest.TestCase):
    def test_full_network_residual_jacobian_matches_finite_difference(self):
        rng = np.random.default_rng(17)
        x = np.linspace(0.05, 0.95, 5)
        p = rng.normal(0, 0.25, 1 + 3 * full.HIDDEN)
        u, ux, uxx, Ju, Jx, Jxx = full.forward_jac(x, p)
        analytic = -full.NU * Jxx + ux[:, None] * Ju + u[:, None] * Jx
        eps = 1e-6
        for k in range(len(p)):
            d = np.zeros_like(p); d[k] = eps
            up = full.forward_jac(x, p + d); um = full.forward_jac(x, p - d)
            fp = -full.NU * up[2] + up[0] * up[1]
            fm = -full.NU * um[2] + um[0] * um[1]
            np.testing.assert_allclose((fp - fm) / (2 * eps), analytic[:, k], rtol=2e-5, atol=2e-7)

    def test_boundary_aware_linear_poisson_defect(self):
        n = 100; x = np.linspace(0, 1, n + 1); h = x[1] - x[0]
        e = 0.2 * (1 - x) - 0.1 * x + 0.03 * np.sin(3 * np.pi * x)
        r = np.zeros_like(e); r[1:-1] = -(e[2:] - 2 * e[1:-1] + e[:-2]) / h**2
        # Verify the implemented defect equation returns the manufactured error magnitude.
        estimate = linear_control.solve_defect(r, float(e[0]), float(e[-1]), h)
        np.testing.assert_allclose(estimate, e, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
