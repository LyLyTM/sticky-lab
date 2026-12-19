import math
import unittest

import numpy as np

from sticky_lab.core import (
    absorbing_step, bulk_density, cdf, clipped_step, contact_prob,
    erfcx, exact_step, exact_step_drift, expected, fold, halfspace_step,
    jhc_lambda, jhc_step, lattice_stationary_wall, lattice_walk, lie_step,
    mu, no_contact_test_step, occupation_wall, reflected_step, simulate,
    wall_fraction, wall_prob,
)

N = 300_000


class TestAnalyticLaw(unittest.TestCase):
    def test_erfcx_known_values(self):
        self.assertAlmostEqual(float(erfcx(np.array([0.0]))[0]), 1.0, places=12)
        # erfcx(1) = e * erfc(1)
        self.assertAlmostEqual(float(erfcx(np.array([1.0]))[0]),
                               math.e * math.erfc(1.0), places=12)
        big = float(erfcx(np.array([50.0]))[0])
        self.assertAlmostEqual(big, 1.0 / (math.sqrt(math.pi) * 50.0), delta=1e-5)

    def test_wall_prob_at_wall_formula(self):
        for t in (0.01, 0.25, 1.0, 4.0):
            self.assertAlmostEqual(
                wall_prob(t, 0.0),
                math.exp(t) * math.erfc(math.sqrt(t)), places=10)

    def test_mass_conservation(self):
        # atom + integral of bulk density = 1
        for y in (0.0, 0.5, 2.0):
            total = cdf(1.0, 30.0, y)
            self.assertAlmostEqual(total, 1.0, delta=2e-3)

    def test_density_at_wall_relation(self):
        # P = beta * p(t, 0+)
        for beta in (0.3, 1.0, 3.0):
            p0 = float(bulk_density(1.0, np.array([1e-9]), 0.5, beta=beta)[0])
            self.assertAlmostEqual(beta * p0, wall_prob(1.0, 0.5, beta=beta),
                                   delta=1e-6)

    def test_long_time_decay(self):
        # P(t|0) ~ beta / sqrt(pi D t)
        t = 400.0
        ratio = wall_prob(t, 0.0) / (1.0 / math.sqrt(math.pi * t))
        self.assertAlmostEqual(ratio, 1.0, delta=0.01)

    def test_small_h_leaving_wall(self):
        # 1 - mu_h(0) = sqrt(4Dh/(pi beta^2)) - Dh/beta^2 + O(h^1.5)
        h = 1e-4
        approx = math.sqrt(4 * h / math.pi) - h
        self.assertAlmostEqual(1.0 - wall_prob(h, 0.0), approx, delta=2e-6)

    def test_occupation_wall(self):
        # integral of mu_s(0) ds over [0,1], cross-checked by trapezoid
        ss = np.linspace(1e-9, 1.0, 200001)
        trap = np.trapz(mu(ss, np.zeros_like(ss)), ss)
        self.assertAlmostEqual(occupation_wall(1.0, 0.0), float(trap),
                               delta=1e-3)


class TestExactStep(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_matches_analytic_law(self):
        for y, h in [(0.0, 1.0), (0.5, 1.0), (1.0, 0.25), (0.0, 0.01)]:
            x = simulate(exact_step, y, h, h, N, self.rng)
            self.assertAlmostEqual(wall_fraction(x), wall_prob(h, y),
                                   delta=0.004)
            self.assertAlmostEqual(float(np.mean(np.exp(-x))),
                                   expected(lambda s: np.exp(-s), h, y),
                                   delta=0.004)

    def test_step_size_invariance(self):
        # 1 x h=1 vs 100 x h=0.01: same law (Chapman-Kolmogorov)
        a = simulate(exact_step, 0.5, 1.0, 1.0, N, self.rng)
        b = simulate(exact_step, 0.5, 1.0, 0.01, N, self.rng)
        self.assertAlmostEqual(wall_fraction(a), wall_fraction(b), delta=0.005)
        self.assertAlmostEqual(float(a.mean()), float(b.mean()), delta=0.01)

    def test_beta_to_zero_is_reflection(self):
        x = simulate(exact_step, 0.5, 1.0, 1.0, N, self.rng, beta=1e-4)
        self.assertLess(wall_fraction(x), 0.002)
        # reflected mean: E|N(0.5, 2)|
        ref = expected(lambda s: s, 1.0, 0.5, beta=1e-4)
        self.assertAlmostEqual(float(x.mean()), ref, delta=0.01)

    def test_beta_large_is_absorbing(self):
        x = simulate(exact_step, 1.0, 1.0, 1.0, N, self.rng, beta=1e4)
        self.assertAlmostEqual(wall_fraction(x), contact_prob(1.0, 1.0),
                               delta=0.004)

    def test_contact_test_matters(self):
        # ablation without bridge test undercounts the wall atom
        x = simulate(no_contact_test_step, 0.5, 1.0, 1.0, N, self.rng)
        self.assertLess(wall_fraction(x), wall_prob(1.0, 0.5) - 0.02)

    def test_clipped_baseline_wrong_atom(self):
        # max(W,0) from the wall puts mass 1/2 at zero for every h
        x = simulate(clipped_step, 0.0, 0.01, 0.01, N, self.rng)
        self.assertAlmostEqual(wall_fraction(x), 0.5, delta=0.005)
        self.assertGreater(wall_prob(0.01, 0.0), 0.85)

    def test_reflected_has_no_atom(self):
        x = simulate(reflected_step, 0.0, 1.0, 1.0, N, self.rng)
        self.assertEqual(wall_fraction(x), 0.0)

    def test_absorbing_overcounts(self):
        x = simulate(absorbing_step, 0.5, 1.0, 1.0, N, self.rng)
        self.assertAlmostEqual(wall_fraction(x), contact_prob(1.0, 0.5),
                               delta=0.004)
        self.assertGreater(wall_fraction(x), wall_prob(1.0, 0.5) + 0.1)


class TestDriftAndSplitting(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_exact_drift_matches_fine_lie(self):
        for b in (-1.0, 1.0):
            x = simulate(exact_step_drift, 0.0, 1.0, 1.0, N, self.rng, b=b)
            xl = simulate(
                lambda s, h, rng: lie_step(
                    s, h, lambda z: np.full_like(z, b),
                    lambda z: np.ones_like(z), rng=rng),
                0.0, 1.0, 1 / 512, 150_000, self.rng)
            self.assertAlmostEqual(wall_fraction(x), wall_fraction(xl),
                                   delta=0.006)
            self.assertAlmostEqual(float(np.mean(np.exp(-x))),
                                   float(np.mean(np.exp(-xl))), delta=0.006)

    def test_exact_drift_zero_drift_matches_alg1(self):
        x = simulate(exact_step_drift, 0.5, 1.0, 1.0, N, self.rng, b=0.0)
        self.assertAlmostEqual(wall_fraction(x), wall_prob(1.0, 0.5),
                               delta=0.004)

    def test_drift_toward_wall_raises_atom(self):
        w = {}
        for b in (-2.0, 0.0, 2.0):
            x = simulate(exact_step_drift, 0.5, 1.0, 1.0, N, self.rng, b=b)
            w[b] = wall_fraction(x)
        self.assertGreater(w[-2.0], w[0.0])
        self.assertGreater(w[0.0], w[2.0])

    def test_lie_error_shrinks_with_h(self):
        ref = simulate(exact_step_drift, 0.0, 1.0, 1.0, N, self.rng, b=-1.0)
        ref_wall = wall_fraction(ref)
        errs = []
        for h in (1 / 4, 1 / 64):
            x = simulate(
                lambda s, hh, rng: lie_step(
                    s, hh, lambda z: np.full_like(z, -1.0),
                    lambda z: np.ones_like(z), rng=rng),
                0.0, 1.0, h, 200_000, self.rng)
            errs.append(abs(wall_fraction(x) - ref_wall))
        self.assertLess(errs[1], errs[0])


class TestJHC(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_lambda_at_wall(self):
        for h in (0.001, 0.01, 0.1):
            expect = 2 * h / (2 * h + math.sqrt(6 * h))
            self.assertAlmostEqual(float(jhc_lambda(0.0, h)), expect,
                                   places=12)

    def test_lambda_ratio_sqrt_pi_over_6(self):
        h = 1e-6
        ratio = float(jhc_lambda(0.0, h)) / (1.0 - wall_prob(h, 0.0))
        self.assertAlmostEqual(ratio, math.sqrt(math.pi / 6.0), delta=0.01)

    def test_jhc_wall_prob_biased(self):
        # one big step from the wall: J-HC leaves too rarely
        x = simulate(jhc_step, 0.0, 1.0, 1.0 / 64, 200_000, self.rng)
        self.assertLess(wall_fraction(x), wall_prob(1.0, 0.0) - 0.003)
        x = simulate(jhc_step, 0.0, 1.0, 1.0 / 1024, 200_000, self.rng)
        self.assertAlmostEqual(wall_fraction(x), wall_prob(1.0, 0.0),
                               delta=0.01)

    def test_jhc_moment_identity_at_wall(self):
        # beta E[Y] + E[Y^2]/2 = D h for one J-HC step from the wall
        h = 0.01
        y = simulate(jhc_step, 0.0, h, h, N, self.rng)
        lhs = float(y.mean()) + float((y**2).mean()) / 2.0
        self.assertAlmostEqual(lhs, h, delta=0.15 * h)


class TestLatticeAndHalfspace(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_lattice_stationary_formula(self):
        self.assertAlmostEqual(lattice_stationary_wall(0.25, 2.0),
                               1.125 / 3.0, places=12)

    def test_lattice_wall_prob_approaches_exact(self):
        for dx, tol in ((0.25, 0.09), (1 / 32, 0.035)):
            ends = [lattice_walk(0.5, 1.0, dx, rng=self.rng)[0]
                    for _ in range(4000)]
            self.assertAlmostEqual(float(np.mean(np.array(ends) == 0.0)),
                                   wall_prob(1.0, 0.5), delta=tol)

    def test_halfspace_normal_and_bulk_time(self):
        x, tang, s = halfspace_step(0.5, 1.0, n=N, rng=self.rng)
        self.assertAlmostEqual(wall_fraction(x), wall_prob(1.0, 0.5),
                               delta=0.004)
        self.assertAlmostEqual(float(s.mean()),
                               1.0 - occupation_wall(1.0, 0.5), delta=0.01)
        # Ds=0: tangential variance = 2 D E[bulk time]
        self.assertAlmostEqual(float(tang.var()), 2.0 * float(s.mean()),
                               delta=0.03)

    def test_halfspace_ds_equals_d(self):
        _, tang, _ = halfspace_step(0.0, 1.0, Ds=1.0, n=N, rng=self.rng)
        self.assertAlmostEqual(float(tang.var()), 2.0, delta=0.03)

    def test_fold(self):
        self.assertTrue(np.allclose(fold(np.array([-0.5, 2.5, 4.5]), 2.0),
                                    [0.5, 1.5, 0.5]))


if __name__ == "__main__":
    unittest.main()
