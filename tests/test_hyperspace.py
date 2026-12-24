import math
import random
import unittest

import numpy as np

from sim import physics
from sim.hyperspace import Lattice
from sim.hyperspace.geometry import MODES, Projection, matter
from sim.rng import serialize_state
from sim.vacuum import DecayFront


class SplineTests(unittest.TestCase):
    def setUp(self):
        self.grid = Lattice([-1, -.37, .21, .8, 1], [0, .3, 2])
        rng = np.random.default_rng(42)
        self.q = rng.normal(size=self.grid.shape)
        self.w = np.exp(self.q)
        self.a = rng.uniform(1.1, 2, self.grid.shape)

    def test_partition_constants_and_gradient_sums(self):
        s = self.grid.stencil(np.linspace(-1, 1, 53), np.linspace(0, 2, 42)[:, None])
        for a in [1, 99/70, math.sqrt(2), self.a]:
            b = s.basis(self.w, a)
            self.assertTrue((b.values >= 0).all())
            self.assertEqual(b.values.shape, (42, 53, 16))
            np.testing.assert_allclose(b.values.sum(-1), 1, atol=1e-14, rtol=0)
            f, dx, dy = b.field(7.)
            np.testing.assert_allclose(f, 7.)
            np.testing.assert_allclose([dx, dy], 0, atol=1e-12)

    def test_greville_linear_precision_including_edges(self):
        x, y = np.linspace(-1, 1, 101), np.linspace(2, 0, 101)
        b = self.grid.stencil(x, y).basis()
        f, dx, dy = b.field(2*self.grid.x - 3*self.grid.y[:, None])
        np.testing.assert_allclose(f, 2*x-3*y, atol=1e-14)
        np.testing.assert_allclose(dx, 2)
        np.testing.assert_allclose(dy, -3)

    def test_clamped_single_patch_matches_bernstein_and_rational_formula(self):
        grid = Lattice([0, 1], [0, 1])
        def bernstein(x):
            return [math.comb(3, i) * x**i * (1-x)**(3-i) for i in range(4)]
        s = grid.stencil(.4, .7)
        p = np.outer(bernstein(.7), bernstein(.4))
        for alpha in [1, .5, math.sqrt(2)]:
            w = self.w[:4, :4]
            q = self.q[:4, :4]
            coeff = w * p**alpha
            self.assertAlmostEqual(s.value(q, w, alpha), (coeff*q).sum()/coeff.sum())

    def test_one_sided_rational_slope_and_nonlinear_flattening(self):
        corner = self.grid.stencil(-1, 0)
        _, dx, dy = corner.basis(self.w).field(self.q)
        expected_x = 3 / .63 * self.w[0, 1] / self.w[0, 0] * (self.q[0, 1] - self.q[0, 0])
        expected_y = 3 / .3 * self.w[1, 0] / self.w[0, 0] * (self.q[1, 0] - self.q[0, 0])
        np.testing.assert_allclose([dx, dy], [expected_x, expected_y])
        _, dx, dy = corner.basis(self.w, math.sqrt(2)).field(self.q)
        np.testing.assert_allclose([dx, dy], 0)

    def test_locality_and_common_weight_scale(self):
        s = self.grid.stencil(-.9, .2)
        q = self.q.copy()
        q[-1, -1] += 100
        ref = s.basis(self.w, self.a).field(self.q)
        for scale in [1e-275, 1, 1e275]:
            np.testing.assert_allclose(s.basis(scale*self.w, self.a).field(q), ref, atol=1e-12)
        extreme = s.basis(1., 3000.)
        self.assertTrue(np.isfinite(extreme.dx).all())
        self.assertAlmostEqual(extreme.values.sum(), 1.)

    def test_derivatives_across_knots_and_interior(self):
        h = 1e-6
        def f(x, y):
            return self.grid.stencil(x, y).value(self.q, self.w, self.a)
        for x, y in [(.22, .21), (-.37, .3), (.8, 1.2)]:
            _, dx, dy = self.grid.stencil(x, y).basis(self.w, self.a).field(self.q)
            self.assertAlmostEqual(dx, (f(x+h, y)-f(x-h, y))/(2*h), places=6)
            self.assertAlmostEqual(dy, (f(x, y+h)-f(x, y-h))/(2*h), places=6)
            left = self.grid.stencil(x-h, y).basis(self.w, self.a).field(self.q)
            right = self.grid.stencil(x+h, y).basis(self.w, self.a).field(self.q)
            np.testing.assert_allclose(left, right, atol=1e-4)

    def test_invalid_inputs_and_singular_slopes(self):
        for breaks in ([0], [0, 0, 1], [0, np.nan], [1, 0]):
            with self.assertRaises(ValueError):
                Lattice(breaks, [0, 1])
        for x in [-1.01, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                self.grid.stencil(x, 0)
        s = self.grid.stencil(-1, 0)
        for bad in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                s.basis(weights=bad)
            with self.assertRaises(ValueError):
                s.basis(alpha=bad)
        self.assertAlmostEqual(s.value(self.q, self.w, .5), self.q[0, 0])
        with self.assertRaises(ValueError):
            s.basis(alpha=.5)


class ProjectionTests(unittest.TestCase):
    def test_manufactured_powered_slope_persists_under_refinement(self):
        errors = []
        for n in (19, 35, 67, 131):
            model = Projection(n, n)
            model.weights = np.ones((n, n))
            x, y = model.points
            value, dx, dy = model._coupled_basis().field(model.sites[0])
            core = (abs(x) <= .5) & (abs(y) <= .5)
            errors.append(np.max(abs(value-x)[core]))
            self.assertAlmostEqual(dx[n//2, n//2], .9321418893, places=9)
            self.assertAlmostEqual(dy[n//2, n//2], 0.)
            if n == 19:
                self.assertAlmostEqual(dx[core].max(), 1.05745, places=5)
        self.assertLess(errors[-1], errors[0]/7)

    def test_rotating_affine_reference_on_translated_charts(self):
        from types import SimpleNamespace
        from sim.hyperspace.force import ForceLookup
        from tools.force_affine import corrected

        m = Projection(19, 19)
        m.radius = 7.
        m.alpha = math.sqrt(2)
        sx, sy = m.sites
        direct = ForceLookup('direct')
        x, y = np.array([0., .23, -.87]), np.array([0., -.51, .14])
        for weights in (np.ones_like(sx), np.exp(sx-.7*sy+sx*sy)):
            m.weights = weights
            for angle in (0., .5, math.pi/2, 2.1):
                a, b = math.cos(angle), math.sin(angle)
                for cx, cy in [(0., 0.), (21., -17.)]:
                    # A fixed world-space plane on a translated and scaled chart.
                    depth = .1 + a*(cx + m.radius*sx) + b*(cy + m.radius*sy)
                    t = SimpleNamespace(model=m, depth=depth, ring=SimpleNamespace(center=(cx, cy)))
                    actual = direct.evaluate(t, cx + m.radius*x, cy + m.radius*y)
                    h = 1e-6
                    def value(u, v):
                        return m.grid.stencil(u, v).value(depth, weights, m.alpha)
                    finite = np.array([value(x+h, y)-value(x-h, y),
                                       value(x, y+h)-value(x, y-h)]) / (2*h*m.radius)
                    np.testing.assert_allclose(actual, finite, atol=2e-8, rtol=0)
                    # Exact differentiation of this spline still misses the target.
                    self.assertGreater(np.linalg.norm(np.array(actual)[:, 0] - [a, b]), .02)
                    for u, v in zip(x, y):
                        basis = m.grid.stencil(u, v).basis(weights, m.alpha)
                        _, fit = corrected(basis, m.sites, depth, u, v, 2/16)
                        np.testing.assert_allclose(np.array(fit[1:])/m.radius, [a, b], atol=1e-12)

    def test_corrected_fit_derivative_and_clamped_rank_loss(self):
        from tools.force_affine import corrected

        m = Projection(19, 19)
        q = np.sin(m.sites[0] + 2*m.sites[1])
        def fit(x, y):
            basis = m.grid.stencil(x, y).basis(np.exp(q), math.sqrt(2))
            return corrected(basis, m.sites, q, x, y, 2/16)[1]
        x, y, h = .43, -.19, 1e-6
        finite = [(fit(x+h, y)[0]-fit(x-h, y)[0])/(2*h),
                  (fit(x, y+h)[0]-fit(x, y-h)[0])/(2*h)]
        np.testing.assert_allclose(fit(x, y)[1:], finite, atol=1e-8)
        self.assertIsNone(fit(1., y))
        self.assertIsNone(fit(-1., 1.))

    def test_cached_basis_matches_general_derivatives_after_mass_changes(self):
        model = Projection(19, 19)
        u = physics.Universe(physics.Barrier((0, 0), (200, 200), 240))
        for x, y in [(13, -7), (-80, 1), (-12, 30)]:
            u.clouds.spawn(x, y, 30)
            model.update(u)
            reference = model.stencil.basis(model.weights, model.alpha)
            for name in ('values', 'dx', 'dy'):
                np.testing.assert_allclose(getattr(model.basis, name), getattr(reference, name), atol=1e-13)

    def test_translation_mass_vacuum_and_read_only_state(self):
        state = physics.SimulationState()
        u = physics.Universe(physics.Barrier((0, 0), (200, 200), 240))
        state.universes.append(u)
        u.clouds.spawn(13, -7, 4)
        u.black_holes.append(physics.BlackHole(0, 0, 120))
        u.vacuum.front = DecayFront(0, 0, -1, 40)
        before = serialize_state(state)
        draws = random.getstate()
        model = Projection(13, 31, 1.4)
        for mode in MODES:
            model.update(u, mode)
            self.assertAlmostEqual(model.density.sum(), matter(u)[2].sum())
            self.assertEqual(len(np.unique(model.controls['vacuum'])), 2)
            self.assertTrue(np.isfinite(model.sample('potential')).all())
        self.assertEqual(serialize_state(state), before)
        self.assertEqual(random.getstate(), draws)
        old = model.sample('mass')
        physics._translate_universe(u, 200, 300)
        model.update(u, mode)
        np.testing.assert_allclose(model.sample('mass'), old)
