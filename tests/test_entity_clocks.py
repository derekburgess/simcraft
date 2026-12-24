import unittest
from unittest.mock import patch

import numpy as np

from sim import physics
from sim.fields import CloudField
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.temporal import advance_lifetimes, interaction_duration
from sim.sim import step_multiverse, physics_ticks


def world(cx=0):
    u = physics.Universe(physics.Barrier((cx, 0), (200, 200), 240))
    u.barrier.radii.fill(100)
    return u


class ClockTests(unittest.TestCase):
    def test_path_and_atomic_validation(self):
        s = physics.SimulationState()
        u, v = s.universes = [world(), world(400)]
        for x in [-100, 100]:
            u.clouds.spawn(x, 0, 1)
        v.clouds.spawn(400, 0, 1)
        Experiment().attach(s)
        u.timeline.dt[:] = np.linspace(1., .5, 19)/60
        for _ in range(120):
            advance_lifetimes(s.universes, 1/60)
        np.testing.assert_allclose(u.clouds.TAU, [2, 1])
        u.clouds.X *= -1
        for _ in range(60):
            advance_lifetimes(s.universes, 1/60)
        np.testing.assert_allclose(u.clouds.TAU, [2.5, 2])
        for bad in (np.nan, -1., np.inf):
            v.timeline.dt.fill(bad)
            with self.assertRaises(ValueError):
                advance_lifetimes(s.universes, 1/60)
            np.testing.assert_allclose(u.clouds.TAU, [2.5, 2])
        v.timeline.dt.fill(0)
        advance_lifetimes([v], 1.)
        self.assertEqual(v.clouds.tau[0], 0)

    def test_storage(self):
        c, d = CloudField(1), CloudField(1)
        c.spawn(0, 0, 1)
        c.tau[0] = 4
        c.spawn_batch([(1, 0, 1, 0, 0, 0)] * 3)
        np.testing.assert_array_equal(c.TAU, [4, 0, 0, 0])
        c.TAU[1:] = [1, 2, 3]
        c.select([2, 0, 3])
        c.move_rows(d, [1])
        c.copy_rows(d, [1])
        np.testing.assert_array_equal(c.TAU, [2, 3])
        np.testing.assert_array_equal(d.TAU, [4, 3])
        c.keep(np.array([False, True]))
        c.spawn(0, 0, 1)
        c.spawn_batch([(0, 0, 1, 0, 0, 0)])
        np.testing.assert_array_equal(c.TAU, [3, 0, 0])

    def test_rules_and_passes(self):
        for rule, expected in zip(('arithmetic','geometric','harmonic','slowest','fastest'),
                                  (2.5, 2, 1.6, 1, 4)):
            x, y = np.array([1., 0., .31]), np.array([4., 0., .31])
            result = interaction_duration(x, y, rule)
            np.testing.assert_array_equal(result, [expected, 0., .31])
            np.testing.assert_array_equal(result, interaction_duration(y, x, rule))
            self.assertTrue(np.all((x <= result) & (result <= y)))
        self.assertEqual(interaction_duration(0, 4, 'harmonic'), 0)
        for bad in (np.nan, -1, np.inf):
            with self.assertRaises(ValueError):
                interaction_duration(0., bad)
        with self.assertRaises(ValueError):
            Experiment(interaction_rule='wrong')
        s = physics.SimulationState()
        u = world()
        s.universes.append(u)
        for x in [-100, 100]:
            u.clouds.spawn(x, 0, 1)
        u.clouds.SHOCK[:] = 1
        Experiment(interaction_rule='slowest').attach(s)
        u.timeline.dt[:, -1] = 1.
        with patch('sim.physics.merge_candidates.merge') as merge:
            physics.handle_collisions(u)
            physics._triggered_mergers(u)
            self.assertEqual(merge.call_count, 2)
            for call in merge.call_args_list:
                accept = call.kwargs.get('accept') or call.args[-1]
                self.assertEqual(accept(0, 1), 0.)
        u.timeline.dt.fill(0)
        upper, accept = u.timeline.collisions(u.clouds, .1)
        self.assertEqual(upper, 0)
        self.assertEqual(accept(0, 1), 0)

    def test_start_population_and_order(self):
        for reverse in (False, True):
            s = physics.SimulationState()
            a, b = world(), world(400)
            s.universes = [b, a] if reverse else [a, b]
            a.clouds.spawn(0, 0, 1)
            run = Experiment()
            run.attach(s)
            rates = iter([.75, .25, .75] if reverse else [.25, .75, .75])
            run.clock = lambda depth, *_: np.full_like(depth, next(rates))
            def transfer(u, *args, **kwargs):
                if u is a and a.clouds.n:
                    a.clouds.move_rows(b.clouds, [0])
                    b.clouds.spawn(400, 0, 1)
            with patch.object(physics, 'step', side_effect=transfer):
                step_multiverse(s, [], 1.)
                np.testing.assert_array_equal(b.clouds.TAU, [.25, 0])
                step_multiverse(s, [], 1.)
                np.testing.assert_array_equal(b.clouds.TAU, [1., .75])

    def test_compacts_and_accepted_ticks(self):
        s = physics.SimulationState()
        u = world()
        s.universes.append(u)
        u.clouds.spawn(0, 0, 1)
        u.clouds.spawn(50, 0, 1)
        u.clouds.SHOCK[:] = 1
        for ms in (0, 50):
            ticks, _ = physics_ticks(ms, 0)
            for _ in range(ticks):
                with patch.object(physics, "MOLECULAR_CLOUD_EMISSION_CHANCE", 0), \
                     patch("sim.gravity.GPU_GRAVITY_ENABLED", False):
                    step_multiverse(s, [], 1/60)
            np.testing.assert_allclose(u.clouds.TAU, ms/1000)
        u = world()
        u.magnetars.append(physics.Magnetar(0, 0, 20))
        u.magnetars[0].field_time = 0
        physics.step(u, u.barrier, 1/60)
        self.assertEqual(u.neutron_stars[0].tau, 0.)
        physics.step(u, u.barrier, 1/60)
        self.assertEqual(u.neutron_stars[0].tau, 1/60)
        u.black_holes.append(physics.BlackHole(0, 0, 10))
        u.white_dwarfs.append(physics.WhiteDwarf(0, 0, 10))
        u.magnetars.append(physics.Magnetar(0, 0, 10))
        advance_lifetimes([u], 1.)
        for group in (u.black_holes, u.white_dwarfs, u.magnetars):
            self.assertEqual(group[0].tau, 1.)
        self.assertTrue((physics.initialize_state().universes[0].clouds.TAU == 0).all())
