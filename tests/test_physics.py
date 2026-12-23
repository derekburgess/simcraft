import copy
import unittest
from unittest.mock import patch

import numpy as np

from sim import entities, physics
from sim.config import PHYSICS_HZ, MAX_CATCHUP_STEPS
from sim.entities import BlackHole, WhiteDwarf
from sim.sim import physics_ticks, ticks_within_frame


class PhysicsTests(unittest.TestCase):
    def test_compact_pairs_match_once_and_keep_all_gravity_kicks(self):
        # The first two stars collide even though the third is closer. The
        # dwarf at the same position belongs to a separate collision group.
        stars = [entities.NeutronStar(0, 0, 12), entities.Magnetar(3, 0, 20),
                 entities.NeutronStar(1, 0, 17)]
        dwarfs = [WhiteDwarf(0, 0, 8), WhiteDwarf(0, 2, 10), WhiteDwarf(0, 1, 9)]
        bodies = stars + dwarfs
        reference = copy.deepcopy(bodies)
        with patch.object(physics, '_fastphysics', None):
            physics._compact_pairs(reference, len(stars), 1 / PHYSICS_HZ)
        wd_pairs, ns_pairs = physics._compact_pairs(bodies, len(stars), 1 / PHYSICS_HZ)
        self.assertEqual(wd_pairs, [(dwarfs[0], dwarfs[1])])
        self.assertEqual(ns_pairs, [(stars[0], stars[1])])
        velocities = np.array([(b.vx, b.vy) for b in bodies])
        np.testing.assert_allclose(velocities, [(b.vx, b.vy) for b in reference], atol=1e-12)
        np.testing.assert_allclose([b.mass for b in bodies] @ velocities, 0, atol=1e-12)
        self.assertGreater(stars[0].vy, 0)  # Gravitational pull from the dwarfs.

    def test_compiled_black_hole_cloud_kicks_match_numpy(self):
        if entities._fastphysics is None or not hasattr(entities._fastphysics, 'black_hole_cloud_kicks'):
            self.skipTest('Cython extension unavailable')
        universe = physics.Universe(None)
        hole = BlackHole(0, 0, 100)
        hole.vx, hole.vy = 3.0, -2.0
        hole.angular_momentum = 20.0
        universe.black_holes.append(hole)
        for x in np.linspace(10, 110, 32):
            universe.clouds.spawn(x, x * 0.2, 2.0, vx=1.0, vy=-0.5)
        reference = copy.deepcopy(universe)
        with patch('sim.entities._fastphysics', None):
            reference.black_holes[0]._attract_clouds(
                reference, 1 / 60, np.ones(reference.clouds.n, bool), [], 1, 80)
        hole._attract_clouds(universe, 1 / 60, np.ones(universe.clouds.n, bool), [], 1, 80)
        np.testing.assert_allclose(universe.clouds.VX, reference.clouds.VX, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(universe.clouds.VY, reference.clouds.VY, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(hole.vx, reference.black_holes[0].vx)
        self.assertAlmostEqual(hole.vy, reference.black_holes[0].vy)

    def test_same_tick_count_at_different_render_rates(self):
        for fps in (15, 30, 60, 120):
            with self.subTest(fps=fps):
                timestamps = [round(i * 1000 / fps) for i in range(fps + 1)]
                total = remainder = 0
                for start, end in zip(timestamps, timestamps[1:]):
                    ticks, remainder = physics_ticks(end - start, remainder)
                    total += ticks
                self.assertEqual((total, remainder), (PHYSICS_HZ, 0))

    def test_stall_discards_excess_whole_ticks(self):
        self.assertEqual(physics_ticks(1000, 200), (MAX_CATCHUP_STEPS, 200))
        self.assertEqual(physics_ticks(0, 200), (0, 200))

    def test_catchup_yields_to_rendering_when_ticks_are_expensive(self):
        for cost, expected in ((0.025, 1), (0.006, 2), (0.001, MAX_CATCHUP_STEPS)):
            with self.subTest(cost=cost):
                now = 0.0
                count = 0
                with patch('sim.sim.perf_counter', side_effect=lambda: now):
                    for _ in ticks_within_frame(MAX_CATCHUP_STEPS):
                        now += cost
                        count += 1
                self.assertEqual(count, expected)

    def test_collapse_inherits_both_velocity_components(self):
        for group, rolls in (("black_holes", [0, 0.99]),
                             ("neutron_stars", [0, 0, 0.99]),
                             ("magnetars", [0, 0, 0])):
            with self.subTest(group=group):
                universe = physics.Universe(None)
                universe.clouds.spawn(0, 0, physics.BLACK_HOLE_THRESHOLD + 1, elem=0, vx=7, vy=-3)
                # Neutron-star construction also draws a random jet orientation.
                with patch.object(physics.random, 'random', side_effect=[*rolls, 0.5]):
                    physics.update_entities(universe, 1 / PHYSICS_HZ)
                remnant, = getattr(universe, group)
                self.assertEqual((remnant.vx, remnant.vy), (7, -3))
                self.assertEqual(universe.clouds.n, 0)

    def test_capture_depends_on_relative_path(self):
        # A 10-mass hole has the minimum horizon. Five pixels starts outside
        # even the combined horizons of this hole and a second smaller one.
        for kind in ("cloud", "dwarf", "hole"):
            for separation, hole_speed, object_speed, expected in (
                (5, -600, -600, False),  # Parallel travel past the hole's old position.
                (5, 600, 0, True),       # Moving hole overtakes a stationary body.
                (5, 0, -600, True),      # Fast infall crosses the full horizon.
                (0, 0, 0, True),         # Already inside with zero relative speed.
            ):
                with self.subTest(kind=kind, speeds=(hole_speed, object_speed)):
                    universe = physics.Universe(None)
                    hole = BlackHole(0, 0, 10)
                    hole.vx = hole_speed
                    universe.black_holes.append(hole)
                    if kind == "cloud":
                        universe.clouds.spawn(separation, 0, 1, vx=object_speed)
                    elif kind == "dwarf":
                        dwarf = WhiteDwarf(separation, 0, 1)
                        dwarf.vx = object_speed
                        universe.white_dwarfs.append(dwarf)
                    else:
                        other = BlackHole(separation, 0, 5)
                        other.vx = object_speed
                        universe.black_holes.append(other)
                    alive = np.ones(universe.clouds.n, dtype=bool)
                    removed_compact, removed_holes = set(), set()
                    hole.attract(universe, 1 / PHYSICS_HZ, alive, [], removed_compact, removed_holes)
                    captured = bool(removed_compact or removed_holes or not alive.all())
                    self.assertEqual(captured, expected)
