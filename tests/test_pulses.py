import math
import unittest
from unittest.mock import patch

import numpy as np

from sim import entities, physics
from sim.barrier import Barrier
from sim.config import (BARRIER_INITIAL_SIZE, BARRIER_POINT_COUNT, BARRIER_PULSE_MAX_FRACTION,
                        BLACK_HOLE_PULSE_SPEED_MULTIPLIER, NEUTRON_STAR_RIPPLE_SPEED, PHYSICS_HZ,
                        SHOCK_DURATION)


DT = 1 / PHYSICS_HZ
SPEED = NEUTRON_STAR_RIPPLE_SPEED * BLACK_HOLE_PULSE_SPEED_MULTIPLIER


def single_pulse(radius, offset=0, mass=42):
    ring = Barrier((0, 0), (BARRIER_INITIAL_SIZE,) * 2, BARRIER_POINT_COUNT)
    ring.radii.fill(radius)
    universe = physics.Universe(ring)
    universe.black_hole_pulses.append([offset, 0, 0, mass])
    return universe, ring


class CloudPulseTests(unittest.TestCase):
    def test_shocks_and_kicks_follow_row_order_until_energy_is_spent(self):
        backends = [None]
        if hasattr(entities._fastphysics, 'pulse_cloud_kicks'):
            backends.append(entities._fastphysics)
        for backend in backends:
            for budget, exponent in ((0.15, 1.5), (math.inf, 0.8)):
                with self.subTest(compiled=backend is not None, budget=budget), patch.object(
                        entities, '_fastphysics', backend):
                    clouds = physics.CloudField()
                    # Coincident and exact band-edge clouds receive no push. Each wavefront
                    # cloud costs 0.1, so the second hit exhausts the merger pulse.
                    for x, y in ((0, 0), (10, 0), (20, 0), (0, -10), (-10, 0)):
                        clouds.spawn(x, y, 1, vx=0, vy=0)
                    left = entities.push_pulse_clouds(clouds, 0, 0, 10, 10, 10 / DT, exponent, DT, budget)
                    final_kick = -10 if budget == math.inf else 0
                    np.testing.assert_allclose(clouds.VX, [0, 10, 0, 0, final_kick])
                    np.testing.assert_allclose(clouds.VY, [0, 0, 0, -10, 0])
                    np.testing.assert_array_equal(clouds.SHOCK,
                                                  [0, SHOCK_DURATION, 0, SHOCK_DURATION,
                                                   SHOCK_DURATION if final_kick else 0])
                    self.assertAlmostEqual(left, math.inf if budget == math.inf else -0.05)


class MergerPulseTests(unittest.TestCase):
    def test_mature_wall_responds_when_the_wave_arrives(self):
        for radius in (112, 240, 320):
            with self.subTest(radius=radius):
                u, ring = single_pulse(radius)
                # These distances all exceeded the old birth-radius fade plus hit band.
                ticks = math.ceil(radius / (SPEED * DT))
                for _ in range(ticks - 1):
                    physics._update_bh_pulses(u, ring, DT)
                self.assertFalse(ring.radii_vel.any())
                physics._update_bh_pulses(u, ring, DT)
                self.assertFalse(u.black_hole_pulses)
                self.assertGreater(ring.radii_vel.min(), 0)
                np.testing.assert_allclose(ring.radii_vel, ring.radii_vel[0])

    def test_off_center_wave_reaches_moving_far_side_once(self):
        u, ring = single_pulse(160, offset=80)
        near, far = 0, ring.num_points // 2
        initial_ticks = round(100 / (SPEED * DT))
        for _ in range(initial_ticks):
            physics._update_bh_pulses(u, ring, DT)
        first_kick = ring.radii_vel[near]
        self.assertGreater(first_kick, 0)
        self.assertEqual(ring.radii_vel[far], 0)
        # The near edge moves ahead of the wave again. The far edge now lies 280 px
        # from the source. Rigid motion of the whole universe should change neither hit.
        ring.radii += 40
        physics._translate_universe(u, 30, -72)
        for _ in range(round(265 / (SPEED * DT)) - initial_ticks):
            physics._update_bh_pulses(u, ring, DT)
        self.assertTrue(u.black_hole_pulses)
        self.assertEqual(ring.radii_vel[far], 0)
        for _ in range(PHYSICS_HZ):
            physics._update_bh_pulses(u, ring, DT)
        self.assertFalse(u.black_hole_pulses)
        self.assertEqual(ring.radii_vel[near], first_kick)
        self.assertGreater(ring.radii_vel[far], 0)

    def test_newborn_displacement_is_bounded_after_relaxation(self):
        radius = BARRIER_INITIAL_SIZE / 2
        u, ring = single_pulse(radius, mass=200)
        for _ in range(5 * PHYSICS_HZ):
            ring.update_deformation(u, DT)
            physics._update_bh_pulses(u, ring, DT)
        self.assertGreater(ring.radii.mean(), radius)
        self.assertLessEqual(ring.radii.max(), radius * (1 + BARRIER_PULSE_MAX_FRACTION))

    def test_expansion_and_ripple_controls_are_independent(self):
        def impulse(expansion, ripple):
            u, ring = single_pulse(112, offset=56)
            ring.radii += 12 * np.cos(2 * ring.angles)
            with patch.multiple(physics, BARRIER_PULSE_EXPANSION=expansion, BARRIER_PULSE_RIPPLE=ripple):
                for _ in range(3 * PHYSICS_HZ):
                    physics._update_bh_pulses(u, ring, DT)
            return ring.radii_vel

        expansion = impulse(1, 0)
        ripple = impulse(0, 1)
        self.assertGreater(expansion.mean(), 0)
        np.testing.assert_allclose(expansion, expansion.mean())
        self.assertAlmostEqual(ripple.mean(), 0)
        self.assertGreater(ripple.std(), 0)
        np.testing.assert_allclose(expansion + ripple, impulse(1, 1))
