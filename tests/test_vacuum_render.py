import unittest

import numpy as np
import pygame

from sim import physics, render
from sim.config import BARRIER_POINT_COUNT
from sim.vacuum import DecayFront, Vacuum


class VacuumRenderTests(unittest.TestCase):
    def setUp(self):
        self.surface = pygame.Surface((144, 144))
        self.wall = physics.Barrier((0, 0), (80, 80), BARRIER_POINT_COUNT)
        self.universe = physics.Universe(self.wall)
        self.universe.vacuum = Vacuum(0, DecayFront(x=10, y=0, radius=35, target_sector=-1))

    def test_front_respects_deformed_wall_and_camera_offset_with_overlays_off(self):
        self.wall.radii[:] = 45 - 16 * np.cos(self.wall.angles)
        before = self.wall.radii.copy()
        render.draw_universe(self.surface, self.universe, 60, 70,
                             show_barrier=False, show_gravity_waves=False)
        # The right edge of the new vacuum would extend to x=105 in free space.
        # Here the wall cuts it off around x=89. The left arc is unobstructed.
        self.assertEqual(self.surface.get_at((96, 70))[:3], (0, 0, 0))
        self.assertEqual(self.surface.get_at((25, 70))[:3], (0, 0, 0))
        self.assertGreater(self.surface.get_at((70, 70)).r, 0)
        self.assertGreater(self.surface.get_at((36, 70)).r, 150)
        np.testing.assert_array_equal(self.wall.radii, before)

    def test_only_reached_wall_changes_to_new_color(self):
        self.wall.radii.fill(40)
        render.draw_universe(self.surface, self.universe, 70, 70)
        left = self.surface.get_at((30, 70))
        right = self.surface.get_at((110, 70))
        self.assertGreater(left.b, left.r)  # neutral
        self.assertGreater(right.r, right.b)  # negative
