import math
import unittest
from unittest.mock import patch

import numpy as np
import pygame

from sim import physics, render, vacuum
from sim.config import BARRIER_POINT_COUNT
from sim.rng import serialize_state
from sim.sim import step_multiverse
from tools import build_landscape as builder, compactification_probe as probe


def world(flux):
    ring = physics.Barrier((0, 0), (120, 120), BARRIER_POINT_COUNT)
    ring.radii.fill(60)
    u = physics.Universe(ring)
    u.vacuum = vacuum.Vacuum(flux=flux)
    u.clouds.spawn(30, 0, 1)
    return u


class LandscapeTests(unittest.TestCase):
    def test_published_stationary_points_and_scales(self):
        m, energy, eigen = builder.solve(79968, builder.MINIMUM, 0)
        s, top, saddle_modes = builder.solve(79968, builder.SADDLE, 1)
        self.assertTrue(np.all(eigen > 0))
        self.assertEqual(np.count_nonzero(saddle_modes < 0), 1)
        self.assertAlmostEqual(energy, 7.02, places=2)
        self.assertAlmostEqual(math.exp(sum(s[:7] - m[:7])), 2.19, places=2)
        self.assertAlmostEqual((top - energy) / energy, 1.02, places=2)
        self.assertAlmostEqual((top - energy), vacuum.BY_FLUX[79968].barrier / 1e-35, places=5)
        _, _, hessian = builder.potential(m, 79968, 2400)
        hubble, kx, (susy, t, n), masses = probe.scales(m, energy, hessian)
        self.assertAlmostEqual(hubble / 1e-18, 4.84, places=2)
        self.assertAlmostEqual(kx / 1e-6, 3.73, places=2)
        self.assertAlmostEqual(susy, .0277, places=4)
        self.assertEqual((t, n), (5, -4))
        np.testing.assert_allclose(masses, [9.55, 49, 78, 89, 133, 149, 7670], rtol=.008)
        bulk, cubic, seventh = (probe.corrections(s) - probe.corrections(m)) / ((top-energy)*1e-35)
        np.testing.assert_allclose([bulk, -math.pi/8*cubic, seventh],
                                   [-1.02e-31, -.0148, -4.69e-5], rtol=.005)
        modes = probe.warp_modes(m)
        self.assertAlmostEqual(modes[0] / modes[1], -4, places=5)

    def test_table_spans_sign_crossing_and_preserves_order(self):
        self.assertEqual(list(vacuum.BY_FLUX), list(range(79432, 80201, 8)))
        wells = list(vacuum.BY_FLUX.values())
        for w in wells:
            self.assertGreater(w.barrier, 0)
            self.assertGreater(w.escape_volume, 1)
            self.assertGreater(w.fusion, 0)
            self.assertIn(w, vacuum.BANDS[w.sector])
        for a, b in zip(wells, wells[1:]):
            self.assertLess(a.energy, b.energy)
            self.assertLess(a.speed, b.speed)
            self.assertGreater(a.barrier, b.barrier)
        self.assertAlmostEqual(vacuum.BY_FLUX[79856].energy / 1e-36, -1.15, places=2)
        self.assertAlmostEqual(vacuum.BY_FLUX[79864].energy / 1e-36, 4.42, places=2)
        delta = vacuum.BY_FLUX[79976].energy - vacuum.BY_FLUX[79968].energy
        self.assertAlmostEqual(delta / 1e-36, 4.55, places=2)

    def test_exact_inheritance_and_reaction_change_on_settlement(self):
        u = world(80192)
        u.vacuum.front = vacuum.DecayFront(20, 0, 1, 15, target_flux=79976)
        before = u.star_formation_efficiency()
        with patch.object(vacuum, 'VACUUM_MUTATION_CHANCE', 0):
            self.assertEqual(u.vacuum.offspring(0, 0).well.flux, 80192)
            self.assertEqual(u.vacuum.offspring(20, 0).well.flux, 79976)
        u.vacuum.advance(u, 1)
        self.assertIsNone(u.vacuum.front)
        self.assertEqual(u.vacuum.well.flux, 79976)
        self.assertGreater(u.star_formation_efficiency(), before)

    def test_custom_big_bang_starts_inflating_in_requested_well(self):
        with patch.object(physics, 'MOLECULAR_CLOUD_COUNT', 2):
            u, = physics.initialize_state(flux=80200).universes
        self.assertGreater(u.vacuum.theta, 0)
        self.assertEqual(u.vacuum.well.flux, 80200)
        self.assertIn('g=80200', u.event_log[0])

    def test_fine_mutations_include_edges(self):
        with patch.multiple(vacuum, VACUUM_MUTATION_CHANCE=1, VACUUM_FINE_MUTATION=1):
            for g in vacuum.BY_FLUX:
                parent = vacuum.Vacuum(flux=g)
                child = parent.offspring(0, 0)
                self.assertEqual(abs(child.well.flux - g), 8)
                self.assertEqual(parent.well.flux, g)

    def test_inflation_ends_once_and_scales_only_diffuse_gas(self):
        sizes = []
        for steps in (1, 240):
            u = world(79856)
            u.clouds.spawn(0, 30, physics.PROTOSTAR_THRESHOLD)
            with patch.object(vacuum, 'VACUUM_DECAY_RATE', 0):
                u.vacuum.theta = 2.
                for _ in range(steps):
                    u.vacuum.advance(u, 4 / steps)
            self.assertEqual(u.vacuum.theta, 0)
            self.assertEqual(len(u.event_log), 1)
            self.assertEqual(u.clouds.Y[1], 30)
            self.assertGreater(u.clouds.X[0], 30)
            self.assertAlmostEqual(u.barrier.radii.mean(), 2*u.clouds.X[0])
            sizes.append(u.clouds.X[0])
        self.assertAlmostEqual(*sizes)

    def test_escape_depends_on_barrier_and_is_exclusive(self):
        high, low = world(79968), world(80200)
        with patch.object(vacuum, 'VACUUM_DECAY_RATE', 0), patch.object(vacuum.random, 'random', return_value=.05):
            for u in (high, low):
                u.vacuum.advance(u, 1)
        self.assertIsNone(high.vacuum.escape)
        self.assertEqual(low.vacuum.escape, 0.)
        low.vacuum.nucleate(low)
        self.assertIsNone(low.vacuum.front)
        high.vacuum.nucleate(high)
        high.vacuum.decompactify(high)
        self.assertIsNone(high.vacuum.escape)

    def test_escape_closes_wormhole_and_final_ring_is_removed(self):
        state = physics.SimulationState()
        parent, child = world(79968), world(80200)
        parent.barrier.center = (500, 500)
        parent.clouds.X[0] = parent.clouds.Y[0] = 500
        bh = physics.BlackHole(520, 520, 100)
        parent.black_holes.append(bh)
        bh.child_universe = child
        state.universes.extend([parent, child])
        child.pending_rip_bhs.append(physics.BlackHole(0, 0, 190))
        child.vacuum.decompactify(child)
        self.assertFalse(child.pending_rip_bhs)
        child.vacuum.advance(child, vacuum.VACUUM_ESCAPE_SECONDS)
        physics.reap_dead_universes(state)
        physics.prune_child_links(state)
        self.assertEqual(state.universes, [parent])
        self.assertIsNone(bh.child_universe)
        parent.event_log.clear()
        parent.vacuum.decompactify(parent)
        ticker = []
        step_multiverse(state, ticker, vacuum.VACUUM_ESCAPE_SECONDS)
        step_multiverse(state, ticker, .01)
        self.assertEqual(state.universes, [])
        self.assertEqual(sum('DECOMPACTIFICATION' in row[0] for row in ticker), 1)

    def test_inspector_and_dissolution_render_without_changing_state(self):
        pygame.font.init()
        state = physics.SimulationState()
        u = world(79976)
        state.universes.append(u)
        screen = pygame.Surface((640, 480))
        renderer = render.WorldRenderer()
        u.vacuum.decompactify(u)
        u.vacuum.advance(u, 1)
        saved = serialize_state(state)
        renderer.render(screen, state, .8, 0, 0, inspect_at=(320, 240))
        pixels = pygame.surfarray.array3d(screen)
        self.assertGreater(pixels[240:400, 150:330, 0].max(), 100)
        self.assertEqual(serialize_state(state), saved)

    def test_trajectory_distinguishes_same_color_fields_and_targets(self):
        state = physics.SimulationState()
        u = world(80160)
        state.universes.append(u)
        def snapshot():
            return serialize_state(state)[0]
        records = [snapshot()]
        u.vacuum = vacuum.Vacuum(flux=80168)
        records.append(snapshot())
        u.vacuum.theta = 1.
        records.append(snapshot())
        u.vacuum.theta = 0.
        for target in (79968, 79976):
            u.vacuum.front = vacuum.DecayFront(0, 0, 1, 5, target_flux=target)
            records.append(snapshot())
        u.vacuum.front = None
        u.vacuum.decompactify(u)
        records.append(snapshot())
        u.vacuum.advance(u, .1)
        records.append(snapshot())
        self.assertEqual(len(records), len(set(records)))
