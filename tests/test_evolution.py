import copy
import json
import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim import gravity, physics
from sim.hyperspace.diagnostics import Probes, clock_field
from sim.hyperspace.evolution import Experiment, Parameters, RowEvents
from sim.hyperspace.temporal import local_rate, probability, relational_increment
from sim.rng import serialize_state
from sim.sim import step_multiverse


def world():
    state = physics.SimulationState()
    u = physics.Universe(physics.Barrier((0, 0), (200, 200), 240))
    u.barrier.radii.fill(100)
    state.universes.append(u)
    for i in range(14):
        u.clouds.spawn(2*i, i, 12, elem=0)
    return state, u


class ClockTests(unittest.TestCase):
    def test_force_metadata_independent_of_lab_samples(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from sim.hyperspace.__main__ import main

        for options, method, samples in [([], 'direct', None),
                                         (['--force-method', 'sampled'], 'sampled', 19),
                                         (['--force-samples', '37'], 'sampled', 37)]:
            argv = ['hyperspace', '--runs', '1', '--steps', '1', '--seed', '100',
                    '--samples', '45', *options]
            output = StringIO()
            with patch('sys.argv', argv), redirect_stdout(output), \
                 patch('sim.hyperspace.__main__.configure_backend', return_value='test'), \
                 patch.object(physics, 'initialize_state', return_value=world()[0]), \
                 patch.object(Experiment, 'step'):
                main()
            record = json.loads(output.getvalue())
            self.assertEqual(record['force_method'], method)
            self.assertEqual(record['force_samples'], samples)
            self.assertEqual(record['resolution'], 19)

    def test_force_snapshots_and_clipping(self):
        from tools.force_snapshots import OUT, kick, lookup
        for fixture in json.loads((OUT / 'fixtures.json').read_text()):
            state, u = world()
            run = Experiment('coupled')
            run.attach(state)
            t = u.timeline
            m = t.model
            t.ring.center = tuple(fixture['center'])
            m.radius = fixture['radius']
            m.weights = np.array(fixture['weights'])
            t.depth = np.array(fixture['depth'])
            _, gx, gy = m._coupled_basis().field(t.depth)
            t.gradient = gx / m.radius, gy / m.radius
            args = [np.array(fixture[name]) for name in ('x', 'y', 'mass')]
            for label, expected in fixture['expected'].items():
                run.force = lookup(label)
                np.testing.assert_allclose(kick(t, *args), expected, atol=1e-11, rtol=0)

    def test_relative_kick_detects_non_affine_slope_after_centering(self):
        state, u = world()
        run = Experiment('coupled')
        run.attach(state)
        t = u.timeline
        m = t.model
        m.radius = 1.
        m.weights = np.ones(m.grid.shape)
        t.depth = m.sites[0]
        t.gradient = m._coupled_basis().field(t.depth)[1:]
        c = SimpleNamespace(n=2, X=np.array([0., 4/9]), Y=np.zeros(2), M=np.ones(2),
                            VX=np.zeros(2), VY=np.zeros(2))
        t.kick(c, 1.)
        # Characterize the residual for a manufactured affine target, whose ideal kick is zero.
        np.testing.assert_allclose(c.VX, [-.062656, .062656], atol=1e-6)
        self.assertAlmostEqual(c.VX.sum(), 0.)
        self.assertGreater(np.ptp(c.VX), .12)

    def test_force_controls_leave_clock_grid_and_flags_unchanged(self):
        state, u = world()
        reference = None
        for method, samples in [('sampled', None), ('sampled', 37), ('direct', None)]:
            run = Experiment('coupled', force_method=method, force_samples=samples)
            run.attach(state)
            t = u.timeline
            t.observe(u, 1/60)
            t.kick(copy.deepcopy(u.clouds), 1/60)
            fields = [t.age, t.rate, t.depth, *t.gradient]
            if reference is None:
                reference = np.array(fields)
            np.testing.assert_array_equal(fields, reference)
            self.assertEqual(t.rate.shape, (19, 19))
        for preset in ('legacy', 'spatial', 'local', 'dynamic'):
            run = Experiment(preset, force_method='direct')
            run.attach(state)
            with patch.object(run.force, 'evaluate', side_effect=AssertionError):
                u.timeline.kick(u.clouds, 1/60)
        with self.assertRaises(ValueError):
            Experiment(force_samples=1)
        with self.assertRaises(ValueError):
            Experiment(force_method='direct', force_samples=37)

    def test_normal_launch_attaches_coupled_physics_and_legend(self):
        import pygame
        from sim import sim, render

        state, u = world()
        with patch.object(pygame.event, 'get', return_value=[pygame.event.Event(pygame.QUIT)]), \
             patch.object(pygame, 'quit'), patch('builtins.print'):
            sim.run_simulation(pygame.Surface((640, 480)), state)
        self.assertEqual(u.timeline.flags, {'dynamic', 'local', 'force'})
        self.assertEqual(u.timeline.run.force.method, 'direct')
        self.assertIn('T', dict(render._HOTKEY_ROWS))
        self.assertEqual([tag for tag, _ in render._ENTITY_KEY_ROWS[:4]],
                         ['vacuum', 'decay', 'escape', 'clouds'])

    def test_overlay_starts_hidden_and_tracks_world_coordinates(self):
        import pygame
        from sim.hyperspace.overlay import Overlay

        state, u = world()
        Experiment().attach(state)
        overlay = Overlay()
        screen = pygame.Surface((640, 480))
        pristine = pygame.image.tostring(screen, 'RGB')
        args = screen, state, (160, 120), (2, 2)
        overlay.draw(*args)
        self.assertEqual(pygame.image.tostring(screen, 'RGB'), pristine)
        toggle = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t)
        overlay.handle(toggle)
        pygame.font.init()
        for button, pos in [(1, (320, 240)), (3, (370, 240))]:
            overlay.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos))
            overlay.draw(*args)
        np.testing.assert_allclose(overlay.probes.points, [(0, 0), (.25, 0)])
        self.assertNotEqual(pygame.image.tostring(screen, 'RGB'), pristine)
        overlay.handle(toggle)
        self.assertFalse(overlay.visible)

    def test_clock_years_follow_changing_hud_rate_while_hidden(self):
        from sim.hyperspace.overlay import Overlay

        state, u = world()
        Experiment('legacy').attach(state)
        overlay = Overlay()
        t = u.timeline
        overlay.advance_years(state, 100)
        np.testing.assert_array_equal(t.years, 0)
        t.observe(u, .5)
        overlay.advance_years(state, 100)
        t.dt[:, :9] *= .5
        overlay.advance_years(state, 200)
        overlay.probes.read(t, years=True)
        np.testing.assert_allclose(overlay.probes.ages, [100, 150])
        self.assertAlmostEqual(overlay.probes.history[-1][1], -50)

    def test_spawned_grid_is_drawn_before_any_entities(self):
        import pygame
        from sim import render
        from sim.hyperspace.overlay import Overlay

        state, parent = world()
        Experiment().attach(state)
        _, child = world()
        child.barrier.center = (240, 0)
        parent.timeline.spawn(child, (0, 0))
        state.universes.append(child)
        overlay = Overlay()
        overlay.visible = True
        screen = pygame.Surface((800, 600))
        renderer = render.WorldRenderer()

        def check_background(surface, universe, ox, oy, *args):
            if universe is parent:
                for cx in (0, 240):
                    area = surface.subsurface((ox+cx-60, oy-60, 120, 120))
                    pixels = pygame.surfarray.array3d(area)
                    self.assertTrue(np.any(pixels != render.BACKGROUND_COLOR[:3]))

        with patch.object(render, 'draw_universe', side_effect=check_background) as draw, \
             patch.object(overlay, 'draw'):
            for zoom in (1., .5):
                renderer.render(screen, state, zoom, 120, 0, overlay=overlay)
            self.assertEqual(draw.call_count, 4)

    def test_survival_under_subdivision(self):
        p = np.array([0, .002, .1, .999, 1])
        np.testing.assert_allclose(probability(p, 1/60), p)
        np.testing.assert_allclose(probability(p, 1/60), 1-(1-probability(p, 1/240))**4)
        np.testing.assert_array_equal(probability(p, 0), 0)
        self.assertEqual(local_rate(3, 1, .5), .5)

    def test_stagnation_and_subdivision(self):
        d = np.arange(25.).reshape(5, 5)
        f = lambda x: relational_increment(x, math.sqrt(2), .25)
        np.testing.assert_allclose(f(d), 5*f(d/5))
        np.testing.assert_array_equal(f(0*d), 0)
        state, u = world()
        Experiment('relational', flags={'relational'}).attach(state)
        u.timeline.observe(u, .1)
        self.assertEqual(u.timeline.age.max(), 0.)
        u.clouds.X[0] += 30
        u.timeline.observe(u, .1)
        self.assertGreater(u.timeline.age.max(), 0)

    def test_local_timers_and_symmetric_pair_thinning(self):
        state, u = world()
        run = Experiment(clock=lambda d, *unused: np.full_like(d, .25))
        run.attach(state)
        u.timeline.observe(u, .5)
        u.white_dwarfs.append(physics.WhiteDwarf(0, 0, 10))
        with patch.object(gravity, 'GPU_GRAVITY_ENABLED', False):
            physics.step(u, u.barrier, 1/60, preobserved=True)
        self.assertAlmostEqual(u.white_dwarfs[0].age, .125)
        upper, accept = u.timeline.collisions(u.clouds, .02)
        self.assertAlmostEqual(upper, probability(.02, .125))
        self.assertAlmostEqual(accept(0, 1), accept(1, 0))

    def test_clock_history_and_pan(self):
        state, u = world()
        Experiment().attach(state)
        probes = Probes()
        probes.move(1, (372, 416))
        probes.move(3, (50, 90))
        for _ in range(4):
            u.timeline.observe(u, 1/60)
            probes.read(u.timeline)
        self.assertLess(probes.ages[0], probes.ages[1])
        self.assertEqual(len(probes.history), 4)
        self.assertAlmostEqual(u.timeline.time, 4/60)
        self.assertAlmostEqual(probes.history[-1][1], probes.ages[0]-probes.ages[1])
        rates = u.timeline.rate.copy()
        physics._translate_universe(u, 600, -230)
        u.timeline.observe(u, .1)
        np.testing.assert_allclose(rates, u.timeline.rate)
        for name in ['age', 'rate', 'depth']:
            self.assertTrue(np.isfinite(clock_field(u.timeline, u.timeline.model.points, name)).all())

    def test_feedback_has_no_net_momentum(self):
        state, u = world()
        run = Experiment('coupled')
        run.attach(state)
        u.timeline.kick(u.clouds, .1)
        self.assertTrue(np.any(u.clouds.VX))
        self.assertAlmostEqual(u.clouds.VX @ u.clouds.M, 0.)
        self.assertAlmostEqual(u.clouds.VY @ u.clouds.M, 0.)

    def test_lineage_tracks_descendants_and_birth_clocks(self):
        state, parent = world()
        run = Experiment('evolutionary', seed=42)
        run.attach(state)
        for i in range(2):
            u = state.universes[i]
            u.timeline.observe(u, .2)
            u.pending_rip_bhs.append(physics.BlackHole(*u.barrier.center, 190))
            with patch.object(physics, 'UNIVERSE_MAX_COUNT', 4):
                physics.process_universe_spawns(state)
        self.assertEqual([r['descendants'] for r in run.records], [2, 1, 0])
        self.assertEqual(run.records[2]['parent'], 1)
        self.assertGreater(run.records[1]['site_age'], 0)
        self.assertNotEqual(run.records[1]['parameters'], run.records[0]['parameters'])
        self.assertEqual(state.universes[-1].timeline.time, 0.)

    def test_row_events_are_causal_and_ordered(self):
        p = Parameters()
        events = RowEvents(4, .25)
        a = np.zeros((4, 4))
        events.advance(.0625, a, np.ones_like(a), p)
        self.assertEqual(events.count, 1)
        self.assertGreater(a[0].min(), 0.)
        self.assertEqual(a[1:].max(), 0.)
        events.advance(.5, a, np.ones_like(a), p)
        self.assertEqual(events.count, 8)
        self.assertTrue(np.all(events.last <= .5))

    def test_legacy_control_preserves_trajectory_and_random_streams(self):
        state, u = world()
        control = copy.deepcopy(state)
        run = Experiment('legacy')
        run.attach(control)
        def simulate(step, state):
            random.seed(45)
            np.random.seed(45)
            with patch.object(gravity, 'GPU_GRAVITY_ENABLED', False):
                for _ in range(12):
                    step(state, [], 1/60)
            return serialize_state(state), random.random(), np.random.random()
        self.assertEqual(simulate(step_multiverse, state), simulate(run.step, control))
