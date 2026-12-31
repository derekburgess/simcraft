"""Live matter, worker transport, projection feedback and inspection controls."""

import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np
import pygame

from sim import entities, physics, sim
from sim.display_worker import snapshot
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.matter_overlay import MatterOverlay, identity, locate
from sim.hyperspace.relations import MatterGraph, measure, name
from sim.hyperspace.temporal import neighbors


class MatterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(setattr, entities, 'entity_id_counter', entities.entity_id_counter)
        random.seed(21)
        np.random.seed(21)
        self.state = physics.SimulationState()
        self.u = self.world()
        for x in (0, 1, 75):
            self.u.clouds.spawn(x, 0, 1, elem=0)
        self.run = Experiment('coupled', emergence=True)
        self.run.attach(self.state)

    def world(self):
        u = physics.Universe(physics.Barrier((0, 0), (200, 200), 240))
        u.barrier.radii.fill(100)
        self.state.universes.append(u)
        return u

    def test_launcher_keeps_worker_and_universe(self):
        for args, enabled in (([], True), (['--emergence'], True), (['--no-emergence'], False)):
            with self.subTest(args=args), patch('sys.argv', ['simcraft', *args]), patch.object(
                sim, 'pygame'
            ), patch.object(sim.physics, 'initialize_state', return_value=self.state), patch.object(
                sim, 'run_simulation'
            ) as launch:
                sim.main()
                self.assertIs(launch.call_args.args[1], self.state)
                experiment = launch.call_args.args[2]
                self.assertEqual(experiment.emergence, enabled)
                self.assertEqual(experiment.matter_coupling, 0)
                self.assertTrue(launch.call_args.kwargs['worker'])

    def test_help_and_readout(self):
        panel = MatterOverlay()
        self.assertEqual([key for key, _ in panel.keys[-5:]], ['E', 'LMB', 'RMB', 'SCROLL', 'CLICK'])
        dest = pygame.Surface((400, 400))
        for tag in (None, identity(self.u, 1), -1):
            panel.follow = tag
            panel.draw_links(dest, [self.u], (200, 200), dest.get_rect(), dest.get_size())
            self.assertEqual(panel.lines[0][0].split(), ['Universe', '0', 'Molecular', 'cloud'])
            self.assertEqual(panel.lines[2][0].split(), ['1', 'neighbor', 'mass', '1.00'])

    def test_clock_and_matter_readouts_stack(self):
        from sim import render

        if not pygame.font.get_init():
            pygame.font.init()
            self.addCleanup(pygame.font.quit)
        self.enterContext(patch.object(render, '_hotkeys_font', None))
        panel = MatterOverlay()
        self.assertEqual(dict(panel.keys)['LMB'], 'Select matter')
        self.assertEqual(dict(panel.keys)['RMB'], 'Largest mass')
        dest = pygame.Surface((640, 480))
        offset = (320, 240)
        panel.draw_links(dest, [self.u], offset, dest.get_rect(), dest.get_size())
        single = panel.draw(dest, self.state, offset, (1, 1))
        panel.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
        stacked = panel.draw(dest, self.state, offset, (1, 1))
        self.assertGreater(stacked.top, single.bottom)
        self.assertEqual(stacked.left, single.left)
        panel.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
        self.assertEqual(panel.draw(dest, self.state, offset, (1, 1)), single)

    def test_real_entities_and_graph_growth(self):
        u = self.u
        self.assertEqual(measure(u)['ball'], [1, 2])
        self.assertEqual(measure(u, 2)['ball'], [1])
        u.clouds.spawn(1, 1, physics.PROTOSTAR_THRESHOLD, elem=0)
        u.black_holes.append(entities.BlackHole(4, 2, 5000))
        u.neutron_stars.append(entities.NeutronStar(-1, 1, 40))
        u.magnetars.append(entities.Magnetar(2, -1, 30))
        u.white_dwarfs.append(entities.WhiteDwarf(0, 0, 15))
        self.run.attach(self.state)
        g = MatterGraph(u)
        self.assertEqual(
            [name(u, i) for i in range(3, 8)],
            ['Star', 'Black hole', 'Neutron star', 'Magnetar', 'White dwarf'],
        )
        self.assertEqual(measure(u)['kind'], 'Black hole')
        self.assertEqual(len(g.mass), self.state.entity_count())
        np.testing.assert_allclose(g.weights.sum(axis=0), 1.0)
        np.testing.assert_allclose(g.scatter(g.mass), u.timeline.model.density)
        self.assertAlmostEqual(g.mass.sum(), self.state.total_mass())
        self.assertEqual(g.growth(0), [1, 7])
        self.assertTrue(g.overlap(0)[4] > 0)

    def test_field_mixing_conservation_and_empty_sites(self):
        u = self.u
        g = MatterGraph(u)
        field = np.arange(g.size, dtype=float).reshape(g.shape)
        fallback = neighbors(field)
        rho = g.scatter(g.mass)
        new = g.mix(field, fallback)
        self.assertAlmostEqual(np.sum(rho * field), np.sum(rho * new))
        np.testing.assert_array_equal(new[rho == 0], fallback[rho == 0])
        np.testing.assert_allclose(g.mix(field * 0 + 1, field * 0 + 1), 1.0)
        u.clouds.n = 0
        np.testing.assert_array_equal(MatterGraph(u).mix(field, fallback), fallback)
        self.assertEqual(measure(u)['entities'], 0)

    def test_feedback_uses_draft_and_changes_clocks(self):
        for weight in (-1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                Experiment('coupled', matter_coupling=weight)
        with self.assertRaises(ValueError):
            Experiment('async', matter_coupling=0.5)
        t = self.u.timeline
        baseline = t.prepare(self.u, 1 / 60)
        self.run.matter_coupling = 1.0
        before = t.depth.copy()
        altered = t.prepare(self.u, 1 / 60)
        np.testing.assert_array_equal(t.depth, before)
        self.assertFalse(np.array_equal(baseline.rate, altered.rate))
        self.assertFalse(np.array_equal(baseline.gradient[0], altered.gradient[0]))
        self.assertTrue(np.isfinite(altered.rate).all())

    def test_transfer_worker_and_clock_input(self):
        u = self.u
        other = self.world()
        u.timeline.spawn(other, (1, 1))
        tag = identity(u, 1)
        u.clouds.move_rows(other.clouds, [1])
        self.assertIsNone(locate(u, tag))
        state, _ = pickle.loads(snapshot(self.state, []))
        self.assertEqual(locate(state.universes[1], tag), 0)
        self.assertEqual(measure(state.universes[1])['ball'], [1])
        panel = MatterOverlay()
        dest = pygame.Surface((400, 400))
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(201, 200))
        panel.handle(click)
        panel.draw_links(dest, state.universes, (200, 200), dest.get_rect(), dest.get_size())
        self.assertEqual(panel.follow, tag)
        self.assertEqual(len(panel.markers), 2)
        panel.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
        panel.handle(click)
        self.assertIsNone(panel.pick)
        self.assertEqual(panel.pending, (1, (201, 200)))
        panel.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e))
        panel.draw_links(dest, state.universes, (200, 200), dest.get_rect(), dest.get_size())
        self.assertFalse(panel.markers)
