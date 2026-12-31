"""The drawing and frame schedule must not change EMG-001 trajectories."""

import unittest
from unittest.mock import patch

import numpy as np
import pygame as pg

from sim import emergence_ui as ui
from sim.emergence.model import Dynamics, initialize


class EmergenceViewTests(unittest.TestCase):
    def test_launcher(self):
        from sim import sim

        with patch('sys.argv', ['simcraft', '--emg-001']), patch.object(
            sim, 'pygame'
        ) as display, patch.object(sim, 'run_simulation') as run, patch.object(
            sim.physics, 'initialize_state'
        ) as normal:
            sim.main()
            run.assert_called_once()
            self.assertIsInstance(run.call_args.kwargs['graph'], ui.Session)
            self.assertEqual(run.call_args.args, (display.display.set_mode.return_value, None))
            normal.assert_not_called()

    def test_observer_matches_headless(self):
        s = ui.Session()
        m = Dynamics(initialize(ui.N, s.seed)[0], s.seed, 2)
        for _ in range(60):
            s.advance(1 / 60)
        m.sweep()
        self.assertEqual(s.model.snapshot(), m.snapshot())
        s.control(pg.K_UP)
        for _ in range(30):
            s.advance(1 / 30)
        m.sweep()
        m.sweep()
        self.assertEqual(s.model.snapshot(), m.snapshot())
        self.assertEqual(s.model.counts, m.counts)
        self.assertEqual(s.model.rng.getstate(), m.rng.getstate())
        self.assertEqual(s.model.accept.getstate(), m.accept.getstate())
        self.assertEqual(s.model.sweeps, 3)

    def test_pause_restart_and_controls(self):
        s = ui.Session()
        initial = s.model.snapshot()
        s.advance(0.5)
        before = s.model.snapshot()
        positions = s.layout.xy.copy()
        s.control(pg.K_SPACE)
        s.advance(1)
        self.assertEqual(before, s.model.snapshot())
        np.testing.assert_array_equal(positions, s.layout.xy)
        s.control(pg.K_LEFT)
        self.assertLess(s.model.beta, 2)
        self.assertEqual(before, s.model.snapshot())
        s.control(pg.K_n)
        self.assertNotEqual(initial, s.model.snapshot())
        s.control(pg.K_p)
        self.assertEqual(initial, s.model.snapshot())
        s.control(pg.K_SPACE)
        s.advance(1)
        s.control(pg.K_r)
        self.assertEqual(initial, s.model.snapshot())
        self.assertEqual(s.attempts, 0)
        self.assertFalse(s.flashes)

    def test_shared_camera_and_hud_do_not_change_trajectory(self):
        from sim import render

        if not pg.font.get_init():
            pg.font.init()
            self.addCleanup(pg.font.quit)
        for key in ('_hotkeys_font', '_stats_font', '_stats_rng_font', 'RNG_CELL_RECT'):
            self.enterContext(patch.object(render, key, None))
        s = ui.Session()
        s.handle(pg.event.Event(pg.KEYDOWN, key=pg.K_t))
        self.assertTrue(s.visible)
        s.advance(0.5)
        renderer = render.WorldRenderer()
        positions = s.layout.xy.copy()
        with patch.object(pg.mouse, 'get_pos', return_value=(400, 300)):
            for zoom, size in [(1.0, (800, 600)), (0.7, (1024, 640)), (1.8, (1200, 720))]:
                screen = pg.Surface(size)
                renderer.render(screen, None, zoom, 960, 540, overlay=s, scene=s)
                s.draw_help(screen, 0.8)
                s.draw_stats(screen, 60, 0.0)
                self.assertTrue(screen.get_rect().contains(render.RNG_CELL_RECT))
        np.testing.assert_array_equal(positions, s.layout.xy)
        s.advance(0.5)
        headless = Dynamics(initialize(ui.N, s.seed)[0], s.seed, 2)
        headless.sweep()
        self.assertEqual(s.model.snapshot(), headless.snapshot())
