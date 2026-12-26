from copy import deepcopy
import random
import unittest
from unittest.mock import patch

import numpy as np

from sim import entities, fields, gravity, merge_candidates, physics
from sim.accounting import Ledger, rows
from sim.hyperspace.evolution import Experiment
from sim.rng import serialize_state
from sim.sim import step_multiverse

DT = 1/60


def universe(x=0):
    ring = physics.Barrier((x, 0), (200, 200), 240)
    ring.radii.fill(100)
    return physics.Universe(ring)


class AccountingTests(unittest.TestCase):
    def setUp(self):
        py, npstate = random.getstate(), np.random.get_state()
        self.addCleanup(random.setstate, py)
        self.addCleanup(np.random.set_state, npstate)
        random.seed(100)
        np.random.seed(100)
        self.enterContext(patch.object(gravity, 'GPU_GRAVITY_ENABLED', False))
        self.s = physics.SimulationState()
        self.u = universe()
        self.s.universes.append(self.u)
        self.c = self.u.clouds
        self.ledger = self.s.ledger = Ledger(strict=True)

    def close(self):
        self.ledger.finish(self.s, DT)
        result = self.ledger.snapshot()
        self.assertFalse(result['breached'])
        self.assertAlmostEqual(result['mass_crosscheck'], 0.)
        return result['global_balance']

    def test_rejected_clock_retry_matches_clean_tick(self):
        def advance(reject):
            random.seed(2026)
            np.random.seed(2026)
            state = physics.SimulationState()
            state.universes = [universe(), universe(500)]
            for i, u in enumerate(state.universes):
                u.clouds.spawn(i * 500, 0, 5)
            run = Experiment('coupled', accounting=Ledger(strict=True))
            run.attach(state)
            if reject:
                rates = iter([1., -1.])
                with patch.object(run, 'clock', lambda d, *_: np.full_like(d, next(rates))):
                    with self.assertRaises(FloatingPointError):
                        run.step(state, [], DT)
                self.assertIsNone(run.accounting.snapshot())
                self.assertEqual(run.elapsed, 0)
                for u in state.universes:
                    self.assertIsNone(u.budget)
                    self.assertEqual(u.timeline.time, 0)
                    self.assertEqual(u.timeline.record['elapsed'], 0)
                    self.assertFalse(u.timeline.age.any())
                    self.assertEqual(u.clouds.tau[0], 0)
            run.step(state, [], DT)
            return (serialize_state(state), run.records, run.accounting.snapshot(),
                    [u.timeline.age.tobytes() for u in state.universes])

        self.assertEqual(advance(True), advance(False))

    def test_async_sampling_failure_does_not_commit_queue_or_budgets(self):
        from sim.hyperspace.evolution import Timeline
        self.s.universes.append(universe(500))
        for u in self.s.universes:
            u.clouds.spawn(0, 0, 5)
        run = Experiment('async', accounting=self.ledger)
        run.attach(self.s)
        t = self.u.timeline
        queue, depth = t.events.queue.copy(), t.depth.copy()
        with patch.object(Timeline, 'at', side_effect=[np.array([DT]), np.array([np.nan])]):
            with self.assertRaises(ValueError):
                run.step(self.s, [], DT)
        self.assertEqual(t.events.queue, queue)
        np.testing.assert_array_equal(t.depth, depth)
        self.assertTrue(all(u.budget is None for u in self.s.universes))
        self.assertEqual(self.ledger.tick, 0)
        run.step(self.s, [], DT)
        self.assertGreater(t.events.count, 0)
        self.assertEqual(self.ledger.tick, 1)

    def test_stale_state_rejected_by_both_step_paths(self):
        for entry in ('experiment', 'multiverse'):
            with self.subTest(entry=entry):
                stale, active = physics.SimulationState(), physics.SimulationState()
                for state in (stale, active):
                    u = universe()
                    u.clouds.spawn(0, 0, 5)
                    state.universes.append(u)
                run = Experiment(accounting=self.ledger, clock=lambda d, *_: np.ones_like(d))
                run.attach(stale)
                run.attach(active)
                records = deepcopy(run.records)
                previous = self.ledger.snapshot(previous=True)
                step = run.step if entry == 'experiment' else step_multiverse
                with self.assertRaisesRegex(ValueError, 'active state'):
                    step(stale, [], DT)

                self.assertEqual(run.elapsed, 0)
                self.assertEqual(run.records, records)
                self.assertEqual(self.ledger.tick, 0)
                self.assertEqual(self.ledger.elapsed, 0)
                self.assertIsNone(self.ledger.snapshot())
                self.assertEqual(self.ledger.snapshot(previous=True), previous)
                for state in (stale, active):
                    u = state.universes[0]
                    self.assertIsNone(u.budget)
                    self.assertEqual(u.timeline.time, 0)
                    self.assertFalse(u.timeline.age.any())
                    self.assertEqual(u.clouds.tau[0], 0)

                step(active, [], DT)
                self.assertEqual(run.elapsed, DT)
                self.assertEqual(active.universes[0].timeline.time, DT)
                self.assertEqual(active.universes[0].clouds.tau[0], DT)
                self.assertEqual(self.ledger.tick, 1)
                self.assertFalse(self.ledger.snapshot()['breached'])

    def test_same_state_can_be_reattached(self):
        self.c.spawn(0, 0, 5)
        run = Experiment(accounting=self.ledger)
        run.attach(self.s)
        run.step(self.s, [], DT)
        first = self.ledger.snapshot()
        run.attach(self.s)
        self.assertEqual(run.elapsed, 0)
        self.assertEqual(self.u.timeline.time, 0)
        self.assertEqual(run.records, [self.u.timeline.record])
        self.assertEqual(self.ledger.tick, 0)
        self.assertIsNone(self.ledger.snapshot())
        self.assertEqual(self.ledger.snapshot(previous=True), first)
        step_multiverse(self.s, [], DT)
        self.assertEqual(run.elapsed, DT)
        self.assertEqual(self.u.timeline.time, DT)
        self.assertEqual(self.ledger.tick, 1)

    def test_direct_multiverse_uses_attached_experiment(self):
        self.c.spawn(0, 0, 5)
        run = Experiment(accounting=self.ledger, interaction_rule='harmonic',
                         clock=lambda d, *_: np.full_like(d, .5))
        run.attach(self.s)
        with self.assertRaisesRegex(ValueError, 'preobserved'):
            physics.step(self.u, self.u.barrier, DT)
        for i in (1, 2):
            step_multiverse(self.s, [], DT)
            report = self.ledger.snapshot()
            self.assertEqual(report['interaction_rule'], 'harmonic')
            self.assertEqual(report['elapsed'], i * DT)
            self.assertEqual(self.u.timeline.time, run.elapsed)
            self.assertEqual(run.elapsed, i * DT)
            self.assertAlmostEqual(self.c.tau[0], i * DT / 2)

    def test_one_sided_internal_transfers(self):
        for sign in (-1, 1):
            self.ledger.reset()
            self.c.spawn(0, 0, 5)
            self.ledger.begin(self.s)
            matter = rows(self.c, 0)
            if sign < 0:
                self.u.budget.event('stream', before=matter, transfer=True)
                self.c.keep(np.array([False]))
            else:
                self.u.budget.event('stream', after=matter, transfer=True)
                self.c.spawn(0, 0, 5)
            with self.assertRaisesRegex(ArithmeticError, 'tick 1.*internal transfer'):
                self.ledger.finish(self.s, DT)
            report = self.ledger.snapshot()
            self.assertFalse(report['universes'][0]['breached'])
            balance = report['global_balance']
            self.assertEqual(balance['first_offending_tick'], 1)
            self.assertEqual(balance['residual']['mass'], 5 * sign)
            self.assertEqual(balance['transfer_imbalance'], 5 * sign)

    def test_mismatched_transfer_categories(self):
        self.c.spawn(0, 0, 5)
        self.ledger.begin(self.s)
        self.u.budget.event('stream', before=rows(self.c), transfer=True)
        self.u.budget.event('rip', after=rows(self.c), transfer=True)
        with self.assertRaisesRegex(ArithmeticError, 'stream transfer'):
            self.ledger.finish(self.s, DT)
        report = self.ledger.snapshot()['global_balance']
        self.assertEqual(report['residual']['mass'], 0)
        self.assertEqual(report['transfer_imbalance'], 0)
        self.assertEqual(report['transfer_by_cause'], {'stream': -5, 'rip': 5})

    def test_free_motion_and_missing_mass(self):
        self.c.spawn(1, 2, 3, vx=4, vy=-1)
        self.ledger.begin(self.s)
        self.c.X += self.c.VX * DT
        self.c.Y += self.c.VY * DT
        report = self.close()
        self.assertEqual(report['opening']['orbital_lz'], -27)
        self.assertEqual(report['opening']['kinetic'], 25.5)
        np.testing.assert_allclose(list(report['residual'].values()), 0., atol=1e-12)
        self.ledger.begin(self.s)
        self.c.mass[0] += 2.25
        with self.assertRaisesRegex(ArithmeticError, 'tick 2'):
            self.ledger.finish(self.s, DT)
        report = self.ledger.snapshot()['global_balance']
        self.assertEqual(report['first_offending_tick'], 2)
        self.assertEqual(report['residual']['mass'], 2.25)
        self.assertEqual(report['peak']['mass'], 2.25)
        report['peak']['mass'] = 0
        self.assertEqual(self.ledger.snapshot()['global_balance']['peak']['mass'], 2.25)

    def test_local_faults_cannot_cancel(self):
        v = universe(300)
        self.s.universes.append(v)
        self.c.spawn(0, 0, 5)
        v.clouds.spawn(300, 0, 5)
        self.ledger.begin(self.s)
        self.c.mass[0] += 1
        v.clouds.mass[0] -= 1
        with self.assertRaises(ArithmeticError):
            self.ledger.finish(self.s, DT)
        self.assertEqual(self.ledger.snapshot()['global_balance']['residual']['mass'], 0)
        self.assertTrue(all(r['breached'] for r in self.ledger.snapshot()['universes']))

    def test_capped_merger_and_kinetic_loss(self):
        for shock in (False, True):
            self.c.spawn(0, 0, 7, elem=1, vx=5)
            self.c.spawn(0, 0, 5, elem=0, vx=-7)
            self.c.TAU[:] = [9, 4]
            self.c.SHOCK[:] = 1
            self.ledger.begin(self.s)
            with patch.object(merge_candidates, 'MOLECULAR_CLOUD_MAX_MASS', 10), \
                 patch.object(physics, 'MOLECULAR_CLOUD_MAX_MASS', 10), \
                 patch.object(physics, 'MOLECULAR_CLOUD_MERGE_CHANCE', 2.), \
                 patch.object(physics, 'SHOCK_MERGE_CHANCE', 2.):
                (physics._triggered_mergers if shock else physics.handle_collisions)(self.u)
            result = self.close()
            event = result['causes']['shock_merge' if shock else 'cloud_merge']
            self.assertEqual(event['removed'], 2)
            self.assertEqual(event['kinetic'], -210)
            self.assertEqual(event['px'], 0)
            self.assertEqual(result['closing']['mass'], 10)
            np.testing.assert_array_equal(self.c.TAU, [9])
            self.c.select([])

    def test_boost_clip_and_trimming(self):
        self.c.spawn(0, 0, 1, elem=0)
        self.c.spawn(1, 1, 60)
        self.c.mass[0] = 46
        self.c.tau[0] = 8
        self.ledger.begin(self.s)
        self.c.refresh(self.u.budget)
        events = self.close()['causes']
        self.assertEqual(events['cloud_clip']['removed'], 12)
        self.assertEqual(events['protostar_net_boost']['created'], 2)
        self.assertEqual(self.c.tau[0], 8)
        self.ledger.begin(self.s)
        with patch.object(physics, 'MULTIVERSE_MAX_CLOUDS', 1):
            physics.enforce_total_cloud_cap(self.s)
        self.assertEqual(self.close()['causes']['global_trim']['removed'], 48)

    def test_retirement_and_ejecta(self):
        self.c.spawn(0, 0, 30, vx=2)
        self.c.giant[0] = .001
        self.c.tau[0] = 10
        self.ledger.begin(self.s)
        physics.update_entities(self.u, DT)
        result = self.close()
        event = result['causes']['stellar_retirement']
        self.assertEqual(event['input_mass'], 30)
        self.assertAlmostEqual(event['output_mass'], self.s.total_mass())
        self.assertEqual(self.u.white_dwarfs[0].tau, 0.)
        np.testing.assert_array_equal(self.c.TAU, 0.)

    def test_capture_growth_and_delayed_compact_removal(self):
        hole = physics.BlackHole(0, 0, 100)
        self.u.black_holes.extend([hole, physics.BlackHole(0, 0, 10)])
        self.u.white_dwarfs.append(physics.WhiteDwarf(0, 0, 9))
        self.c.spawn(0, 0, 1)
        with patch.object(physics, 'MOLECULAR_CLOUD_EMISSION_CHANCE', 0):
            step_multiverse(self.s, [], DT)
        event = self.ledger.snapshot()['global_balance']['causes']
        self.assertEqual(event['cloud_capture']['removed'], 1.)
        self.assertEqual(event['hole_merger_capture']['removed'], 10.)
        self.assertEqual(event['compact_capture']['removed'], 9.)
        self.assertGreater(event['accretion_growth']['created'], 0.)
        self.assertGreater(event['hole_decay']['removed'], 0.)
        self.assertAlmostEqual(self.s.total_mass(), hole.mass)

    def test_rip_reaping_and_reset(self):
        self.c.spawn(0, 0, 5, vx=3)
        self.c.spawn(4, 1, 5, vx=3)
        self.c.TAU[:] = 7
        h = physics.BlackHole(0, 0, 100)
        self.u.pending_rip_bhs.append(h)
        run = Experiment('coupled', accounting=self.ledger, interaction_rule='slowest')
        run.attach(self.s)
        self.ledger.begin(self.s)
        physics.process_universe_spawns(self.s)
        report = self.close()
        self.assertEqual(report['closing']['mass'], 10)
        self.assertEqual(report['imported'], 5)
        self.assertEqual(report['exported'], 5)
        self.assertEqual(report['causes']['rip_remap']['px'], -15)
        a, b = self.ledger.snapshot()['universes']
        self.assertEqual((a['exported'], b['imported']), (5, 5))
        self.assertEqual(b['lifetime']['mean'], 7)
        self.assertEqual(b['elapsed'], 0)
        self.assertEqual(b['interaction_rule'], 'slowest')
        self.ledger.begin(self.s)
        h.child_universe.barrier.radii.fill(1)
        physics.reap_dead_universes(self.s)
        self.assertEqual(self.close()['causes']['reap_crunch']['removed'], 5)
        run.attach(physics.initialize_state())
        self.assertIsNone(self.ledger.snapshot())
        self.assertEqual(self.ledger.snapshot(previous=True)['tick'], 2)

    def test_wormhole_either_order(self):
        for reverse in (False, True):
            a, b = universe(), universe(500)
            self.s.universes = [b, a] if reverse else [a, b]
            h = physics.BlackHole(0, 0, 50)
            a.black_holes.append(h)
            h.child_universe = b
            a.clouds.spawn(0, 0, 5, vx=1)
            a.clouds.tau[0] = 3
            run = Experiment(accounting=self.ledger)
            run.attach(self.s)
            rates = iter(([.2, .1] if reverse else [.1, .2]) * 2)
            run.clock = lambda depth, *_: np.full_like(depth, next(rates) / DT)
            with patch.object(entities, 'UNIVERSE_STREAM_FRACTION', 1.), \
                 patch.object(physics, 'MOLECULAR_CLOUD_EMISSION_CHANCE', 0):
                step_multiverse(self.s, [], DT)
                self.assertEqual(b.clouds.tau[0], 3.1)
                event = self.ledger.snapshot()['global_balance']['causes']
                self.assertEqual(event['stream']['imported'], 5)
                self.assertEqual(event['stream']['exported'], 5)
                self.assertIn('stream_remap', event)
                step_multiverse(self.s, [], DT)
                self.assertAlmostEqual(b.clouds.tau[0], 3.3)

    def test_boundary_and_empty_statistics(self):
        step_multiverse(self.s, [], DT)
        stats = self.ledger.snapshot()['universes'][0]['lifetime']
        self.assertEqual(stats, dict(count=0, minimum=None, maximum=None, mean=None))
        self.c.spawn(105, 0, 2, vx=3)
        with patch.object(physics, 'MOLECULAR_CLOUD_EMISSION_CHANCE', 0), \
             patch.object(self.u.barrier, 'apply_gravity'):
            step_multiverse(self.s, [], DT)
        event = self.ledger.snapshot()['global_balance']['causes']['boundary']
        self.assertAlmostEqual(event['px'], -6.)
        self.assertAlmostEqual(event['kinetic'], -9.)

    def test_passive_accounting(self):
        def simulate(ledger):
            random.seed(123)
            np.random.seed(123)
            state = physics.initialize_state()
            run = Experiment('coupled', accounting=ledger)
            run.attach(state)
            ticker = []
            for _ in range(12):
                run.step(state, ticker, DT)
            c = state.universes[0].clouds
            return (serialize_state(state), random.getstate(), np.random.get_state()[1].tobytes(),
                    c.TAU.tobytes(), c.GIANT.tobytes(), c.SHOCK.tobytes())
        self.assertEqual(simulate(None), simulate(self.ledger))
