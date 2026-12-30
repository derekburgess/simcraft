import pickle
import random
import unittest

import numpy as np

from sim import entities, gravity, merge_candidates, physics, resources
from sim.display_worker import Owner, snapshot, reuse_sprites
from sim.hyperspace.evolution import Experiment
from tools.shock_probe import Trace, census, measure_impulse, replay_signature, DT
from tools.shock_cohorts import Group, pack, members, emit, pulse, decay, domains


class ShockTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(setattr, entities, 'entity_id_counter', entities.entity_id_counter)
        self.addCleanup(setattr, gravity, 'GPU_GRAVITY_ENABLED', gravity.GPU_GRAVITY_ENABLED)
        gravity.GPU_GRAVITY_ENABLED = False
        random.seed(5001)
        np.random.seed(5001)
        self.state = physics.initialize_state()
        self.run = Experiment('coupled', seed=5001)
        self.run.attach(self.state)
        self.u = self.state.universes[0]

    def test_counterfactuals_read_only(self):
        c = self.u.clouds
        c.n = 0
        for x in [0, 1, 50, 51]:
            c.spawn(x, 0, 1, elem=0)
        c.SHOCK[:] = 1.0
        c.emission_count[:2] = 10
        before = pickle.dumps((c, random.getstate(), np.random.get_state()))
        report = census(self.u)
        self.assertEqual(
            [report[k]['matches'] for k in ('actual', 'ignore_shock', 'ignore_emission', 'both')],
            [0, 1, 0, 2],
        )
        self.assertEqual(before, pickle.dumps((c, random.getstate(), np.random.get_state())))

    def test_observer_passive_and_row_ids_follow_selection(self):
        u = self.u
        u.black_hole_pulses.extend([[960.0, 540.0, 0.0, 100.0] for _ in range(10)])
        run, state = pickle.loads(pickle.dumps((self.run, self.state)))
        before = random.getstate(), np.random.get_state(), entities.entity_id_counter
        with Trace() as probe:
            info = probe.measure(self.run, self.state, [])['exposure'][0]
            self.assertGreater(info['overlapping'], 0)
            ids = probe.rows(u.clouds)
            saved = pickle.dumps((np.random.get_state(), random.getstate()))
            a = [getattr(u.clouds, k).copy() for k in ['X', 'VX', 'M', 'SHOCK', 'TAU']]
            u.clouds.select([3, 1])
            np.testing.assert_array_equal(probe.rows(u.clouds), ids[[3, 1]])
        random.setstate(before[0])
        np.random.set_state(before[1])
        entities.entity_id_counter = before[2]
        run.step(state, [], DT)
        self.assertEqual(saved, pickle.dumps((np.random.get_state(), random.getstate())))
        for actual, key in zip(a, ['X', 'VX', 'M', 'SHOCK', 'TAU']):
            np.testing.assert_array_equal(actual, getattr(state.universes[0].clouds, key))

    def test_snapshot_does_not_alias(self):
        old, _ = pickle.loads(snapshot(self.state, []))
        old.universes[0].clouds.sprites[0] = object()
        new, _ = pickle.loads(snapshot(self.state, []))
        reuse_sprites(old, new)
        self.assertIs(old.universes[0].clouds.sprites[0], new.universes[0].clouds.sprites[0])
        new.universes[0].clouds.X[0] += 1
        self.assertNotEqual(self.u.clouds.X[0], new.universes[0].clouds.X[0])
        owner = Owner(self.state)
        self.assertEqual(owner.execute(0, False, 1)[1], 1)
        self.assertEqual(owner.execute(1, True, 0)[0], 1)
        self.assertEqual(owner.state.experiment.ticks, 0)

    @unittest.skipUnless(merge_candidates.nearby_trials, 'compiled filter')
    def test_exhaustive_ordered_and_triangular(self):
        rng = np.random.default_rng(123)
        x, y = rng.uniform(-60, 60, (2, 70))
        for selected in [None, np.arange(0, len(x), 2, dtype=np.intp)]:
            rows = range(len(x)) if selected is None else selected
            pairs = [(a, b) for a in rows for b in rows if selected is None or b > a]
            expected = [(a, b) for a, b in pairs if abs(x[a] - x[b]) <= 20 and abs(y[a] - y[b]) <= 20]
            got = merge_candidates.nearby_trials(np.arange(len(pairs)), x, y, len(rows), 20, selected)
            self.assertEqual(list(zip(*got)), expected)

    def test_interleaved_groups_and_partial_exhaustion(self):
        groups = [Group(3, 10, 0), Group(2, 0, 9), Group(3, 10, 0)]
        self.assertEqual(pack(members(groups)), groups)
        args = (0, 0, 10, 5, 600, 1.5, DT, 0.43)
        grouped, budget = pulse(groups, *args)
        explicit, reference = pulse(members(groups), *args)
        self.assertEqual(list(members(grouped)), explicit)
        self.assertEqual(budget, reference)
        self.assertLess(budget, 0)
        self.assertEqual(domains(grouped), (64, 15))

    def test_staggered_lingering_clocks_and_emissions(self):
        groups = [Group(3, 0, 0, shock=DT), Group(2, 0, 0, shock=1.0, local_dt=0.0)]
        self.assertEqual(domains(decay(groups, DT)), (25, 1))
        self.assertEqual(domains(decay(groups, 1.0)), (25, 0))
        self.assertEqual(pulse(groups, 0, 0, 10, 1, 1, 1.5, DT)[0], groups)
        rng = np.random.default_rng(87)
        parents, births = emit([Group(1800, 0, 0, shock=1.0), groups[1]], rng)
        self.assertEqual(sum(p.used * p.count for p in parents), len(births))
        self.assertEqual(sum(p.count for p in parents), 1802)
        self.assertEqual(parents[-1], groups[1])
        self.assertTrue(290 < len(births) < 430)
        self.assertTrue(all(b.shock == b.used == 0 for b in births))

    def test_lingering_refresh_and_removal(self):
        c = self.u.clouds
        c.n = 0
        for x in (0.0, 1000.0, 1001.0):
            c.spawn(x, 0, 1, elem=0)
        c.SHOCK[:] = [DT, 1.0, 1.0]
        with Trace(impulses=True) as probe:
            probe.tick = 3
            physics._update_bh_pulses(self.u, self.u.barrier, DT)
            probe.finish_fronts()
            initial = probe.record['exposure'][0]
            self.assertEqual((initial['active'], initial['lingering'], initial['expiring']), (0, 3, 1))
            self.u.launch_wave('kilonova', 990.0, 0.0, 10.0)
            self.u.black_hole_pulses[-1][2] = 9.0
            for tick in (4, 5):
                probe.tick = tick
                probe.begin()
                vx = c.VX.copy()
                physics._update_bh_pulses(self.u, self.u.barrier, DT)
                probe.finish_fronts()
                probe.previous = probe.current
                probe.streaks = probe.next_streaks
                (impulse,) = probe.record['impulses']
                self.assertEqual(impulse['source'], 'kilonova')
                self.assertAlmostEqual(sum(impulse['px']), np.sum(c.M * (c.VX - vx)))
                if tick == 4:
                    c.select([2, 0])
            info = probe.record['exposure'][0]
            self.assertEqual((info['merger']['repeat'], info['active']), (1, 1))
            self.assertEqual(c.SHOCK[0], physics.SHOCK_DURATION)
            self.assertGreater(impulse['absolute'][1], 0)

    def test_impulse_streaks_and_cancellation(self):
        data = measure_impulse(
            np.full(5, 2.0),
            np.array([0.0, 3.0, -3.0, 0.5, 0.0]),
            np.array([0.0, 4.0, -4.0, 0.0, 0.05]),
            np.array([1, 2, 2, 9, 10]),
        )
        self.assertEqual(data['absolute'], [0.0, 20.0, 1.0, 0.1])
        self.assertEqual(data['px'], [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(data['py'], [0.0, 0.0, 0.0, 0.1])
        self.assertEqual(data['histogram'][0][0], 1)
        self.assertEqual(data['histogram'][1][-1], 2)
        self.assertEqual(data['histogram'][3][-2], 1)

    def test_fallback_keeps_survivor_history_and_uses_both_clocks(self):
        from tools.shock_cohorts import explicit_mergers

        groups = [Group(3, 0, 0, used=4, shock=1), Group(1, 0, 0)]
        c = explicit_mergers(groups, 0.0, 1.0, 42)
        self.assertEqual(c.M.tolist(), [3, 1])
        self.assertEqual(c.emission_count[: c.n].tolist(), [4, 0])
        stopped = explicit_mergers([Group(3, 0, 0, shock=1, local_dt=0)], 1.0, 1.0, 42)
        self.assertEqual(stopped.n, 3)

    def test_generation_and_pipe_fallback(self):
        from concurrent.futures import Future
        from unittest.mock import patch
        from sim.display_worker import DisplayWorker

        with patch('sim.display_worker.shared_memory.SharedMemory', side_effect=OSError), patch(
            'sim.display_worker.ProcessPoolExecutor'
        ) as pool:
            worker = DisplayWorker(self.state)
            self.addCleanup(worker.close)
            stale = Future()
            worker.future = stale
            worker.restart()
            stale.set_result((0, 1, 0.0, 0.0, 0.0, None, 'tree', b'not a valid snapshot'))
            self.assertIsNone(worker.poll(1, False))
            self.assertIsNone(worker.slot)
            args = pool.return_value.submit.call_args.args
            self.assertEqual(args[1:], (1, True, 0))
            packet = Future()
            packet.set_result(Owner(self.state).execute(1, True, 0))
            worker.future = packet
            worker.pause()
            self.assertEqual(worker.poll(5, False)[2], 0)
            self.assertIsNone(worker.future)

    def test_conservation_of_regrouping(self):
        explicit = [Group(1, 2, 3, 2.0, 1, 0.7, 3, 0.2, 4, -5)] * 45 + [Group(1, 4, 2, 3.0)] * 20

        def moments(groups):
            return np.sum(
                [
                    [
                        g.count,
                        g.count * g.used,
                        g.mass * g.count,
                        g.mass * g.count * g.element,
                        g.mass * g.count * g.x,
                        g.mass * g.count * g.y,
                        g.mass * g.count * g.vx,
                        g.mass * g.count * g.vy,
                        g.mass * g.count * (g.x * g.vy - g.y * g.vx),
                        0.5 * g.mass * g.count * (g.vx**2 + g.vy**2),
                        g.mass * g.count * g.age,
                    ]
                    for g in groups
                ],
                axis=0,
            )

        groups = pack(explicit)
        for _ in range(10):
            groups = pack(members(groups))
        self.assertEqual(len(groups), 2)
        np.testing.assert_allclose(moments(groups), moments(explicit), atol=1e-10, rtol=1e-12)

    def test_replay_signature_matches_with_trace_and_production(self):
        self.u.black_hole_pulses.extend([[960.0, 540.0, 0.0, 100.0] for _ in range(10)])
        baseline = pickle.dumps(
            (self.run, self.state, random.getstate(), np.random.get_state(), entities.entity_id_counter)
        )

        def replay(timing):
            run, state, rng, np_rng, entities.entity_id_counter = pickle.loads(baseline)
            random.setstate(rng)
            np.random.set_state(np_rng)
            ticker = []
            with Trace(timing, impulses=not timing) as probe:
                for _ in range(5):
                    probe.measure(run, state, ticker)
            return replay_signature(state, ticker)

        self.assertEqual(replay(False), replay(True))


class LauncherTests(unittest.TestCase):
    def test_worker_default_and_overrides(self):
        from unittest.mock import patch
        from sim import sim

        with patch.object(sim, 'pygame'), patch.object(sim.physics, 'initialize_state'), patch.object(
            sim, 'run_simulation'
        ) as launch:
            for flags, enabled in [([], True), (['--worker'], True), (['--no-worker'], False)]:
                with self.subTest(flags=flags), patch('sys.argv', ['simcraft', *flags]):
                    sim.main()
                    self.assertEqual(launch.call_args.kwargs['worker'], enabled)
                    self.assertEqual(launch.call_args.args[2].policy.mode, 'legacy')
