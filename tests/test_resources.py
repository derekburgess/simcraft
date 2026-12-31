import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np

from sim import entities, gravity, physics, resources
from sim.accounting import Ledger, inventory
from sim.hyperspace.evolution import Experiment
from sim.rng import serialize_state
from sim.sim import step_multiverse

DT = 1/60


def world(x=0):
    ring = physics.Barrier((x, 0), (200, 200), 240)
    ring.radii.fill(100)
    return physics.Universe(ring)


def gas(u, x, m=2, elem=0, vy=0, age=0):
    c = u.clouds
    i = c.spawn(x, 0, m, elem=elem, vy=vy)
    c.emission_count[i] = physics.MOLECULAR_CLOUD_EMISSION_COUNT
    c.tau[i] = age


def start(worlds, mode='compact', history_window=None, history_limit=None, **limits):
    state = physics.SimulationState()
    state.universes = worlds
    run = Experiment('coupled', accounting=Ledger(strict=True), seed=5001,
                     history_window=history_window, history_limit=history_limit,
                     policy=resources.Policy(mode, **limits))
    run.attach(state)
    return state, run


def signature(s, run):
    report = run.accounting.snapshot()
    if report:
        report.pop('resources', None)  # Policy labels can differ between matched runs.
    return pickle.dumps((serialize_state(s), run.elapsed, run.ticks, run.records,
                         report, random.getstate(), np.random.get_state(),
                         run.rng.getstate(), entities.entity_id_counter,
                         run.history.edges if run.history else None,
                         [(u.clouds._ids[:u.clouds.n], u.clouds._next, u.event_log, u.black_hole_pulses,
                           [h.id for h in u.pending_rip_bhs], u.timeline.age, u.timeline.depth, u.clouds.TAU, u.clouds.GIANT,
                           u.clouds.SHOCK, u.clouds.emission_count[:u.clouds.n]) for u in s.universes]))


class ResourcesTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(gravity, 'GPU_GRAVITY_ENABLED', False))
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        random.seed(88)
        np.random.seed(88)

    def test_validation(self):
        for options in [dict(mode='other'), dict(local=0), dict(local=1.5), dict(holes=float('inf')),
                        dict(local=5, total=4), dict(universes=9), dict(mode='legacy', local=500)]:
            with self.assertRaises(ValueError):
                resources.Policy(**{'mode': 'compact', **options})
        self.assertEqual(resources.Policy('resolved').local, 4096)

    def test_conservative_pairs_and_permutations(self):
        for reverse in [True, False]:
            u = world()
            gas(u, 19, 2, vy=.3, age=1)
            gas(u, 21, 3, vy=-.1, age=1.01)
            gas(u, 25, 2, elem=1)
            if reverse:
                u.clouds.select([2, 1, 0])
            s, run = start([u], local=2)
            run.accounting.begin(s)
            before = inventory(u)
            resources.enforce([u], run.policy)
            run.accounting.finish(s, DT)
            c = u.clouds
            i = np.argmax(c.M)
            self.assertEqual(c.n, 2)
            self.assertEqual(c.M[i], 5)
            self.assertAlmostEqual(c.X[i], 20.2)
            self.assertAlmostEqual(c.TAU[i], 1.006)
            delta = inventory(u)-before
            np.testing.assert_allclose(delta[:3], 0, atol=1e-12)
            self.assertLess(delta[4], 0)
            self.assertAlmostEqual(resources.metrics(u)['unresolved_lz'], delta[3])
            report = run.accounting.snapshot()['global_balance']
            self.assertEqual(report['created']+report['removed'], 0)
            self.assertAlmostEqual(report['causes']['cloud_reduction']['kinetic'], delta[4])

    def test_protected_and_thresholds(self):
        for column, value in [('is_star', True), ('has_civ', True), ('shock', 1.), ('giant', 1.),
                              ('emission_count', 0), ('elem', 1), ('mass', 22), ('vx', 1.),
                              ('mass', float('nan')), ('tau', .03), ('x', 30)]:
            u = world()
            gas(u, 0)
            gas(u, 1)
            getattr(u.clouds, column)[0] = value
            self.assertFalse(resources.candidates(u), column)
        u = world()
        u.clouds.spawn(1, 0, 1)
        u.clouds.spawn(1, 0, 1)
        self.assertFalse(resources.candidates(u))

    def test_dense_global_quota_and_empty(self):
        a, b = world(), world(500)
        for u, n in [(a, 128), (b, 64)]:
            for _ in range(n):
                gas(u, u.barrier.center[0])
        s, run = start([a, b], local=128, total=144)
        resources.enforce([], run.policy)
        resources.enforce(s.universes, run.policy)
        self.assertEqual((a.clouds.n, b.clouds.n), (96, 48))
        self.assertEqual(s.total_mass(), 384)
        resources.enforce(s.universes, run.policy)
        self.assertEqual(run.summary()['totals']['reductions'], 48)

    def test_exact_then_overflow_atomic_reset(self):
        for mode in ('compact', 'resolved'):
            u = world()
            gas(u, -30)
            s, run = start([u], mode, local=1)
            run.step(s, [], DT)
            gas(u, 30, elem=1)
            prior = signature(s, run)
            for _ in range(2):
                with self.assertRaisesRegex(resources.CapacityStop, 'Cloud capacity'):
                    step_multiverse(s, [], DT)
                self.assertEqual(prior, signature(s, run))
                self.assertIsNone(u.budget)
            self.assertEqual(run.summary()['capacity_stops'], 1)
            u.clouds.keep(np.array([True, False]))
            run.attach(s)
            run.step(s, [], DT)
            self.assertIsNone(run.stop_reason)
            self.assertEqual(run.ticks, 1)

    def test_late_ejecta_and_staging(self):
        for limit in [1, resources.STAGING]:
            u = world()
            u.white_dwarfs = [physics.WhiteDwarf(x, 0, 15) for x in (0, 1)]
            s, run = start([u], 'resolved', local=1)
            prior = signature(s, run)
            with patch.object(resources, 'STAGING', limit), self.assertRaises(resources.CapacityStop):
                run.step(s, [], DT)
            self.assertEqual(prior, signature(s, run))
            self.assertEqual(len(u.white_dwarfs), 2)
            self.assertIsNone(u.budget)

    def test_blocked_and_completed_child(self):
        u = world()
        h = physics.BlackHole(0, 0, 100)
        u.black_holes.append(h)
        u.pending_rip_bhs.append(h)
        for x in range(4):
            gas(u, x)
        s, run = start([u], 'resolved', universes=1)
        prior = signature(s, run)
        with self.assertRaisesRegex(resources.CapacityStop, 'Universe'):
            run.step(s, [], DT)
        self.assertEqual(prior, signature(s, run))
        self.assertEqual(run.capacity['resource'], 'universes')
        s, run = start([u], 'compact', universes=1)
        physics.process_universe_spawns(s)
        self.assertEqual(u.pending_rip_bhs, [h])
        self.assertIsNone(h.child_universe)
        self.assertEqual(run.summary()['totals']['blocked_births'], 1)
        s, run = start([u], 'resolved')
        physics.process_universe_spawns(s)
        self.assertIs(h.child_universe.timeline.run.policy, run.policy)
        self.assertEqual(s.total_mass(), 108)

    def test_rollback_after_child_birth(self):
        u = world()
        h = physics.BlackHole(0, 0, 190)
        u.black_holes.append(h)
        u.pending_rip_bhs.append(h)
        for x in [-80, -40, 40, 80]:
            gas(u, x)
        worlds = [u]
        s, run = start(worlds, 'resolved', local=1, total=3)
        prior = signature(s, run)
        with self.assertRaisesRegex(resources.CapacityStop, 'total 4/3'):
            run.step(s, [], DT)
        self.assertEqual(worlds, [u])
        self.assertIsNone(h.child_universe)
        self.assertEqual(u.pending_rip_bhs, [h])
        self.assertEqual(signature(s, run), prior)
        self.assertEqual(run.records[0]['descendants'], 0)
        self.assertIsNone(u.budget)

    def test_missing_accounting_entry_still_detected_after_reduction(self):
        u = world()
        gas(u, 0)
        gas(u, 1)
        s, run = start([u], local=1)
        run.accounting.begin(s)
        u.clouds.mass[0] += 3
        resources.enforce([u], run.policy)
        with self.assertRaisesRegex(ArithmeticError, 'global mass residual'):
            run.accounting.finish(s, DT)
        self.assertEqual(run.accounting.snapshot()['global_balance']['residual']['mass'], 3)

    def test_sixth_hole_and_unrelated_supernova(self):
        for mode, limit, rolls in [('resolved', 6, [0., .99]), ('resolved', 5, [.99, 0.]),
                                   ('legacy', None, []), ('resolved', 5, [0., .99])]:
            u = world()
            u.black_holes = [physics.BlackHole(10*i, 0, 50) for i in range(5)]
            u.clouds.spawn(90, 0, 48, elem=0)
            s, run = start([u], mode, holes=limit)
            u.timeline.dt.fill(DT)
            draws = iter(rolls)
            with patch.object(random, 'random', side_effect=lambda: next(draws, .5)):
                if limit == 5 and rolls[0] == 0:
                    with self.assertRaises(resources.CapacityStop):
                        physics.update_entities(u, DT)
                    continue
                physics.update_entities(u, DT)
            stats = run.summary()['totals']
            self.assertEqual(len(u.black_holes), 6 if limit == 6 else 5)
            self.assertEqual(stats['skipped_candidates'], int(mode == 'legacy'))
            self.assertEqual(stats['supernovae'], int(limit == 5))

    def test_history_observes_kicks_and_expires_by_commit(self):
        u = world()
        u.magnetars.append(m := entities.Magnetar(-50, 0, 20))
        gas(u, 0, elem=6)
        gas(u, 5)
        s, run = start([u], 'resolved', history_window=3)
        h, c = run.history, u.clouds
        a, unrelated = map(int, c._ids[:2])
        key = (h.generation, 0, m.id, a)
        run.step(s, [], DT)
        self.assertEqual(h.pair(*key)[:3], (1, 1, 1))
        self.assertIsNone(h.pair(h.generation, 0, m.id, unrelated))
        c.select([1, 0])
        h.kicks(0, m.id, [a, a])
        run.step(s, [], DT)
        self.assertEqual(h.pair(*key)[:3], (1, 2, 2))
        c.x[1], m.x = 85, -85
        for tick in (3, 4):
            run.step(s, [], DT)
            report = h.report([u], tick)['worlds'][0]
            self.assertEqual((report['active'], report['without_overlap']), (0, 1))
            self.assertEqual(h.pair(*key).last, 2)
        run.step(s, [], DT)
        self.assertEqual(h.expired, 1)
        self.assertIsNone(h.pair(*key))
        run.attach(s)
        self.assertFalse(h.edges)
        self.assertNotEqual(key[0], h.generation)

    def test_history_identity_and_transfer(self):
        u, v = world(), world(500)
        u.magnetars.append(m := entities.Magnetar(-50, 0, 20))
        for x in (0, 20):
            gas(u, x, elem=6)
        gas(v, 500)
        s, run = start([u, v], 'resolved', history_window=10)
        h, c = run.history, u.clouds
        first, second = map(int, c._ids[:2])
        run.step(s, [], DT)
        self.assertEqual(len(h.edges[0]), 2)
        c.select([1])
        gas(u, 30)
        self.assertNotIn(c._ids[1], (first, second))
        m.field_time = 0
        run.step(s, [], DT)
        star = u.neutron_stars[0]
        self.assertEqual(h.pair(h.generation, 0, star.id, second).first, 1)
        self.assertEqual(h.retired, 1)
        c.move_rows(v.clouds, [0])
        self.assertEqual(v.clouds._ids[1], second)
        run.step(s, [], DT)
        self.assertFalse(any(h.edges.values()))
        self.assertEqual(h.retired, 2)

    def test_history_merger_keeps_only_survivor(self):
        u = world()
        u.magnetars.append(m := entities.Magnetar(-50, 0, 20))
        gas(u, 0, elem=6)
        gas(u, 20, elem=6)
        s, run = start([u], 'resolved', history_window=3)
        run.step(s, [], DT)
        c, h = u.clouds, run.history
        first, second = map(int, c._ids[:2])
        c.x[1], c.y[1] = c.x[0], c.y[0]
        with patch.object(physics.merge_candidates, '_successful_trials', return_value=[np.array([1])]), \
                patch.object(u.timeline, 'collisions', return_value=(1., None)):
            run.step(s, [], DT)
        self.assertEqual(h.ancestry[0], ((first, second),))
        self.assertEqual(h.pair(h.generation, 0, m.id, first).count, 2)
        self.assertIsNone(h.pair(h.generation, 0, m.id, second))

    def test_history_atomic_limit(self):
        for args in [dict(history_window=0), dict(history_limit=2), dict(history_window=2, history_limit=1)]:
            with self.assertRaises(ValueError):
                Experiment(**args)
        with self.assertRaises(ValueError):
            Experiment(policy=resources.Policy('compact'), history_window=2)
        u = world()
        u.magnetars.append(entities.Magnetar(-50, 0, 20))
        gas(u, 0, elem=6)
        s, run = start([u], 'resolved', history_window=2, history_limit=1)
        run.step(s, [], DT)
        gas(u, 20, elem=6)
        before = signature(s, run)
        with self.assertRaises(resources.CapacityStop):
            run.step(s, [], DT)
        self.assertEqual(before, signature(s, run))
        self.assertEqual(run.capacity, dict(resource='history', requested=2, available=1,
                                           world=0, attempted_tick=2, committed_tick=1))
        self.assertFalse(run.history.pending)

    def test_collapse_rejected_after_clock_advance(self):
        u = world()
        u.black_holes = [physics.BlackHole(10*i, 0, 50) for i in range(5)]
        gas(u, 90, m=48)
        s, run = start([u], 'resolved', holes=5, history_window=3)
        before = signature(s, run)
        with (patch.object(physics, 'BLACK_HOLE_CHANCE', 1.),
              patch.object(random, 'random', return_value=.99),
              self.assertRaises(resources.CapacityStop)):
            run.step(s, [], DT)
        self.assertEqual(before, signature(s, run))
        self.assertEqual(run.capacity, dict(resource='holes', requested=6, available=5,
                                           world=0, attempted_tick=1, committed_tick=0))

    def test_total_and_holes_atomic(self):
        for kind in ('total', 'holes'):
            u, v = world(), world(500)
            gas(u, 0)
            gas(v, 500)
            if kind == 'holes':
                u.black_holes = [physics.BlackHole(x, 0, 50) for x in (-80, 80)]
            s, run = start([u, v], 'resolved', local=1, total=1, holes=1, history_window=2)
            before = signature(s, run)
            with self.assertRaises(resources.CapacityStop):
                run.step(s, [], DT)
            self.assertEqual(before, signature(s, run))
            self.assertEqual(run.capacity['resource'], kind)

    def test_pacing_and_replay(self):
        def replay(mode, cores, busy):
            random.seed(101)
            np.random.seed(101)
            u = world()
            for i in range(20):
                gas(u, i*3)
            with patch.object(physics, 'UNIVERSE_MAX_COUNT', cores):
                if busy:
                    u.clouds._ensure(4000)
                s, run = start([u], mode, local=2048 if busy else 4096)
                pacing = resources.Pacing(60)
                for i in range(60):
                    run.step(s, [], DT)
                    if busy is not None:
                        pacing.sample(DT, .01 if busy else .002, 1, .012 if busy else .001, 0)
                        pacing.due(i*DT)
                if busy:
                    self.assertEqual(pacing.hz, 30)
                    for _ in range(5):
                        pacing.sample(1, .12, 60, .002, 0)
                    self.assertEqual(pacing.hz, 60)
                return signature(s, run)
        self.assertEqual(replay('resolved', 2, None), replay('resolved', 64, True))
        self.assertEqual(replay('compact', 4, False), replay('resolved', 4, False))

    def test_blocked_gravity_exact(self):
        x, y, m = np.random.random((3, 257))
        fx, fy = gravity.forces_brute(x, y, m)
        dx, dy = x[None, :]-x[:, None], y[None, :]-y[:, None]
        d2 = dx*dx+dy*dy+gravity.BARNES_HUT_SOFTENING**2
        f = gravity.MOLECULAR_CLOUD_GRAVITY_CONSTANT*m[:, None]*m[None, :]/d2
        for axis, values in [(dx, fx), (dy, fy)]:
            np.testing.assert_array_equal(values, (axis*(1/np.sqrt(d2))*f).sum(axis=1))
