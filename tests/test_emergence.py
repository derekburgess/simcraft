import pickle
import unittest
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.emergence.model import Dynamics, Snapshot, audit, initialize, mismatch, stream
from sim.emergence.controls import periodic, shuffle
from sim.emergence.measure import diffusion, distances, growth, growth_fit


def relabel(s, perm):
    rows = [None] * len(perm)
    q = rows.copy()
    for a, i in enumerate(perm):
        rows[i] = tuple(perm[b] for b in s.g[a])
        q[i] = s.q[a]
    return Snapshot(tuple(rows), tuple(q), s.h)


def run_seed(seed, observe=False, permute=False):
    s = initialize(64, seed)[0]
    if permute:
        s = relabel(s, stream(64, seed, 11).sample(range(64), 64))
    m = Dynamics(s, seed, 0.5)
    for i in range(20):
        m.sweep()
        if observe:
            growth(m.snapshot().g, [0, 2])
            diffusion(m.snapshot().g, [3])
    return m.snapshot()


def walks(g):
    for a, row in enumerate(g):
        for b in row:
            yield a, b
            for c in g[b]:
                if c != a:
                    for d in g[c]:
                        if d != b:
                            yield a, b, c, d


class ModelTests(unittest.TestCase):
    def test_exchange_rejection_noop_and_reverse(self):
        for n in (4, 7):
            with self.assertRaises(ValueError):
                initialize(n, 5)
        for n in (6, 12, 20):
            s = initialize(n, 50)[0]
            audit(s, n)
            paths = set(walks(s.g))
            self.assertEqual(len(paths), n * 4 * (1 + 3 * 3))
            for path in paths:
                m = Dynamics(s, 15, 2)
                if m.apply(path, 0):
                    self.assertEqual(m.h, mismatch(m.g, m.q))
                    if len(path) == 4:
                        a, b, c, d = path
                        path = (a, c, b, d)
                        reverse = set(walks(m.g))
                        self.assertIn(path, reverse)
                        self.assertEqual(len(reverse), len(paths))
                    self.assertTrue(m.apply(path, 0))
                    self.assertEqual(m.snapshot(), s)
                else:
                    self.assertEqual(m.snapshot(), s)
        cases = set()
        for path in walks(s.g):
            m = Dynamics(s, 15, 2)
            if not m.apply(path, 0.999):
                cases.add((len(path), sum(m.counts[1::3])))
                self.assertEqual(m.snapshot(), s)
        self.assertEqual(len(cases), 4)

    def test_relabel_and_conservation(self):
        s = initialize(80, 2)[0]
        perm = stream(80, 2, 11).sample(range(80), 80)
        m = Dynamics(s, 3, 0.5)
        other = Dynamics(relabel(s, perm), 3, 0.5)
        for i in range(10000):
            m.attempt(m.rng.randrange(80))
            path, u = m.last
            other.apply(tuple(perm[x] for x in path), u)
            if i % 100 == 0:
                self.assertEqual(relabel(m.snapshot(), perm), other.snapshot())
        self.assertEqual(relabel(m.snapshot(), perm), other.snapshot())

    def test_ensemble(self):
        samples = [[run_seed(i, permute=p) for i in range(40)] for p in (False, True)]
        for metric in (lambda s: s.h, lambda s: sum(distances(s.g, 0))):
            a, b = [np.array(list(map(metric, side))) for side in samples]
            self.assertLess(abs((a - b).mean()), 4 * (a - b).std() / np.sqrt(len(a)))

    def test_independent_orders(self):
        s = initialize(80, 45)[0]
        paths = []
        used = set()
        for path in walks(s.g):
            neighborhood = set(path).union(*(s.g[i] for i in path))
            if not used.intersection(neighborhood) and Dynamics(s, 45, 0).apply(path, 0):
                paths.append(path)
                used.update(neighborhood)
        self.assertGreater(len(paths), 1)

        def apply(order):
            m = Dynamics(s, 45, 0)
            for path in order:
                self.assertTrue(m.apply(path, 0))
            return m.snapshot()

        self.assertEqual(apply(paths), apply(reversed(paths)))

    def test_restart_freeze_shuffle(self):
        s = initialize(128, 7)[0]
        m = Dynamics(s, 7, 2)
        m.sweep()
        restarted = pickle.loads(pickle.dumps(m))
        for shuffled in [False, True] * 5:
            m.sweep(shuffled)
            restarted.sweep(shuffled)
            self.assertEqual(m.snapshot(), restarted.snapshot())
        with self.assertRaises(TypeError):
            m.snapshot().g[0][0] = 0
        frozen = Dynamics(s, 7, 2, True)
        frozen.sweep()
        self.assertEqual(s.g, frozen.snapshot().g)
        for factor, end, attempts, done in shuffle(s, 7):
            audit(end, 128)
            self.assertEqual(done, 256 * factor)
            self.assertGreaterEqual(attempts, done)
            self.assertEqual(end.q, s.q)
            self.assertNotEqual(end.g, s.g)

    def test_parallel_observation(self):
        with ProcessPoolExecutor(2) as pool:
            results = list(pool.map(run_seed, [5, 6]))
        self.assertEqual(results, [run_seed(i, observe=True) for i in [5, 6]])

    def test_measurements(self):
        g = periodic(8, 1)
        self.assertEqual(distances(g, 0), [0, 1, 2, 3, 4, 3, 2, 1])
        self.assertFalse(growth(g, [0])['fits']['20']['usable'])
        self.assertFalse(growth_fit(np.array([1, 5, 20, 40, 100, 100, 100, 100]), 100)['usable'])
        with self.assertRaises(ValueError):
            growth([[1], [0], [3], [2]], [0])
        for g in [g, initialize(16, 42)[0].g]:
            d = diffusion(g, [0, 2])
            mat = np.eye(len(g)) * 0.5
            for a, row in enumerate(g):
                mat[a, list(row)] = 0.5 / len(row)
            expected = [np.linalg.matrix_power(mat, t).diagonal()[[0, 2]].mean() for t in d['steps']]
            np.testing.assert_allclose(d['probability'], expected, atol=1e-13)
            self.assertIsNone(d['spectral'])

    def test_predictive_screen(self):
        radius = np.arange(41)
        polynomial = growth_fit(5 * radius**2, 50000)
        self.assertTrue(polynomial['passes'])
        self.assertAlmostEqual(polynomial['slope'], 2.0)
        exponential = growth_fit(10 * np.exp(radius * 0.12), 50000)
        self.assertFalse(exponential['passes'])
        self.assertLess(exponential['exponential'], 1e-12)

    def test_resume_rejects_corrupt_or_mismatched_block(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from sim.emergence.run import block, read_block

        with TemporaryDirectory() as folder:
            out = Path(folder)
            block((out, 64, 13, 'smoke', 'v1'))
            rows = read_block(out, 64, 13, 'v1')
            self.assertEqual(len(rows), 23)
            with self.assertRaises(ValueError):
                read_block(out, 64, 13, 'v2')
            data = out / '64-13.jsonl.gz'
            data.write_bytes(data.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                read_block(out, 64, 13, 'v1')
