"""Freeze eight trajectories at birth and after 600 ticks. No alternative advances them."""
import csv
import json
from pathlib import Path
import random
from time import perf_counter
import tracemalloc
from types import SimpleNamespace

import numpy as np

from sim import gravity, physics
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.experiments import configure_backend
from sim.hyperspace.force import ForceLookup

OUT = Path(__file__).resolve().parents[1] / 'experiments' / 'force_audit'
METHODS = ('direct', '19', '37', '73', '145')


def lookup(label):
    return ForceLookup('direct') if label == 'direct' else ForceLookup(samples=int(label))


def kick(t, x, y, mass):
    # Measure actual velocity deltas without mutating the simulated particles.
    c = SimpleNamespace(X=x, Y=y, M=mass, n=len(x), VX=np.zeros_like(x), VY=np.zeros_like(y))
    t.kick(c, 1/60)
    return np.stack((c.VX, c.VY)) * 60


def fixture(t, clouds):
    m = t.model
    cx, cy = t.ring.center
    x = np.r_[clouds.X[:10], cx + m.radius*np.array([-1.1, 0, 1, .98])]
    y = np.r_[clouds.Y[:10], cy + m.radius*np.array([.4, 0, -1, -1.2])]
    mass = np.r_[clouds.M[:10], 4., 2., 3., 5.]
    expected = {}
    for label in METHODS:
        t.run.force = lookup(label)
        expected[label] = kick(t, x, y, mass).tolist()
    return dict(center=list(map(float, t.ring.center)), radius=m.radius, x=x.tolist(), y=y.tolist(),
                mass=mass.tolist(), depth=t.depth.tolist(), weights=m.weights.tolist(), expected=expected)


def measure(writer, seed, tick, u):
    t, c = u.timeline, u.clouds
    m = t.model
    xy = np.array([c.X, c.Y]) - np.asarray(t.ring.center)[:, None]
    edge = np.max(abs(xy), axis=0) >= .8 * m.radius
    mutual = np.array(gravity.cloud_forces(c.X, c.Y, c.M, c.IS_STAR)) * u.local.g
    original = t.run.force
    try:
        for label in METHODS:
            t.run.force = lookup(label)
            tracemalloc.start()
            a = kick(t, c.X, c.Y, c.M)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            if label == 'direct':
                ref = a
            times = []
            for _ in range(7):
                start = perf_counter()
                kick(t, c.X, c.Y, c.M)
                times.append((perf_counter()-start)*1000)
            for band, mask in [('all', np.ones_like(edge)), ('interior', ~edge), ('edge', edge)]:
                if not mask.any():
                    continue
                error = np.linalg.norm((a-ref)[:, mask], axis=0)
                rms = np.sqrt(np.mean(error**2))
                scale = np.sqrt(np.mean(np.sum(ref[:, mask]**2, axis=0)))
                mutual_scale = np.sqrt(np.mean(np.sum(mutual[:, mask]**2, axis=0)))
                writer.writerow([seed, tick, label, band, mask.sum(), f'{scale:.9g}', f'{rms:.9g}',
                                 f'{error.max():.9g}', round(100*rms/scale, 6) if scale else '',
                                 round(np.median(times), 5), peak,
                                 f'{100*rms/mutual_scale:.8g}' if mutual_scale else ''])
        if seed == 100:
            return fixture(t, c)
    finally:
        t.run.force = original


def main():
    configure_backend('tree')
    fixtures = []
    with (OUT/'snapshots.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('seed tick lookup band count direct_rms rms_error max_error relative_pct warm_ms cold_peak_bytes pct_of_mutual'.split())
        for seed in range(100, 108):
            random.seed(seed)
            np.random.seed(seed)
            state = physics.initialize_state()
            run = Experiment('coupled', seed=seed, force_method='sampled')
            run.attach(state)
            root = state.universes[0]
            ticker = []
            for tick in (0, 600):
                if tick:
                    for _ in range(tick):
                        run.step(state, ticker, 1/60)
                    # Observe for the next tick, before any more motion.
                    root.timeline.observe(root, 1/60)
                result = measure(writer, seed, tick, root)
                if result:
                    fixtures.append(result)
            stream.flush()
    (OUT/'fixtures.json').write_text(json.dumps(fixtures, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
