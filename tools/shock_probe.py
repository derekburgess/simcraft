"""Read-only census and opt-in, single-process pulse tracing. Emits one JSON record per tick.

Trace mode uses the sequential pulse kernel so each write is attributable.
Use --timing for timings of the production kernels without per-front tracing.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import pickle
import platform
import sys
import os
import random
import resource
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np

from sim import entities, gravity, merge_candidates, physics, resources
from sim import config as cfg
from sim.rng import serialize_state
from sim.fields import CloudField
from sim.accounting import Ledger
from sim.hyperspace.evolution import Experiment, Timeline

DT = 1 / cfg.PHYSICS_HZ


def environment():
    cpu = platform.processor() or platform.machine()
    try:
        with open('/proc/cpuinfo') as lines:
            cpu = next(
                (line.split(':', 1)[1].strip() for line in lines if line.startswith('model name')), cpu
            )
    except OSError:
        pass
    return dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        cpu=cpu,
        backend=gravity.backend_name(),
        compiled=physics._fastphysics is not None,
        compiled_filter=merge_candidates.nearby_trials is not None,
        threads={
            key: os.getenv(key)
            for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
        },
        kernel_threads=getattr(physics._fastphysics, 'kernel_threads', lambda: None)(),
    )


# Upper boundaries are exclusive. The first bucket isolates exact zeros.
IMPULSE_BINS = [np.nextafter(0.0, 1.0), 1e-12, 1e-9, 1e-6, 0.001, 0.1, 1.0]
STREAK_BINS = [2, 3, 10]


def measure_impulse(mass, dvx, dvy, streak):
    """Measure realized momentum deltas, including rounding to unchanged velocity."""
    px, py = mass * dvx, mass * dvy
    magnitude = np.hypot(px, py)
    bin_id = np.searchsorted(STREAK_BINS, streak, side='right')
    size = len(IMPULSE_BINS) + 1
    joint = bin_id * size + np.searchsorted(IMPULSE_BINS, magnitude, side='right')
    histogram = np.bincount(joint, minlength=4 * size).reshape(4, size)
    return dict(
        histogram=histogram.tolist(),
        peak=float(magnitude.max(initial=0.0)),
        px=np.bincount(bin_id, weights=px, minlength=4).tolist(),
        py=np.bincount(bin_id, weights=py, minlength=4).tolist(),
        absolute=np.bincount(bin_id, weights=magnitude, minlength=4).tolist(),
    )


def replay_signature(state, ticker):
    """Compare like-for-like replays, excluding timing and UI caches."""
    run = state.experiment
    h = hashlib.sha256(serialize_state(state)[0])
    for u in state.universes:
        c = u.clouds
        for column in (c.TAU, c.SHOCK, c.ELEM, c.GIANT, c.HAS_CIV, c.emission_count[: c.n]):
            h.update(column.tobytes())
        h.update(pickle.dumps(u.black_hole_pulses, protocol=5))
    accounting = run.accounting.snapshot() if run.accounting else None
    h.update(
        pickle.dumps(
            (
                run.records,
                accounting,
                ticker,
                entities.entity_id_counter,
                random.getstate(),
                np.random.get_state(),
                run.rng.getstate(),
            ),
            protocol=5,
        )
    )
    return h.hexdigest()


def census(u):
    c = u.clouds
    count = c.emission_count[: c.n]
    blocked = ~(
        (count == cfg.MOLECULAR_CLOUD_EMISSION_COUNT)
        | ((count == 0) & (c.M < cfg.MOLECULAR_CLOUD_EMISSION_MIN_PARENT_MASS))
    )
    result = dict(
        rows=c.n,
        shocked=int((c.SHOCK > 0).sum()),
        unshocked_credit_exclusions=int(((c.SHOCK == 0) & blocked).sum()),
    )
    valid = np.ones(c.n, dtype=bool)
    result['excluded'] = {}
    for reason, bad in (
        ('star', c.IS_STAR),
        ('civilization', c.HAS_CIV),
        ('giant', c.GIANT != 0),
        ('mass', (c.M <= 0) | (c.M >= min(cfg.BARRIER_DEFORM_CLOUD_MASS, cfg.PROTOSTAR_THRESHOLD))),
        ('nonfinite', ~np.isfinite([c.X, c.Y, c.VX, c.VY, c.M, c.TAU]).all(axis=0)),
        ('shock', c.SHOCK != 0),
        ('emission', blocked),
    ):
        result['excluded'][reason] = dict(independent=int(bad.sum()), first=int((valid & bad).sum()))
        valid &= ~bad
    for name, shock, emission in [
        ('actual', False, False),
        ('ignore_shock', True, False),
        ('ignore_emission', False, True),
        ('both', True, True),
    ]:
        start = perf_counter()
        result[name] = counts = {}
        pairs = resources.candidates(u, census=counts, ignore_shock=shock, ignore_emission=emission)
        counts.update(
            matches=len(pairs),
            ms=1000 * (perf_counter() - start),
            unmatched=counts['eligible'] - 2 * len(pairs),
        )
    return result


class Trace(ExitStack):
    """Temporary instrumentation for an isolated benchmark, never installed by the game."""

    def __init__(self, timing=False, impulses=False):
        super().__init__()
        self.ids = {}
        self.serial = 0
        self.previous = {}
        self.retained = []
        self.impulses = impulses
        self.sources = {}
        self.streaks = {}
        self.front_serial = 0
        self.scratch = np.zeros(0, dtype=np.int32)
        self.timing = timing
        self.begin()

    def begin(self):
        self.record = dict(phases_ms=Counter(), passes=[], exposure=[])
        if not self.timing:
            self.record['prior_contacts'] = (
                'previous_tick' if getattr(self, 'measured', False) else 'unknown'
            )
        if self.impulses:
            self.record['impulses'] = []
            self.next_streaks = {}
        self.current = {}
        self.fronts = []

    def rows(self, c):
        ids = self.ids.get(c, np.empty(0, dtype=np.int64))
        if len(ids) < c.n:
            extra = c.n - len(ids)
            ids = np.concatenate((ids, np.arange(self.serial, self.serial + extra)))
            self.serial += extra
            self.ids[c] = ids
        return ids

    def __enter__(self):
        def replace(obj, name, fn):
            self.enter_context(patch.object(obj, name, fn))

        def timed(obj, name):
            original = getattr(obj, name)

            def call(*args, **kwargs):
                start = perf_counter()
                value = original(*args, **kwargs)
                self.record['phases_ms'][name] += (perf_counter() - start) * 1000
                return value

            replace(obj, name, call)

        merge = merge_candidates.merge

        def visit(c, removed, chance, shocked=None, accept=None, **kwargs):
            trace = dict(kind='ambient' if shocked is None else 'shock')
            start = perf_counter()
            merge(c, removed, chance, shocked, accept, trace=trace, **kwargs)
            trace['ms'] = (perf_counter() - start) * 1000
            self.record['passes'].append(trace)

        replace(merge_candidates, 'merge', visit)
        if not self.timing:
            self.install_fronts(replace)
        for obj, names in [
            (CloudField, ['spawn_batch', 'select']),
            (gravity, ['cloud_forces']),
            (Timeline, ['prepare', 'kick']),
            (physics, ['update_entities', '_update_bh_pulses', '_compact_pairs']),
            (entities.BlackHole, ['attract']),
            (entities.NeutronStar, ['update_pulse']),
            (resources, ['enforce']),
            (resources.Checkpoint, ['__init__', 'restore']),
        ]:
            for name in names:
                timed(obj, name)
        return self

    def install_fronts(self, replace):
        shock = CloudField.SHOCK

        def decay(c, values):
            expired = (c.SHOCK > 0) & (values <= 0)
            self.record['expired'] = self.record.get('expired', 0) + int(expired.sum())
            shock.fset(c, values)

        replace(CloudField, 'SHOCK', shock.setter(decay))

        select, copy = CloudField.select, CloudField.copy_rows

        def reorder(c, idx):
            self.ids[c] = self.rows(c)[idx]
            select(c, idx)

        def transfer(c, dst, idx):
            self.ids[dst] = np.concatenate((self.rows(dst), self.rows(c)[np.asarray(idx, dtype=int)]))
            return copy(c, dst, idx)

        replace(CloudField, 'select', reorder)
        replace(CloudField, 'copy_rows', transfer)

        if self.impulses:
            launch = physics.Universe.launch_wave

            def tagged(u, source, x, y, energy):
                launch(u, source, x, y, energy)
                self.sources[id(u.black_hole_pulses[-1])] = source

            replace(physics.Universe, 'launch_wave', tagged)

        original = physics._update_bh_pulses

        def start(u, ring, dt):
            c = u.clouds
            self.before = c.SHOCK.copy()
            self.hits = {kind: np.zeros(c.n, np.int32) for kind in ('merger', 'pulsar')}
            self.info = {kind: Counter() for kind in self.hits}
            for i, pulse in enumerate(u.black_hole_pulses):
                if not isinstance(pulse, physics._MergerPulse):
                    u.black_hole_pulses[i] = physics._MergerPulse(pulse, ring)
                    if self.impulses:
                        self.sources[id(u.black_hole_pulses[i])] = self.sources.pop(id(pulse), 'unknown')
            self.fronts.extend(u.black_hole_pulses)
            self.keys = iter([id(p) for p in u.black_hole_pulses if p[3] > 0])
            self.world = u.timeline.record['id']
            self.active = c
            original(u, ring, dt)

        replace(physics, '_update_bh_pulses', start)

        update = entities.NeutronStar.update_pulse

        def pulsar(star, u, ring, dt):
            self.source = star.id
            return update(star, u, ring, dt)

        replace(entities.NeutronStar, 'update_pulse', pulsar)

        # Track individual fronts even if several intersect the same row.
        push = entities.push_pulse_clouds

        def observe(c, x, y, radius, width, strength, exponent, dt, budget=float('inf')):
            kind = 'pulsar' if exponent == 0.8 else 'merger'
            speed = cfg.NEUTRON_STAR_RIPPLE_SPEED
            if kind == 'merger':
                speed *= cfg.BLACK_HOLE_PULSE_SPEED_MULTIPLIER
                key = next(self.keys)
            else:
                key = (self.source, round(radius / (speed * dt)) - self.tick)
            data = self.info[kind]
            data['fronts'] += 1
            d = np.sqrt((c.X - x) ** 2 + (c.Y - y) ** 2)
            data['band'] += int((abs(d - radius) < width).sum())
            data['predicted_static_next_band'] += int((abs(d - (radius + speed * dt)) < width).sum())
            if self.impulses:
                vx, vy = c.VX.copy(), c.VY.copy()
            before = c.SHOCK.copy()
            c.SHOCK[:] = 0
            left = push(c, x, y, radius, width, strength, exponent, dt, budget)
            hit = c.SHOCK > 0
            c.SHOCK[~hit] = before[~hit]
            ids = self.rows(c)[hit]
            self.current[key] = ids
            if self.impulses:
                if self.serial > self.scratch.size:
                    self.scratch = np.zeros(2 * self.serial, dtype=np.int32)
                if key in self.previous:
                    old, front = self.streaks[key]
                    self.scratch[self.previous[key]] = old
                    streak = self.scratch[ids] + 1
                    self.scratch[self.previous[key]] = 0
                else:
                    self.front_serial += 1
                    front = self.front_serial
                    streak = np.ones(ids.size, dtype=np.int32)
                self.next_streaks[key] = streak, front
                data['repeat'] += int((streak > 1).sum())
                delta = measure_impulse(c.M[hit], (c.VX - vx)[hit], (c.VY - vy)[hit], streak)
                self.record['impulses'].append(
                    dict(world=self.world, front=front, source=self.sources.get(key, kind), **delta)
                )
            elif key in self.previous:
                data['repeat'] += int(np.isin(ids, self.previous[key], assume_unique=True).sum())
            data['kicks'] += len(ids)
            data['first'] += int((before[hit] == 0).sum())
            data['refresh'] += int((before[hit] > 0).sum())
            self.hits[kind] += hit
            return left

        replace(entities, 'push_pulse_clouds', observe)
        replace(physics, 'push_pulse_clouds', observe)
        # Preserve the compiled wall, pair and single-front kernels.
        if hasattr(physics._fastphysics, 'merger_cloud_batch'):
            fast = physics._fastphysics

            class SingleFront:
                def __getattr__(self, name):
                    if name == 'merger_cloud_batch':
                        raise AttributeError(name)
                    return getattr(fast, name)

            replace(physics, '_fastphysics', SingleFront())

        settle = physics._compact_pairs

        # The row set is unchanged between the merger wave pass and removal.
        # Observe the end of the pulse phase before transfers and new spawns.
        def finish(*args, **kwargs):
            self.finish_fronts()
            return settle(*args, **kwargs)

        replace(physics, '_compact_pairs', finish)

    def finish_fronts(self):
        c = self.active
        if c is None:
            return
        self.active = None
        hits = sum(self.hits.values())
        mass = c.M
        total = float(mass.sum()) or 1
        info = dict(
            world=self.world,
            rows=c.n,
            active=int((hits > 0).sum()),
            active_mass=float(mass[hits > 0].sum()) / total,
            overlapping=int((hits > 1).sum()),
            lingering=int(((hits == 0) & (self.before > 0)).sum()),
            first=int(((hits > 0) & (self.before == 0)).sum()),
            refreshed=int(((hits > 0) & (self.before > 0)).sum()),
            expiring=int(((hits == 0) & (self.before > 0) & (self.before <= DT)).sum()),
            timer_histogram=np.histogram(
                self.before, bins=[0, np.nextafter(0.0, 1.0), 0.25, 0.5, 0.75, 1, 1.25, 1.51]
            )[0].tolist(),
        )
        for kind, count in self.hits.items():
            info[kind] = dict(
                self.info[kind],
                unique=int((count > 0).sum()),
                overlapping=int((count > 1).sum()),
                mass_fraction=float(mass[count > 0].sum()) / total,
            )
        self.record['exposure'].append(info)

    def measure(self, run, state, ticker):
        self.begin()
        self.tick = run.ticks
        self.measured = True
        now = perf_counter()
        run.step(state, ticker, DT)
        if '__init__' in self.record['phases_ms']:
            self.record['phases_ms']['checkpoint'] = self.record['phases_ms'].pop('__init__')
        self.record.update(
            tick=run.ticks,
            ms=(perf_counter() - now) * 1000,
            rows=sum(u.clouds.n for u in state.universes),
        )
        if self.impulses:
            self.streaks = self.next_streaks
            active = {id(p) for u in state.universes for p in u.black_hole_pulses}
            self.sources = {k: v for k, v in self.sources.items() if k in active}
        self.previous = self.current
        self.retained = self.fronts  # don't recycle pulse object IDs between adjacent ticks
        self.record.update(
            worlds=len(state.universes),
            mass=state.total_mass(),
            metallicity=state.mean_metallicity(),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            totals=run.summary()['totals'],
        )
        live = {u.clouds for u in state.universes}
        self.ids = {k: v for k, v in self.ids.items() if k in live}
        return self.record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--worlds', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--strict', action='store_true')
    detail = parser.add_mutually_exclusive_group()
    detail.add_argument('--timing', action='store_true')
    detail.add_argument('--impulses', action='store_true', help='Trace actual cloud momentum per front')
    parser.add_argument('--numpy-filter', action='store_true')
    resources.options(parser)
    args = parser.parse_args()
    gravity.GPU_GRAVITY_ENABLED = False
    if args.numpy_filter:
        merge_candidates.nearby_trials = None
    random.seed(5001)
    np.random.seed(5001)
    state = physics.initialize_state()
    for i in range(1, args.worlds):
        center = (cfg.SCREEN_WIDTH // 2 + 4096 * (i % 2), cfg.SCREEN_HEIGHT // 2 + 4096 * (i // 2))
        state.universes.append(physics.spawn_universe(center))
    run = Experiment(
        'coupled',
        seed=5001,
        policy=resources.policy_from(args),
        accounting=Ledger(strict=True) if args.strict else None,
    )
    run.attach(state)
    random.seed(args.seed)
    np.random.seed(args.seed)
    ticker = []
    metadata = dict(
        environment(),
        seed=args.seed,
        initialization_seed=5001,
        worlds=args.worlds,
        strict=args.strict,
        policy=vars(run.policy),
    )
    if args.impulses:
        metadata.update(impulse_edges=IMPULSE_BINS, streak_edges=STREAK_BINS)
    with Trace(args.timing, args.impulses) as probe:
        for _ in range(args.steps):
            try:
                report = probe.measure(run, state, ticker)
            except resources.CapacityStop as exc:
                print(json.dumps(dict(stop=str(exc), committed=run.ticks, environment=metadata)))
                break
            if run.ticks in (300, 420, 500, 570):
                report['census'] = [census(u) for u in state.universes]
            if run.ticks in (300, 320, 420, 440, 500, 520, 570, 590, args.steps):
                report['signature'] = replay_signature(state, ticker)
                report['environment'] = metadata
            if run.ticks == 1:
                report['environment'] = metadata
            print(json.dumps(report))


if __name__ == '__main__':
    main()
