"""Coupled geometry, clocks and lineage data. No state shared between runs."""
from copy import copy
from dataclasses import asdict, dataclass, replace
import heapq
import math
import random

import numpy as np

from sim import resources
from .geometry import Projection
from .force import ForceLookup
from .temporal import (PAIR_RULES, check_duration, interpolate,
                       local_rate, neighbors, probability, relational_increment)


PRESETS = {
    'legacy': (), 'spatial': (), 'local': ('local',), 'dynamic': ('dynamic',),
    'coupled': ('dynamic', 'local', 'force'),
    'evolutionary': ('dynamic', 'local', 'force', 'inherit'),
    'relational': ('dynamic', 'relational', 'force', 'inherit'),
    'async': ('dynamic', 'relational', 'force', 'inherit', 'async'),
}


@dataclass(frozen=True)
class Parameters:
    gravity: float = 1.
    alpha: float = math.sqrt(2)
    beta: float = .6
    response: float = 8.
    density: float = 1.
    vacuum: float = .1
    sensitivity: float = 1.
    connectivity: float = .25
    relaxation: float = 2.
    relational_scale: float = .25

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError('Parameters must be finite and nonnegative')
        if self.alpha < 1 or self.connectivity > 1:
            raise ValueError('Require alpha >= 1 and connectivity <= 1')

    def mutated(self, rng, sigma):
        values = {k: v * math.exp(rng.gauss(0, sigma)) for k, v in asdict(self).items()}
        values['alpha'] = 1 + (self.alpha - 1) * math.exp(rng.gauss(0, sigma))
        values['connectivity'] = min(1., values['connectivity'])
        return replace(self, **values)


class RowEvents:
    """Stagger graph relaxation by row. Each event reads the latest causal neighbors."""
    def __init__(self, n, period):
        self.period = period
        self.queue = [(period*(i+1)/n, i) for i in range(n)]
        self.last = np.zeros(n)
        self.count = 0

    def advance(self, end, field, source, p):
        while self.queue[0][0] <= end:
            stamp, i = heapq.heappop(self.queue)
            row = field[i]
            sides = np.pad(row, 1, mode='edge')
            near = (sides[:-2] + sides[2:] + field[max(0, i-1)] + field[min(len(field)-1, i+1)])*.25
            row[:] = relax(row, near, source[i], p, stamp-self.last[i])
            self.last[i] = stamp
            self.count += 1
            heapq.heappush(self.queue, (stamp+self.period, i))


def relax(field, near, source, p, dt):
    rate = p.response + p.relaxation
    if rate == 0:
        return field
    target = (p.response*source + p.relaxation*p.connectivity*near)/rate
    return field + (target-field)*(-math.expm1(-rate*dt))


class Timeline:
    def __init__(self, experiment, u, parameters, parent=None, site=None):
        self.run = experiment
        self.p = parameters
        self.flags = experiment.flags
        self.clocked = bool(self.flags & {"local", "relational"})
        self.model = Projection(experiment.n, experiment.n, experiment.grading)
        self.ring = u.barrier
        self.time = 0.
        self.age = np.zeros((experiment.n, experiment.n))
        self.years = np.zeros_like(self.age)  # Display time in the main simulation
        self.rate = np.ones_like(self.age)
        self.depth = None
        self.events = RowEvents(experiment.n, experiment.period) if 'async' in self.flags else None
        self.record = dict(id=len(experiment.records), parent=None, descendants=0,
                           birth=experiment.elapsed, parameters=asdict(parameters),
                           resources=resources.counters(), holes=[], transitions=0, elapsed=0., universe_time=0., alive=True)
        if parent:
            self.record.update(parent=parent.record['id'], parent_age=parent.age.mean(),
                               site_age=float(parent.at(parent.age, *site)))
            ancestor = parent.record
            while ancestor is not None:
                ancestor['descendants'] += 1
                key = ancestor['parent']
                ancestor = experiment.records[key] if key is not None else None
        u.clouds.begin_generation(self.record['id'], transferred=parent is not None)
        experiment.records.append(self.record)
        self.observe(u, 0.)

    def formation(self, hole):
        self.record['holes'].append(float(self.at(self.age, hole.x, hole.y)))

    def spawn(self, u, site):
        child = self.p.mutated(self.run.rng, self.run.sigma) if 'inherit' in self.flags else self.run.parameters
        u.timeline = Timeline(self.run, u, child, self, site)

    def at(self, field, x, y):
        cx, cy = self.ring.center
        return interpolate(field, (x-cx)/self.model.radius, (y-cy)/self.model.radius)

    def prepare(self, u, dt):
        """Observe on a draft, sharing immutable spline data and unchanged fields."""
        draft = copy(self)
        draft.model = copy(self.model)  # Projection.update replaces its outputs.
        draft.age = self.age.copy()
        draft.record = self.record.copy()
        if self.events is not None:
            # Only asynchronous relaxation mutates depth and its queue in place.
            draft.depth = self.depth.copy()
            draft.events = copy(self.events)
            draft.events.last = self.events.last.copy()
            draft.events.queue = self.events.queue.copy()
        draft.observe(u, dt)
        return draft

    def commit(self, draft):
        # Preserve references held by the experiment and inspection tools.
        self.record.update(draft.record)
        draft.record = self.record
        self.__dict__.update(vars(draft))

    def observe(self, u, dt):
        m, p = self.model, self.p
        m.update(u, self.run.mode, p.alpha if self.run.mode == 'sqrt2' else None)
        # Bounded logarithmic contrast in mass per site. Vacuum modulates the source.
        raw = -m.controls['potential']
        source = np.log1p(p.density*raw/100) * np.exp(p.vacuum*m.controls['vacuum']/1e-34)
        if self.depth is None or 'dynamic' not in self.flags:
            self.depth = source
        elif self.events:
            # No look-ahead. Events between samples read the last measured source.
            self.events.advance(self.time + dt, self.depth, self.source, p)
        else:
            near = neighbors(self.depth)
            if self.run.matter_coupling:
                from .relations import MatterGraph
                graph = MatterGraph(u, m)
                linked = graph.mix(self.depth, near)
                near = near + self.run.matter_coupling * (linked - near)
            self.depth = relax(self.depth, near, source, p, dt)
        self.source = source
        depth, gx, gy = m.basis.field(self.depth)
        self.gradient = gx/m.radius, gy/m.radius
        if 'relational' in self.flags:
            # The first observation establishes a baseline, never an artificial birth impulse.
            self.rate = (relational_increment(depth-self.previous, p.alpha, p.relational_scale)/dt
                         if dt else np.zeros_like(depth))
        elif 'local' in self.flags:
            self.rate = self.run.clock(depth, p.sensitivity, p.beta)
        self.previous = depth
        if not np.isfinite(self.rate).all() or np.any(self.rate < 0):
            raise FloatingPointError('Invalid local clock rate')
        self.time += dt
        self.dt = dt * self.rate
        self.age += self.dt
        self.record.update(elapsed=self.time, universe_time=float(self.age.mean()),
                           clock_variance=float(self.age.var()), peak_gradient=float(np.hypot(*self.gradient).max()),
                           events=self.events.count if self.events else 0)

    def kick(self, c, dt):
        if 'force' not in self.flags or c.n < 2:
            return
        # Internal field acceleration toward increasing depth. Remove bulk recoil.
        forces = self.run.force.evaluate(self, c.X, c.Y)
        for force, velocity in zip(forces, (c.VX, c.VY)):
            velocity += self.p.gravity * dt * (force - np.average(force, weights=c.M))

    def collisions(self, clouds, chance):
        durations = self.at(self.dt, clouds.X, clouds.Y)
        check_duration(durations)
        upper = float(probability(chance, durations.max(initial=0.)))

        def accept(i, j):
            if not upper:
                return np.zeros_like(durations[i])
            elapsed = self.run.interaction_duration(durations[i], durations[j])
            return probability(chance, elapsed) / upper
        return upper, accept


class Experiment:
    history = capacity = None  # Snapshots from before optional diagnostics.

    def __init__(self, preset='local', *, flags=None, n=19, grading=1., mode='sqrt2',
                 parameters=Parameters(), seed=None, sigma=.03, clock=local_rate, period=1/30,
                 force_method=None, force_samples=None, interaction_rule='arithmetic',
                 accounting=None, policy=None, matter_coupling=0., emergence=False,
                 history_window=None, history_limit=None):
        self.policy = policy or resources.Policy()
        from .history import History
        self.history = History.configure(self.policy.mode, history_window, history_limit)
        self.capacity = None
        self.accounting = accounting
        if interaction_rule not in PAIR_RULES:
            raise ValueError(f'Unknown interaction rule: {interaction_rule}')
        self.interaction_rule = interaction_rule
        # Each pass validates the full duration vector once before thinning.
        self.interaction_duration = PAIR_RULES[interaction_rule]
        self.force = ForceLookup(force_method, force_samples)
        self.flags = set(PRESETS[preset] if flags is None else flags)
        if self.flags - set().union(*PRESETS.values()) or {'local','relational'} <= self.flags:
            raise ValueError('Invalid or conflicting experiment flags')
        if 'async' in self.flags and 'dynamic' not in self.flags:
            raise ValueError('Asynchronous geometry requires dynamic fields')
        if not math.isfinite(period) or period <= 0 or not math.isfinite(sigma) or sigma < 0:
            raise ValueError('Invalid event period or mutation scale')
        if not 0 <= matter_coupling <= 1 or (matter_coupling and
                ('dynamic' not in self.flags or 'async' in self.flags)):
            raise ValueError('Matter coupling requires synchronous dynamic fields and a weight in [0, 1]')
        self.matter_coupling = matter_coupling
        self.emergence = emergence or bool(matter_coupling)
        self.parameters, self.sigma, self.clock = parameters, sigma, clock
        self.n, self.grading, self.mode, self.period = n, grading, mode, period
        self.rng = random.Random(seed)
        self.elapsed = 0.
        self.records = []
        self._active_state = None

    def attach(self, state):
        """Start a run on this state, invalidating any previous attachment."""
        self._active_state = None
        self.ticks = self.peak_rows = 0
        self.capacity = None
        if self.history is not None:
            self.history.reset()
        self.stop_reason = None
        self.pacing = None
        self.records.clear()
        self.elapsed = 0.
        state.experiment = self
        state.ledger = self.accounting
        if self.accounting is not None:
            self.accounting.reset()
        for u in state.universes:
            u.clouds.staging = resources.STAGING if self.policy.bounded else None
            u.timeline = Timeline(self, u, self.parameters)
            resources.metrics(u)['peak_rows'] = u.clouds.n
        self.peak_rows = sum(u.clouds.n for u in state.universes)
        self._active_state = state

    def step(self, state, ticker, dt):
        from sim.sim import _step_multiverse
        if state.experiment is not self or self._active_state is not state:
            raise ValueError('Cannot step a stale or unattached state. Use the active state or call attach() to reset.')
        old = list(state.universes)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Expected positive finite dt')
        if self.stop_reason:
            raise resources.CapacityStop(self.stop_reason)
        checkpoint = None
        try:
            if self.policy.bounded:
                if len(old) > self.policy.universes:
                    raise resources.CapacityStop('Initial universe limit exceeded', 'universes', len(old), self.policy.universes)
                checkpoint = resources.Checkpoint(state, self)
            if self.history is not None:
                self.history.begin(old)
            _step_multiverse(state, ticker, dt, experiment=self)
        except resources.CapacityStop as exc:
            if self.accounting:
                self.accounting.abort()
            if checkpoint:
                checkpoint.restore(state, self)
            self.capacity = dict(exc.details, attempted_tick=self.ticks+1, committed_tick=self.ticks)
            self.stop_reason = str(exc)
            raise
        finally:
            if self.history is not None:
                self.history.clear_pending(old)
        self.ticks += 1
        for u in old:
            if u.timeline and u not in state.universes:
                u.timeline.record['alive'] = False

    def summary(self):
        data = resources.summary(self, self._active_state.universes)
        if self.pacing is not None:
            data['pacing'] = self.pacing.report.copy()
        return data
