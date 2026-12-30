"""Optional matter budgets. Coordinates and orbital moments use the fixed world origin."""
from copy import deepcopy
import math
from weakref import WeakKeyDictionary

import numpy as np

KEYS = ('mass', 'px', 'py', 'orbital_lz', 'kinetic')
FLOWS = ('created', 'removed', 'imported', 'exported')
ZERO = np.zeros(5)


def vector(m, x, y, vx, vy):
    """One body or an array of bodies, in simulation units."""
    quantities = (m, m*vx, m*vy, m*(x*vy-y*vx), .5*m*(vx*vx+vy*vy))
    if np.isscalar(m):
        return np.array(quantities, dtype=float)
    return np.array([np.sum(v, dtype=float) for v in quantities])


def body(b):
    return vector(b.mass, b.x, b.y, b.vx, b.vy)


def rows(c, idx=slice(None)):
    return vector(c.M[idx], c.X[idx], c.Y[idx], c.VX[idx], c.VY[idx])


def ejecta(spawns, start):
    if start == len(spawns):
        return ZERO
    x, y, m, _, vx, vy = np.asarray(spawns[start:], dtype=float).T
    return vector(m, x, y, vx, vy)


def compacts(u):
    return (*u.black_holes, *u.neutron_stars, *u.magnetars, *u.white_dwarfs)


def inventory(u):
    result = rows(u.clouds)
    objects = compacts(u)
    if objects:
        result += vector(*(np.array([getattr(b, key) for b in objects], dtype=float)
                           for key in ('mass', 'x', 'y', 'vx', 'vy')))
    return result


def total(state):
    values = sum((inventory(u) for u in state.universes), ZERO.copy())
    values[0] = state.total_mass()
    return values


def lifetimes(u):
    ages = np.concatenate((u.clouds.TAU, [b.tau for b in compacts(u)]))
    return dict(count=len(ages), minimum=float(ages.min()) if ages.size else None,
                mean=float(ages.mean()) if ages.size else None,
                maximum=float(ages.max()) if ages.size else None)


def named(values):
    return dict(zip(KEYS, map(float, values)))


def combine(target, events):
    for name, values in events.items():
        entry = target.setdefault(name, {})
        for key, value in values.items():
            entry[key] = entry.get(key, 0.) + value


class Budget:
    """Operation-level changes and compact removals pending this tick."""
    def __init__(self, ledger, opening):
        self.ledger = ledger
        self.opening = opening
        self.causes = {}
        self.pending = []
        self.stream_remap = np.zeros(5)

    def retire(self, cause, obj, after=ZERO):
        # Pending victims can still receive gravity kicks before compaction.
        self.pending.append((cause, obj, after))

    def settle(self):
        for cause, obj, after in self.pending:
            self.event(cause, body(obj), after)
        self.pending.clear()

    def event(self, name, before=ZERO, after=ZERO, *, transfer=False, **details):
        delta = after - before
        entry = named(delta)
        for prefix, values in (('input', before), ('output', after)):
            entry.update({f'{prefix}_{key}': value for key, value in named(values).items()})
        entry.update({k: float(v) for k, v in details.items()})
        entry.update(dict.fromkeys(FLOWS, 0.))
        if transfer:
            key = 'imported' if delta[0] >= 0 else 'exported'
        else:
            key = 'created' if delta[0] >= 0 else 'removed'
        entry[key] = abs(float(delta[0]))
        combine(self.causes, {name: entry})

    def transfer(self, name, destination, values):
        self.event(name, before=values, transfer=True)
        destination.event(name, after=values, transfer=True)

    def impulse(self, name, delta):
        # A force measurement must never absorb an unexpected mass change.
        change = named(delta)
        change['mass'] = 0.
        combine(self.causes, {name: change})


def history():
    return dict(totals={}, peak={k: 0. for k in KEYS}, first_offending_tick=None)


class Ledger:
    """Opt-in tick accounting, retained for live universes and one previous run."""
    def __init__(self, *, strict=False, atol=1e-9, rtol=1e-12):
        if any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
            raise ValueError('Mass tolerances must be finite and nonnegative')
        self.strict, self.atol, self.rtol = strict, atol, rtol
        self._latest = self._previous = None
        self.reset()

    def reset(self):
        if self._latest is not None:
            self._previous = self._latest
        self._latest = None
        self.tick = 0
        self.elapsed = 0.
        self._global = history()
        self._local = WeakKeyDictionary()
        self._budgets = {}
        self._opening = None

    def __getstate__(self):
        """Transfer committed histories with the worlds in the same pickle graph."""
        if self._opening is not None or self._budgets:
            raise RuntimeError("Cannot serialize an open accounting transaction")
        # WeakKeyDictionary owns an unpicklable callback. Pickle memoization
        # preserves both world identities and the shared experiment ledger.
        return {**vars(self), '_local': list(self._local.items())}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._local = WeakKeyDictionary(dict(self._local))

    def snapshot(self, *, previous=False):
        return deepcopy(self._previous if previous else self._latest)

    def register(self, u, *, newborn=False):
        u.budget = Budget(self, ZERO if newborn else inventory(u))
        self._budgets[u] = u.budget

    def begin(self, state):
        self._opening = total(state)
        for u in state.universes:
            self.register(u)

    def abort(self):
        """Discard unpublished budgets when clock preparation fails."""
        for u in self._budgets:
            u.budget = None
        self._budgets.clear()
        self._opening = None

    def _report(self, opening, closing, causes, record, *, closed=False):
        combine(record['totals'], causes)

        def amount(key):
            return math.fsum(e.get(key, 0.) for e in causes.values())

        flows = {k: amount(k) for k in FLOWS}
        tolerance = self.atol + self.rtol * max(1., abs(opening[0]), abs(closing[0]), sum(flows.values()))
        residual = named(closing - opening)
        residual['mass'] += flows['removed'] - flows['created']
        if not closed:
            residual['mass'] += flows['exported'] - flows['imported']
        for key in KEYS[1:]:
            residual[key] -= amount(key)
        for key, value in residual.items():
            record['peak'][key] = max(record['peak'][key], abs(value))
        failed = not math.isfinite(residual['mass']) or abs(residual['mass']) > tolerance
        if failed and record['first_offending_tick'] is None:
            record['first_offending_tick'] = self.tick
        return dict(opening=named(opening), closing=named(closing), causes=causes, **flows,
                    residual=residual, tolerance=float(tolerance), breached=bool(failed),
                    **record)

    def finish(self, state, dt, *, experiment=None):
        self.tick += 1
        self.elapsed = experiment.elapsed if experiment is not None else self.elapsed + dt
        causes, reports = {}, []
        for u, budget in self._budgets.items():
            live = u in state.universes
            closing = inventory(u) if live else ZERO
            if u not in self._local:
                self._local[u] = history()
            record = self._local[u]
            report = self._report(budget.opening, closing, budget.causes, record)
            t = u.timeline
            report.update(alive=live, lifetime=lifetimes(u) if live else
                          dict(count=0, minimum=None, mean=None, maximum=None),
                          elapsed=t.time if t else None, universe=t.record['id'] if t else None,
                          interaction_rule=t.run.interaction_rule if t else None)
            reports.append(report)
            combine(causes, budget.causes)
            u.budget = None
            if not live:
                del self._local[u]
        self._budgets.clear()
        overall = self._report(self._opening, total(state), causes, self._global, closed=True)
        local_sum = math.fsum(r['residual']['mass'] for r in reports)
        mismatch = overall['residual']['mass'] - local_sum
        # Internal transport can explain a local change, never a global one.
        imbalance = overall['imported'] - overall['exported']
        by_cause = {name: e['imported'] - e['exported'] for name, e in causes.items()
                    if e.get('imported') or e.get('exported')}
        overall.update(transfer_imbalance=imbalance, transfer_by_cause=by_cause)
        reasons = []
        if overall['breached']:
            reasons.append('global mass residual')
        checks = {'internal transfer': imbalance, 'mass crosscheck': mismatch}
        checks.update({f'{k} transfer': v for k, v in by_cause.items()})
        for name, value in checks.items():
            if not math.isfinite(value) or abs(value) > overall['tolerance']:
                reasons.append(f'{name} imbalance')
        overall['breached'] = bool(reasons)
        reasons.extend(f'local mass residual (universe index {i})'
                       for i, r in enumerate(reports) if r['breached'])
        failed = bool(reasons)
        if failed and self._global['first_offending_tick'] is None:
            self._global['first_offending_tick'] = overall['first_offending_tick'] = self.tick
        self._latest = dict(tick=self.tick, elapsed=self.elapsed, universes=reports,
                            interaction_rule=experiment.interaction_rule if experiment else None,
                            global_balance=overall, local_mass_residual=local_sum,
                            mass_crosscheck=mismatch, breached=failed, failure_reasons=reasons,
                            coverage=dict(mass='modeled sources and sinks',
                                          momentum='partial: solver recoil and internal exchanges grouped',
                                          orbital_lz='partial: world origin, no spin exchange model',
                                          kinetic='partial: no heat, radiation or field energy',
                                          intrinsic='unavailable: gameplay spin lacks consistent units',
                                          potential='unavailable: no shared potential for all force laws'))
        if experiment is not None:
            self._latest['resources'] = dict(experiment.summary(), completed_ticks=self.tick)
        self._opening = None
        if failed and self.strict:
            raise ArithmeticError(f"Mass balance failed at tick {self.tick}: {', '.join(reasons)}")
