"""Run-local resource limits. None of these decisions use frame timing."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import random

import numpy as np

from sim import config as cfg
from sim.accounting import compacts, rows

STAGING = 32768
BODY_LIMIT = 4096
CELL = cfg.MOLECULAR_CLOUD_START_SIZE
MAX_SPEED = cfg.MOLECULAR_CLOUD_EMISSION_VELOCITY
MAX_AGE = 1 / cfg.PHYSICS_HZ
MAX_PROBES = 16
PASSES = 4


class CapacityStop(RuntimeError):
    """The attempted tick was discarded. Reset before continuing."""
    def __init__(self, message, resource=None, requested=None, available=None, world=None):
        super().__init__(message)
        self.details = dict(resource=resource, requested=requested, available=available, world=world)


def world_id(u):
    return u.timeline.record['id'] if u.timeline else None


@dataclass(frozen=True)
class Policy:
    mode: str = 'legacy'
    local: int | None = None
    total: int | None = None
    universes: int | None = None
    holes: int | None = None

    def __post_init__(self):
        if self.mode not in ('legacy', 'resolved', 'compact'):
            raise ValueError('Unknown resource mode')
        legacy = self.mode == 'legacy'
        defaults = (cfg.MOLECULAR_CLOUD_MAX_PER_UNIVERSE, cfg.MULTIVERSE_MAX_CLOUDS,
                    cfg.UNIVERSE_MAX_COUNT, cfg.BLACK_HOLE_MAX_COUNT) if legacy else (
                        800 if self.mode == 'compact' else 4096, 16000, 8, 16)
        for key, default, maximum in zip(('local', 'total', 'universes', 'holes'),
                                         defaults, (32000, 32000, 8, 128)):
            value = getattr(self, key)
            if value is None:
                object.__setattr__(self, key, default)
            elif legacy or type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f'Invalid {key} limit (legacy limits are fixed, otherwise 1..{maximum})')
        if not legacy and cfg.MOLECULAR_CLOUD_COUNT > STAGING:
            raise ValueError('Big Bang exceeds cloud staging capacity')
        if self.local > self.total:
            raise ValueError('Local cloud limit exceeds total')

    @property
    def bounded(self):
        return self.mode != 'legacy'


def options(parser):
    parser.add_argument('--resources', choices=('legacy', 'resolved', 'compact'), default='legacy')
    for key in ('local', 'total', 'universes', 'holes'):
        parser.add_argument('--limit-' + key, type=int)


def policy_from(args):
    return Policy(args.resources, args.limit_local, args.limit_total, args.limit_universes, args.limit_holes)


class Burst(list):
    def append(self, item):
        if len(self) >= STAGING:
            raise CapacityStop('Ejecta staging exhausted', 'ejecta', len(self)+1, STAGING)
        super().append(item)


def counters():
    return dict(peak_rows=0, emissions=0, emitted_mass=0., local_trim=0., global_trim=0., reductions=0, processed_mass=0.,
                unresolved_kinetic=0., unresolved_lz=0., blocked_births=0, hole_limit_ticks=0,
                skipped_candidates=0, redirected_kilonovae=0, stars_born=0, supernovae=0,
                holes_born=0, children=0, bound_hits=0, clipped_mass=0., exact_fallbacks=0)


def summary(run, worlds):
    from sim.gravity import backend_name
    totals = counters()
    for record in run.records:
        for key in totals:
            totals[key] += record['resources'].get(key, 0)
    totals['peak_rows'] = run.peak_rows
    totals['compact_objects'] = sum(len(compacts(u)) for u in worlds)
    totals['holes'] = sum(len(u.black_holes) for u in worlds)
    return dict(**({'capacity': run.capacity} if run.capacity else {}), policy=asdict(run.policy), completed_ticks=run.ticks, backend=backend_name(),
                status='incomplete' if run.stop_reason else 'running', stop_reason=run.stop_reason,
                capacity_stops=int(bool(run.stop_reason)), totals=totals,
                worlds=[dict(id=u.timeline.record['id'], rows=u.clouds.n, holes=len(u.black_holes),
                             compact_objects=len(compacts(u)), **u.timeline.record['resources']) for u in worlds])


def metrics(u):
    return u.timeline.record['resources'] if u.timeline else None


def reserve_body(u):
    # Allow space for one replacement per existing compact object before
    # compaction removes the retired parents. Final population is checked too.
    if (len(u.black_holes) + len(u.neutron_stars) +
            len(u.magnetars) + len(u.white_dwarfs)) >= 2*BODY_LIMIT:
        raise CapacityStop('Compact-object staging exhausted', 'body_staging', len(compacts(u))+1, 2*BODY_LIMIT, world_id(u))


def check_stage(u):
    if u.clouds.n > STAGING:
        raise CapacityStop('Cloud staging exhausted', 'cloud_staging', u.clouds.n, STAGING, world_id(u))
    if len(compacts(u)) > BODY_LIMIT:
        raise CapacityStop('Compact-object staging exhausted', 'bodies', len(compacts(u)), BODY_LIMIT, world_id(u))
    if len(u.black_holes) > u.timeline.run.policy.holes:
        raise CapacityStop('Black-hole ceiling reached', 'holes', len(u.black_holes), u.timeline.run.policy.holes, world_id(u))


def candidates(u, *, census=None, ignore_shock=False, ignore_emission=False):
    """Bounded matching. Only combine equal, fully spent emission histories,
    or untouched sub-threshold pairs that cannot activate emission."""
    c = u.clouds
    n = c.n
    count = c.emission_count[:n]
    ceiling = min(cfg.BARRIER_DEFORM_CLOUD_MASS, cfg.PROTOSTAR_THRESHOLD)
    if (ignore_shock or ignore_emission) and census is None:
        raise ValueError("Counterfactual rules are for the read-only census only")
    valid = (~c.IS_STAR & ~c.HAS_CIV & (c.GIANT == 0)
             & (c.M > 0) & (c.M < ceiling) & np.isfinite(c.TAU))
    if not ignore_shock:
        valid &= c.SHOCK == 0
    if not ignore_emission:
        valid &= ((count == cfg.MOLECULAR_CLOUD_EMISSION_COUNT)
                  | ((count == 0) & (c.M < cfg.MOLECULAR_CLOUD_EMISSION_MIN_PARENT_MASS)))
    for values in (c.X, c.Y, c.VX, c.VY):
        valid &= np.isfinite(values)
    indices = np.flatnonzero(valid)
    if census is not None:
        census.update(eligible=len(indices), compatible=0, probes=0)
    if len(indices) < 2:
        return []

    def key(i):
        return (c.elem[i], count[i], c.x[i], c.y[i], c.vx[i], c.vy[i], c.tau[i], c.mass[i])

    cells = {}
    pairs = []
    for i in sorted(indices.tolist(), key=key):
        x, y = math.floor(c.x[i]/CELL), math.floor(c.y[i]/CELL)
        limit = ceiling if ignore_emission or count[i] else cfg.MOLECULAR_CLOUD_EMISSION_MIN_PARENT_MASS
        best = None
        for a in range(x-1, x+2):
            for b in range(y-1, y+2):
                bucket = cells.get((c.elem[i], count[i], a, b), ())
                for j in bucket:
                    if census is not None:
                        census['probes'] += 1
                    if c.mass[i]+c.mass[j] >= limit or abs(c.tau[i]-c.tau[j]) > MAX_AGE:
                        continue
                    distance = math.hypot(c.x[i]-c.x[j], c.y[i]-c.y[j])
                    speed = math.hypot(c.vx[i]-c.vx[j], c.vy[i]-c.vy[j])
                    if distance > CELL or speed > MAX_SPEED:
                        continue
                    if census is not None:
                        census['compatible'] += 1
                    score = (distance/CELL)**2 + (speed/MAX_SPEED)**2
                    if best is None or score < best[0]:
                        best = score, j, bucket
        if best is not None:
            score, j, bucket = best
            bucket.remove(j)
            pairs.append((score, j, i))
        else:
            bucket = cells.setdefault((c.elem[i], count[i], x, y), [])
            if len(bucket) == MAX_PROBES:
                bucket.pop(0)
            bucket.append(i)
    return sorted(pairs, key=lambda pair: pair[0])


def reduce_pairs(u, pairs):
    if not pairs:
        return
    c = u.clouds
    a, b = np.array([(i, j) for _, i, j in pairs], dtype=np.intp).T
    before = rows(c, np.concatenate((a, b)))
    left, right = c.M[a], c.M[b]
    mass = left + right
    for values in (c.X, c.Y, c.VX, c.VY, c.TAU):
        values[a] = (left*values[a] + right*values[b]) / mass
    c.M[a] = mass
    c.SIZE[a] = [c._size_for(m, False) for m in mass]
    c.sprite_keys[a] = -1
    after = rows(c, a)
    delta = after-before
    if not np.allclose(before[:3], after[:3], rtol=1e-12, atol=1e-9):
        raise CapacityStop('Cloud reduction lost mass or momentum')
    stats = metrics(u)
    stats['reductions'] += len(a)
    stats['processed_mass'] += float(before[0])
    stats['unresolved_kinetic'] += float(delta[4])
    stats['unresolved_lz'] += float(delta[3])
    if u.budget:
        u.budget.impulse('cloud_reduction', delta)
    keep = np.ones(c.n, dtype=bool)
    keep[b] = False
    c.keep(keep)


def enforce(worlds, policy):
    """Reserve local reductions first. Apportion remaining work by available pairs."""
    for u in worlds:
        check_stage(u)
    for _ in range(PASSES):
        needs = [max(0, u.clouds.n-policy.local) for u in worlds]
        excess = sum(u.clouds.n for u in worlds) - policy.total
        if not any(needs) and excess <= 0:
            return
        if policy.mode != 'compact':
            break
        pools = [candidates(u) if need or excess > sum(needs) else []
                 for u, need in zip(worlds, needs)]
        take = [min(len(pool), need) for pool, need in zip(pools, needs)]
        spare = [len(pool)-k for pool, k in zip(pools, take)]
        available = sum(spare)
        extra = min(available, max(0, excess-sum(take)))
        if extra:
            shares = [divmod(extra*n, available) for n in spare]
            take = [k+q for k, (q, _) in zip(take, shares)]
            for i in sorted(range(len(worlds)), key=lambda i: -shares[i][1])[:extra-sum(q for q, _ in shares)]:
                take[i] += 1
        if not sum(take):
            break
        for u, pool, k in zip(worlds, pools, take):
            reduce_pairs(u, pool[:k])
    peak = max((u.clouds.n for u in worlds), default=0)
    total = sum(u.clouds.n for u in worlds)
    if peak > policy.local or total > policy.total:
        local = peak > policy.local
        world = world_id(max(worlds, key=lambda u: u.clouds.n)) if local else None
        raise CapacityStop(f'Cloud capacity: local {peak}/{policy.local}, total {total}/{policy.total}',
                           'local' if local else 'total', peak if local else total,
                           policy.local if local else policy.total, world)


class Checkpoint:
    """Undo log for bounded modes. Keep references to immutable grids, caches and
    old timeline fields. Copy live columns and small mutable physics containers."""
    def __init__(self, state, run):
        from sim import entities
        self.rng = random.getstate(), np.random.get_state(), run.rng.getstate(), entities.entity_id_counter
        self.elapsed = run.elapsed
        self.peak = run.peak_rows
        self.worlds = state.universes.copy()
        self.record_count = len(run.records)
        self.records = []
        self.ancestors = {}
        for u in self.worlds:
            r = u.timeline.record
            self.records.append((r, dict(r, holes=r['holes'].copy(), resources=r['resources'].copy())))
            # A birth increments the descendant count of retired ancestors too.
            parent = r['parent']
            while parent is not None and parent not in self.ancestors:
                self.ancestors[parent] = run.records[parent]['descendants']
                parent = run.records[parent]['parent']
        self.objects, self.fields = [], []
        for u in self.worlds:
            check_stage(u)
            c = u.clouds
            self.fields.append((c, c.n, c._next, c.sprites[:c.n], {k: getattr(c, k)[:c.n].copy()
                                        for k in c.__slots__ if isinstance(getattr(c, k), np.ndarray)}))
            self.objects.append((u.timeline, vars(u.timeline).copy()))
            for obj in (u, u.barrier, u.vacuum, *compacts(u)):
                saved = vars(obj).copy()
                for k, v in saved.items():
                    if isinstance(v, np.ndarray):
                        saved[k] = v.copy()
                    elif isinstance(v, list):
                        saved[k] = deepcopy(v) if k in ('black_hole_pulses', 'pulses') else v.copy()
                self.objects.append((obj, saved))
            if u.vacuum.front is not None:
                self.objects.append((u.vacuum.front, vars(u.vacuum.front).copy()))

    def restore(self, state, run):
        from sim import entities
        py, numpy, experiment, entities.entity_id_counter = self.rng
        random.setstate(py)
        np.random.set_state(numpy)
        run.rng.setstate(experiment)
        run.elapsed, run.peak_rows = self.elapsed, self.peak
        state.universes[:] = self.worlds
        del run.records[self.record_count:]
        for index, descendants in self.ancestors.items():
            run.records[index]['descendants'] = descendants
        for obj, saved in self.objects:
            vars(obj).clear()
            vars(obj).update(saved)
        for record, saved in self.records:
            record.clear()
            record.update(saved)
        for c, n, next_id, sprites, columns in self.fields:
            c.n, c._next = n, next_id
            for key, values in columns.items():
                getattr(c, key)[:n] = values
            c.sprites[:n] = sprites


class Pacing:
    """One-second windows. The renderer may skip a frame, never a physics update."""
    def __init__(self, target):
        self.target = self.hz = target
        self.next_draw = self.wall = self.headroom = 0.
        self.physics = self.draw = 0.
        self.ticks = self.frames = self.dropped = 0
        self.report = {}

    def due(self, now):
        # SDL already limits the input loop to target. A second 60 Hz
        # deadline would discard frames due to millisecond clock rounding.
        if self.hz == self.target:
            self.next_draw = now + 1/self.hz
            return True
        if now + .001 < self.next_draw:
            return False
        self.next_draw = max(now, self.next_draw + 1/self.hz)
        return True

    def sample(self, elapsed, physics, ticks, draw, discarded):
        self.wall += elapsed
        self.ticks += ticks
        self.physics += physics
        self.dropped += max(0, discarded)
        if draw is not None:
            self.frames += 1
            self.draw += draw
        if self.wall < 1:
            return
        step = self.physics/max(1, self.ticks)
        paint = self.draw/max(1, self.frames)
        tps = self.ticks/self.wall
        self.report = dict(ticks_s=tps, fps=self.frames/self.wall, physics_ms=step*1000,
                           draw_ms=paint*1000, speed=tps/cfg.PHYSICS_HZ, discarded=self.dropped)
        load = step*cfg.PHYSICS_HZ + paint*self.target
        self.headroom = self.headroom+self.wall if load < .8 else 0.
        if load > 1:
            self.hz = min(30, self.target)
        elif self.headroom >= 3:
            self.hz = min(self.target, self.hz+10)
        self.wall = self.physics = self.draw = 0.
        self.ticks = self.frames = 0
