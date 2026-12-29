"""Isolated exact-class experiment. Never imported by the simulator.

Each run represents consecutive, interchangeable diffuse rows. Different phase
space points stay separate, so all within-run spread and residual moments are
zero. No claim of equivalence for coarsened spatial or timer bins.
"""

from dataclasses import dataclass, replace
from math import cos, sin, sqrt, tau
from time import perf_counter
import json
import sys
import numpy as np

from sim import config as cfg
from sim.hyperspace.temporal import probability


@dataclass(frozen=True, slots=True)
class Group:
    count: int
    x: float
    y: float
    mass: float = 1.0
    element: int = 0
    age: float = 0.0
    used: int = 0
    shock: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    local_dt: float = 1 / cfg.PHYSICS_HZ

    def __post_init__(self):
        if (
            not isinstance(self.count, int)
            or self.count < 1
            or not 0 < self.mass < cfg.PROTOSTAR_THRESHOLD
        ):
            raise ValueError('Only diffuse clouds with positive multiplicity')
        if not 0 <= self.used <= cfg.MOLECULAR_CLOUD_EMISSION_COUNT or self.shock < 0:
            raise ValueError('Invalid emission or timer state')


def pack(groups):
    result = []
    for g in groups:
        if result and replace(g, count=result[-1].count) == result[-1]:
            g = replace(g, count=result.pop().count + g.count)
        result.append(g)
    return result


def members(groups):
    for g in groups:
        single = replace(g, count=1)
        for _ in range(g.count):
            yield single


def pulse(groups, x, y, radius, width, strength, exponent, dt, budget=float('inf')):
    """Spend like the Python kernel. Retain the prefix that exhausted a budget."""
    out, spent = [], 0.0
    for g in groups:
        dx, dy = g.x - x, g.y - y
        distance = sqrt(dx * dx + dy * dy)
        gap = abs(distance - radius)
        if spent >= budget or distance == 0 or gap >= width:
            out.append(g)
            continue
        kick = strength * (1 - gap / width) / ((gap + 1) ** exponent) * dt
        n = g.count
        if budget != float('inf'):
            for n in range(1, g.count + 1):
                spent += kick * 0.01
                if spent >= budget:
                    break
        out.append(
            replace(
                g,
                count=n,
                shock=cfg.SHOCK_DURATION,
                vx=g.vx + dx / distance * kick,
                vy=g.vy + dy / distance * kick,
            )
        )
        if n < g.count:
            out.append(replace(g, count=g.count - n))
    return out, budget - spent


def decay(groups, dt):
    return pack(replace(g, shock=max(0.0, g.shock - dt)) for g in groups)


def emit(groups, rng):
    """One isolated emission pass. Materialize heterogeneous births explicitly.

    Draw a binomial count, then uniform parent positions conditional on it.
    Do not reorder parents around a later pulse-budget boundary.
    """
    parents, daughters = [], []
    for g in groups:
        if (
            g.used == cfg.MOLECULAR_CLOUD_EMISSION_COUNT
            or g.mass < cfg.MOLECULAR_CLOUD_EMISSION_MIN_PARENT_MASS
        ):
            parents.append(g)
            continue
        p = float(probability(cfg.MOLECULAR_CLOUD_EMISSION_CHANCE, g.local_dt))
        k = int(rng.binomial(g.count, p))
        # Sequential conditional draws need constant auxiliary space.
        start = 0
        for i in range(g.count):
            if not k:
                break
            if rng.random() >= k / (g.count - i):
                continue
            if i > start:
                parents.append(replace(g, count=i - start))
            parents.append(replace(g, count=1, used=g.used + 1))
            start, k = i + 1, k - 1
            mass = rng.uniform(
                cfg.MOLECULAR_CLOUD_EMISSION_MASS_MIN, cfg.MOLECULAR_CLOUD_EMISSION_MASS_MAX
            )
            angle = rng.uniform(0, tau)
            offset = rng.uniform(2, cfg.MOLECULAR_CLOUD_EMISSION_SPREAD)
            speed = cfg.MOLECULAR_CLOUD_EMISSION_VELOCITY
            daughters.append(
                Group(
                    1,
                    g.x + offset * cos(angle),
                    g.y + offset * sin(angle),
                    mass=mass,
                    element=g.element,
                    vx=g.vx + speed * cos(angle),
                    vy=g.vy + speed * sin(angle),
                )
            )
        if start < g.count:
            parents.append(replace(g, count=g.count - start))
    return pack(parents), daughters


def domains(groups):
    n = sum(g.count for g in groups)
    k = sum(g.count for g in groups if g.shock > 0)
    return n * n, k * (k - 1) // 2


def explicit_mergers(groups, ambient, shock, seed):
    """Resolve the entire ambiguous pass, preserving live order and credit inheritance.

    This is the expensive fallback, not the storage representation. Return a
    field because a survivor may have crossed the protostar threshold.
    """
    from sim.fields import CloudField
    from sim.merge_candidates import merge

    n = sum(g.count for g in groups)
    c = CloudField(max(n, 1))
    c.n = n
    elapsed = np.empty(n)
    i = 0
    for g in groups:
        span = slice(i, i + g.count)
        for key in ('x', 'y', 'mass', 'vx', 'vy', 'shock'):
            getattr(c, key)[span] = getattr(g, key)
        c.elem[span] = g.element
        c.emission_count[span] = g.used
        c.tau[span] = g.age
        c.size[span] = c._size_for(g.mass, False)
        elapsed[span] = g.local_dt
        i += g.count
    saved = np.random.get_state()
    try:
        np.random.seed(seed)
        for chance, shocked in [(ambient, False), (shock, True)]:
            upper = float(probability(chance, elapsed.max(initial=0.0)))
            if not upper:
                continue
            rows = np.flatnonzero(c.SHOCK > 0.0) if shocked else None
            removed = np.zeros(c.n, dtype=np.uint8)

            def accept(i, j):
                return probability(chance, (elapsed[i] + elapsed[j]) * 0.5) / upper

            merge(c, removed, upper, rows, accept)
            c.keep(removed == 0)
            elapsed = elapsed[removed == 0]
    finally:
        np.random.set_state(saved)
    return c


def benchmark(n=1800):
    for label, step in [('uniform', 0.0), ('distinct', 0.001)]:
        explicit = [Group(1, 10 + i * step, 0, shock=0.75) for i in range(n)]
        start = perf_counter()
        groups = pack(explicit)
        hits, left = pulse(groups, 0, 0, 10, 5, 600, 1.5, 1 / 60, 10.05)
        parents, daughters = emit(decay(hits, 1 / 60), np.random.default_rng(1))
        elapsed = perf_counter() - start
        fallback = perf_counter()
        resolved = explicit_mergers(
            parents + daughters, cfg.MOLECULAR_CLOUD_MERGE_CHANCE, cfg.SHOCK_MERGE_CHANCE, 5
        )
        fallback = perf_counter() - fallback
        print(
            json.dumps(
                dict(
                    case=label,
                    input=n,
                    initial_groups=len(groups),
                    groups=len(parents) + len(daughters),
                    births=len(daughters),
                    saved=n - len(parents),
                    remaining=left,
                    group_storage_bytes=sum(sys.getsizeof(g) for g in parents + daughters),
                    resolved_survivors=resolved.n,
                    fallback_ms=fallback * 1000,
                    ms=elapsed * 1000,
                )
            )
        )


if __name__ == '__main__':
    benchmark()
