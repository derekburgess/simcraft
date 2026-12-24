"""Spatial clock laws and conversions from baseline per-tick probabilities."""
import numpy as np
from sim.config import PHYSICS_HZ


def probability(p, elapsed):
    """Equivalent survival over elapsed seconds, including p=1 and stopped clocks."""
    with np.errstate(divide='ignore', invalid='ignore'):
        hazard = -PHYSICS_HZ * np.log1p(-np.clip(p, 0, 1))
        return np.where(elapsed > 0, -np.expm1(-hazard * elapsed), 0.)


def local_rate(depth, sensitivity, beta):
    return (1 + sensitivity * np.maximum(depth, 0)) ** -beta


def neighbors(a):
    """Four-neighbor mean with reflecting boundaries."""
    p = np.pad(a, 1, mode='edge')
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2]) * .25


def relational_increment(change, alpha, scale):
    """Neighbor power mean of absolute changes. Homogeneous of degree one."""
    order = 2 * alpha
    return scale * neighbors(abs(change)**order)**(1/order)


def interpolate(field, x, y):
    """Bilinear read on a uniform sample grid in the moving [-1,1] chart."""
    n = field.shape[0] - 1
    def axis(v):
        t = np.clip((v+1)*n/2, 0, n)
        i = np.minimum(t.astype(np.intp), n-1)
        return i, t-i
    i, a = axis(x)
    j, b = axis(y)
    return ((field[j, i]*(1-a) + field[j, i+1]*a)*(1-b)
            + (field[j+1, i]*(1-a) + field[j+1, i+1]*a)*b)


def _harmonic(x, y):
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    ratio = np.divide(lo, hi, out=np.zeros_like(lo), where=hi > 0)
    return lo / (.5 * (1 + ratio))


def _arithmetic(x, y):
    with np.errstate(over='ignore'):
        result = .5 * (x + y)
    return result if np.isfinite(result).all() else x*.5 + y*.5


PAIR_RULES = {
    'arithmetic': _arithmetic,
    'geometric': lambda x, y: np.where(x == y, x, np.sqrt(x) * np.sqrt(y)),
    'harmonic': _harmonic,
    'slowest': np.minimum,
    'fastest': np.maximum,
}


def check_duration(value):
    if not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError('Local clock increments must be finite and nonnegative')


def interaction_duration(x, y, rule='arithmetic'):
    """Combine current increments in seconds, independently of lifetime history."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    check_duration(x)
    check_duration(y)
    try:
        combine = PAIR_RULES[rule]
    except KeyError:
        raise ValueError(f'Unknown interaction rule: {rule}') from None
    return combine(x, y)


def advance_lifetimes(universes, dt, *, timelines=None):
    """Snapshot all increments before any population moves, even between rings."""
    check_duration(float(dt))
    pending = []
    for i, u in enumerate(universes):
        c = u.clouds
        t = u.timeline if timelines is None else timelines[i]
        bodies = (*u.black_holes, *u.neutron_stars, *u.magnetars, *u.white_dwarfs)
        if t is not None and t.clocked:
            x, y = c.X, c.Y
            if bodies:
                x = np.concatenate((x, [b.x for b in bodies]))
                y = np.concatenate((y, [b.y for b in bodies]))
            with np.errstate(invalid="ignore"):
                increments = t.at(t.dt, x, y)
            check_duration(increments)
            pending.append((c, increments[:c.n], bodies, increments[c.n:]))
        else:
            pending.append((c, dt, bodies, (dt,) * len(bodies)))
    for clouds, delta, bodies, increments in pending:
        clouds.TAU[:] += delta
        for body, amount in zip(bodies, increments):
            body.tau += float(amount)
