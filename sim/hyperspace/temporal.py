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
