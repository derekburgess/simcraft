"""Clamped cubic tensor splines with positive weights and per-control powers."""
from dataclasses import dataclass

import numpy as np


def _axis(breaks):
    b = np.asarray(breaks, dtype=float)
    if b.ndim != 1 or b.size < 2 or not np.isfinite(b).all() or np.any(np.diff(b) <= 0):
        raise ValueError("Expected finite, strictly increasing breakpoints")
    # End multiplicity four. Greville abscissae reproduce linear coordinates.
    knots = np.pad(b, 3, mode='edge')
    sites = (knots[1:-3] + knots[2:-2] + knots[3:-1]) / 3
    return knots, sites


def _cubic(knots, x):
    if not np.isfinite(x).all() or np.any((x < knots[0]) | (x > knots[-1])):
        raise ValueError("Point outside the closed spline domain")
    span = np.minimum(np.searchsorted(knots, x, side='right') - 1, len(knots) - 5)
    # Cox-de Boor on just the active span. Each denominator spans this
    # nonempty interval even at a clamped endpoint.
    values = np.ones((x.size, 1))
    for degree in range(1, 4):
        left = span[:, None] - degree + 1 + np.arange(degree)
        lo, hi = knots[left], knots[left + degree]
        scaled = values / (hi - lo)
        values = np.zeros((x.size, degree + 1))
        values[:, :-1] += (hi - x[:, None]) * scaled
        values[:, 1:] += (x[:, None] - lo) * scaled
    derivative = np.zeros_like(values)
    derivative[:, :-1] -= 3 * scaled
    derivative[:, 1:] += 3 * scaled
    return span[:, None] + np.arange(-3, 1), values, derivative


def _controls(value, shape, name):
    a = np.broadcast_to(np.asarray(value, dtype=float), shape)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite {name}")
    return a


@dataclass(frozen=True)
class Basis:
    """Sparse normalized basis. Last dimension enumerates local controls."""
    shape: tuple
    indices: np.ndarray
    values: np.ndarray
    dx: np.ndarray
    dy: np.ndarray

    def field(self, controls):
        """Return F, dF/dx and dF/dy for scalar controls in [y, x] order."""
        q = _controls(controls, self.shape, 'field').ravel()[self.indices]
        return tuple(np.einsum('...i,...i->...', a, q) for a in (self.values, self.dx, self.dy))


@dataclass(frozen=True)
class Stencil:
    shape: tuple
    indices: np.ndarray
    values: np.ndarray
    dx: np.ndarray
    dy: np.ndarray

    def _normalize(self, weights=1., alpha=1.):
        """Reweight cached polynomial samples. Powers below one can have
        singular derivatives at zeros. Use value-only evaluation for those.
        """
        w = _controls(weights, self.shape, 'weights')
        a = _controls(alpha, self.shape, 'powers')
        if np.any(w <= 0) or np.any(a <= 0):
            raise ValueError("Weights and powers must be positive")
        local = a.ravel()[self.indices]
        b = self.values
        active = b > 0
        # Scale before exponentiating, including the weight in the logarithm.
        with np.errstate(divide='ignore', over='raise', invalid='raise'):
            log_b = np.log(b)
            score = np.log(w.ravel()[self.indices]) + local * log_b
            peak = score.max(axis=-1, keepdims=True)
            scaled = np.exp(score - peak)
            total = scaled.sum(axis=-1, keepdims=True)
            r = scaled / total
        return r, active, local, peak + np.log(total)

    def value(self, controls, weights=1., alpha=1.):
        r = self._normalize(weights, alpha)[0]
        q = _controls(controls, self.shape, 'field').ravel()[self.indices]
        return np.einsum('...i,...i->...', r, q)

    def basis(self, weights=1., alpha=1.):
        r, active, local, log_total = self._normalize(weights, alpha)
        # At zero use the exact derivative for alpha=1, and zero for alpha>1.
        # At interior simple knots the new basis vanishes cubically, but
        # clamped edges can vanish linearly. Reject ambiguous singular samples.
        if np.any((~active) & (local < 1)):
            raise ValueError("Subunit powers at basis zeros require value-only evaluation")
        factor = np.divide(local * r, self.values, out=np.zeros_like(r), where=active)
        edge = (~active) & (local == 1) & ((self.dx != 0) | (self.dy != 0))
        if edge.any():
            log_w = np.log(_controls(weights, self.shape, 'weights').ravel()[self.indices])
            with np.errstate(over='raise'):
                factor[edge] = np.exp((log_w - log_total)[edge])

        def derivative(db):
            d = factor * db
            return d - r * d.sum(axis=-1, keepdims=True)

        return Basis(self.shape, self.indices, r, derivative(self.dx), derivative(self.dy))


class Lattice:
    def __init__(self, x_breaks, y_breaks):
        self.kx, self.x = _axis(x_breaks)
        self.ky, self.y = _axis(y_breaks)
        self.shape = (self.y.size, self.x.size)

    def stencil(self, x, y):
        """Prepare arbitrary broadcastable coordinates once for repeated use."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        ix, bx, dx = _cubic(self.kx, x.ravel())
        iy, by, dy = _cubic(self.ky, y.ravel())
        shape = x.shape + (16,)
        indices = (iy[:, :, None] * self.shape[1] + ix[:, None, :]).reshape(shape)

        def product(a, b):
            return (b[:, :, None] * a[:, None, :]).reshape(shape)

        return Stencil(self.shape, indices, product(bx, by), product(dx, by), product(bx, dy))
