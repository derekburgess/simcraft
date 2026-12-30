"""Force-only sampling controls. The timeline's clock and display grid stay fixed."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from .temporal import interpolate


# Threads start on first use. Keep the pool outside the pickled timeline.
_FORCE_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="simcraft-force")
_BLOCK = 2048


def _direct(timeline, x, y):
    m = timeline.model
    stencil = m.grid.stencil(np.clip(x, -1, 1), np.clip(y, -1, 1))
    basis = stencil.basis(m.weights, m.alpha)
    return tuple(g / m.radius for g in basis.field(timeline.depth)[1:])


class ForceLookup:
    def __init__(self, method=None, samples=None):
        if method is None:
            method = 'direct' if samples is None else 'sampled'
        if method not in ('sampled', 'direct'):
            raise ValueError('Use sampled or direct force evaluation')
        if samples is not None:
            if method == 'direct':
                raise ValueError('Direct force evaluation has no sample grid')
            if not isinstance(samples, int) or samples < 2:
                raise ValueError('Need at least two force samples per axis')
        self.method = method
        self.samples = samples
        self._stencil = None

    def evaluate(self, timeline, x, y):
        """World acceleration before coupling and centering, at world positions."""
        m = timeline.model
        cx, cy = timeline.ring.center
        x, y = (x - cx) / m.radius, (y - cy) / m.radius
        if self.method == 'direct':
            if np.ndim(x) == 1 and x.shape == np.shape(y) and x.size >= 2 * _BLOCK:
                # Independent read-only evaluations. Concatenate in row order
                # before Timeline.kick performs the global recoil reduction.
                def evaluate_block(start):
                    rows = slice(start, start + _BLOCK)
                    return _direct(timeline, x[rows], y[rows])

                parts = _FORCE_POOL.map(evaluate_block, range(0, x.size, _BLOCK))
                return tuple(np.concatenate(axis) for axis in zip(*parts))
            return _direct(timeline, x, y)

        gradients = timeline.gradient
        if self.samples is not None and self.samples != gradients[0].shape[0]:
            # All timelines in one experiment share knots, never weights or depth.
            if self._stencil is None:
                axis = np.linspace(-1, 1, self.samples)
                self._stencil = m.grid.stencil(*np.meshgrid(axis, axis))
            basis = self._stencil.basis(m.weights, m.alpha)
            gradients = tuple(g / m.radius for g in basis.field(timeline.depth)[1:])
        return tuple(interpolate(g, x, y) for g in gradients)
