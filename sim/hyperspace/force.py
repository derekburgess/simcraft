"""Force-only sampling controls. The timeline's clock and display grid stay fixed."""
import numpy as np

from .temporal import interpolate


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
            stencil = m.grid.stencil(np.clip(x, -1, 1), np.clip(y, -1, 1))
            basis = stencil.basis(m.weights, m.alpha)
            return tuple(g / m.radius for g in basis.field(timeline.depth)[1:])

        gradients = timeline.gradient
        if self.samples is not None and self.samples != gradients[0].shape[0]:
            # All timelines in one experiment share knots, never weights or depth.
            if self._stencil is None:
                axis = np.linspace(-1, 1, self.samples)
                self._stencil = m.grid.stencil(*np.meshgrid(axis, axis))
            basis = self._stencil.basis(m.weights, m.alpha)
            gradients = tuple(g / m.radius for g in basis.field(timeline.depth)[1:])
        return tuple(interpolate(g, x, y) for g in gradients)
