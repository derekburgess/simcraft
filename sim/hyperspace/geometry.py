"""Project a Simcraft universe onto its local spline lattice."""
import math

import numpy as np

from .basis import Basis, Lattice


MODES = {'polynomial': 1., 'rational': 1., '99/70': 99/70, 'sqrt2': math.sqrt(2),
         'variable': None}


def compact_bodies(u):
    """Body order after cloud and star rows in the hyperspace projection."""
    return [*u.black_holes, *u.neutron_stars, *u.magnetars, *u.white_dwarfs]


def matter(u):
    """Positions relative to the barrier and raw masses, including compact objects."""
    c = u.clouds
    bodies = compact_bodies(u)
    x, y = u.barrier.center
    return (np.concatenate((c.X, [b.x for b in bodies])) - x,
            np.concatenate((c.Y, [b.y for b in bodies])) - y,
            np.concatenate((c.M, [b.mass for b in bodies])))


def footprint(grid, x, y):
    """Bilinear support shared by density deposition and matter relations."""
    def split(sites, p):
        i = np.clip(np.searchsorted(sites, p) - 1, 0, len(sites) - 2)
        return i, np.clip((p - sites[i]) / (sites[i + 1] - sites[i]), 0, 1)

    i, a = split(grid.x, x)
    j, b = split(grid.y, y)
    for col, wx in ((i, 1-a), (i+1, a)):
        for row, wy in ((j, 1-b), (j+1, b)):
            yield row, col, wx, wy


def deposit(grid, x, y, mass):
    """Split mass bilinearly among four surrounding Greville sites."""
    rho = np.zeros(grid.shape)
    for row, col, wx, wy in footprint(grid, x, y):
        np.add.at(rho, (row, col), mass * wx * wy)
    return rho


def potential(rho):
    """Finite-range diagnostic on the four-neighbor graph, with zero exterior."""
    # Keep the zero border across sweeps. Only the interior changes.
    p = np.pad(-np.asarray(rho, dtype=float), 1)
    phi = p[1:-1, 1:-1]
    for _ in range(12):
        phi[:] = -rho + .23 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    return phi


class Projection:
    def __init__(self, resolution=19, samples=81, grading=1.):
        if resolution < 4 or samples < 2 or not math.isfinite(grading) or grading <= 0:
            raise ValueError("Need at least four controls, two samples and positive grading")
        t = np.linspace(-1, 1, resolution - 2)
        breaks = np.sign(t) * abs(t)**grading
        self.grid = Lattice(breaks, breaks)
        self.sites = np.meshgrid(self.grid.x, self.grid.y)
        self.points = np.meshgrid(*[np.linspace(-1, 1, samples)] * 2)
        self.stencil = self.grid.stencil(*self.points)
        self._powered = None

    def _coupled_basis(self):
        # The standard exponent and sample points stay fixed. Cache the powered
        # stencil and its derivatives, then only reweight as the mass moves.
        s = self.stencil
        if self._powered is None:
            derivative = math.sqrt(2) * s.values ** (math.sqrt(2) - 1)
            self._powered = s.values ** math.sqrt(2), derivative * s.dx, derivative * s.dy
        values, dx, dy = self._powered
        w = self.weights.ravel()[s.indices]
        weighted = w * values
        total = weighted.sum(axis=-1, keepdims=True)
        normalized = weighted / total

        def gradient(d):
            slope = w * d
            return (slope - normalized * slope.sum(axis=-1, keepdims=True)) / total

        return Basis(s.shape, s.indices, normalized, gradient(dx), gradient(dy))

    def update(self, u, mode='sqrt2', alpha=None):
        cx, cy = u.barrier.center
        self.radius = float(u.barrier.radii.max())
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Invalid barrier radius")
        x, y, mass = matter(u)
        self.xy = x / self.radius, y / self.radius
        rho = deposit(self.grid, *self.xy, mass)
        self.density = rho
        self.weights = 1 + np.log1p(rho) if mode != 'polynomial' else np.ones_like(rho)
        self.alpha = MODES[mode] if alpha is None else alpha
        if self.alpha is None:
            self.alpha = 1 + (math.sqrt(2)-1) * rho / (1 + rho)
        v = u.vacuum
        energy = np.full(self.grid.shape, v.well.energy)
        if v.front:
            reached = v.front.contains(cx + self.radius*self.sites[0], cy + self.radius*self.sites[1])
            energy[reached] = v.front.target.energy
        self.controls = {'potential': potential(rho), 'mass': rho, 'vacuum': energy,
                         'weight': self.weights}
        if mode == 'sqrt2' and self.alpha == math.sqrt(2):
            self.basis = self._coupled_basis()
        else:
            self.basis = self.stencil.basis(self.weights, self.alpha)

    def sample(self, field):
        """Derivatives in world pixels at fixed lattice and barrier."""
        f, dx, dy = self.basis.field(self.controls[field])
        return f, dx / self.radius, dy / self.radius
