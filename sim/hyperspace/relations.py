"""A universe-local bipartite graph of live matter and hyperspace control sites."""

import numpy as np

from .geometry import compact_bodies, footprint, matter


class MatterGraph:
    """Four incidence entries per entity, with zero weights excluded from adjacency."""

    def __init__(self, u, projection=None):
        model = u.timeline.model if projection is None else projection
        grid = model.grid
        self.shape = grid.shape
        x, y, self.mass = matter(u)
        self.xy = np.column_stack((x, y)) + u.barrier.center
        self.sites = np.empty((4, len(x)), dtype=np.intp)
        self.weights = np.empty((4, len(x)))
        for k, (row, col, wx, wy) in enumerate(footprint(grid, x / model.radius, y / model.radius)):
            self.sites[k] = row * grid.shape[1] + col
            self.weights[k] = wx * wy
        self.size = grid.shape[0] * grid.shape[1]

    def scatter(self, values):
        return np.bincount(
            self.sites.ravel(), weights=(self.weights * values).ravel(), minlength=self.size
        ).reshape(self.shape)

    def mix(self, field, fallback):
        """Average site depths through entities, weighted by their deposited mass.

        A constant field stays constant. With a fixed graph, summing depth times
        deposited mass gives the same total before and after this averaging step.
        """
        local = (field.ravel()[self.sites] * self.weights).sum(axis=0)
        rho = self.scatter(self.mass)
        return np.divide(self.scatter(self.mass * local), rho, out=fallback.copy(), where=rho > 0)

    def overlap(self, root):
        """Dot product of deposition fractions, including self only during calculation."""
        f = np.zeros(self.size)
        f[self.sites[:, root]] = self.weights[:, root]
        shares = (f[self.sites] * self.weights).sum(axis=0)
        shares[root] = 0
        return shares

    def growth(self, root):
        """Exact single-root balls without materializing any all-pairs matrix."""
        reached = np.zeros(len(self.mass), dtype=bool)
        reached[root] = True
        counts = [1]
        while counts[-1] < len(reached):
            sites = self.scatter(reached).ravel() > 0
            reached = ((self.weights > 0) & sites[self.sites]).any(axis=0)
            count = int(reached.sum())
            if count == counts[-1]:
                break
            counts.append(count)
        return counts


def name(u, index):
    if index < u.clouds.n:
        if u.clouds.IS_STAR[index] and u.clouds.GIANT[index] > 0:
            return 'Red giant'
        return 'Star' if u.clouds.IS_STAR[index] else 'Molecular cloud'
    body = compact_bodies(u)[index - u.clouds.n]
    return {
        'BlackHole': 'Black hole',
        'NeutronStar': 'Neutron star',
        'Magnetar': 'Magnetar',
        'WhiteDwarf': 'White dwarf',
    }[type(body).__name__]


def measure(u, root=None):
    """Sample the final, committed matter distribution in one universe."""
    g = MatterGraph(u)
    record = dict(
        world=u.timeline.record['id'],
        entities=len(g.mass),
        mass=float(g.mass.sum()),
        occupied=int(np.count_nonzero(g.scatter(g.mass))),
    )
    if len(g.mass):
        if root is None:
            root = int(g.mass.argmax())
        neighbors = g.overlap(root) > 0
        clock = u.timeline.at(u.timeline.rate, *g.xy[root])
        record.update(
            root=root,
            kind=name(u, root),
            root_mass=float(g.mass[root]),
            clock=float(clock),
            neighbor_mass=float(g.mass[neighbors].sum()),
            ball=g.growth(root),
        )
    return record
