"""Manufactured affine fields, evaluated directly with a fixed 19-control grid."""
import csv

import numpy as np

from sim.hyperspace.geometry import Projection
from tools.force_snapshots import OUT


def corrected(basis, sites, q, x, y, spacing):
    """Weighted local linear fit at one point, including derivatives of the weights.

    In the moving coordinate frame, translating the origin contributes the fitted
    slope. Differentiating the normal equations adds a residual-dependent term.
    Refuse a singular or ill-conditioned fit rather than silently falling back.
    """
    idx = basis.indices
    design = np.column_stack((np.ones_like(idx), (sites[0].ravel()[idx]-x)/spacing,
                              (sites[1].ravel()[idx]-y)/spacing))
    values = q.ravel()[idx]
    weighted = design.T * basis.values
    moment = weighted @ design
    condition = np.linalg.cond(moment)
    if condition > 1e10:
        return condition, None
    inverse_row = np.linalg.solve(moment, [1., 0., 0.])
    fit = np.linalg.solve(moment, weighted @ values)
    residual = values - design @ fit
    derivative = np.stack((basis.dx, basis.dy))
    gradient = fit[1:] / spacing + derivative @ (residual * (design @ inverse_row))
    return condition, (fit[0], *gradient)


def main():
    model = Projection(19, 19)
    sx, sy = model.sites
    with (OUT/'affine.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['weights', 'chart_x', 'chart_y', 'angle_deg', 'method', 'condition',
                         'absolute_value_error', 'gradient_error'])
        for name, weights in [('unit', 1.), ('frozen', np.exp(sx - .7*sy + sx*sy))]:
            for x, y in [(0., 0.), (.23, -.51), (.97, .92), (.9999, .92), (.99999999, .92),
                         (1., .92), (1., 1.)]:
                stencil = model.grid.stencil(x, y)
                ordinary = stencil.basis(weights)
                powered = stencil.basis(weights, np.sqrt(2))
                for deg in (0, 30, 90, 135):
                    a, b = np.cos(np.radians(deg)), np.sin(np.radians(deg))
                    field = .1 + a*sx + b*sy
                    cond, fit = corrected(powered, model.sites, field, x, y, 2/16)
                    for method, result in [('unit_power', ordinary.field(field)),
                                           ('powered', powered.field(field)), ('linear_fit', fit)]:
                        row = [name, x, y, deg, method, f'{cond:.6g}' if method == 'linear_fit' else '']
                        if result is None:
                            writer.writerow(row + ['', ''])
                        else:
                            value, dx, dy = result
                            writer.writerow(row + [f'{abs(value-(.1+a*x+b*y)):.6g}',
                                                   f'{np.hypot(dx-a, dy-b):.6g}'])


if __name__ == '__main__':
    main()
