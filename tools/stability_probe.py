"""Report vacuum wells and compare a merger wave to an undisturbed universe.

Run from the repository root with python -m tools.stability_probe.
The two rings start with the same mean radius and optional oval deformation.
Empty universes isolate wall motion from matter, collisions and further events.
"""
import argparse
import math
from unittest.mock import patch

import numpy as np

from sim import compactification, physics, vacuum


def report_wells(all_flux=False):
    print('Relaxed wells from Eq. (4.15). Energy and fixed-flux escape barrier in units of M4^4.')
    print('sector   flux g       energy       barrier   volume ratio     px/s    fusion')
    for well in (vacuum.BY_FLUX if all_flux else vacuum.WELLS).values():
        print(f'{well.sector:6d} {well.flux:8d} {well.energy:13.5e} {well.barrier:13.5e}'
              f' {well.escape_volume:14.5f} {well.speed:8.3f} {well.fusion:9.4f}')
    energy = compactification.reference_energy(shears=(8.83e-8, 9.95e-6, -6.04e-4))
    print(f'Reference energy at the shears in Eq. (4.25) is {energy:.5e} (paper ~7.02e-35).')
    print()


def make_universe(radius, oval, sector, center=(0, 0)):
    # A mature ring still has its natal rest_radius. Only its live radii have grown.
    size = physics.BARRIER_INITIAL_SIZE
    ring = physics.Barrier(center, (size, size), physics.BARRIER_POINT_COUNT)
    ring.radii[:] = radius + oval * np.cos(2 * ring.angles)
    universe = physics.Universe(ring)
    universe.vacuum.sector = sector
    return universe


def preview_state(mass, cosmology=False):
    """Set up four populated rings. Only the initial conditions are scripted."""
    state = physics.SimulationState()
    for sector, dx, dy in ((-1, -240, -225), (0, 240, -225), (1, -240, 225), (2, 240, 225)):
        x, y = physics.SCREEN_WIDTH / 2 + dx, physics.SCREEN_HEIGHT / 2 + dy
        u = make_universe(180, 12, sector, (x, y))
        # Use the same spiral of light gas in each ring so changes in scale are visible.
        for i in range(144):
            angle = i * math.pi * (3 - math.sqrt(5))
            r = 13 * math.sqrt(i)
            u.clouds.spawn(x + r * math.cos(angle), y + r * math.sin(angle), 1,
                           abundance=physics.SEED_ELEMENTAL_ABUNDANCE)
        if sector == 0:
            u.vacuum.nucleate(u)
        elif cosmology and sector == 1:
            u.vacuum.ignite(u)
        elif cosmology and sector == 2:
            u.vacuum.decompactify(u)
        else:
            u.black_hole_pulses.append([x + 90, y, 0, mass])
        state.universes.append(u)
    return state


def measure(radius, oval, offset, sector, mass, ticks):
    control = make_universe(radius, oval, sector)
    trial = make_universe(radius, oval, sector)
    trial.black_hole_pulses.append([offset * radius, 0.0, 0.0, mass])
    dt = 1 / physics.PHYSICS_HZ
    peak = 0.0
    cleared = None
    for tick in range(1, ticks + 1):
        for u in (control, trial):
            u.barrier.update_deformation(u, dt)
            physics.step(u, u.barrier, dt)
        if cleared is None and not trial.black_hole_pulses:
            cleared = tick * dt
        # Subtract the control point by point so normal relaxation of the oval
        # and uniform vacuum drift do not count as a response to the pulse.
        delta = trial.barrier.radii - control.barrier.radii
        ripple = delta.std()
        peak = max(peak, ripple)
    drift = control.barrier.radii.mean() - radius
    return drift, delta.mean(), peak, ripple, cleared


def cases():
    expansion = physics.BARRIER_PULSE_EXPANSION
    ripple = physics.BARRIER_PULSE_RIPPLE
    # Include the old 112 px cutoff and the same shapes used in the initial review.
    for radius, oval, offset in (
        (physics.BARRIER_INITIAL_SIZE / 2, 0, 0),
        (112, 0, 0), (112, 6, 0), (112, 12, 0), (112, 0, 0.5),
        (240, 0, 0), (240, 0, 0.5),
    ):
        yield radius, oval, offset, 0, expansion, ripple
    # Hold the off-center launch fixed while varying one control at a time.
    for sector in (-1, 1, 2):
        yield 240, 0, 0.5, sector, expansion, ripple
    yield 240, 0, 0.5, 0, expansion, 0.0
    yield 240, 0, 0.5, 0, 0.0, ripple


def main():
    parser = argparse.ArgumentParser(prog='python -m tools.stability_probe', description=__doc__)
    parser.add_argument('--mass', type=float, default=42, help='consumed mass (default 42)')
    parser.add_argument('--seconds', type=float, default=5, help='simulation time per case (default 5)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--flux', type=int, metavar='G', help='start a live Big Bang at a sampled flux')
    mode.add_argument('--landscape', action='store_true', help='list every relaxed flux setting')
    mode.add_argument('--cosmology', action='store_true',
                        help='preview inflation, a flux transition and decompactification together')
    mode.add_argument('--preview', action='store_true',
                        help='open a live four-ring comparison with an immediate decay in the upper right')
    args = parser.parse_args()
    if not math.isfinite(args.mass) or args.mass <= 0:
        parser.error('mass must be finite and positive')
    if args.landscape:
        report_wells(True)
        return
    if args.flux is not None and args.flux not in vacuum.BY_FLUX:
        parser.error('unknown flux, run --landscape to list available values')
    if args.preview or args.cosmology or args.flux is not None:
        from sim.sim import main as launch
        if args.flux is not None:
            launch(physics.initialize_state(flux=args.flux))
        else:
            launch(preview_state(args.mass, args.cosmology))
        return
    if not math.isfinite(args.seconds) or args.seconds < 1 / physics.PHYSICS_HZ:
        parser.error('duration must be finite and cover at least one physics tick')
    ticks = round(args.seconds * physics.PHYSICS_HZ)
    report_wells()
    print(f'Mass {args.mass:g}, {ticks} ticks at {physics.PHYSICS_HZ} Hz. Distances in pixels.')
    print('Offset is measured in initial radii. Drift is the unpulsed change in mean radius.')
    print('Growth and ripple (peak and final standard deviation) are relative to that control.')
    print('Clear is the time until wave removal in seconds. A dash means it is still active.')
    print('     R   oval  offset  sector  expand  ripple     drift   growth     peak    final   clear')
    for radius, oval, offset, sector, expand, ripple in cases():
        with patch.multiple(physics, BARRIER_PULSE_EXPANSION=expand, BARRIER_PULSE_RIPPLE=ripple):
            drift, growth, peak, final, cleared = measure(radius, oval, offset, sector, args.mass, ticks)
        end = '-' if cleared is None else f'{cleared:.2f}'
        print(f'{radius:6g} {oval:6g} {offset:7g} {sector:7d} {expand:7g} {ripple:7g}'
              f' {drift:z9.3f} {growth:z8.3f} {peak:8.3f} {final:8.3f} {end:>7}')


if __name__ == '__main__':
    main()
