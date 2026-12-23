"""Inherited flux, expanding bubbles and escape toward large internal volume.

The stationary points come from (4.15). The hazard laws, visible drift,
Wilson-line dynamics and coupling to clouds are Simcraft choices.
"""
from dataclasses import dataclass
import math
import random

import numpy as np

from sim.config import (INFLATION_H, INFLATION_ROLL, VACUUM_DECAY_RATE,
                        VACUUM_DRIFT_EXPONENT, VACUUM_DRIFT_SPEED, VACUUM_ESCAPE_RATE,
                        VACUUM_ESCAPE_SECONDS, VACUUM_FINE_MUTATION, VACUUM_FLUX,
                        VACUUM_FRONT_SPEED, VACUUM_MUTATION_CHANCE, VACUUM_ROOT_SECTOR,
                        VACUUM_STRONG_FLUX, WALL_FUSION_RESPONSE)
from sim.landscape import LANDSCAPE

LABELS = {-1: 'Negative', 0: 'Neutral', 1: 'Positive', 2: 'Strongly positive'}


@dataclass(frozen=True)
class Well:
    flux: int
    sector: int
    energy: float
    barrier: float
    escape_volume: float
    speed: float
    fusion: float


def _well(g):
    energy, barrier, volume, wall = LANDSCAPE[g]
    neutral, _, _, base_wall = LANDSCAPE[VACUUM_FLUX[0]]
    ratio = (energy - neutral) / (LANDSCAPE[VACUUM_FLUX[1]][0] - neutral)
    if ratio <= 0:
        sector = -1 if ratio < 0 else 0
    else:
        sector = 1 if g < VACUUM_STRONG_FLUX else 2
    speed = VACUUM_DRIFT_SPEED * math.copysign(abs(ratio)**VACUUM_DRIFT_EXPONENT, ratio)
    return Well(g, sector, energy, barrier, volume, speed, (base_wall / wall)**WALL_FUSION_RESPONSE)


BY_FLUX = {g: _well(g) for g in LANDSCAPE}
BANDS = {s: tuple(w for w in BY_FLUX.values() if w.sector == s) for s in LABELS}
WELLS = {s: BY_FLUX[g] for s, g in VACUUM_FLUX.items()}


def drift_speed(sector):
    return WELLS[sector].speed


class DecayFront:
    def __init__(self, x, y, target_sector, radius=0., *, target_flux=None):
        self.x, self.y = x, y
        self.target = WELLS[target_sector] if target_flux is None else BY_FLUX[target_flux]
        self.radius = radius

    @property
    def target_sector(self):
        return self.target.sector

    def contains(self, x, y):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.radius ** 2


class Vacuum:
    def __init__(self, sector=VACUUM_ROOT_SECTOR, front=None, *, flux=None):
        self.well = WELLS[sector] if flux is None else BY_FLUX[flux]
        self.front = front
        self.theta = 0.0
        self.escape = None  # Fraction through terminal dissolution, or None while compact.

    @property
    def sector(self):
        return self.well.sector

    @sector.setter
    def sector(self, sector):
        self.well = WELLS[sector]

    @property
    def label(self):
        return f"{LABELS[self.sector]} g={self.well.flux}"

    def offspring(self, x, y):
        """Inherit the exact flux on the parent's side of the wormhole."""
        well = self.well
        if self.front is not None and self.front.contains(x, y):
            well = self.front.target
        if random.random() < VACUUM_MUTATION_CHANCE:
            if random.random() < VACUUM_FINE_MUTATION:
                well = random.choice([BY_FLUX[g] for g in (well.flux - 8, well.flux + 8) if g in BY_FLUX])
            else:
                sector = random.choice([s for s in (well.sector - 1, well.sector + 1) if s in BANDS])
                well = random.choice(BANDS[sector])
        return Vacuum(flux=well.flux)

    def ignite(self, universe):
        """Only a Big Bang or a rip starts a new rolling Wilson line."""
        if INFLATION_H > 0:
            self.theta = random.uniform(math.pi / 3, 5 * math.pi / 6)
            universe.event_log.append(f"INFLATION — {self.label} vacuum, Wilson angle {self.theta:.2f} rad")

    def _inflate(self, universe, dt):
        # Toy periodic potential 1-cos(theta). Integrate dtheta/dt=-k sin(theta)
        # and H=H_peak sin(theta/2) exactly in tan(theta/2), ending near zero.
        before = math.tan(self.theta / 2)
        after = max(0.01, before * math.exp(-INFLATION_ROLL * dt))
        factor = math.expm1(INFLATION_H / INFLATION_ROLL * (math.asinh(before) - math.asinh(after)))
        self.theta = 2 * math.atan(after) if after > 0.01 else 0.
        if not self.theta:
            universe.event_log.append(f"INFLATION ENDS — {self.label} vacuum")
        universe.barrier.radii *= 1 + factor
        self._scale_gas(universe, factor)

    @staticmethod
    def _scale_gas(universe, fraction):
        clouds = universe.clouds
        if clouds.n:
            cx, cy = universe.barrier.center
            change = np.where(clouds.IS_STAR, 0., fraction)
            clouds.X += (clouds.X - cx) * change
            clouds.Y += (clouds.Y - cy) * change

    def nucleate(self, universe):
        """Start a lower-flux bubble in the inner part of a randomly selected ray."""
        if self.front is not None or self.sector == -1 or self.escape is not None:
            return
        ring = universe.barrier
        angle = random.uniform(0, math.tau)
        radius = ring.get_radius_at_angle(angle) * 0.6 * math.sqrt(random.random())
        target = random.choice(BANDS[self.sector - 1])
        self.front = DecayFront(ring.center[0] + radius * math.cos(angle),
                                ring.center[1] + radius * math.sin(angle),
                                target.sector, target_flux=target.flux)
        universe.event_log.append(
            f"VACUUM DECAY — {self.label} to {LABELS[target.sector].lower()} g={target.flux}")

    def decompactify(self, universe):
        """Escape at fixed flux. The internal volume is separate from the visible ring."""
        if self.escape is not None or self.front is not None or self.sector <= 0:
            return
        self.escape = 0.
        self.theta = 0.
        universe.pending_rip_bhs.clear()
        universe.event_log.append(
            f"DIMENSIONS UNFOLD — {self.label}, internal volume crosses {self.well.escape_volume:.2f}x")

    def advance(self, universe, dt):
        """Advance one bubble or escape. All rates use physics seconds."""
        if self.escape is not None:
            self.escape += dt / VACUUM_ESCAPE_SECONDS
            if self.escape >= 1. - 1e-12:
                self.escape = 1.
            return
        if self.theta:
            self._inflate(universe, dt)
        elif self.front is None and self.sector >= 0 and universe.has_matter():
            # The saddle is at fixed g. Only the escape channel uses its height.
            escape_rate = VACUUM_ESCAPE_RATE * WELLS[1].barrier / self.well.barrier if self.sector > 0 else 0.
            total = VACUUM_DECAY_RATE + escape_rate
            timeline = universe.timeline
            elapsed = timeline.dt.mean() if timeline and timeline.clocked else dt
            if total and random.random() < -math.expm1(-total * elapsed):
                if escape_rate and random.random() < escape_rate / total:
                    self.decompactify(universe)
                    return
                self.nucleate(universe)

        front = self.front
        speed = self.well.speed
        if front is None and speed == 0:
            return
        ring = universe.barrier
        clouds = universe.clouds
        cx, cy = ring.center
        wall_speed = gas_speed = speed
        if front is not None:
            front.radius += VACUUM_FRONT_SPEED * dt
            reached = front.contains(cx + ring.cos_a * ring.radii, cy + ring.sin_a * ring.radii)
            new_speed = front.target.speed
            if reached.all():
                self.well = front.target
                if universe.timeline:
                    universe.timeline.record['transitions'] += 1
                self.front = None
                universe.event_log.append(f"VACUUM SETTLED — {self.label} vacuum fills the universe")
                wall_speed = gas_speed = new_speed
            else:
                wall_speed = np.where(reached, new_speed, speed)
                gas_speed = np.where(front.contains(clouds.X, clouds.Y), new_speed, speed)

        # Bound stars and compact objects keep their orbits. No velocity accumulates.
        if clouds.n:
            self._scale_gas(universe, gas_speed * dt / ring.radii.mean())
        ring.radii += wall_speed * dt
        np.maximum(ring.radii, 1., out=ring.radii)
