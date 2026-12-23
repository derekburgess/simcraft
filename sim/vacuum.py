"""Inherited vacuum energy and local transitions in Simcraft.

The potential sets the order of the sectors and relative well depths. The
conversion to wall speeds, mutation rule and decay hazard are design choices.
"""
from dataclasses import dataclass
import math
import random

import numpy as np

from sim.compactification import radial_well
from sim.config import (VACUUM_DECAY_RATE, VACUUM_DRIFT_EXPONENT, VACUUM_DRIFT_SPEED, VACUUM_FLUX,
                        VACUUM_FRONT_SPEED, VACUUM_MUTATION_CHANCE, VACUUM_ROOT_SECTOR)


LABELS = {-1: 'Negative', 0: 'Neutral', 1: 'Positive', 2: 'Strongly positive'}
WELLS = {sector: radial_well(g) for sector, g in VACUUM_FLUX.items()}


def drift_speed(sector):
    """Subtract the neutral residual and use the positive sector as the speed unit."""
    ratio = (WELLS[sector].energy - WELLS[0].energy) / (WELLS[1].energy - WELLS[0].energy)
    return VACUUM_DRIFT_SPEED * math.copysign(abs(ratio) ** VACUUM_DRIFT_EXPONENT, ratio)


@dataclass
class DecayFront:
    x: float
    y: float
    target_sector: int
    radius: float = 0.0

    def contains(self, x, y):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.radius ** 2


@dataclass
class Vacuum:
    sector: int = VACUUM_ROOT_SECTOR
    front: DecayFront | None = None

    @property
    def label(self):
        return LABELS[self.sector]

    def offspring(self, x, y):
        """The vacuum on the parent's side of the wormhole seeds the child."""
        sector = self.sector
        if self.front is not None and self.front.contains(x, y):
            sector = self.front.target_sector
        if random.random() < VACUUM_MUTATION_CHANCE:
            sector = random.choice([s for s in (sector - 1, sector + 1) if s in WELLS])
        return Vacuum(sector)

    def nucleate(self, universe):
        """Start a bubble in the inner part of a randomly selected ray."""
        if self.front is not None or self.sector == min(WELLS):
            return
        ring = universe.barrier
        angle = random.uniform(0, math.tau)
        radius = ring.get_radius_at_angle(angle) * 0.6 * math.sqrt(random.random())
        self.front = DecayFront(ring.center[0] + radius * math.cos(angle),
                                ring.center[1] + radius * math.sin(angle), self.sector - 1)
        universe.event_log.append(
            f"VACUUM DECAY — {self.label} to {LABELS[self.front.target_sector].lower()}")

    def advance(self, universe, dt):
        """Propagate a single bubble and apply the local vacuum to the wall and loose gas."""
        ring = universe.barrier
        clouds = universe.clouds
        if self.front is None and self.sector > min(WELLS) and VACUUM_DECAY_RATE > 0:
            # Shallower barriers give shorter waiting times. Use physics time so
            # changing the rendering rate or display year cannot alter the hazard.
            rate = VACUUM_DECAY_RATE * WELLS[0].barrier / WELLS[self.sector].barrier
            if universe.has_matter() and random.random() < -math.expm1(-rate * dt):
                self.nucleate(universe)

        front = self.front
        speed = drift_speed(self.sector)
        if front is None and speed == 0:
            return
        cx, cy = ring.center
        wall_speed = speed
        gas_speed = speed
        if front is not None:
            front.radius += VACUUM_FRONT_SPEED * dt
            reached = front.contains(cx + ring.cos_a * ring.radii, cy + ring.sin_a * ring.radii)
            new_speed = drift_speed(front.target_sector)
            if reached.all():
                self.sector = front.target_sector
                self.front = None
                universe.event_log.append(f"VACUUM SETTLED — {self.label} vacuum fills the universe")
                wall_speed = gas_speed = new_speed
            else:
                wall_speed = np.where(reached, new_speed, speed)
                gas_speed = np.where(front.contains(clouds.X, clouds.Y), new_speed, speed)

        # Prescribe a bounded radial drift independent of impulse damping. Move
        # gas with the scale change before collisions. Bound stars and compact
        # objects keep their orbital motion. No extra velocity accumulates.
        if clouds.n:
            fraction = np.where(clouds.IS_STAR, 0., gas_speed * dt / ring.radii.mean())
            clouds.X += (clouds.X - cx) * fraction
            clouds.Y += (clouds.Y - cy) * fraction
        ring.radii += wall_speed * dt
        np.maximum(ring.radii, 1., out=ring.radii)
