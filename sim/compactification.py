"""Homogeneous M-theory reference potential from arXiv:2612.30255, §4.

Lengths are in eleven-dimensional Planck units. Energies are V / M4**4,
with the reference volume fixed at (4.25). The visible ring is never an internal
length. The live simulation uses the table from tools.build_landscape.
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


LENGTHS = (1.68236e6, 8276.37, 185.307, 122.617, 1243.52, 93.2368, 196.492)
KAPPA_SQUARED = (2 * math.pi) ** 8 / 2
Q = (2 * math.pi) ** 3
M4_SQUARED = math.prod(LENGTHS) / (16 * KAPPA_SQUARED)


@lru_cache(maxsize=4)
def _casimir(u, v, f, w, z, dw, cutoff):
    """Positive magnitude D, (2.43), (4.16). Sum half-integral windings.

    The u, v, z signs and simultaneous (s, t) reversal give multiplicity 16.
    Chunk the sum by s to avoid allocating the full five-dimensional lattice.
    """
    j = np.arange(cutoff) + 0.5
    t = np.arange(-cutoff, cutoff) + 0.5
    base = ((u * j[:, None, None]) ** 2 + (v * j[None, :, None]) ** 2 + (z * j) ** 2)
    total = 0.0
    for s in j:
        twisted = (f * (t - 5 * s / 6) + dw * w * s) ** 2 + (w * s) ** 2
        total += float(np.sum((base[..., None] + twisted) ** -5.5))
    return 16 * total * 128 * KAPPA_SQUARED * math.gamma(5.5) / math.pi ** 5.5


def _fields(lengths, g, b):
    x, y, u, v, f, w, z = lengths
    a = 4 * f / (x * y)
    flux = 8 * Q / (u * v * f * z)
    r1 = Q * (2 / 3) / (x * v * w * z)
    r2 = Q * (2 / 3) / (y * u * w * z)
    r3 = Q * (g - 2 + 16 * b ** 2) / (x * y * f * z)
    wall = 2 * Q / z * (1 / (3 * (x * u) ** 2) + 16 * b ** 2 / (x * y) ** 2)
    return (a - flux) ** 2 / 4 + wall, flux, r1, r2, r3


def reference_energy(lengths=LENGTHS, shears=(0., 0., 0.), b=0., g=79968, cutoff=14):
    """Evaluate (4.15) with the other fluxes fixed as in (4.24)."""
    density = _density(lengths, shears, b, g) - _casimir(*lengths[2:], shears[2], cutoff)
    return density * (math.prod(LENGTHS) / math.prod(lengths)) / M4_SQUARED


def _density(lengths, shears, b, g):
    """Terms of (4.15) before subtracting the winding sum, scalar or batched."""
    dx, dy, dw = shears
    a, flux, r1, r2, r3 = _fields(lengths, g, b)
    squares = (flux ** 2 * (dx ** 2 + dy ** 2 + dw ** 2)
               + (r1 - flux * dw * dx) ** 2 + (r2 + flux * dw * dy) ** 2
               + (r3 - flux * dx * dy) ** 2)
    return a + squares / 4


@dataclass(frozen=True)
class RadialWell:
    rho: float
    energy: float
    barrier: float  # Energy rise from the minimum to the neighbouring maximum.


def radial_well(g):
    """Solve (4.19)–(4.22) analytically at zero shear and wall amplitude.

    x = rho**-3, V = x**6 * (A - B*x + C*x**2). The larger root is
    the minimum, the smaller the escape saddle along this restricted path.
    """
    a, _, r1, r2, r3 = _fields(LENGTHS, g, 0.)
    b = _casimir(*LENGTHS[2:], 0., 14) - (r1 ** 2 + r2 ** 2) / 4
    c = r3 ** 2 / 4
    disc = 49 * b ** 2 - 192 * a * c
    if c <= 0 or disc <= 0:
        raise ValueError(f"Flux {g} has no radial well")

    def energy(x):
        return x ** 6 * (a - b * x + c * x ** 2) / M4_SQUARED

    minimum = (7 * b + math.sqrt(disc)) / (16 * c)
    saddle = (7 * b - math.sqrt(disc)) / (16 * c)
    return RadialWell(minimum ** (-1 / 3), energy(minimum), energy(saddle) - energy(minimum))
