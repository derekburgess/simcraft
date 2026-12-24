"""CPU step + offscreen world render, including all three grids and clock panel."""
import csv
import random
from time import perf_counter

import numpy as np
import pygame

from sim import physics, render
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.experiments import configure_backend
from sim.hyperspace.overlay import Overlay
from tools.force_snapshots import METHODS, OUT, lookup
from tools.stability_probe import make_universe


def measure(method):
    random.seed(444)
    np.random.seed(444)
    screen = pygame.Surface((1920, 1080))
    renderer = render.WorldRenderer()
    state = physics.SimulationState()
    for i in range(3):
        x = 400 + 560*i
        u = make_universe(221, 6, i, (x, 540))
        state.universes.append(u)
        for _ in range(600):
            u.clouds.spawn(x + random.uniform(-140, 140), 540 + random.uniform(-140, 140),
                           1, abundance=physics.SEED_ELEMENTAL_ABUNDANCE)
    run = Experiment('coupled')
    run.force = lookup(method)
    run.attach(state)
    ticker, frames = [], []
    overlay = Overlay()
    overlay.visible = True
    for j in range(200):
        start = perf_counter()
        run.step(state, ticker, 1/60)
        overlay.advance_years(state, 500)
        renderer.render(screen, state, 1, 960, 540, overlay=overlay)
        if j >= 25:
            frames.append(1000 * (perf_counter() - start))
    return [method, len(frames), len(state.universes), *np.percentile(frames, [50, 95]).round(3)]


if __name__ == '__main__':
    configure_backend('tree')
    pygame.font.init()
    with (OUT/'frames.csv').open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['lookup', 'frames', 'end_universes', 'median_ms', 'p95_ms'])
        for method in METHODS:
            writer.writerow(measure(method))
            f.flush()
