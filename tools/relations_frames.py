"""Hash deterministic offscreen frames using the installed Simcraft renderer."""

import argparse
import hashlib
import pickle
import random
from unittest.mock import patch

import numpy as np
import pygame

from sim import physics, render, resources
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.matter_overlay import MatterOverlay, identity
from sim.rng import serialize_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--translate", action="store_true")
    args = parser.parse_args()
    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    random.seed(13001)
    np.random.seed(13001)
    state = physics.initialize_state()
    x, y = state.universes[0].barrier.center
    state.universes[0].magnetars.append(physics.Magnetar(x, y, 20))
    state.universes[0].clouds.spawn(x+20, y, 2, elem=6)
    other = physics.Universe(physics.Barrier((x + 410, y), (200, 200), 240))
    other.barrier.radii.fill(100)
    other.black_holes.append(physics.BlackHole(x + 410, y, 150))
    other.clouds.spawn(x + 474, y, 2, elem=0)
    other.launch_wave("hole_merger", x + 410, y, 120)
    other.black_hole_pulses[0][2] = 68
    state.universes.append(other)
    options = dict(history_window=60) if args.history else {}
    run = Experiment(
        "coupled",
        seed=13001,
        emergence=True,
        policy=resources.Policy("resolved"),
        **options
    )
    run.attach(state)
    run.step(state, [], 1 / 60)
    if args.history:
        assert run.history.peak
    offset = 64 if args.translate else 0
    renderer = (
        render.WorldRenderer(render.DisplayProjection(offset, 0))
        if offset
        else render.WorldRenderer()
    )
    overlay = MatterOverlay()

    def signature():
        return pickle.dumps(
            (
                serialize_state(state),
                random.getstate(),
                np.random.get_state(),
                run.rng.getstate(),
            )
        )

    before = signature()
    with patch.object(render.time, "time", return_value=1234):
        for i in range(3):
            if i == 1:
                overlay.pick = (1050 + offset, 360)
                overlay.visible = True
            if i == 2:
                overlay.enabled = False
            renderer.render(screen, state, 1.25 if i == 2 else 1, x, y, overlay=overlay)
            if i == 1:
                assert overlay.follow == identity(other, other.clouds.n)
            assert before == signature()
            print(hashlib.sha256(pygame.image.tobytes(screen, "RGB")).hexdigest())
    print(hashlib.sha256(before).hexdigest())


if __name__ == "__main__":
    main()
