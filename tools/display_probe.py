"""Measure the display worker through the real Pygame loop using dummy SDL."""

import argparse
import json
import os
import random
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
import numpy as np
import pygame

from sim import gravity, physics, resources, sim
from sim.display_worker import DisplayWorker
from sim.accounting import Ledger
from sim.hyperspace.evolution import Experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--pause-every', type=int, default=0)
    resources.options(parser)
    args = parser.parse_args()
    random.seed(5001)
    np.random.seed(5001)
    gravity.GPU_GRAVITY_ENABLED = False
    state = physics.initialize_state()
    run = Experiment('coupled', seed=5001, policy=resources.policy_from(args),
                     accounting=Ledger(strict=True) if args.strict else None)
    random.seed(args.seed)
    np.random.seed(args.seed)
    last = 0
    stopped = None
    next_pause = args.pause_every
    pause_sent = None
    resume = False
    ack, transfers, frames = [], [], []
    original = DisplayWorker.poll
    mass = None

    def observe(worker, *command):
        nonlocal last, stopped, mass, pause_sent, resume
        packet = original(worker, *command)
        if packet:
            current = packet[0]
            last, stopped = current.experiment.ticks, current.experiment.stop_reason
            if args.strict and (not current.ledger.strict or current.ledger.tick != last):
                raise RuntimeError('Missing or stale strict accounting snapshot')
            transfers.append(1000 * worker.transfer)
            mass = current.total_mass()
        if pause_sent and worker.paused and worker.command is None:
            ack.append(1000 * (perf_counter() - pause_sent))
            pause_sent = None
            resume = True
        return packet

    def events():
        nonlocal next_pause, pause_sent, resume
        if last >= args.steps or stopped:
            return [pygame.event.Event(pygame.QUIT)]
        if resume:
            resume = False
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        if next_pause and last >= next_pause and pause_sent is None:
            next_pause += args.pause_every
            pause_sent = perf_counter()
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)]
        return []

    def flip():
        frames.append(perf_counter())

    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    started = perf_counter()
    with patch.object(DisplayWorker, 'poll', observe), patch.object(
        pygame.event, 'get', events
    ), patch.object(pygame.display, 'flip', flip):
        sim.run_simulation(screen, state, run, worker=True)
    if not stopped and last < args.steps:
        raise RuntimeError('Simulation ended prematurely')
    seconds = perf_counter() - started
    print(
        json.dumps(
            dict(
                ticks=last,
                stopped=stopped,
                seconds=seconds,
                mass=mass,
                ticks_s=last / seconds,
                fps=len(frames) / seconds,
                transfer_ms_p95=np.percentile(transfers, 95) if transfers else None,
                pauses=len(ack),
                pause_ms_p95=np.percentile(ack, 95) if ack else None,
            )
        )
    )


if __name__ == '__main__':
    main()
