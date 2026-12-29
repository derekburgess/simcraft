"""Paired fixed-step benchmark. Run each profile in a fresh Linux process for RSS."""
import argparse
import json
import os
import random
import resource
from time import perf_counter

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np
import pygame

from sim import physics, render, resources
from sim.accounting import Ledger, compacts
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.experiments import configure_backend


def measure(args, seed, steps):
    start = perf_counter()
    random.seed(5001)
    np.random.seed(5001)
    state = physics.initialize_state()
    root = state.universes[0]
    if args.scene == 'spent':
        # A controlled gas fixture where compaction actually binds. Isolate
        # the spatial approximation from changes in emission opportunities.
        c = root.clouds
        c.n = 0
        for i in range(60):
            x, y = 900 + (i%10)*12, 510 + (i//10)*12
            for dx in (-1, 1):
                j = c.spawn(x+dx, y, 4+i%5, elem=i%3, vy=dx*.1)
                c.emission_count[j] = physics.MOLECULAR_CLOUD_EMISSION_COUNT
    elif args.scene == 'dense':
        for i in range(3):
            state.universes.append(physics.spawn_universe((1600+650*i, 540)))
    elif args.scene == 'compact-objects':
        for i in range(48):
            root.white_dwarfs.append(physics.WhiteDwarf(850+30*(i%8), 460+30*(i//8), 12))
    run = Experiment('coupled', seed=5001, policy=resources.policy_from(args),
                     accounting=Ledger(strict=True) if args.strict else None)
    run.attach(state)
    random.seed(seed)
    np.random.seed(seed)
    ticker, times, draws = [], [], []
    renderer = render.WorldRenderer()
    screen = pygame.Surface((1280, 720))
    setup = 1000*(perf_counter()-start)
    rejected = None
    for _ in range(steps):
        start = perf_counter()
        try:
            run.step(state, ticker, 1/60)
        except resources.CapacityStop:
            rejected = 1000*(perf_counter()-start)
            break
        times.append(1000*(perf_counter()-start))
        if args.draw:
            start = perf_counter()
            renderer.render(screen, state, .55, 960, 540)
            draws.append(1000*(perf_counter()-start))
    summary = run.summary()
    if run.ticks == steps:
        summary["status"] = "complete"
    masses, ages = [], []
    for u in state.universes:
        masses.extend(u.clouds.M)
        ages.extend(u.clouds.TAU)
        for b in compacts(u):
            masses.append(b.mass)
            ages.append(b.tau)

    def quantile(values):
        return np.percentile(values, [50, 95]).tolist() if values else None

    return dict(seed=seed, scene=args.scene, strict=args.strict, setup_ms=setup,
                first_ms=times[0] if times else None, physics_ms=quantile(times[1:]),
                draw_ms=quantile(draws), rejected_ms=rejected, requested=steps,
                ticks_s=1000*len(times)/(sum(times)+sum(draws)) if times else 0,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                mass=state.total_mass(), mass_quantiles=quantile(masses),
                age_sd=float(np.std(ages)) if ages else None, worlds=len(state.universes),
                holes=sum(len(u.black_holes) for u in state.universes),
                **{k: v for k, v in summary.items() if k != 'worlds'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    resources.options(parser)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--draw', action='store_true')
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--backend', default='tree', choices=('tree', 'numpy', 'auto'))
    parser.add_argument('--scene', default='ordinary', choices=('ordinary', 'dense', 'compact-objects', 'spent'))
    args = parser.parse_args()
    configure_backend(args.backend)
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    measure(args, 1, min(15, args.steps))
    for seed in args.seeds:
        for _ in range(args.repeat):
            print(json.dumps(measure(args, seed, args.steps)), flush=True)
