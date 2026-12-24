"""Matched 10-second trials. Run with python -m tools.force_trials > trials.csv."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import os
import random
import sys

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from sim import physics
from sim.hyperspace.evolution import Experiment, Parameters
from sim.hyperspace.experiments import configure_backend


def trial(task):
    seed, preset, variant, steps = task
    configure_backend('tree')
    random.seed(seed)
    np.random.seed(seed)
    state = physics.initialize_state()
    run = Experiment(preset, seed=seed, force_method='direct' if variant == 'direct' else 'sampled',
                     force_samples=73 if variant == 'dense' else None,
                     parameters=Parameters(gravity=0. if variant == 'zero' else 1.))
    run.attach(state)
    target = .05 if 'relational' in run.flags else 7.
    if steps == 4200:
        target = 40.
    ticker, rows = [], []
    root = run.records[0]
    for step in range(1, 2*steps + 1):
        if not state.universes:
            break
        run.step(state, ticker, 1/60)
        for checkpoint in ('scheduler', 'parent'):
            if checkpoint == 'scheduler':
                if step != steps:
                    continue
            elif target is None or root['universe_time'] < target:
                continue
            else:
                target = None
            rows.append([seed, preset, variant, run.force.method,
                         (run.force.samples or run.n) if run.force.method == 'sampled' else '',
                         run.parameters.gravity, checkpoint, step, round(root['universe_time'], 9),
                         sum(int(u.clouds.IS_STAR.sum()) for u in state.universes),
                         sum(len(u.black_holes) for u in state.universes),
                         sum(len(r['holes']) for r in run.records), root['descendants']])
        if step >= steps and (target is None or not root['alive']):
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long', action='store_true', help='70 seconds, seeds 100–102, coupled only')
    args = parser.parse_args()
    tasks = [(s, p, v, 600) for p in ('coupled', 'evolutionary', 'relational', 'async')
             for s in range(100, 108)
             for v in (('baseline', 'repeat', 'zero', 'direct', 'dense') if p == 'coupled'
                       else ('baseline', 'direct'))]
    if args.long:
        tasks = [(s, 'coupled', v, 4200) for s in range(100, 103)
                 for v in ('dense', 'direct', 'baseline', 'zero')]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('seed preset variant method samples coupling checkpoint step root_seconds stars live_holes formed_holes descendants'.split())
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for rows in pool.map(trial, tasks):
            writer.writerows(rows)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
