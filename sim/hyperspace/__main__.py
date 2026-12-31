"""Run Hyperspace in Simcraft, open the diagnostic lab or run headless experiments."""
import argparse
from contextlib import redirect_stdout
import sys
import json
import math
import random
import os
import time

import numpy as np

from .geometry import MODES, Projection
from .evolution import PRESETS
from .experiments import configure_backend, population, setup


def benchmark(model, u, repeats):
    """Use identical frozen matter for all controls. Include projection and gradient."""
    reference = None
    for mode in MODES:
        model.update(u, mode)
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            model.update(u, mode)
            f, dx, dy = model.sample('potential')
            durations.append((time.perf_counter()-start)*1000)
        if not all(np.isfinite(v).all() for v in (f, dx, dy)):
            raise FloatingPointError('Nonfinite sampled field')
        if mode == '99/70':
            reference = f
        result = dict(mode=mode, median_ms=float(np.median(durations)),
                      p95_ms=float(np.percentile(durations, 95)),
                      partition_error=float(abs(model.basis.values.sum(axis=-1)-1).max()),
                      peak_slope=float(np.hypot(dx, dy).max()))
        if mode == 'sqrt2':
            result['relative_max_difference_from_99_70'] = float(
                abs(f-reference).max() / max(abs(f).max(), np.finfo(float).tiny))
        print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from sim import resources
    resources.options(parser)
    parser.add_argument('--resolution', type=int, default=19, help='controls per axis')
    parser.add_argument('--samples', type=int, default=81, help='display samples per axis')
    parser.add_argument('--force-method', choices=['sampled', 'direct'],
                        help='default: direct unless --force-samples is supplied')
    parser.add_argument('--force-samples', type=int, help='force samples per axis (defaults to control count)')
    parser.add_argument('--grading', type=float, default=1., help='breakpoint power, 1 for uniform')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--benchmark', type=int, metavar='REPEATS')
    parser.add_argument('--hz', type=float, default=12., help='diagnostic refresh rate')
    parser.add_argument('--gain', type=float, default=.1, help='peak grid displacement / radius')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--mode', choices=MODES, default='sqrt2')
    group.add_argument('--alpha', type=float, help='constant exponent >=1 for the closed display domain')
    parser.add_argument('--experiment', choices=PRESETS,
                        default='coupled')
    parser.add_argument('--lab', action='store_true', help='open the separate field viewer')
    parser.add_argument('--relational-scale', type=float, default=.25)
    parser.add_argument('--period', type=float, default=1/30, help='asynchronous row period')
    parser.add_argument('--features', help='override preset with comma-separated features')
    parser.add_argument('--sensitivity', type=float, default=1.)
    parser.add_argument('--coupling', type=float, default=1.)
    parser.add_argument('--history-window', type=int, metavar='TICKS', help='Retain magnetic interactions')
    parser.add_argument('--history-limit', type=int, metavar='EDGES', help='Resolved history budget')
    parser.add_argument('--emergence', action='store_true', help='Measure shared hyperspace sites')
    parser.add_argument('--matter-coupling', type=float, default=0., help='Matter-mediated relaxation weight')
    parser.add_argument('--beta', type=float, default=.6)
    parser.add_argument('--mutation', type=float, default=.03)
    parser.add_argument('--runs', type=int, help='headless population size per preset')
    parser.add_argument('--compare', nargs='+', choices=PRESETS)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--dt', type=float, default=1/60)
    parser.add_argument('--backend', choices=['auto', 'tree', 'numpy', 'local'])
    parser.add_argument('--flux', type=int)
    args = parser.parse_args()
    if args.matter_coupling and not args.emergence:
        parser.error('--matter-coupling requires --emergence')
    if args.emergence and (args.lab or args.benchmark):
        parser.error('use --emergence with --runs or the interactive simulator')
    if not (args.lab or args.runs or args.benchmark) and args.dt != 1/60:
        parser.error('use --lab or --runs for nonstandard timesteps')
    if args.compare and (not args.runs or args.features):
        parser.error('--compare needs --runs and distinct presets without --features')
    if args.runs is not None and (args.runs < 1 or args.benchmark):
        parser.error('use a positive population size separately from --benchmark')
    if args.steps < 1 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error('steps and dt must be positive')
    if args.alpha is not None and (not math.isfinite(args.alpha) or args.alpha < 1):
        parser.error('display exponent must be finite and at least one')
    if not 0 < args.hz <= 60 or not 0 <= args.gain <= 1:
        parser.error('use 0 < hz <= 60 and 0 <= gain <= 1')
    if args.benchmark is not None and args.benchmark < 1:
        parser.error('benchmark requires positive repeats')
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error('seed must be an unsigned 32-bit integer')
        random.seed(args.seed)
        np.random.seed(args.seed)
    try:
        model = Projection(args.resolution, args.samples, args.grading)
    except ValueError as exc:
        parser.error(str(exc))
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from sim import physics
    from sim.vacuum import BY_FLUX
    if args.flux is not None and args.flux not in BY_FLUX:
        parser.error('flux must be a sampled value from 79432 through 80200 in steps of eight')
    try:
        run = setup(args, args.experiment, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.benchmark:
        default_backend = 'tree' if physics._fastphysics else 'numpy'
        with redirect_stdout(sys.stderr):
            backend = configure_backend(args.backend or (default_backend if args.runs else 'auto'))
    if args.runs:
        population(args, backend)
        return
    state = physics.initialize_state(flux=args.flux)
    if args.benchmark:
        print(json.dumps(dict(seed=args.seed, resolution=args.resolution, samples=args.samples,
                              grading=args.grading, repeats=args.benchmark, bodies=state.entity_count(),
                              snapshot='Big Bang', backend='NumPy, no gravity steps')))
        benchmark(model, state.universes[0], args.benchmark)
    elif args.lab:
        from .diagnostics import view
        run.attach(state)
        view(state, model, args.mode, args.alpha, args.hz, args.gain, run, args.dt)
    else:
        from sim.sim import main as launch
        launch(state, experiment=run)


if __name__ == '__main__':
    main()
