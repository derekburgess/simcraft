"""Streaming, matched-seed population trials. One JSON record per run."""
import json
import random
from time import perf_counter

import numpy as np

from sim.resources import CapacityStop, policy_from
from .evolution import Experiment, Parameters


def configure_backend(name):
    from sim import gravity
    if name == 'auto':
        if gravity.GPU_GRAVITY_ENABLED and gravity._init_gpu():
            return 'taichi'
        name = 'tree' if gravity._fastphysics is not None else 'numpy'
    gravity.GPU_GRAVITY_ENABLED = False
    gravity.BARNES_HUT_ENABLED = name != 'local'
    if name == 'numpy':
        gravity._fastphysics = None
    if name == 'tree' and gravity._fastphysics is None:
        raise RuntimeError("Barnes-Hut requires the compiled extension")
    return name


def setup(args, preset, seed):
    return Experiment(preset, policy=policy_from(args), flags=args.features.split(',') if args.features else None,
                      n=args.resolution, grading=args.grading, mode=args.mode, seed=seed,
                      parameters=Parameters(alpha=args.alpha if args.alpha is not None else 2**.5,
                                            sensitivity=args.sensitivity, gravity=args.coupling,
                                            beta=args.beta, relational_scale=args.relational_scale),
                      force_method=args.force_method, force_samples=args.force_samples,
                      sigma=args.mutation, period=args.period, emergence=args.emergence,
                      matter_coupling=args.matter_coupling, history_window=args.history_window,
                      history_limit=args.history_limit)


def distribution(u):
    """Participation dimension of the 2-D mass covariance, between one and two."""
    from .geometry import matter
    x, y, mass = matter(u)
    if len(mass) < 2 or mass.sum() <= 0:
        return 0.
    xy = np.array([x, y])
    xy -= np.average(xy, axis=1, weights=mass)[:, None]
    cov = (xy*mass) @ xy.T / mass.sum()
    norm = (cov**2).sum()
    return float(cov.trace()**2 / norm) if norm else 0.


def population(args, backend):
    from sim import physics
    first = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    for trial in range(args.runs):
        seed = (first + trial) % 2**32
        for preset in args.compare or [args.experiment]:
            random.seed(seed)
            np.random.seed(seed)
            state = physics.initialize_state(flux=args.flux)
            root = state.universes[0]
            run = setup(args, preset, seed)
            run.attach(state)
            data = dict(seed=seed, preset=preset, flags=sorted(run.flags), backend=backend,
                        force_method=run.force.method, coupling=run.parameters.gravity,
                        force_samples=(run.force.samples or run.n) if run.force.method == 'sampled' else None,
                        dt=args.dt, steps=args.steps, resolution=args.resolution,
                        mode=args.mode, grading=args.grading, mutation=args.mutation, period=args.period,
                        initial_flux=root.vacuum.well.flux, initial_bodies=state.entity_count(),
                        initial_mass=state.total_mass(), divergence=None)
            if run.emergence:
                from .relations import measure
                data.update(matter_coupling=run.matter_coupling,
                            neighborhoods=[dict(tick=0, worlds=[measure(u) for u in state.universes])])
            ticker = []
            start = perf_counter()
            try:
                with np.errstate(invalid='raise', over='raise', divide='raise'):
                    for _ in range(args.steps):
                        if not state.universes:
                            break
                        run.step(state, ticker, args.dt)
                        if run.emergence and run.ticks % 60 == 0:
                            data['neighborhoods'].append(dict(tick=run.ticks, worlds=[measure(u) for u in state.universes]))
                    data.update(stars=sum(int(u.clouds.IS_STAR.sum()) for u in state.universes),
                                dimensions=[distribution(u) for u in state.universes],
                                clustering=[float(u.timeline.model.density.std()) for u in state.universes])
            except CapacityStop:
                pass
            except (FloatingPointError, OverflowError) as exc:
                data['divergence'] = str(exc)
            if run.emergence and not data['divergence'] and data['neighborhoods'][-1]['tick'] != run.ticks:
                data['neighborhoods'].append(dict(tick=run.ticks, worlds=[measure(u) for u in state.universes]))
            if run.history is not None:
                data['history'] = run.history.report(state.universes, run.ticks)
            data['resources'] = run.summary()
            data['final_mass'] = state.total_mass()
            data['completed_ticks'] = run.ticks
            if not run.stop_reason:
                data['resources']['status'] = ('diverged' if data['divergence'] else
                                               'complete' if run.ticks == args.steps else 'extinct')
            data['status'] = data['resources']['status']
            exposure = sum(r['elapsed'] for r in run.records)
            holes = sum(len(r['holes']) for r in run.records)
            data.update(seconds=perf_counter()-start, elapsed=run.elapsed, universes=run.records,
                        hole_rate=holes/exposure if exposure else 0.)
            print(json.dumps(data, allow_nan=False), flush=True)
