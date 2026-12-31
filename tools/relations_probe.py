"""One isolated process per measurement. Run with PYTHONPATH pointing at the checkout."""

import argparse
import json
import random
import resource
import time

import numpy as np

from sim import physics, resources, config
from sim.accounting import Ledger
from sim.hyperspace.evolution import Experiment
from sim.hyperspace.experiments import configure_backend
from tools.shock_probe import replay_signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("weight", type=float)
    parser.add_argument("ticks", type=int)
    parser.add_argument("--history-window", type=int)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    configure_backend("tree")
    random.seed(args.seed)
    np.random.seed(args.seed)
    state = physics.initialize_state()
    options = dict(history_window=args.history_window) if args.history_window else {}
    policy = (
        resources.Policy()
        if args.legacy
        else resources.Policy("resolved", 16000, 32000, 8, 128)
    )
    ledger = Ledger(strict=True)
    run = Experiment(
        "coupled",
        policy=policy,
        accounting=ledger,
        seed=args.seed,
        emergence=True,
        matter_coupling=args.weight,
        **options
    )
    run.attach(state)
    ticker = []
    worst = 0
    started = time.perf_counter()
    for _ in range(args.ticks):
        try:
            run.step(state, ticker, 1 / 60)
        except resources.CapacityStop:
            break
        worst = max(worst, abs(ledger._latest["global_balance"]["residual"]["mass"]))
    seconds = time.perf_counter() - started
    report = run.summary()
    history = (
        run.history.report(state.universes, run.ticks) if args.history_window else None
    )
    print(
        json.dumps(
            dict(
                seed=args.seed,
                weight=args.weight,
                requested=args.ticks,
                committed=run.ticks,
                status="incomplete" if run.stop_reason else "complete",
                stop=run.stop_reason,
                capacity=report.get("capacity"),
                mode=policy.mode,
                physics_ms=1000 * seconds / run.ticks if run.ticks else None,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                totals=report["totals"],
                stars=sum(int(u.clouds.IS_STAR.sum()) for u in state.universes),
                mass=state.total_mass(),
                elements=sum(
                    (
                        np.bincount(
                            u.clouds.ELEM, minlength=len(config.ELEMENT_SYMBOLS)
                        )
                        for u in state.universes
                    ),
                    np.zeros(len(config.ELEMENT_SYMBOLS), dtype=int),
                ).tolist(),
                max_residual=worst,
                history=history,
                signature=replay_signature(state, ticker),
            )
        )
    )


if __name__ == "__main__":
    main()
