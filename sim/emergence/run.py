"""One independent output per size and seed. Publish only audited blocks."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .controls import periodic, bridge, shuffle
from .measure import growth, diffusion, describe, growth_fit
from .model import Dynamics, initialize, edges, stream, audit

ARMS = {'frozen': 2, 'neutral': 0, 'weak': 0.5, 'strong': 2}
PROFILES = {
    'smoke': ([256, 1024], list(range(13001, 13004)), [0, 10, 50, 100]),
    'pilot': ([512, 2048, 8192], list(range(13101, 13113)), [0, 10, 50, 100, 250, 500]),
}


def atomic(path, content):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(content)
    tmp.replace(path)


def save(path, data):
    atomic(path, json.dumps(data, indent=2, allow_nan=False).encode())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plan(out, profile, resume):
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent
    config = dict(
        profile=profile,
        grid=PROFILES.get(profile),
        arms=ARMS,
        protocol=(root / 'PROTOCOL.md').read_text(),
        code={
            f.name: sha(f.read_bytes())
            for f in sorted(root.glob('*.py'))
            if f.name not in ('analysis.py', '__main__.py')
        },
        python=platform.python_version(),
        numpy=np.__version__,
    )
    path = out / 'plan.json'
    if path.exists() and (not resume or json.loads(path.read_text()) != json.loads(json.dumps(config))):
        raise ValueError('Existing results require --resume with identical plan and runtime')
    save(path, config)
    return sha(path.read_bytes())


def git(*args):
    result = subprocess.run(['git', *args], capture_output=True, text=True)
    return result.stdout.strip() if not result.returncode else 'unavailable'


def read_block(out, n, seed, token):
    data = (out / f'{n}-{seed}.jsonl.gz').read_bytes()
    meta = json.loads((out / f'{n}-{seed}.json').read_text())
    if meta['plan'] != token or meta['sha'] != sha(data) or not meta['complete']:
        raise ValueError('invalid block')
    rows = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    if len(rows) != meta['rows'] or any((r['n'], r['seed']) != (n, seed) for r in rows):
        raise ValueError('incomplete block')
    return rows


def block(args):
    out, n, seed, profile, token = args
    start = time.monotonic()
    initial, tries = initialize(n, seed)
    audit(initial, n)
    original = set(edges(initial.g))
    roots = stream(n, seed, 5).sample(range(n), 32)
    checkpoints = PROFILES[profile][2]
    rows = []
    baseline = growth(initial.g, roots)
    diffusion0 = diffusion(initial.g, roots[:8])

    def record(s, arm, t, counts=None, swaps=None):
        audit(s, n)
        same = s.g == initial.g
        late = t in checkpoints[-2:] or t == 0
        row = dict(
            n=n,
            seed=seed,
            arm=arm,
            sweep=t,
            counts=counts,
            swaps=swaps,
            **describe(s, original, roots, late),
        )
        row['growth'] = baseline if same else growth(s.g, roots)
        if t in (0, checkpoints[-1]):
            row['diffusion'] = diffusion0 if same else diffusion(s.g, roots[:8])
        if late and min(row['regions']) >= n / 4:
            ball = np.array(row['growth']['ball'])
            k = int(np.argmin(abs(ball - min(row['regions']) / 2)))
            row['cut_check'] = growth_fit(ball, n, exclude=[k - 1, k, k + 1])
        rows.append(row)

    record(initial, 'initial', 0)
    arms = dict(ARMS)
    if n == 2048 or profile == 'smoke':
        arms.update(weak_perm=0.5, strong_perm=2)
    for arm, beta in arms.items():
        model = Dynamics(initial, seed, beta, arm == 'frozen')
        for t in checkpoints[1:]:
            while model.sweeps < t:
                model.sweep(arm.endswith('_perm'))
            s = model.snapshot()
            if arm == 'frozen' and s.g != initial.g:
                raise ValueError((n, seed, 'frozen topology changed'))
            record(s, arm, t, model.counts.copy())
        if arm in ('weak', 'strong'):
            for factor, end, attempts, accepted in shuffle(s, seed):
                record(end, f'{arm}_{factor}E', t, swaps=[attempts, accepted])
    data = gzip.compress(
        b''.join(json.dumps(r, allow_nan=False).encode() + b'\n' for r in rows), mtime=0
    )
    atomic(out / f'{n}-{seed}.jsonl.gz', data)
    seconds = time.monotonic() - start
    save(
        out / f'{n}-{seed}.json',
        dict(
            plan=token,
            sha=sha(data),
            complete=True,
            rows=len(rows),
            tries=tries,
            seconds=seconds,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            attempts=n * checkpoints[-1] * len(arms),
        ),
    )
    return n, seed, round(seconds, 2)


def calibration(out):
    results = {}
    for name, factory in [
        ('cycle', lambda: periodic(4096, 1)),
        ('square', lambda: periodic(128, 2)),
        ('cubic', lambda: periodic(64, 3)),
        ('random', lambda: initialize(8192, 12991)[0].g),
        ('bridge', lambda: bridge(8192, 12992)),
    ]:
        g = factory()
        roots = stream(len(g), 12990, 5).sample(range(len(g)), 32)
        profile = growth(g, roots)
        profile['diffusion'] = diffusion(g, roots[:8])
        results[name] = profile
        print(
            name,
            profile['fits']['20'].get('slope'),
            profile['fits']['20']['passes'],
            profile['diffusion']['spectral'],
            flush=True,
        )
    save(out / 'fixtures.json', results)
    for expected, name in enumerate(('cycle', 'square', 'cubic'), 1):
        if abs(results[name]['fits']['20']['slope'] - expected) > 0.25:
            raise ValueError('failed calibration ' + name)


def execute(out, profile, jobs, resume):
    token = plan(out, profile, resume)
    log = out / f'run-{time.time_ns()}.json'
    meta = dict(
        start=time.time(),
        command=sys.orig_argv,
        commit=git('rev-parse', 'HEAD'),
        status=git('status', '--short'),
        platform=platform.platform(),
        jobs=jobs,
        plan=token,
        complete=False,
        skipped=[],
    )
    save(log, meta)
    try:
        if profile == 'calibration':
            calibration(out)
        else:
            sizes, seeds, _ = PROFILES[profile]
            tasks = []
            for n in reversed(sizes):
                for seed in seeds:
                    if resume:
                        try:
                            read_block(out, n, seed, token)
                            meta['skipped'].append([n, seed])
                            continue
                        except (OSError, ValueError, KeyError, EOFError):
                            pass
                    tasks.append((out, n, seed, profile, token))
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                for result in pool.map(block, tasks):
                    print(*result, flush=True)
        meta['complete'] = True
    except BaseException as exc:
        meta['failure'] = repr(exc)
        raise
    finally:
        meta['end'] = time.time()
        save(log, meta)
