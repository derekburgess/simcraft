"""Analyze only complete matrices, preserving seed blocks and rejected fits."""

from collections import defaultdict
import csv
import json
from statistics import median

import numpy as np

from .model import stream
from .run import ARMS, PROFILES, read_block, save, sha


def mid(values):
    valid = [v for v in values if v is not None]
    return median(valid) if valid else None


def metrics(row):
    g = row['growth']
    fit = g['fits']['20']
    c = row['counts']
    inside = [x for x in row.get('inside', []) if x]
    return dict(
        path=g['distances'][2],
        B2=g['ball'][2],
        B4=g['ball'][4],
        B6=g['ball'][min(6, g['eccentricity'])],
        fraction=row['fraction'],
        turnover=row['turnover'],
        clustering=row['clustering'],
        region=min(row['regions']) / row['n'],
        exchange=c[2] / c[0] if c and c[0] else None,
        rewire=c[5] / c[3] if c and c[3] else None,
        width=len(fit['r']),
        spectral=row.get('diffusion', {}).get('spectral'),
        **{
            key: fit.get(key) for key in ['slope', 'first', 'last', 'polynomial', 'exponential', 'ratio']
        },
        internal_path=mid(x['distances'][2] for x in inside),
    )


def summarize(group):
    sample = [metrics(x) for x in group]
    summary = {k: mid(r[k] for r in sample) for k in sample[0]}
    summary['blocks'] = len(group)
    summary['spectral_count'] = sum(x['spectral'] is not None for x in sample)
    fits = [x['fits']['20'] for row in group for x in row.get('inside', []) if x]
    cuts = [x['cut_check'] for x in group if 'cut_check' in x]
    for name, items in [('internal', fits), ('cut', cuts)]:
        summary[name] = [sum(x['passes'] for x in items), sum(x['usable'] for x in items), len(items)]
    for k in ('10', '20', '30'):
        eligible = [x for x in group if x['growth']['fits'][k]['usable']]
        summary[k] = dict(
            usable=len(eligible), passed=sum(x['growth']['fits'][k]['passes'] for x in eligible)
        )
    return summary


def screen(groups, arm, sizes, checkpoints):
    results = {}
    times = [0] if arm == 'initial' else checkpoints[-1:] if arm.endswith('E') else checkpoints[-2:]
    for n in sizes:
        profiles = [[r['growth']['fits']['20'] for r in groups[n, arm, t]] for t in times]
        pairs = list(zip(*profiles, strict=True))
        qualifying = [i for i, p in enumerate(pairs) if all(x['passes'] for x in p)]
        results[n] = dict(
            usable=sum(all(x['usable'] for x in p) for p in pairs),
            passed=len(qualifying),
            rejected=[
                row['seed'] for i, row in enumerate(groups[n, arm, times[0]]) if i not in qualifying
            ],
            median_slope=[mid(profile[i]['slope'] for i in qualifying) for profile in profiles],
            span=[
                mid(profile[i]['r'][-1] - profile[i]['r'][0] for i in qualifying) for profile in profiles
            ],
        )
    small, large = [results[n] for n in sizes[-2:]]
    eligible = all(x['passed'] >= 9 for x in (small, large))

    def stable(a, b):
        return abs(b - a) <= 0.2 * a

    passed = (
        eligible
        and all(stable(x['median_slope'][0], x['median_slope'][-1]) for x in (small, large))
        and all(stable(a, b) for a, b in zip(small['median_slope'], large['median_slope']))
        and all(a < b for a, b in zip(small['span'], large['span']))
    )
    return dict(sizes=results, primary_screen=passed)


def paired(left, right, draws):
    assert [r['seed'] for r in left] == [r['seed'] for r in right]
    pairs = [(metrics(a), metrics(b)) for a, b in zip(left, right)]
    data = {}
    for k in pairs[0][0]:
        diff = [a[k] - b[k] for a, b in pairs if a[k] is not None and b[k] is not None]
        if len(diff) == len(left):
            arr = np.asarray(diff)
            data[k] = [float(arr.mean()), *np.percentile(arr[draws].mean(axis=1), [2.5, 97.5]).tolist()]
    return data


def analyze(source, out):
    out.mkdir(parents=True, exist_ok=True)
    plan = (source / 'plan.json').read_bytes()
    profile = json.loads(plan)['profile']
    sizes, seeds, times = PROFILES[profile]
    groups = defaultdict(list)
    for n in sizes:
        for seed in seeds:
            for row in read_block(source, n, seed, sha(plan)):
                groups[n, row['arm'], row['sweep']].append(row)
    with (out / 'per_seed.csv').open('w', newline='') as f:
        writer = None
        for key, rows in sorted(groups.items()):
            if [x['seed'] for x in rows] != seeds:
                raise ValueError(('missing seed', key))
            for r in rows:
                fit = r['growth']['fits']['20']
                row = dict(
                    n=r['n'],
                    arm=r['arm'],
                    sweep=r['sweep'],
                    seed=r['seed'],
                    radii=fit['r'],
                    usable=fit['usable'],
                    passes=fit['passes'],
                    **metrics(r),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    save(
        out / 'summary.json',
        {f'{n}/{arm}/{t}': summarize(group) for (n, arm, t), group in sorted(groups.items())},
    )
    arms = ['initial', *ARMS, 'weak_5E', 'weak_10E', 'strong_5E', 'strong_10E']
    if profile == 'pilot':
        save(out / 'screen.json', {a: screen(groups, a, sizes, times) for a in arms})
    comparisons = {}
    t = times[-1]
    for n in sizes:
        rng = stream(n, seeds[0], 8)
        draws = np.array([rng.choices(range(len(seeds)), k=len(seeds)) for _ in range(2000)])
        for a in ('weak', 'strong'):
            for b in ('neutral', 'initial', 'frozen', a + '_5E', a + '_10E', a + '_perm'):
                key = n, b, 0 if b == 'initial' else t
                if key in groups:
                    comparisons[f'{n}/{a}-{b}'] = paired(groups[n, a, t], groups[key], draws)
    save(out / 'paired.json', comparisons)
    plots(out, groups, sizes, times, profile)


def plots(out, groups, sizes, times, profile):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), layout='constrained')
    n, t = sizes[-1], times[-1]
    labels = {
        'initial': 'Initial',
        'frozen': 'Frozen',
        'neutral': 'Neutral',
        'weak': 'β = 0.5',
        'strong': 'β = 2',
        'weak_10E': 'β = 0.5 shuffled',
        'strong_10E': 'β = 2 shuffled',
    }
    for i, (a, label) in enumerate(labels.items()):
        color = f'C{i}'
        end = 0 if a == 'initial' else t
        rows = groups[n, a, end]
        length = max(len(r['growth']['ball']) for r in rows)
        balls = np.array(
            [
                np.pad(r['growth']['ball'], (0, length - len(r['growth']['ball'])), mode='edge')
                for r in rows
            ]
        )
        r = np.arange(1, length)
        mean = balls.mean(axis=0)[1:]
        for ax in axes[0, :2]:
            ax.plot(r, mean, color=color, label=label, ls='--' if a.endswith('E') else '-')
        slopes = np.diff(np.log(mean)) / np.diff(np.log(r))
        axes[0, 2].plot(np.sqrt(r[1:] * r[:-1]), slopes, color=color)
        steps = rows[0]['diffusion']['steps']
        axes[1, 0].plot(
            steps, np.mean([x['diffusion']['probability'] for x in rows], axis=0), color=color
        )
        axes[1, 1].plot(
            sizes,
            [mid(x['growth']['distances'][2] for x in groups[m, a, end]) for m in sizes],
            color=color,
            marker='o',
        )
        counts = [sum(x['growth']['fits']['20']['usable'] for x in groups[m, a, end]) for m in sizes]
        axes[1, 2].plot(sizes, counts, color=color, marker='o')
        if a in ARMS:
            for ax, k in zip(axes[2], ('fraction', 'exchange', 'rewire')):
                xs = times if k == 'fraction' else times[1:]
                ax.plot(
                    xs,
                    [mid(metrics(x)[k] for x in groups[n, a if u else 'initial', u]) for u in xs],
                    marker='o',
                    color=color,
                )
    for ax in axes[0, :2]:
        ax.axhline(0.2 * n, ls=':', color='gray')
        ax.set_yscale('log')
    axes[0, 0].set_xscale('log')
    axes[1, 0].loglog()
    axes[1, 0].axhline(5 / n, ls=':', color='gray')
    for ax in axes[1, 1:]:
        ax.set_xscale('log', base=2)
        ax.set_xticks(sizes, labels=sizes)
    axes[1, 2].set_ylim(-0.4, len(rows) + 0.4)
    for ax, title, xlabel in zip(
        axes.flat,
        [
            'Mean ball · log–log',
            'Mean ball · semilog',
            'Adjacent log slopes · full profile',
            'Lazy return probability',
            'Median shortest path',
            'Usable windows · others unresolved',
            'Mismatch fraction',
            'Exchange acceptance',
            'Rewire acceptance',
        ],
        ['Hops'] * 3 + ['Walk steps', 'Nodes', 'Nodes'] + ['Sweeps'] * 3,
    ):
        ax.set(title=title, xlabel=xlabel)
        ax.grid(alpha=0.2)
    fig.suptitle(
        f'EMG-001  /  {profile}  ·  {n:,} nodes unless varying  ·  endpoints after {t} sweeps\n'
        'Dotted lines mark fit cutoffs. Curves include saturation. Acceptance is cumulative.',
        fontsize=14,
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=7)
    fig.savefig(out / 'diagnostics.png', dpi=145)
    plt.close(fig)

    if profile == 'pilot':
        # Nearly overlapping raw curves can hide the size of paired differences.
        paired_data = json.loads((out / 'paired.json').read_text())
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout='constrained')
        for ax, metric, title in zip(
            axes,
            ['fraction', 'B6', 'spectral'],
            ['Unlike-edge fraction', 'Nodes within six hops', 'Diffusion slope × −2'],
        ):
            ax.axvline(0, color='#67778a', lw=1, ls=':')
            for i, (a, label, color) in enumerate(
                [('weak', 'β = 0.5', '#007277'), ('strong', 'β = 2', '#ad4427')]
            ):
                for j, size in enumerate(sizes):
                    value, lo, hi = paired_data[f'{size}/{a}-neutral'][metric]
                    ax.errorbar(
                        value,
                        j + 0.16 - i * 0.32,
                        xerr=[[value - lo], [hi - value]],
                        color=color,
                        fmt='o',
                        capsize=3,
                        label=label if j == 0 else None,
                    )
            ax.set_yticks(range(3), labels=[f'{x:,}' for x in sizes])
            ax.set_title(title, fontsize=11)
            ax.grid(axis='x', alpha=0.2)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Nodes')
        fig.suptitle(
            'Coupled minus neutral after 500 sweeps  ·  paired means and 95% bootstrap intervals'
        )
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.savefig(out / 'differences.png', dpi=145)
        plt.close(fig)
