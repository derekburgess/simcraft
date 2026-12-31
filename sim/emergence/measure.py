"""Read-only diagnostics on frozen adjacency. No geometry enters the dynamics."""

import numpy as np

from .model import reachable, edges

STEPS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]


def line(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def predictive(x, y):
    errors = []
    for fold in (0, 1):
        train = np.arange(len(x)) % 2 == fold
        m, b = line(x[train], y[train])
        errors.extend(y[~train] - (m * x[~train] + b))
    return float(np.sqrt(np.mean(np.square(errors))))


def growth_fit(ball, n, cutoff=0.20, exclude=()):
    r = np.arange(len(ball))
    r = r[(r >= 2) & (ball >= 10) & (ball <= cutoff * n) & ~np.isin(r, exclude)]
    result = dict(r=r.tolist(), usable=False, passes=False)
    if len(r) < 5 or r[-1] < 3 * r[0]:
        return result
    x, y = np.log(r), np.log(ball[r])
    slope = line(x, y)[0]
    local = np.diff(y) / np.diff(x)
    half = (len(r) + 1) // 2
    first, last = line(x[:half], y[:half])[0], line(x[-half:], y[-half:])[0]
    poly, expo = predictive(x, y), predictive(r, y)
    result.update(
        usable=True,
        slope=slope,
        first=first,
        last=last,
        local=local.tolist(),
        median=float(np.median(local)),
        sd=float(np.std(local)),
        polynomial=poly,
        exponential=expo,
        ratio=poly / expo if expo else None,
        passes=poly < expo and poly <= 0.8 * expo and abs(first - last) <= 0.25 * slope,
    )
    return result


def distances(g, root):
    dist = [-1] * len(g)
    dist[root] = 0
    queue = [root]
    for a in queue:
        level = dist[a] + 1
        for b in g[a]:
            if dist[b] == -1:
                dist[b] = level
                queue.append(b)
    if len(queue) != len(g):
        raise ValueError('disconnected graph')
    return dist


def growth(g, roots):
    n = len(g)
    hist = [np.bincount(distances(g, a)) for a in roots]
    shells = np.zeros((len(roots), max(map(len, hist))), dtype=int)
    for i, h in enumerate(hist):
        shells[i, : len(h)] = h
    balls = shells.cumsum(axis=1)
    mean = balls.mean(axis=0)
    cumulative = shells.sum(axis=0).cumsum() - len(roots)
    quantiles = np.searchsorted(cumulative, np.array([0.1, 0.25, 0.5, 0.75, 0.9]) * cumulative[-1])
    return dict(
        roots=roots,
        shells=shells.tolist(),
        ball=mean.tolist(),
        median=np.median(balls, axis=0).tolist(),
        sd=balls.std(axis=0).tolist(),
        eccentricity=len(mean) - 1,
        distances=quantiles.tolist(),
        fits={str(k): growth_fit(mean, n, k / 100) for k in (10, 20, 30)},
    )


def diffusion(g, roots):
    # On regular graphs the lazy matrix is symmetric, so P_ii(2t)=||P^t e_i||².
    adj = np.asarray(g, dtype=np.intp)
    if adj.ndim != 2 or len(reachable(g)) != len(g):
        raise ValueError('need connected regular graph')
    p = np.zeros((len(g), len(roots)))
    p[roots, np.arange(len(roots))] = 1
    values = {}
    buf = np.empty_like(p)
    for t in range(1, 129):
        nxt = p * 0.5
        for col in adj.T:
            np.take(p, col, axis=0, out=buf, mode='clip')
            nxt += buf * (0.5 / adj.shape[1])
        p = nxt
        if t in (1, 3):
            values[t] = p[roots, np.arange(len(roots))]
        if 2 * t in STEPS:
            values[2 * t] = np.einsum('ij,ij->j', p, p)
    per_root = np.array([values[t] for t in STEPS])
    mean = per_root.mean(axis=1)
    steps = np.array(STEPS)
    keep = (steps >= 4) & (mean >= 5 / len(g))
    s = steps[keep]
    usable = len(s) >= 5 and s[-1] >= 4 * s[0]
    return dict(
        steps=STEPS,
        roots=roots,
        probability=mean.tolist(),
        sd=per_root.std(axis=1).tolist(),
        eligible=s.tolist(),
        spectral=-2 * line(np.log(s), np.log(mean[keep]))[0] if usable else None,
    )


def regions(snapshot):
    g, q = snapshot.g, snapshot.q
    same = [[b for b in row if q[b] == q[a]] for a, row in enumerate(g)]
    largest = [[], []]
    seen = set()
    for a in range(len(g)):
        if a not in seen:
            nodes = reachable(same, a)
            seen.update(nodes)
            if len(nodes) > len(largest[q[a]]):
                largest[q[a]] = nodes
    return same, largest


def describe(s, initial, roots, secondary=False):
    g = s.g
    same, largest = regions(s)
    links = edges(g)
    triangles = sum(c in g[b] for a, b in links for c in g[a]) // 3
    stats = dict(
        components=1,
        degrees={'4': len(g)},
        mismatch=s.h,
        fraction=s.h / len(links),
        turnover=1 - len(initial.intersection(links)) / len(links),
        triangles=triangles,
        clustering=triangles / (2 * len(g)),
        regions=list(map(len, largest)),
    )
    if secondary:
        stats['inside'] = []
        for nodes in largest:
            idx = {a: i for i, a in enumerate(nodes)}
            sample = [idx[a] for a in roots if a in idx]
            sub = [[idx[b] for b in same[a]] for a in nodes]
            stats['inside'].append(growth(sub, sample) if sample else None)
    return stats
