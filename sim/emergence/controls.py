"""Fixtures and endpoint randomization, separate from the model."""

from .model import initialize, edges, reachable, switch, Snapshot, mismatch, audit, stream


def periodic(side, dimension):
    g = []
    for a in range(side**dimension):
        row = []
        for axis in range(dimension):
            stride = side**axis
            x = a // stride % side
            row.extend(a + stride * ((x + step) % side - x) for step in (-1, 1))
        g.append(row)
    return g


def bridge(n, seed):
    half = n // 2
    left = initialize(half, seed)[0].g
    right = initialize(half, seed + 1)[0].g
    g = list(map(list, left)) + [[x + half for x in row] for row in right]
    switch(g, 0, g[0][0], half, g[half][0])
    return g


def shuffle(s, seed):
    """Certify batches using the untouched spanning subgraph; split if inconclusive."""
    g = list(map(list, s.g))
    n = len(g)
    rng = stream(n, seed, 6)
    links = edges(g)
    m = len(links)
    attempts = accepted = 0

    def batch(draws):
        nonlocal attempts, accepted
        touched = {k for i, j, _, _ in draws for k in (i, j)}
        for k in touched:
            a, b = links[k]
            g[a].remove(b)
            g[b].remove(a)
        safe = len(reachable(g)) == n
        for k in touched:
            a, b = links[k]
            g[a].append(b)
            g[b].append(a)
        if not safe and len(draws) > 1:
            mid = len(draws) // 2
            batch(draws[:mid])
            batch(draws[mid:])
            return
        for i, j, x, y in draws:
            attempts += 1
            a, b = links[i]
            c, d = links[j]
            if x:
                a, b = b, a
            if y:
                c, d = d, c
            if len({a, b, c, d}) < 4 or c in g[a] or d in g[b]:
                continue
            switch(g, a, b, c, d)
            if not safe and len(reachable(g)) != n:
                switch(g, a, c, b, d)
                continue
            links[i], links[j] = (a, c), (b, d)
            accepted += 1

    for factor in (5, 10):
        while accepted < factor * m:
            size = min(max(1, n // 24), factor * m - accepted)
            batch(
                [
                    (rng.randrange(m), rng.randrange(m), rng.getrandbits(1), rng.getrandbits(1))
                    for _ in range(size)
                ]
            )
            if attempts > 100 * m:
                raise RuntimeError((seed, n, 'shuffle stalled', attempts, accepted))
        result = Snapshot(tuple(map(tuple, g)), s.q, mismatch(g, s.q))
        audit(result, n)
        yield factor, result, attempts, accepted
