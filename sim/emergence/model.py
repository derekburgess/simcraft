"""Bounded local updates. Neighbor slot order is part of the replay state."""

from dataclasses import dataclass
from math import exp
from random import Random

from numpy.random import SeedSequence


def stream(n, seed, key):
    return Random(
        int.from_bytes(SeedSequence([n, seed, key]).generate_state(4).astype('<u4').tobytes(), 'little')
    )


def edges(g):
    return [(a, b) for a, row in enumerate(g) for b in row if a < b]


def reachable(g, start=0):
    queue = [start]
    seen = {start}
    for a in queue:
        for b in g[a]:
            if b not in seen:
                queue.append(b)
                seen.add(b)
    return queue


def mismatch(g, q):
    return sum(q[a] ^ q[b] for a, b in edges(g))


@dataclass(frozen=True)
class Snapshot:
    g: tuple
    q: tuple
    h: int


def initialize(n, seed):
    if n < 6 or n % 2:
        raise ValueError('Need even N >= 6')
    rng = stream(n, seed, 0)
    order = list(range(n))
    rng.shuffle(order)
    first = [[] for _ in order]
    for i, a in enumerate(order):
        first[a] = [order[i - 1], order[(i + 1) % n]]
    for tries in range(1, 10001):
        rng.shuffle(order)
        if all(order[i - 1] not in first[a] for i, a in enumerate(order)):
            for i, a in enumerate(order):
                first[a].extend([order[i - 1], order[(i + 1) % n]])
            q = [0, 1] * (n // 2)
            stream(n, seed, 1).shuffle(q)
            return Snapshot(tuple(map(tuple, first)), tuple(q), mismatch(first, q)), tries
    raise RuntimeError((n, seed, 'no disjoint second cycle after 10000 tries'))


def audit(s, n):
    g, q = s.g, s.q
    if not (
        len(g) == len(q) == n
        and all(x in (0, 1) for x in q)
        and sum(q) == n // 2
        and all(
            len(set(row)) == len(row) == 4
            and a not in row
            and all(0 <= b < n and a in g[b] for b in row)
            for a, row in enumerate(g)
        )
        and len(edges(g)) == 2 * n
        and len(reachable(g)) == n
        and mismatch(g, q) == s.h
    ):
        raise ValueError('graph, excitation or incremental mismatch invariant failed')


def switch(g, a, b, c, d):
    for u, old, new in ((a, b, c), (b, a, d), (c, d, a), (d, c, b)):
        g[u][g[u].index(old)] = new


def onward(row, previous, rng):
    # Map three equally likely slots to the three allowed neighbors.
    x = row[rng.randrange(3)]
    return row[3] if x == previous else x


class Dynamics:
    def __init__(self, snapshot, seed, beta, frozen=False):
        self.n = len(snapshot.g)
        self.seed, self.beta, self.frozen = seed, beta, frozen
        self.g = list(map(list, snapshot.g))
        self.q, self.h = list(snapshot.q), snapshot.h
        self.rng = stream(self.n, seed, 2)
        self.accept = stream(self.n, seed, 3)
        self.schedule = stream(self.n, seed, 4)
        self.counts = [0] * 6  # proposals, valid changes, accepted for exchange then rewire
        self.last = None
        self.sweeps = 0

    def snapshot(self):
        s = Snapshot(tuple(map(tuple, self.g)), tuple(self.q), self.h)
        try:
            audit(s, self.n)
        except ValueError as exc:
            raise ValueError((self.n, self.seed, self.sweeps, self.last)) from exc
        return s

    def apply(self, walk, uniform):
        """Apply a proposed edge or nonbacktracking walk drawn from the live graph."""
        self.last = walk, uniform
        g, q, counts = self.g, self.q, self.counts
        if len(walk) == 2:
            a, b = walk
            counts[0] += 1
            if q[a] == q[b]:
                return False
            # The shared edge remains unlike. Each other incident edge flips.
            delta = (sum(q[x] for x in g[b]) - sum(q[x] for x in g[a])) * (2 - 4 * q[a]) + 2
            offset = 0
        else:
            a, b, c, d = walk
            counts[3] += 1
            if self.frozen or a == d or c in g[a] or d in g[b]:
                return False
            delta = (q[a] ^ q[c]) + (q[b] ^ q[d]) - (q[a] ^ q[b]) - (q[c] ^ q[d])
            offset = 3
        counts[offset + 1] += 1
        if delta > 0 and uniform >= exp(-self.beta * delta):
            return False
        if offset:
            switch(g, a, b, c, d)
        else:
            q[a], q[b] = q[b], q[a]
        self.h += delta
        counts[offset + 2] += 1
        return True

    def attempt(self, a):
        rng, g = self.rng, self.g
        rewire = rng.getrandbits(1)
        b = g[a][rng.getrandbits(2)]
        if rewire:
            c = onward(g[b], a, rng)
            d = onward(g[c], b, rng)
            return self.apply((a, b, c, d), self.accept.random())
        return self.apply((a, b), self.accept.random())

    def sweep(self, shuffled=False):
        if shuffled:
            order = list(range(self.n))
            self.schedule.shuffle(order)
            for a in order:
                self.attempt(a)
        else:
            for _ in range(self.n):
                self.attempt(self.rng.randrange(self.n))
        self.sweeps += 1
