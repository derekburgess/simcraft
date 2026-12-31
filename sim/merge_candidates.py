"""Sparse Bernoulli pair visits for low-probability cloud mergers.

A geometric waiting time samples the next successful trial directly. Every
ordered or upper-triangular pair still has its original independent merge
probability. Failed trials cannot change the field, so they need no geometry
check. Pair visits remain in the original order.
"""
import math
import numpy as np

try:
    from sim.fastphysics import nearby_trials
except ImportError:
    nearby_trials = None

from sim.config import (MOLECULAR_CLOUD_MAX_MASS, MOLECULAR_CLOUD_MIN_SIZE,
                        MOLECULAR_CLOUD_START_MASS, MOLECULAR_CLOUD_START_SIZE,
                        MOLECULAR_CLOUD_GROWTH_RATE, PROTOSTAR_THRESHOLD)


def _successful_trials(total, chance):
    if chance <= 0 or total <= 0:
        return
    offset = 0
    if chance >= 1:
        for start in range(0, total, 8192):
            yield np.arange(start, min(start + 8192, total), dtype=np.intp)
        return
    scale = -1.0 / math.log1p(-chance)
    while offset < total:
        expected = (total - offset) * chance
        count = min(8192, max(16, int(expected + 7 * math.sqrt(expected) + 16)))
        jumps = np.random.standard_exponential(count)
        jumps *= scale
        np.minimum(jumps, total, out=jumps)
        hits = np.cumsum(jumps.astype(np.intp) + 1) + offset - 1
        limit = int(np.searchsorted(hits, total))
        if limit:
            yield hits[:limit]
        if limit < count:
            return
        offset = int(hits[-1]) + 1


def merge(clouds, removed, chance, shocked=None, accept=None, *, budget=None, trace=None):
    """Mutate live cloud arrays and mark removed rows, preserving pair scan order."""
    x, y, mass, size = clouds.X, clouds.Y, clouds.M, clouds.SIZE
    vx, vy, elem = clouds.VX, clouds.VY, clouds.ELEM
    n = clouds.n if shocked is None else len(shocked)
    total = n * n if shocked is None else n * (n - 1) // 2
    if trace is not None:
        trace.update(rows=n, domain=total, envelope=float(chance), trials=0, spatial=0,
                     clock=0, live=0, mergers=0, peak_index_bytes=0)
    if total <= 0:
        return
    # A merge can enlarge a small star, so use the largest possible post-merge size.
    max_size = max(float(size.max()), float(MOLECULAR_CLOUD_START_SIZE))
    for hits in _successful_trials(total, chance):
        if nearby_trials is not None and hits.size >= 128:
            src, dst = nearby_trials(hits, x, y, n, max_size, shocked)
            index_bytes = hits.nbytes * 3
        else:
            if shocked is None:
                src, dst = np.divmod(hits, n)
            else:
                k = 2 * n - 1
                src = ((k - np.sqrt(k * k - 8 * hits)) * 0.5).astype(np.intp)
                dst = hits - src * (k - src) // 2 + src + 1
                src, dst = shocked[src], shocked[dst]
            candidate = ((np.abs(x[src] - x[dst]) <= max_size)
                         & (np.abs(y[src] - y[dst]) <= max_size))
            src, dst = src[candidate], dst[candidate]
            index_bytes = hits.nbytes * 3 + candidate.nbytes
        if trace is not None:
            trace['trials'] += hits.size
            trace['peak_index_bytes'] = max(trace['peak_index_bytes'], index_bytes)
            trace['spatial'] += src.size
        if accept is not None and src.size:
            # Thin envelope trials symmetrically using both clocks.
            keep = np.random.random(src.size) < accept(src, dst)
            src, dst = src[keep], dst[keep]
        if trace is not None:
            trace['clock'] += src.size
        for i, j in zip(src.tolist(), dst.tolist()):
            if i == j or removed[i] or removed[j]:
                continue
            if not (mass[i] >= PROTOSTAR_THRESHOLD or mass[j] >= PROTOSTAR_THRESHOLD
                    or abs(int(elem[i]) - int(elem[j])) <= 1):
                continue
            if trace is not None:
                trace['live'] += 1
            if not (x[i] < x[j] + size[j] and x[i] + size[i] > x[j]
                    and y[i] < y[j] + size[j] and y[i] + size[i] > y[j]):
                continue
            survivor, consumed = (j, i) if elem[j] > elem[i] else (i, j)
            if budget:
                from sim.accounting import rows
                before = rows(clouds, [survivor, consumed])
            combined = mass[survivor] + mass[consumed]
            if combined > 0:
                vx[survivor] = (mass[survivor] * vx[survivor]
                                + mass[consumed] * vx[consumed]) / combined
                vy[survivor] = (mass[survivor] * vy[survivor]
                                + mass[consumed] * vy[consumed]) / combined
            mass[survivor] = min(combined, MOLECULAR_CLOUD_MAX_MASS)
            size[survivor] = max(MOLECULAR_CLOUD_MIN_SIZE,
                                 MOLECULAR_CLOUD_START_SIZE - int((mass[survivor]
                                 - MOLECULAR_CLOUD_START_MASS) * MOLECULAR_CLOUD_GROWTH_RATE))
            removed[consumed] = 1
            if clouds._mergers is not None:
                clouds._mergers.append((int(clouds._ids[survivor]), int(clouds._ids[consumed])))
            if trace is not None:
                trace['mergers'] += 1
            if budget:
                name = 'cloud_merge' if shocked is None else 'shock_merge'
                budget.event(name, before, rows(clouds, survivor))
