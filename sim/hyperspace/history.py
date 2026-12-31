"""Opt-in, transactional history of magnetic kicks. No dynamics reads edges."""

from typing import NamedTuple

from sim.resources import CapacityStop, world_id
from .relations import MatterGraph
from .geometry import compact_bodies


class Encounter(NamedTuple):
    first: int
    last: int
    count: int
    kind: str = "magnetic_kick"


class History:
    @classmethod
    def configure(cls, mode, window, limit):
        if window is None and limit is None:
            return None
        if mode == "compact":
            raise ValueError("Compact reductions cannot preserve history identities")
        if type(window) is not int or window < 1:
            raise ValueError("Expected a positive history window in ticks")
        if limit is not None and (
            mode != "resolved" or type(limit) is not int or limit < 1
        ):
            raise ValueError(
                "An edge limit requires resolved mode and a positive integer"
            )
        return cls(window, limit)

    def __init__(self, window, limit):
        self.window, self.limit = window, limit
        self.generation = 0

    def reset(self):
        self.generation += 1
        self.edges = {}
        self.pending = {}
        self.settled = {}
        self.ancestry = {}
        self.peak = self.expired = self.retired = self.merges = 0

    def begin(self, worlds):
        for u in worlds:
            u.clouds._mergers = []

    def clear_pending(self, worlds):
        self.pending.clear()
        self.settled.clear()
        for u in worlds:
            u.clouds._mergers = None

    def kicks(self, world, magnetar, clouds):
        # Canonical pair order: compact ID, cloud ID. Once per pair per tick.
        self.pending.setdefault(world, set()).update((magnetar, int(c)) for c in clouds)

    def pair(self, generation, world, magnetar, cloud):
        if generation == self.generation:
            return self.edges.get(world, {}).get((magnetar, cloud))

    def prepare(self, worlds, tick):
        result, ancestry = {}, {}
        expired = retired = count = 0
        for u in worlds:
            w = world_id(u)
            if u.clouds._mergers:
                ancestry[w] = tuple(u.clouds._mergers)
            old, hits = self.edges.get(w, {}), self.pending.get(w, set())
            # Settlement replaces the object but continues the same stellar life.
            # Re-key the draft only. Newly formed merger products get no alias.
            if self.settled:
                old = {(self.settled.get(b, b), c): e for (b, c), e in old.items()}
                hits = {(self.settled.get(b, b), c) for b, c in hits}
            live = result[w] = {}
            if not old and not hits:
                continue
            bodies = {b.id for b in compact_bodies(u)}
            clouds = set(u.clouds._ids[: u.clouds.n].tolist())
            retired += len({b for b, c in old} - bodies) + len(
                {c for b, c in old} - clouds
            )
            for key, edge in old.items():
                if key[0] not in bodies or key[1] not in clouds:
                    continue
                if tick - edge.last >= self.window and key not in hits:
                    expired += 1
                else:
                    live[key] = edge
            for key in hits:
                if key[0] in bodies and key[1] in clouds:
                    prev = live.get(key)
                    live[key] = Encounter(
                        prev.first if prev else tick,
                        tick,
                        prev.count + 1 if prev else 1,
                    )
            count += len(live)
            if self.limit is not None and count > self.limit:
                raise CapacityStop(
                    "History capacity exhausted", "history", count, self.limit, w
                )
        for w in self.edges.keys() - result.keys():
            retired += sum(len({key[i] for key in self.edges[w]}) for i in (0, 1))
        return result, ancestry, expired, retired, count

    def commit(self, draft):
        self.edges, self.ancestry, expired, retired, count = draft
        self.expired += expired
        self.retired += retired
        self.peak = max(self.peak, count)
        self.merges += sum(map(len, self.ancestry.values()))

    def report(self, worlds, tick):
        rows = []
        for u in worlds:
            edges = self.edges.get(world_id(u), {})
            detached = age = active = 0
            if edges:
                g = MatterGraph(u)
                indices = {
                    int(key): i for i, key in enumerate(u.clouds._ids[: u.clouds.n])
                }
                sites = {
                    b.id: set(g.sites[g.weights[:, i] > 0, i])
                    for i, b in enumerate(compact_bodies(u), u.clouds.n)
                }
                for (body, cloud), e in edges.items():
                    i = indices[cloud]
                    detached += sites[body].isdisjoint(g.sites[g.weights[:, i] > 0, i])
                    age = max(age, tick - e.first)
                    active += e.last == tick
            rows.append(
                dict(
                    world=world_id(u),
                    retained=len(edges),
                    active=active,
                    without_overlap=detached,
                    oldest_ticks=age,
                )
            )
        return dict(
            window=self.window,
            limit=self.limit,
            generation=self.generation,
            expired=self.expired,
            retired_endpoints=self.retired,
            peak_edges=self.peak,
            mergers=self.merges,
            worlds=rows,
        )
