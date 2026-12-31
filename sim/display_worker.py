"""Optional single owner for interactive physics. No SDL calls run in this process."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, shared_memory
from io import BytesIO
import math
import pickle
import random
from time import perf_counter

import numpy as np

from sim import config as cfg, entities, physics, resources


def advance(state, ticker, year, empty):
    """One committed tick and its display clocks, shared with the inline loop."""
    from sim.hyperspace.overlay import Overlay

    dt = 1 / cfg.PHYSICS_HZ
    state.experiment.step(state, ticker, dt)
    rate = min(cfg.MAX_YEAR_RATE, math.log(10) / cfg.COSMIC_DECADE_SECONDS * (year + 1000.0))
    year += dt * rate
    Overlay.advance_years(state, rate)
    empty = empty + dt if not state.entity_count() or state.total_mass() <= 0 else 0.0
    reason = None
    if year >= cfg.MAX_SIMULATION_YEARS:
        reason = ("Age limit reset", b'age-limit-reset')
    elif state.mean_metallicity() >= cfg.MAX_SIMULATION_METALLICITY:
        reason = ("Metallicity limit reset", b'metallicity-limit-reset')
    elif empty >= cfg.HEAT_DEATH_LINGER_DURATION:
        reason = ("Reset", b'heat-death-reset')
    return year, empty, reason


# Only one transfer can be pending. The UI deserializes into its own
# arrays before returning this slot. Larger payloads use the pipe instead.
SLOT_BYTES = 12 * 1024 * 1024


def _field(columns, next_id=None, staging=None):
    c = physics.CloudField(len(columns['mass']))
    c.n = c.cap
    c.staging = staging
    c._next = next_id if next_id is not None else c.n
    if next_id is None:
        c._ids[:] = np.arange(1, c.n+1)
    for key, value in columns.items():
        setattr(c, key, value)
    return c


def _live_columns(c):
    return _field, (
        {
            k: getattr(c, k)[: c.n]
            for k in c.__slots__
            if k not in ('sprites', 'sprite_keys', 'n', 'staging', 'cap', '_next', '_mergers')
        }, c._next, c.staging,
    )


def snapshot(state, ticker):
    stream = BytesIO()
    writer = pickle.Pickler(stream, protocol=5)
    writer.dispatch_table = {physics.CloudField: _live_columns}
    writer.dump((state, ticker))
    return stream.getvalue()


def _offset_keys(c):
    offsets = c.offsets[: c.n]
    width = int(np.prod(offsets.shape[1:]))
    flat = offsets.reshape(c.n, width)
    return flat.view(np.dtype((np.void, width * offsets.itemsize))).ravel().tolist()


def reuse_sprites(previous, state):
    """The visual offsets travel with rows, even across sorting or streaming.
    A match only reuses the sprite if draw_clouds also matches the visual key.
    """
    cached = {}
    for u in previous.universes:
        c = u.clouds
        for i, key in enumerate(_offset_keys(c)):
            if c.sprites[i] is not None:
                cached[key] = c, i
    for u in state.universes:
        c = u.clouds
        for i, key in enumerate(_offset_keys(c)):
            if key in cached:
                old, j = cached[key]
                c.sprites[i] = old.sprites[j]
                c.sprite_keys[i] = old.sprite_keys[j]


class Owner:
    def __init__(self, state):
        self.state = state
        self.ticker = []
        self.year = self.empty = 0.0

    def execute(self, generation, reset, ticks):
        from sim.sim import ticks_within_frame

        run = self.state.experiment
        if reset:
            self.state = physics.initialize_state()
            run.attach(self.state)
            self.year = self.empty = 0.0
            self.ticker.clear()
        started = perf_counter()
        count = 0
        reason = None
        for _ in ticks_within_frame(ticks):
            try:
                self.year, self.empty, reason = advance(self.state, self.ticker, self.year, self.empty)
            except resources.CapacityStop:
                break
            count += 1
            if reason:
                break
        committed = perf_counter()
        # Freeze before handing ownership to the transport. The UI never
        # writes a sprite cache or an entropy draw back to the live field.
        data = snapshot(self.state, self.ticker)
        return (
            generation,
            count,
            committed - started,
            committed,
            self.year,
            reason,
            physics.gravity.backend_name(),
            data,
        )


def _initialize(data, rng, numpy_rng, next_id, gpu, slot):
    global _owner, _slot
    _slot = shared_memory.SharedMemory(name=slot) if slot else None
    random.setstate(rng)
    np.random.set_state(numpy_rng)
    entities.entity_id_counter = next_id
    physics.gravity.GPU_GRAVITY_ENABLED = gpu
    _owner = Owner(pickle.loads(data))


def _execute(*command):
    *header, data = _owner.execute(*command)
    if _slot and len(data) <= _slot.size:
        _slot.buf[: len(data)] = data
        return (*header, len(data))
    return (*header, data)


class DisplayWorker:
    """One outstanding job, one displayed generation. Coalesce excess demand."""

    def __init__(self, state):
        try:
            self.slot = shared_memory.SharedMemory(create=True, size=SLOT_BYTES)
        except OSError:
            self.slot = None
        try:
            self.pool = ProcessPoolExecutor(
                max_workers=1,
                mp_context=get_context('spawn'),
                initializer=_initialize,
                initargs=(
                    pickle.dumps(state, protocol=5),
                    random.getstate(),
                    np.random.get_state(),
                    entities.entity_id_counter,
                    physics.gravity.GPU_GRAVITY_ENABLED,
                    self.slot.name if self.slot else None,
                ),
            )
        except Exception:
            self.release_slot()
            raise
        self.requested = 0
        self.future = None
        self.generation = self.pending = self.dropped = 0
        self.reset = self.paused = False
        self.stamp = perf_counter()
        self.backend = 'starting'
        self.latency = self.transfer = self.bytes = 0
        self.command = None

    def restart(self):
        self.generation += 1
        self.reset = True
        self.paused = False
        self.pending = 0
        self.command = perf_counter()

    def pause(self):
        self.paused = not self.paused
        self.pending = 0
        self.command = perf_counter()

    def poll(self, ticks, stopped):
        self.dropped = 0
        result = None
        if self.future is not None and self.future.done():
            generation, count, cost, stamp, year, reason, backend, data = self.future.result()
            self.future = None
            if generation == self.generation:
                self.dropped = self.requested - count
                if isinstance(data, int):
                    data = self.slot.buf[:data]
                state, ticker = pickle.loads(data)
                self.stamp, self.backend = stamp, backend
                self.transfer, self.bytes = perf_counter() - stamp, len(data)
                stopped = bool(state.experiment.stop_reason or reason)
                result = state, ticker, count, cost, year, reason
        if self.command is not None and self.future is None and not self.reset:
            self.latency = perf_counter() - self.command
            self.command = None
        if not stopped and not self.paused and not self.reset:
            self.pending += ticks
            self.dropped += max(0, self.pending - cfg.MAX_CATCHUP_STEPS)
            self.pending = min(self.pending, cfg.MAX_CATCHUP_STEPS)
        if self.future is None and (self.reset or (self.pending and not stopped)):
            self.requested = self.pending
            self.future = self.pool.submit(_execute, self.generation, self.reset, self.pending)
            self.pending = 0
            self.reset = False
        return result

    def release_slot(self):
        if self.slot:
            self.slot.close()
            self.slot.unlink()
            self.slot = None

    def close(self):
        try:
            self.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self.release_slot()
