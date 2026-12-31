"""Exercise the actual spawned owner and its shared-memory return path."""

from multiprocessing import shared_memory
import pickle
import random
import unittest
from unittest.mock import patch
from weakref import WeakKeyDictionary

import numpy as np

from sim import entities, gravity, physics, resources
from sim.accounting import Ledger
from sim.display_worker import DisplayWorker, Owner, snapshot
from sim.hyperspace.evolution import Experiment
from sim.rng import serialize_state


def random_streams():
    return pickle.dumps((random.getstate(), np.random.get_state(), entities.entity_id_counter))


class WorkerAccountingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(setattr, entities, 'entity_id_counter', entities.entity_id_counter)

    def make_state(self, strict, mode='resolved'):
        random.seed(5001)
        np.random.seed(5001)
        state = physics.initialize_state()
        ledger = None if strict is None else Ledger(strict=strict)
        history = mode == 'resolved' and strict is True
        if history:
            u = state.universes[0]
            x, y = u.barrier.center
            u.magnetars.append(entities.Magnetar(x, y, 20))
            u.clouds.spawn(x+20, y, 2, elem=6)
        Experiment('coupled', seed=5001, history_window=10 if history else None, policy=resources.Policy(mode), accounting=ledger).attach(state)
        return state

    def test_open_transaction_is_never_published(self):
        state = self.make_state(True)
        state.ledger.begin(state)
        with self.assertRaisesRegex(RuntimeError, 'open accounting'):
            snapshot(state, [])
        state.ledger.abort()
        restored, _ = pickle.loads(snapshot(state, []))
        self.assertIs(restored.ledger, restored.experiment.accounting)
        self.assertTrue(restored.ledger.strict)

    def compare(self, worker, inline, strict, reset=False):
        if reset:
            worker.restart()
        self.assertIsNone(worker.poll(0 if reset else 1, False))
        worker.future.result(timeout=30)
        state, ticker, count, _, year, _ = worker.poll(0, False)
        reference = inline.execute(worker.generation, reset, 0 if reset else 1)
        expected = inline.state
        self.assertEqual((count, year, ticker), (reference[1], inline.year, inline.ticker))
        self.assertEqual(state.experiment.ticks, expected.experiment.ticks)
        self.assertEqual(state.experiment.records, expected.experiment.records)
        for u, v in zip(state.universes, expected.universes):
            self.assertEqual(u.clouds.staging, v.clouds.staging)
            self.assertEqual(u.clouds._next, v.clouds._next)
            np.testing.assert_array_equal(u.clouds._ids[:u.clouds.n], v.clouds._ids[:v.clouds.n])
        if expected.experiment.history:
            self.assertEqual(state.experiment.history.edges, expected.experiment.history.edges)
            self.assertEqual(state.experiment.history.generation, expected.experiment.history.generation)
            if not reset and state.experiment.history.generation == 1:
                self.assertTrue(state.experiment.history.peak)
        self.assertEqual(state.experiment.rng.getstate(), expected.experiment.rng.getstate())
        self.assertEqual(worker.pool.submit(random_streams).result(timeout=30), random_streams())
        self.assertEqual(serialize_state(state), serialize_state(expected))
        self.assertEqual(state.experiment.stop_reason, expected.experiment.stop_reason)
        self.assertIs(state.ledger, state.experiment.accounting)
        if strict is None:
            self.assertIsNone(state.ledger)
        else:
            ledger = state.ledger
            self.assertIs(ledger.strict, strict)
            self.assertIsInstance(ledger._local, WeakKeyDictionary)
            self.assertEqual(ledger.tick, state.experiment.ticks)
            for previous in (True, False):
                self.assertEqual(
                    ledger.snapshot(previous=previous), expected.ledger.snapshot(previous=previous)
                )
            if ledger.tick:
                for u, v in zip(state.universes, expected.universes):
                    self.assertEqual(ledger._local[u], expected.ledger._local[v])
        return state

    @patch.object(gravity, 'GPU_GRAVITY_ENABLED', False)
    def test_spawn_commit_pause_restart_and_rollback(self):
        for strict in (None, False, True):
            for mode in ('resolved', 'compact'):
                with self.subTest(strict=strict, mode=mode):
                    state = self.make_state(strict, mode)
                    inline = Owner(state)
                    worker = DisplayWorker(state)
                    name = worker.slot.name if worker.slot else None
                    try:
                        result = self.compare(worker, inline, strict)
                        if mode == 'compact':
                            self.assertTrue(result.experiment.stop_reason)
                            self.assertEqual(result.experiment.ticks, 0)
                        else:
                            self.compare(worker, inline, strict)
                            result = self.compare(worker, inline, strict)
                            self.assertEqual(result.experiment.ticks, 3)
                            worker.pause()
                            self.assertIsNone(worker.poll(1, False))
                            self.assertIsNone(worker.future)
                        self.compare(worker, inline, strict, reset=True)
                        self.compare(worker, inline, strict)
                    finally:
                        worker.close()
                    if name:
                        with self.assertRaises(FileNotFoundError):
                            shared_memory.SharedMemory(name=name)
