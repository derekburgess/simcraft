import unittest
from unittest.mock import patch

import numpy as np

from sim import compactification as model, physics, vacuum
from sim.config import BARRIER_POINT_COUNT, PHYSICS_HZ, UNIVERSE_COLLAPSE_RADIUS, VACUUM_ROOT_SECTOR
from sim.entities import BlackHole
from sim.rng import serialize_state
from sim.sim import step_multiverse


DT = 1 / PHYSICS_HZ


def world(sector=0, radius=120):
    ring = physics.Barrier((0, 0), (32, 32), BARRIER_POINT_COUNT)
    ring.radii.fill(radius)
    u = physics.Universe(ring)
    u.vacuum.sector = sector
    return u


class CompactificationTests(unittest.TestCase):
    def test_reference_energy_with_nonzero_shears(self):
        shears = (8.83e-8, 9.95e-6, -6.04e-4)
        # Eqs. (4.25)–(4.26), with rounded input lengths and truncated windings.
        self.assertAlmostEqual(model.reference_energy(shears=shears) / 1e-35, 7.02, places=2)
        refined = model.reference_energy(shears=shears, cutoff=16)
        self.assertLess(abs(model.reference_energy(shears=shears) / refined - 1), 1e-4)

    def test_wells_are_local_minima_of_the_radial_family(self):
        energies = []
        for flux in vacuum.VACUUM_FLUX.values():
            well = model.radial_well(flux)

            def potential(rho):
                lengths = [length * rho ** (2.5 if i < 2 else 1)
                           for i, length in enumerate(model.LENGTHS)]
                return model.reference_energy(lengths, g=flux)

            self.assertGreater(well.barrier, 0)
            self.assertAlmostEqual(potential(well.rho) / well.energy, 1., places=8)
            for offset in (-0.001, 0.001):
                self.assertGreater(potential(well.rho + offset), well.energy)
            energies.append(well.energy)
        self.assertLess(energies[0], 0)
        self.assertGreater(energies[-1], 0)
        self.assertTrue(np.all(np.diff(energies) > 0))
        with self.assertRaises(ValueError):
            model.radial_well(100000)


class VacuumTests(unittest.TestCase):
    def test_unforced_drift_separates_sectors_without_creating_ripples(self):
        changes = []
        for sector in (-1, 0, 1, 2):
            u = world(sector)
            b = u.barrier
            for _ in range(PHYSICS_HZ):
                b.update_deformation(u, DT)
                physics.step(u, b, DT)
            changes.append(b.radii.mean() - 120)
            self.assertAlmostEqual(changes[-1], vacuum.drift_speed(sector))
            self.assertAlmostEqual(b.radii.std(), 0)
            self.assertFalse(b.radii_vel.any())
        self.assertAlmostEqual(changes[1], 0)
        self.assertTrue(np.all(np.diff(changes) > 0))

    def test_gas_tracks_scale_and_stars_keep_their_orbits(self):
        u = world(2)
        u.clouds.spawn(60, 0, 1)
        u.clouds.spawn(0, 60, physics.PROTOSTAR_THRESHOLD)
        with patch.multiple(vacuum, VACUUM_DECAY_RATE=0, VACUUM_ESCAPE_RATE=0):
            u.vacuum.advance(u, 1)
        self.assertGreater(u.clouds.X[0], 60)
        self.assertAlmostEqual(u.clouds.X[0] / u.barrier.radii.mean(), 0.5)
        self.assertEqual(u.clouds.Y[1], 60)
        self.assertFalse(u.clouds.VX.any())

    def test_front_changes_only_reached_gas_and_wall_then_settles_once(self):
        u = world(0)
        u.clouds.spawn(60, 0, 1)
        u.clouds.spawn(-60, 0, 1)
        u.vacuum.front = vacuum.DecayFront(60, 0, -1, 70)
        physics._translate_universe(u, 11, 32)
        u.vacuum.advance(u, DT)
        self.assertLess(u.clouds.X[0], 71)
        self.assertEqual(u.clouds.X[1], -49)
        self.assertLess(u.barrier.radii[0], 120)
        self.assertEqual(u.barrier.radii[BARRIER_POINT_COUNT // 2], 120)
        self.assertEqual(u.vacuum.front.x, 71)
        self.assertEqual(u.vacuum.front.y, 32)
        self.assertAlmostEqual(u.vacuum.front.radius, 70 + vacuum.VACUUM_FRONT_SPEED * DT)
        self.assertEqual(u.vacuum.sector, 0)
        for _ in range(2 * PHYSICS_HZ):
            u.vacuum.advance(u, DT)
        self.assertIsNone(u.vacuum.front)
        self.assertEqual(u.vacuum.sector, -1)
        self.assertEqual(sum('VACUUM SETTLED' in s for s in u.event_log), 1)

    def test_nucleation_is_time_based_and_ground_state_is_stable(self):
        u = world()
        u.clouds.spawn(0, 0, 1)
        with patch.object(vacuum, 'VACUUM_DECAY_RATE', 1), patch.object(vacuum.random, 'random', return_value=0.2):
            u.vacuum.advance(u, 0.1)  # 9.5% chance
            self.assertIsNone(u.vacuum.front)
            u.vacuum.advance(u, 0.3)  # 25.9% chance
            front = u.vacuum.front
            self.assertEqual(front.target_sector, -1)
            u.vacuum.advance(u, 0.3)
            self.assertIs(u.vacuum.front, front)
            u.vacuum.advance(u, 2)
            self.assertEqual(u.vacuum.sector, -1)
            u.vacuum.advance(u, 2)
            self.assertIsNone(u.vacuum.front)
            self.assertEqual(sum('VACUUM DECAY' in s for s in u.event_log), 1)

    def test_rip_inherits_local_sector_but_no_active_front(self):
        state = physics.SimulationState()
        parent = world(1)
        parent.vacuum.front = vacuum.DecayFront(45, 0, 0, 12)
        bh = BlackHole(45, 0, 190)
        parent.black_holes.append(bh)
        parent.pending_rip_bhs.append(bh)
        state.universes.append(parent)
        with patch.object(vacuum, 'VACUUM_MUTATION_CHANCE', 0):
            physics.process_universe_spawns(state)
            self.assertEqual(parent.vacuum.offspring(-45, 0).sector, 1)
        child = bh.child_universe
        self.assertIs(child, state.universes[-1])
        self.assertIsNone(child.vacuum.front)
        self.assertEqual(child.vacuum.sector, 0)
        self.assertEqual(parent.vacuum.sector, 1)
        self.assertIn(child.vacuum.label, parent.event_log[-1])

    def test_mutations_are_bounded_adjacent_and_independent(self):
        self.assertEqual(physics.Universe(None).vacuum.sector, VACUUM_ROOT_SECTOR)
        with patch.multiple(vacuum, VACUUM_MUTATION_CHANCE=1, VACUUM_FINE_MUTATION=0):
            for sector in vacuum.WELLS:
                parent = vacuum.Vacuum(sector)
                child = parent.offspring(0, 0)
                self.assertEqual(abs(child.sector - sector), 1)
                self.assertIn(child.sector, vacuum.WELLS)
                self.assertEqual(parent.sector, sector)

    def test_final_universe_can_crunch_and_log_its_fate(self):
        state = physics.SimulationState()
        u = world(-1, UNIVERSE_COLLAPSE_RADIUS + 0.001)
        u.white_dwarfs.append(physics.WhiteDwarf(0, 0, 10))
        state.universes.append(u)
        ticker = []
        step_multiverse(state, ticker, DT)
        self.assertEqual(state.universes, [])
        self.assertIn('BIG CRUNCH', ticker[-1][0])
        step_multiverse(state, ticker, DT)
        self.assertEqual(len(ticker), 1)
        empty = world()
        state.universes.append(empty)
        step_multiverse(state, ticker, DT)
        self.assertEqual(state.universes, [empty])

    def test_trajectory_records_sector_and_front_position(self):
        state = physics.SimulationState()
        u = world()
        state.universes.append(u)
        snapshots = [serialize_state(state)[0]]
        u.vacuum.sector = 2
        snapshots.append(serialize_state(state)[0])
        u.vacuum.nucleate(u)
        snapshots.append(serialize_state(state)[0])
        u.vacuum.front.radius += 1
        snapshots.append(serialize_state(state)[0])
        self.assertEqual(len(set(snapshots)), len(snapshots))
