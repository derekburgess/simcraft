"""Per-frame simulation step and multiverse mechanics.

Tick order per universe:
  barrier deformation → vacuum drift → cloud gravity → collisions/entity updates/events → barrier
  gravity+containment → tracer spin → merger pulses → black-hole pass (attract/decay/rip/
  evaporate) → neutron-star pass (gravity/pulses/spin-down/decay) → magnetar pass (gravity/
  magnetism/flares/field decay→settle into NS) → white-dwarf pass (cooling/Type Ia) →
  kilonova mergers → removals & spawns → integration.
Captured clouds stay in the arrays until the end-of-step removal (the neutron-star pass sees
them, as it always did); streamed clouds get their position rewritten at capture and the row
moves to the child universe at the end of the step — visible before the child steps.
"""
import math
import random

import numpy as np

from sim.config import *
from sim.accounting import body, ejecta, inventory, rows
from sim.fields import CloudField, pick_element, blend_abundance
from sim.barrier import Barrier
from sim.vacuum import Vacuum
from sim.entities import BlackHole, NeutronStar, Magnetar, WhiteDwarf, push_pulse_clouds
from sim.rng import EntropyPool
from sim import gravity
from sim import merge_candidates, resources

try:
    from sim import fastphysics as _fastphysics  # compiled hot loops (build: python setup_fastphysics.py build_ext --inplace)
except Exception:
    _fastphysics = None


class LocalPhysics:
    """Per-universe physical constants, as multipliers on the global dials. Root (Big-Bang)
    universes are born at baseline 1.0; a child ripped from a parent inherits the parent's
    values with a small log-normal mutation, clamped to [UNIVERSE_DIAL_MIN, UNIVERSE_DIAL_MAX].
    Selection does the rest: universes whose physics makes more black holes rip more children
    under the multiverse's carrying capacity — cosmological natural selection, with the
    variation the clonal version lacked. Scope is deliberately narrow (the star-formation
    pipeline only): BH gravity/disk dynamics stay globally tuned — see the galaxy-swirl
    couplings — so mutation can change how MANY holes form, never how disks behave."""
    __slots__ = ('g', 'fusion', 'collapse')

    def __init__(self, g=1.0, fusion=1.0, collapse=1.0):
        self.g = g                # x cloud/star self-gravity (force is linear in G, so this scales the summed output)
        self.fusion = fusion      # x cloud merge chance, ambient and shock-triggered
        self.collapse = collapse  # x core-collapse chance at the mass threshold

    def mutated(self):
        def drift(v):
            return min(UNIVERSE_DIAL_MAX,
                       max(UNIVERSE_DIAL_MIN, v * math.exp(random.gauss(0.0, UNIVERSE_MUTATION_SCALE))))
        return LocalPhysics(drift(self.g), drift(self.fusion), drift(self.collapse))


class Universe:
    """One self-contained world: a barrier plus the matter inside it."""
    def __init__(self, barrier):
        self.barrier = barrier
        self.clouds = CloudField()
        self.black_holes = []
        self.neutron_stars = []
        self.magnetars = []
        self.white_dwarfs = []
        self.black_hole_pulses = []
        self.pending_rip_bhs = []  # black holes in this universe that reached rip mass this step
        self.metallicity = 0.0  # Z in [0,1]: chemical age, ratcheted up by enrichment events
        self.local = LocalPhysics()  # this universe's own constants (mutated at rip, see class)
        self.vacuum = Vacuum()
        self.budget = None
        self.timeline = None  # Attached by the interactive simulation or experiment runner
        self.event_log = []     # astrophysical events this step, drained into the HUD ticker

    def launch_wave(self, source, x, y, energy):
        """Keep the four-field pulse format. Profiling can observe the source at launch."""
        self.black_hole_pulses.append([x, y, 0, energy])

    def has_matter(self):
        return bool(self.clouds.n or self.black_holes or self.neutron_stars
                    or self.magnetars or self.white_dwarfs)

    def star_formation_efficiency(self):
        """Quenching: merge chances scale by (1-Z)^exponent, so the metallicity ratchet
        doubles as a thermodynamic age. Chemically completed gas stops making stars and a
        universe can die quietly of exhaustion — the arrow of time points at heat death."""
        # The internal wall sets a global coupling once the bubble has settled.
        return self.vacuum.well.fusion * (1.0 - self.metallicity) ** STAR_FORMATION_QUENCH_EXPONENT


class SimulationState:
    """The multiverse: a list of Universes. Universes never interact gravitationally — only
    their barriers push/deform each other."""
    def __init__(self):
        self.universes = []
        self.ledger = None
        self.experiment = None
        self.entropy_pool = EntropyPool()

    def entity_count(self):
        return sum(u.clouds.n + len(u.black_holes) + len(u.neutron_stars) + len(u.magnetars)
                   + len(u.white_dwarfs)
                   for u in self.universes)

    def total_mass(self):
        return sum(float(u.clouds.M.sum())
                   + sum(bh.mass for bh in u.black_holes)
                   + sum(ns.mass for ns in u.neutron_stars)
                   + sum(m.mass for m in u.magnetars)
                   + sum(wd.mass for wd in u.white_dwarfs)
                   for u in self.universes)

    def mean_metallicity(self):
        if not self.universes:
            return 0.0
        return sum(u.metallicity for u in self.universes) / len(self.universes)

    def present_elements(self):
        """Sorted indices of every element currently carried by a live cloud/star, anywhere
        in the multiverse — drives the HUD's element inventory row."""
        present = set()
        for u in self.universes:
            if u.clouds.n:
                present.update(np.unique(u.clouds.ELEM).tolist())
        return sorted(present)


def _spawn_size(mass):
    return max(MOLECULAR_CLOUD_MIN_SIZE,
               MOLECULAR_CLOUD_START_SIZE - int((mass - MOLECULAR_CLOUD_START_MASS) * MOLECULAR_CLOUD_GROWTH_RATE))


def handle_collisions(universe):
    """Cloud-cloud merge pass. Visit successful random trials in pair order.
    The merge chance carries this universe's fusion dial and its quenching factor."""
    clouds = universe.clouds
    n = clouds.n
    if n < 2:
        return
    merge_chance = (MOLECULAR_CLOUD_MERGE_CHANCE * universe.local.fusion
                    * universe.star_formation_efficiency())
    removed = np.zeros(n, dtype=np.uint8)
    if universe.timeline and universe.timeline.clocked:
        merge_chance, accept = universe.timeline.collisions(clouds, merge_chance)
        merge_candidates.merge(clouds, removed, merge_chance, accept=accept, budget=universe.budget)
    else:
        merge_candidates.merge(clouds, removed, merge_chance, budget=universe.budget)
    if removed.any():
        clouds.keep(removed == 0)


def _collide_python(clouds, removed, n, merge_chance):
    """Pure-Python port of fastphysics.collide (fallback when the extension isn't built)."""
    x, y, size, mass = clouds.X, clouds.Y, clouds.SIZE, clouds.M
    vx, vy, elem = clouds.VX, clouds.VY, clouds.ELEM
    for i in range(n):
        if removed[i]:
            continue
        for j in range(n):
            if j == i or removed[j]:
                continue
            is_proto = mass[i] >= PROTOSTAR_THRESHOLD or mass[j] >= PROTOSTAR_THRESHOLD
            if not (is_proto or abs(int(elem[i]) - int(elem[j])) <= 1):
                continue
            if not (x[i] < x[j] + size[j] and x[i] + size[i] > x[j]
                    and y[i] < y[j] + size[j] and y[i] + size[i] > y[j]):
                continue
            if random.random() >= merge_chance:
                continue
            surv, cons = (j, i) if elem[j] > elem[i] else (i, j)
            merged = mass[surv] + mass[cons]
            if merged > 0:
                vx[surv] = (mass[surv] * vx[surv] + mass[cons] * vx[cons]) / merged
                vy[surv] = (mass[surv] * vy[surv] + mass[cons] * vy[cons]) / merged
            mass[surv] = min(merged, MOLECULAR_CLOUD_MAX_MASS)
            size[surv] = _spawn_size(mass[surv])
            removed[cons] = 1
            if cons == i:
                break


def _triggered_mergers(universe):
    """Shock-triggered star formation: clouds a wavefront just compressed (shock timer > 0)
    merge at a much higher rate than the ambient pass — supernova shocks beget the next
    generation of stars. Same overlap/element rules as the base collide, boosted chance,
    restricted to shocked-shocked pairs. Sparse successful trials avoid the full
    pair scan during wave storms."""
    clouds = universe.clouds
    n = clouds.n
    if n < 2:
        return
    shocked = np.nonzero(clouds.SHOCK > 0.0)[0]
    if len(shocked) < 2:
        return
    merge_chance = SHOCK_MERGE_CHANCE * universe.local.fusion * universe.star_formation_efficiency()
    clocked = universe.timeline and universe.timeline.clocked
    if len(shocked) > 24 or clocked:
        removed_u8 = np.zeros(n, dtype=np.uint8)
        accept = None
        if clocked:
            merge_chance, accept = universe.timeline.collisions(clouds, merge_chance)
        merge_candidates.merge(clouds, removed_u8, merge_chance, shocked, accept, budget=universe.budget)
        if removed_u8.any():
            clouds.keep(removed_u8 == 0)
        return
    x, y, size, mass = clouds.x, clouds.y, clouds.size, clouds.mass
    vx, vy, elem = clouds.vx, clouds.vy, clouds.elem
    removed = np.zeros(n, dtype=bool)
    for a in range(len(shocked)):
        i = shocked[a]
        if removed[i]:
            continue
        for b in range(a + 1, len(shocked)):
            j = shocked[b]
            if removed[j]:
                continue
            is_proto = mass[i] >= PROTOSTAR_THRESHOLD or mass[j] >= PROTOSTAR_THRESHOLD
            if not (is_proto or abs(int(elem[i]) - int(elem[j])) <= 1):
                continue
            if not (x[i] < x[j] + size[j] and x[i] + size[i] > x[j]
                    and y[i] < y[j] + size[j] and y[i] + size[i] > y[j]):
                continue
            if random.random() >= merge_chance:
                continue
            surv, cons = (j, i) if elem[j] > elem[i] else (i, j)
            if universe.budget:
                before = rows(clouds, [surv, cons])
            merged = mass[surv] + mass[cons]
            if merged > 0:
                vx[surv] = (mass[surv] * vx[surv] + mass[cons] * vx[cons]) / merged
                vy[surv] = (mass[surv] * vy[surv] + mass[cons] * vy[cons]) / merged
            mass[surv] = min(merged, MOLECULAR_CLOUD_MAX_MASS)
            size[surv] = _spawn_size(mass[surv])
            if clouds._mergers is not None:
                clouds._mergers.append((int(clouds._ids[surv]), int(clouds._ids[cons])))
            removed[cons] = True
            if universe.budget:
                universe.budget.event("shock_merge", before, rows(clouds, surv))
            if cons == i:
                break
    if removed.any():
        clouds.keep(~removed[:n])


def update_entities(universe, delta_time):
    """Collisions, star transitions, and the per-cloud random events (collapse to BH/NS,
    supernova, red-giant swelling → white-dwarf retirement, emission). Fate follows MASS,
    as in reality: only stars above BLACK_HOLE_THRESHOLD can die violently; everything below
    swells into a red giant and then quietly becomes a white dwarf. The event loop stays
    scalar: events are rare and branchy."""
    clouds = universe.clouds
    # Red giants are merge-exempt: the retirement roll already sealed their fate, and the
    # phase is a visible exit, not extra lifetime. Left in the merge pool they kept growing
    # past the violent-death line — the A/B probe showed retirements funneling into the
    # supernova track (nebulae 64→1 per run) instead of white dwarfs. The sentinel must be
    # STRONGLY negative, not zero: the AABB test is `x[i] < x[j]+size[j] and x[i]+size[i] >
    # x[j]`, so a size-0 giant is a point that still overlaps any box it sits inside; at
    # -1e9 its clause fails in both roles of the test, in both merge passes and both code
    # paths. refresh() below recomputes every row's size from mass, healing it right after.
    giant_rows = np.nonzero(clouds.GIANT > 0.0)[0]
    if len(giant_rows):
        clouds.size[giant_rows] = -1e9
    incoming_mass = float(clouds.M.sum()) if universe.timeline else 0.
    handle_collisions(universe)
    _triggered_mergers(universe)
    budget = universe.budget
    stats = resources.metrics(universe)
    policy = universe.timeline.run.policy if universe.timeline else None
    bounded = policy and policy.bounded
    if stats is not None:
        stats['stars_born'] += int(np.count_nonzero((clouds.M >= PROTOSTAR_THRESHOLD) & ~clouds.IS_STAR))
        stats['clipped_mass'] += max(0., incoming_mass-float(clouds.M.sum()))
        stats['clipped_mass'] += float(np.maximum(0, clouds.M - MOLECULAR_CLOUD_MAX_MASS).sum())
        stats['hole_limit_ticks'] += int(len(universe.black_holes) >= policy.holes)
    clouds.refresh(budget, stats)

    # The old scalar loop rolled `random.random()` per cloud per frame. Restructured into
    # three candidate passes with the same per-cloud Bernoulli statistics: heavy stars stay
    # scalar in row order (the BH cap check is sequential), while the every-star WD roll and
    # the every-eligible-cloud emission roll become single vectorized draws whose HITS take
    # the branchy path. Only the draw stream changes — statistics, not physics.
    to_remove = np.zeros(clouds.n, dtype=bool)
    spawns = resources.Burst() if bounded else []  # (x, y, mass, elem_index, vx, vy) — batch-applied via spawn_batch
    n = clouds.n
    mass = clouds.mass
    elem = clouds.elem

    timeline = universe.timeline if universe.timeline and universe.timeline.clocked else None
    if timeline:
        from sim.hyperspace.temporal import probability
        local_dt = timeline.at(timeline.dt, clouds.X, clouds.Y)

    # ── Heavy stars: collapse or supernova (scalar, row order — cap fills sequentially) ──
    a_entered = np.zeros(n, dtype=bool)
    heavy = np.flatnonzero(mass[:n] > BLACK_HOLE_THRESHOLD)
    # Only the clock conversion is independent. Keep the random draws and
    # all capacity checks in encounter order.
    if heavy.size:
        ratio = mass[heavy] / BLACK_HOLE_THRESHOLD
        collapses = BLACK_HOLE_CHANCE * universe.local.collapse * ratio ** COLLAPSE_MASS_EXPONENT
        novas = MOLECULAR_CLOUD_DEFAULT_STATE_CHANCE * ratio ** SUPERNOVA_LIFETIME_MASS_EXPONENT
        if timeline:
            elapsed = local_dt[heavy]
            collapses = probability(collapses, elapsed)
            novas = probability(novas, elapsed)
    for index, k in enumerate(heavy):
        if not bounded and len(universe.black_holes) >= BLACK_HOLE_MAX_COUNT:
            if stats is not None:
                stats['skipped_candidates'] += 1
            continue  # cap full: this cloud falls through to the emission pass, as the old elif chain did
        a_entered[k] = True
        # Fate is a steep function of mass: the heaviest stars collapse soonest.
        collapse, nova = collapses[index], novas[index]
        if random.random() < collapse:
            if bounded:
                resources.reserve_body(universe)
            # A civilization can ride its star up here: a medium-tier host can merge past the
            # violent-death threshold, and its end deserves a ticker line like the quiet one.
            if clouds.has_civ[k]:
                universe.event_log.append("CIVILIZATION LOST — its star collapses in an instant")
            # The star's own metallicity biases the remnant: metal-rich stars shed mass
            # in winds and tend to leave neutron stars; metal-poor ones collapse to holes.
            bias = COLLAPSE_NS_METALLICITY_BIAS if elem[k] >= STAR_ENRICHED_ELEMENT_MIN else -COLLAPSE_NS_METALLICITY_BIAS
            if random.random() < NEUTRON_STAR_CHANCE + bias:
                # A small fraction of neutron-star births come out as magnetars, so the
                # black-hole formation rate (which drives the matter cycle) is untouched.
                if random.random() < MAGNETAR_CHANCE:
                    remnant = Magnetar(clouds.x[k], clouds.y[k], mass[k])
                    universe.magnetars.append(remnant)
                    universe.event_log.append(f"CORE COLLAPSE — {star_class_name(mass[k], elem[k])} collapses; a magnetar is born")
                else:
                    remnant = NeutronStar(clouds.x[k], clouds.y[k], mass[k])
                    universe.neutron_stars.append(remnant)
                    universe.event_log.append(f"CORE COLLAPSE — {star_class_name(mass[k], elem[k])} collapses; a pulsar is born")
            else:
                if bounded and len(universe.black_holes) >= policy.holes:
                    raise resources.CapacityStop('Black-hole ceiling at core collapse', 'holes', len(universe.black_holes)+1, policy.holes)
                if stats is not None:
                    stats['holes_born'] += 1
                remnant = BlackHole(clouds.x[k], clouds.y[k], mass[k])
                universe.black_holes.append(remnant)
                if universe.timeline:
                    universe.timeline.formation(remnant)
                universe.event_log.append(f"CORE COLLAPSE — {star_class_name(mass[k], elem[k])} implodes into a black hole")
            remnant.vx, remnant.vy = clouds.vx[k], clouds.vy[k]
            if budget:
                budget.event('core_collapse', rows(clouds, k), body(remnant))
            to_remove[k] = True
        elif random.random() < nova:
            if stats is not None:
                stats['supernovae'] += 1
            # Core-collapse supernova: the star resets to a light gas cloud and ejects
            # material whose composition reflects the universe's chemical age.
            ejecta_count = SUPERNOVA_EJECTA_COUNT_BASE + int((mass[k] - BLACK_HOLE_THRESHOLD) * SUPERNOVA_EJECTA_COUNT_PER_MASS)
            sn_abundance = blend_abundance(EJECTA_ELEMENTAL_ABUNDANCE,
                                           BLACK_HOLE_DECAY_ELEMENTAL_ABUNDANCE, universe.metallicity)
            if budget:
                before, start = rows(clouds, k), len(spawns)
            for _ in range(ejecta_count):
                offset_angle = random.uniform(0, 2 * math.pi)
                offset_dist = random.uniform(5, SUPERNOVA_EJECTA_SPREAD)
                ex = clouds.x[k] + offset_dist * math.cos(offset_angle)
                ey = clouds.y[k] + offset_dist * math.sin(offset_angle)
                emass = random.uniform(MOLECULAR_CLOUD_START_MASS, PROTOSTAR_THRESHOLD * SUPERNOVA_EJECTA_MAX_MASS_FRACTION)
                child_elem = pick_element(sn_abundance)
                spawns.append((ex, ey, emass, child_elem,
                               math.cos(offset_angle) * offset_dist * 0.5,
                               math.sin(offset_angle) * offset_dist * 0.5))
            # The row survives as gas, so per-star flags must be cleared here — a lingering
            # civ flag "resurrects" if the gas re-ignites, and a lingering giant timer would
            # shed a phantom nebula from the newborn cloud.
            if clouds.has_civ[k]:
                clouds.has_civ[k] = False
                universe.event_log.append("CIVILIZATION LOST — vaporized by its star's supernova")
            universe.event_log.append(f"SUPERNOVA (TYPE II) — {star_class_name(mass[k], elem[k])} explodes, seeding metals")
            mass[k] = MOLECULAR_CLOUD_START_MASS
            if budget:
                debris = ejecta(spawns, start)
                budget.event('supernova_ii', before, rows(clouds, k) + debris, ejecta_mass=debris[0])
            clouds.is_star[k] = False
            clouds.giant[k] = 0.0
            clouds.size[k] = MOLECULAR_CLOUD_START_SIZE
            universe.metallicity = min(1.0, universe.metallicity + METALLICITY_PER_SUPERNOVA)

    # ── Civilizations: rare Dyson-swarm emergence on stable, non-violent, metal-enriched stars ──
    # Rocky planets and biochemistry need real metals, not just H/He/O, so a pristine
    # Population III star is never eligible (same enriched-vs-pristine split ignition and
    # collapse fate already use). On top of that hard gate, a chemically older universe (higher
    # Z) makes emergence more likely — the same enrichment that eventually quenches star
    # formation also makes the stars that do form better odds for hosting something.
    civ_idx = np.nonzero(clouds.IS_STAR & (clouds.M >= STAR_TIER_MEDIUM_MASS)
                          & (clouds.M < STAR_TIER_HIGH_MASS) & ~clouds.HAS_CIV
                          & (clouds.ELEM >= STAR_ENRICHED_ELEMENT_MIN)
                          & (clouds.GIANT <= 0.0))[0]  # nothing arises around a star already dying
    if len(civ_idx):
        civ_chance = CIVILIZATION_CHANCE * (1.0 + universe.metallicity * CIVILIZATION_Z_BOOST)
        if timeline:
            civ_chance = probability(civ_chance, local_dt[civ_idx])
        hits = civ_idx[np.random.random(len(civ_idx)) < civ_chance]
        if len(hits):
            clouds.has_civ[hits] = True
            universe.event_log.append("CIVILIZATION EMERGES — a world lights its star's shadow")

    # ── Red giants: tick the swell; expiry sheds the planetary nebula ──
    # The retirement roll below no longer removes the star in the same frame — it starts a
    # red-giant phase (a swollen, visible ending). The RATE of retirement is the roll's,
    # unchanged; only the exit is delayed by RED_GIANT_DURATION.
    giant_rows = np.nonzero(clouds.GIANT > 0.0)[0]
    for k in giant_rows:
        clouds.giant[k] -= local_dt[k] if timeline else delta_time
        if clouds.giant[k] > 0.0:
            continue
        clouds.giant[k] = 0.0
        if mass[k] >= STAR_TIER_HIGH_MASS:
            continue  # merged past the violent-death line while swollen — the heavy pass owns it now
        # The common stellar ending: no explosion. The giant sheds its envelope as a
        # planetary nebula (light elements drift back to the cloud sea) and the core
        # remains as a white dwarf that will spend a long time cooling.
        for _ in range(PLANETARY_NEBULA_EJECTA_COUNT):
            offset_angle = random.uniform(0, 2 * math.pi)
            offset_dist = random.uniform(4, PLANETARY_NEBULA_SPREAD)
            ex = clouds.x[k] + offset_dist * math.cos(offset_angle)
            ey = clouds.y[k] + offset_dist * math.sin(offset_angle)
            emass = random.uniform(MOLECULAR_CLOUD_START_MASS,
                                   mass[k] * (1.0 - WHITE_DWARF_MASS_FRACTION) / PLANETARY_NEBULA_EJECTA_COUNT * 2)
            child_elem = pick_element(EJECTA_ELEMENTAL_ABUNDANCE)
            spawns.append((ex, ey, emass, child_elem,
                           math.cos(offset_angle) * offset_dist * 0.4,
                           math.sin(offset_angle) * offset_dist * 0.4))
        if bounded:
            resources.reserve_body(universe)
        wd = WhiteDwarf(clouds.x[k], clouds.y[k], mass[k] * WHITE_DWARF_MASS_FRACTION)
        wd.vx, wd.vy = clouds.vx[k], clouds.vy[k]
        universe.white_dwarfs.append(wd)
        if budget:
            debris = ejecta(spawns, len(spawns) - PLANETARY_NEBULA_EJECTA_COUNT)
            budget.event('stellar_retirement', rows(clouds, k), body(wd) + debris,
                         retained_mass=wd.mass, ejecta_mass=debris[0])
        to_remove[k] = True
        universe.metallicity = min(1.0, universe.metallicity + METALLICITY_PER_NEBULA)
        universe.event_log.append("PLANETARY NEBULA — the giant sheds its envelope; a white dwarf remains")

    # ── Sub-massive stars: retirement roll (one vectorized roll over all main-sequence stars) ──
    star_idx = np.nonzero(clouds.IS_STAR & (clouds.M < STAR_TIER_HIGH_MASS)
                          & (clouds.GIANT <= 0.0) & ~to_remove)[0]
    if len(star_idx):
        wd_chance = (WHITE_DWARF_CHANCE
                     * (clouds.M[star_idx] / STAR_TIER_HIGH_MASS) ** WHITE_DWARF_LIFETIME_MASS_EXPONENT)
        if timeline:
            wd_chance = probability(wd_chance, local_dt[star_idx])
        star_idx = star_idx[np.random.random(len(star_idx)) < wd_chance]
    for k in star_idx:
        clouds.giant[k] = RED_GIANT_DURATION
        if clouds.has_civ[k]:
            # Earth's actual fate: the swelling star engulfs its worlds long before the nebula.
            clouds.has_civ[k] = False
            universe.event_log.append("CIVILIZATION LOST — engulfed by its swelling star")
        universe.event_log.append(f"RED GIANT — {star_class_name(mass[k], elem[k])} swells off the main sequence")

    # ── Emission: clouds shed small daughter clouds (one vectorized roll over eligibles) ──
    eligible = ((clouds.M >= MOLECULAR_CLOUD_EMISSION_MIN_PARENT_MASS)
                & (clouds.emission_count[:n] < MOLECULAR_CLOUD_EMISSION_COUNT)
                & ~to_remove & ~a_entered
                & (clouds.GIANT <= 0.0))  # dying stars shed their nebula at expiry, not daughters now — the retired star emitted nothing either
    c_idx = np.nonzero(eligible)[0]
    if len(c_idx):
        emission = MOLECULAR_CLOUD_EMISSION_CHANCE
        if timeline:
            emission = probability(emission, local_dt[c_idx])
        c_idx = c_idx[np.random.random(len(c_idx)) < emission]
    emission_start = len(spawns)
    emitted_mass = 0.
    for k in c_idx:
        emit_mass = random.uniform(MOLECULAR_CLOUD_EMISSION_MASS_MIN, MOLECULAR_CLOUD_EMISSION_MASS_MAX)
        offset_angle = random.uniform(0, 2 * math.pi)
        offset_dist = random.uniform(2, MOLECULAR_CLOUD_EMISSION_SPREAD)
        spawns.append((clouds.x[k] + offset_dist * math.cos(offset_angle),
                       clouds.y[k] + offset_dist * math.sin(offset_angle),
                       emit_mass, int(elem[k]),
                       clouds.vx[k] + math.cos(offset_angle) * MOLECULAR_CLOUD_EMISSION_VELOCITY,
                       clouds.vy[k] + math.sin(offset_angle) * MOLECULAR_CLOUD_EMISSION_VELOCITY))
        clouds.emission_count[k] += 1
        emitted_mass += emit_mass
    if stats is not None:
        stats['emissions'] = stats.get('emissions', 0) + len(c_idx)
        stats['emitted_mass'] = stats.get('emitted_mass', 0.) + emitted_mass

    if budget and len(spawns) > emission_start:
        budget.event('emission', after=ejecta(spawns, emission_start))
    if to_remove.any():
        clouds.keep(~to_remove)
    clouds.spawn_batch(spawns)

    # Hard cap on clouds per universe: bounds per-frame physics + rendering cost. Trim the
    # lowest-mass clouds when over the cap (rows end up mass-sorted, as the old list.sort did).
    if stats is not None:
        stats['peak_rows'] = max(stats['peak_rows'], clouds.n)
    if not bounded and clouds.n > MOLECULAR_CLOUD_MAX_PER_UNIVERSE:
        order = np.argsort(-clouds.M, kind='stable')[:MOLECULAR_CLOUD_MAX_PER_UNIVERSE]
        if budget or stats is not None:
            drop = np.ones(clouds.n, dtype=bool)
            drop[order] = False
            if stats is not None:
                stats['local_trim'] += float(clouds.M[drop].sum())
            if budget:
                budget.event('local_trim', before=rows(clouds, drop))
        clouds.select(order)


class _MergerPulse(list):
    """Keep the four pulse fields used by rendering and translation, plus wall contact history."""
    __slots__ = ("crossed", "launch_radius")

    def __init__(self, pulse, ring):
        super().__init__(pulse)
        self.crossed = np.zeros(ring.num_points, dtype=bool)
        self.launch_radius = float(ring.radii.mean())

    def hit_barrier(self, ring, speed, delta_time):
        """Kick each vertex once as the wave overtakes it. Return True after the far side."""
        x, y, radius, energy = self
        # Integrate the force over one wave width. Geometric spreading weakens distant
        # impacts continuously, even when an off-center burst hits a nearby wall first.
        width = BARRIER_PULSE_WIDTH
        impulse = BARRIER_WAVE_PUSH * (energy / BLACK_HOLE_PULSE_MASS_SCALE) * (width / speed)
        impulse *= width / (width + self.launch_radius)

        # A velocity kick v travels dt*v*d/(1-d) under the wall's per-tick damping d.
        # Bound the settled displacement of a newborn ring even for a huge merger.
        damping = BARRIER_DAMPING ** delta_time
        limit = math.inf
        if 0 < damping < 1:
            limit = BARRIER_PULSE_MAX_FRACTION * self.launch_radius * (1 - damping) / (delta_time * damping)

        offset_x, offset_y = ring.center[0] - x, ring.center[1] - y
        if hasattr(_fastphysics, 'merger_wall'):
            return _fastphysics.merger_wall(
                ring.radii, ring.cos_a, ring.sin_a, ring.radii_vel, ring.flash, self.crossed.view(np.uint8),
                offset_x, offset_y, radius, width, impulse, limit, BARRIER_PULSE_EXPANSION, BARRIER_PULSE_RIPPLE)

        distance = np.hypot(offset_x + ring.radii * ring.cos_a, offset_y + ring.radii * ring.sin_a)
        hit = ~self.crossed & (distance <= radius + 1e-9)
        if not hit.any():
            return False
        self.crossed |= hit
        ring.flash[hit] = np.maximum(ring.flash[hit], 0.9)
        kicks = np.minimum(impulse * width / (width + distance[hit]), limit)

        # Split the velocity change into a uniform expansion and a zero-mean ripple.
        # With both multipliers at one, only the vertices touched this tick move.
        mean = float(kicks.sum()) / ring.num_points
        ring.radii_vel += (BARRIER_PULSE_EXPANSION - BARRIER_PULSE_RIPPLE) * mean
        ring.radii_vel[hit] += BARRIER_PULSE_RIPPLE * kicks
        return self.crossed.all()


def _update_bh_pulses(universe, ring, delta_time):
    """Expanding gravitational-wave pulses from BH mergers / kilonovae: push matter in the
    wavefront band, draining a shared per-pulse energy budget in row order, then ripple the barrier."""
    clouds = universe.clouds
    pulses_to_remove = []
    speed = NEUTRON_STAR_RIPPLE_SPEED * BLACK_HOLE_PULSE_SPEED_MULTIPLIER
    bh_ew = NEUTRON_STAR_RIPPLE_EFFECT_WIDTH * 3
    budgets = None
    pulses = universe.black_hole_pulses
    if clouds.n >= 2048 and len(pulses) >= 8 and hasattr(_fastphysics, 'merger_cloud_batch'):
        waves = np.array([(x, y, radius + speed * delta_time,
                           NEUTRON_STAR_PULSE_STRENGTH * 3 * (mass / BLACK_HOLE_PULSE_MASS_SCALE
                                                             * BLACK_HOLE_PULSE_ENTITY_FACTOR), mass)
                          for x, y, radius, mass in pulses], dtype=float)
        budgets = _fastphysics.merger_cloud_batch(
            clouds.X, clouds.Y, clouds.VX, clouds.VY, clouds.SHOCK, waves, bh_ew,
            delta_time, SHOCK_DURATION)
    for i, pulse in enumerate(pulses):
        if not isinstance(pulse, _MergerPulse):
            pulse = universe.black_hole_pulses[i] = _MergerPulse(pulse, ring)
        x, y, radius, consumed_mass = pulse
        new_radius = radius + speed * delta_time
        pulse[2] = new_radius

        energy_budget = consumed_mass
        mass_scale = consumed_mass / BLACK_HOLE_PULSE_MASS_SCALE
        entity_mass_scale = mass_scale * BLACK_HOLE_PULSE_ENTITY_FACTOR

        if budgets is not None:
            energy_budget = float(budgets[i])
        elif clouds.n and energy_budget > 0:
            energy_budget = push_pulse_clouds(
                clouds, x, y, new_radius, bh_ew, NEUTRON_STAR_PULSE_STRENGTH * 3 * entity_mass_scale,
                1.5, delta_time, energy_budget)

        for black_hole in universe.black_holes:
            if energy_budget <= 0:
                break
            dx = black_hole.x - x
            dy = black_hole.y - y
            distance = math.hypot(dx, dy)
            ripple_dist = abs(distance - new_radius)
            if ripple_dist < NEUTRON_STAR_RIPPLE_EFFECT_WIDTH * 4:
                effect_factor = 1.0 - (ripple_dist / (NEUTRON_STAR_RIPPLE_EFFECT_WIDTH * 4))
                force = NEUTRON_STAR_PULSE_STRENGTH * 2 * effect_factor * entity_mass_scale / ((ripple_dist + 1) ** 2)
                if distance > 0:
                    black_hole.vx += (dx / distance) * force * delta_time
                    black_hole.vy += (dy / distance) * force * delta_time
                    energy_budget -= force * delta_time * 0.01

        for neutron_star in (*universe.neutron_stars, *universe.magnetars):
            if energy_budget <= 0:
                break
            dx = neutron_star.x - x
            dy = neutron_star.y - y
            distance = math.hypot(dx, dy)
            ripple_dist = abs(distance - new_radius)
            if ripple_dist < NEUTRON_STAR_RIPPLE_EFFECT_WIDTH * 3:
                effect_factor = 1.0 - (ripple_dist / (NEUTRON_STAR_RIPPLE_EFFECT_WIDTH * 3))
                force = NEUTRON_STAR_PULSE_STRENGTH * 2.5 * effect_factor * entity_mass_scale / ((ripple_dist + 1) ** 1.8)
                if distance > 0:
                    neutron_star.vx += (dx / distance) * force * delta_time
                    neutron_star.vy += (dy / distance) * force * delta_time
                    energy_budget -= force * delta_time * 0.01

        pulse[3] = max(0, energy_budget)
        if pulse.hit_barrier(ring, speed, delta_time):
            pulses_to_remove.append(i)

    for i in reversed(pulses_to_remove):
        universe.black_hole_pulses.pop(i)


def _compact_pairs(bodies, first_dwarf, delta_time):
    """Apply mutual gravity, then report disjoint collisions in encounter order.

    Neutron stars and magnetars precede white dwarfs. Both groups gravitate
    together, but each can merge only with members of its own group.
    """
    if len(bodies) < 2:
        return (), ()
    if hasattr(_fastphysics, 'compact_pairs'):
        return _fastphysics.compact_pairs(
            bodies, first_dwarf, NEUTRON_STAR_GRAVITY_CONSTANT, delta_time,
            KILONOVA_COLLISION_DISTANCE, TYPE_IA_COLLISION_DISTANCE)

    matched = set()
    dwarfs, neutron_stars = [], []
    for i in range(len(bodies)):
        a = bodies[i]
        for j in range(i + 1, len(bodies)):
            b = bodies[j]
            dx = b.x - a.x
            dy = b.y - a.y
            separation = math.hypot(dx, dy)
            distance = max(separation, 1)
            force = NEUTRON_STAR_GRAVITY_CONSTANT * (a.mass * b.mass) / (distance ** 2)
            # Newton's 3rd law: equal and opposite impulse, each side's velocity change is that
            # impulse over its own mass (not the same raw kick applied to both regardless of mass).
            ux, uy = dx / distance, dy / distance
            impulse = force * delta_time
            a.vx += ux * impulse / a.mass
            a.vy += uy * impulse / a.mass
            b.vx -= ux * impulse / b.mass
            b.vy -= uy * impulse / b.mass

            if i in matched or j in matched:
                continue
            if i >= first_dwarf and separation < TYPE_IA_COLLISION_DISTANCE:
                dwarfs.append((a, b))
            elif j < first_dwarf and separation < KILONOVA_COLLISION_DISTANCE:
                neutron_stars.append((a, b))
            else:
                continue
            matched.update((i, j))
    return dwarfs, neutron_stars


def step(universe, ring, delta_time, *, clocks_advanced=False, preobserved=False):
    """Advance one universe. Use preobserved=True only for a prepared timeline.

    The multiverse driver owns experiment time, accounting and cross-world clocks.
    """
    stats = resources.metrics(universe)
    policy = universe.timeline.run.policy if universe.timeline else None
    bounded = policy and policy.bounded
    if not clocks_advanced:
        if universe.timeline is not None and not preobserved:
            raise ValueError('Use Experiment.step or explicitly supply preobserved=True')
        from sim.hyperspace.temporal import advance_lifetimes
        advance_lifetimes((universe,), delta_time)
    clouds = universe.clouds
    budget = universe.budget
    if budget:
        before = inventory(universe)
    universe.vacuum.advance(universe, delta_time)
    if budget:
        budget.impulse('vacuum', inventory(universe) - before)
    if universe.vacuum.escape is not None:
        return

    # Cloud/star mutual gravity (backend-dispatched: GPU / Barnes-Hut / brute / local).
    # Force is linear in G, so this universe's local gravity dial scales the summed output —
    # no backend needs to know about it.
    if clouds.n >= 2:
        fx, fy = gravity.cloud_forces(clouds.X, clouds.Y, clouds.M, clouds.IS_STAR, stats=stats)
        if budget:
            before = inventory(universe)
        clouds.VX += fx * (universe.local.g * delta_time)
        clouds.VY += fy * (universe.local.g * delta_time)
        if budget:
            budget.impulse('cloud_gravity', inventory(universe) - before)

    if universe.timeline:
        if budget:
            before = inventory(universe)
        universe.timeline.kick(clouds, delta_time)
        if budget:
            budget.impulse('geometry', inventory(universe) - before)
    update_entities(universe, delta_time)
    if bounded:
        resources.check_stage(universe)

    if budget:
        before = inventory(universe)
    ring.apply_gravity(universe, delta_time)
    if budget:
        budget.impulse('wall_gravity', inventory(universe) - before)
    if budget:
        before = inventory(universe)
    ring.enforce(universe, delta_time)
    if budget:
        budget.impulse('boundary', inventory(universe) - before)

    for black_hole in universe.black_holes:
        # Tracer rotation driven by angular momentum (with base rotation)
        spin_rate = BLACK_HOLE_DISK_ROTATION + black_hole.angular_momentum / max(black_hole.mass, 1.0)
        black_hole.tracer_angle += spin_rate * delta_time
        # Gradually dissipate angular momentum
        black_hole.angular_momentum *= BLACK_HOLE_ANGULAR_MOMENTUM_DISSIPATION ** delta_time

    if budget:
        before = inventory(universe)
    _update_bh_pulses(universe, ring, delta_time)
    if budget:
        budget.impulse('merger_waves', inventory(universe) - before)

    # ── Black-hole pass ──
    alive = np.ones(clouds.n, dtype=bool)
    stream_moves = []
    ns_to_remove = set()
    bh_to_remove = set()
    spawns = resources.Burst() if bounded else []

    for black_hole in universe.black_holes:
        if black_hole in bh_to_remove:
            continue
        if budget:
            before = inventory(universe)
            budget.stream_remap.fill(0.)
        black_hole.attract(universe, delta_time, alive, stream_moves, ns_to_remove, bh_to_remove)
        if budget:
            budget.impulse('hole_gravity_and_recoil', inventory(universe) - before - budget.stream_remap)
            if budget.stream_remap.any():
                budget.impulse('stream_remap', budget.stream_remap)
        black_hole.decay(delta_time, universe)
        # A hole that grows to near-max "rips" open a new universe and then streams matter into it.
        # It only rips once (while it has a child); if that child later dies, it can rip again.
        rip_mass = BLACK_HOLE_RIP_MASS_FACTOR * BLACK_HOLE_MAX_MASS
        if black_hole.child_universe is None and black_hole.mass >= rip_mass:
            if not bounded or black_hole not in universe.pending_rip_bhs:
                universe.pending_rip_bhs.append(black_hole)
        if black_hole.mass <= BLACK_HOLE_DECAY_THRESHOLD:
            bh_to_remove.add(black_hole)
            universe.event_log.append("BLACK HOLE EVAPORATED — Hawking radiation wins in the end")
            for _ in range(BLACK_HOLE_DECAY_CLOUD_COUNT):
                offset_angle = random.uniform(0, 2 * math.pi)
                offset_dist = random.uniform(5, BLACK_HOLE_DECAY_EJECTA_SPREAD)
                ex = black_hole.x + offset_dist * math.cos(offset_angle)
                ey = black_hole.y + offset_dist * math.sin(offset_angle)
                emass = random.uniform(BLACK_HOLE_DECAY_CLOUD_MASS_MIN, BLACK_HOLE_DECAY_CLOUD_MASS_MAX)
                child_elem = pick_element(BLACK_HOLE_DECAY_ELEMENTAL_ABUNDANCE)
                spawns.append((ex, ey, emass, child_elem,
                               math.cos(offset_angle) * offset_dist * 0.5,
                               math.sin(offset_angle) * offset_dist * 0.5))

            if budget:
                budget.retire('evaporation', black_hole,
                             ejecta(spawns, len(spawns) - BLACK_HOLE_DECAY_CLOUD_COUNT))

    # ── Neutron-star pass (sees captured clouds, as the object version did) ──
    for neutron_star in universe.neutron_stars:
        if neutron_star in ns_to_remove:
            continue
        if budget:
            before = inventory(universe)
        neutron_star.apply_gravity(universe, delta_time)
        if budget:
            budget.impulse('compact_gravity', inventory(universe) - before)
        if budget:
            before = inventory(universe)
        neutron_star.update_pulse(universe, ring, delta_time)
        if budget:
            budget.impulse('pulsar_waves', inventory(universe) - before)
        if budget:
            before = body(neutron_star)
        neutron_star.decay(delta_time)
        if budget:
            budget.event('pulsar_decay', before, body(neutron_star))
        if neutron_star.mass <= NEUTRON_STAR_DECAY_THRESHOLD:
            # A dead pulsar dissipates QUIETLY — a few cold clouds, no pulse, no fireworks.
            # (Kilonovae are exclusively mergers now, as in reality; this slow crumble is the
            # matter-cycle concession that returns locked-up neutron-star mass to the gas.)
            ns_to_remove.add(neutron_star)
            remnant_abundance = blend_abundance(EJECTA_ELEMENTAL_ABUNDANCE,
                                                BLACK_HOLE_DECAY_ELEMENTAL_ABUNDANCE, universe.metallicity)
            for _ in range(PULSAR_REMNANT_CLOUD_COUNT):
                offset_angle = random.uniform(0, 2 * math.pi)
                offset_dist = random.uniform(4, PULSAR_REMNANT_SPREAD)
                ex = neutron_star.x + offset_dist * math.cos(offset_angle)
                ey = neutron_star.y + offset_dist * math.sin(offset_angle)
                emass = random.uniform(2, 8)
                child_elem = pick_element(remnant_abundance)
                spawns.append((ex, ey, emass, child_elem,
                               math.cos(offset_angle) * offset_dist * 0.3,
                               math.sin(offset_angle) * offset_dist * 0.3))

            if budget:
                budget.retire('pulsar_dissipation', neutron_star,
                             ejecta(spawns, len(spawns) - PULSAR_REMNANT_CLOUD_COUNT))

    # ── Magnetar pass ──
    for magnetar in universe.magnetars:
        if magnetar in ns_to_remove:
            continue
        if budget:
            before = inventory(universe)
        magnetar.apply_gravity(universe, delta_time)
        if budget:
            budget.impulse('compact_gravity', inventory(universe) - before)
        if budget:
            before = inventory(universe)
        magnetar.apply_magnetism(universe, delta_time)
        if budget:
            budget.impulse('magnetism', inventory(universe) - before)
        if budget:
            before = body(magnetar)
        magnetar.update_field(universe, delta_time)
        if budget:
            budget.event('magnetar_flare', before, body(magnetar))
        if budget:
            before = body(magnetar)
        magnetar.decay(delta_time)
        if budget:
            budget.event('magnetar_decay', before, body(magnetar))
        if magnetar.field_time <= 0 or magnetar.mass <= NEUTRON_STAR_DECAY_THRESHOLD:
            # The field dies: the magnetar settles into a plain neutron star. (If mass is
            # already below the NS decay threshold, the NS pass quietly dissipates it into
            # cold clouds next frame — no duplicated ejecta path here.)
            ns_to_remove.add(magnetar)
            if bounded:
                resources.reserve_body(universe)
            settled = NeutronStar(magnetar.x, magnetar.y, magnetar.mass)
            settled.vx, settled.vy = magnetar.vx, magnetar.vy
            universe.neutron_stars.append(settled)
            if universe.timeline and universe.timeline.run.history is not None:
                universe.timeline.run.history.settled[magnetar.id] = settled.id
            if budget:
                budget.event('magnetar_settlement', body(magnetar), body(settled))

    # ── White-dwarf pass ──
    # White dwarfs cool and pull on nearby gas. Once fully cooled they are black dwarfs —
    # invisible against space — and are removed. Two that collide detonate as a Type Ia
    # supernova: total thermonuclear destruction, no remnant, and a spray of iron-peak elements.
    for wd in universe.white_dwarfs:
        if wd in ns_to_remove:
            continue
        if budget:
            before = inventory(universe)
        wd.apply_gravity(universe, delta_time)
        if budget:
            budget.impulse('compact_gravity', inventory(universe) - before)
        timeline = universe.timeline
        wd.age += timeline.at(timeline.dt, wd.x, wd.y) if timeline and timeline.clocked else delta_time
        if wd.age >= WHITE_DWARF_COOL_TIME:
            ns_to_remove.add(wd)
            if budget:
                budget.retire('dwarf_cooling', wd)
            universe.event_log.append("BLACK DWARF — a white dwarf finishes cooling, fades from view")

    # All mutual gravity kicks precede the Type Ia and kilonova events.
    bodies = [ns for ns in (*universe.neutron_stars, *universe.magnetars) if ns not in ns_to_remove]
    first_dwarf = len(bodies)
    bodies.extend(wd for wd in universe.white_dwarfs if wd not in ns_to_remove)
    if budget:
        before = inventory(universe)
    dwarf_pairs, ns_pairs = _compact_pairs(bodies, first_dwarf, delta_time)
    if budget:
        budget.impulse('compact_pairs', inventory(universe) - before)
    for wd_a, wd_b in dwarf_pairs:
        ns_to_remove.add(wd_a)
        ns_to_remove.add(wd_b)
        cx = (wd_a.x + wd_b.x) / 2
        cy = (wd_a.y + wd_b.y) / 2
        for _ in range(TYPE_IA_EJECTA_COUNT):
            offset_angle = random.uniform(0, 2 * math.pi)
            offset_dist = random.uniform(5, TYPE_IA_EJECTA_SPREAD)
            ex = cx + offset_dist * math.cos(offset_angle)
            ey = cy + offset_dist * math.sin(offset_angle)
            emass = random.uniform(MOLECULAR_CLOUD_START_MASS, PROTOSTAR_THRESHOLD * SUPERNOVA_EJECTA_MAX_MASS_FRACTION)
            child_elem = pick_element(TYPE_IA_ELEMENTAL_ABUNDANCE)
            spawns.append((ex, ey, emass, child_elem,
                           math.cos(offset_angle) * offset_dist * 0.5,
                           math.sin(offset_angle) * offset_dist * 0.5))
        if budget:
            budget.event('type_ia', body(wd_a) + body(wd_b),
                         ejecta(spawns, len(spawns) - TYPE_IA_EJECTA_COUNT))
        universe.launch_wave('type_ia', cx, cy, wd_a.mass + wd_b.mass)
        universe.metallicity = min(1.0, universe.metallicity + METALLICITY_PER_TYPE_IA)
        if stats is not None:
            stats['supernovae'] += 1
        universe.event_log.append("SUPERNOVA (TYPE IA) — white dwarfs detonate, forging iron")

    for ns_a, ns_b in ns_pairs:
        ns_to_remove.add(ns_a)
        ns_to_remove.add(ns_b)
        cx = (ns_a.x + ns_b.x) / 2
        cy = (ns_a.y + ns_b.y) / 2
        combined_mass = ns_a.mass + ns_b.mass
        for _ in range(KILONOVA_EJECTA_COUNT):
            offset_angle = random.uniform(0, 2 * math.pi)
            offset_dist = random.uniform(5, KILONOVA_EJECTA_SPREAD)
            ex = cx + offset_dist * math.cos(offset_angle)
            ey = cy + offset_dist * math.sin(offset_angle)
            emass = random.uniform(MOLECULAR_CLOUD_START_MASS, PROTOSTAR_THRESHOLD * SUPERNOVA_EJECTA_MAX_MASS_FRACTION)
            child_elem = pick_element(KILONOVA_ELEMENTAL_ABUNDANCE)
            spawns.append((ex, ey, emass, child_elem,
                           math.cos(offset_angle) * offset_dist * 0.5,
                           math.sin(offset_angle) * offset_dist * 0.5))
        universe.launch_wave('kilonova', cx, cy, combined_mass)
        universe.metallicity = min(1.0, universe.metallicity + METALLICITY_PER_KILONOVA)
        # The remnant depends on the combined mass (the GW170817 lesson): light pairs
        # leave a hypermassive magnetar, heavy pairs collapse straight to a black hole
        # except for legacy redirection at the historical five-hole limit.
        rem_vx = (ns_a.mass * ns_a.vx + ns_b.mass * ns_b.vx) / combined_mass
        rem_vy = (ns_a.mass * ns_a.vy + ns_b.mass * ns_b.vy) / combined_mass
        redirect = not bounded and len(universe.black_holes) >= BLACK_HOLE_MAX_COUNT
        if bounded:
            resources.reserve_body(universe)
        if combined_mass < KILONOVA_MAGNETAR_REMNANT_MAX or redirect:
            if stats is not None and combined_mass >= KILONOVA_MAGNETAR_REMNANT_MAX:
                stats['redirected_kilonovae'] += 1
            remnant = Magnetar(cx, cy, combined_mass)
            remnant.vx, remnant.vy = rem_vx, rem_vy
            universe.magnetars.append(remnant)
            universe.event_log.append("KILONOVA — neutron stars merge; gold forged, magnetar left")
        else:
            if bounded and len(universe.black_holes)-len(bh_to_remove) >= policy.holes:
                raise resources.CapacityStop('Black-hole ceiling at kilonova', 'holes', len(universe.black_holes)-len(bh_to_remove)+1, policy.holes)
            if stats is not None:
                stats['holes_born'] += 1
                stats['clipped_mass'] += max(0., float(combined_mass - BLACK_HOLE_MAX_MASS))
            new_bh = BlackHole(cx, cy, combined_mass)
            new_bh.vx, new_bh.vy = rem_vx, rem_vy
            universe.black_holes.append(new_bh)
            remnant = new_bh
            if universe.timeline:
                universe.timeline.formation(new_bh)
            universe.event_log.append("KILONOVA — neutron stars merge; gold forged, black hole left")

        if universe.clouds._mergers is not None:
            universe.clouds._mergers.append((remnant.id, ns_a.id, ns_b.id))
        if budget:
            debris = ejecta(spawns, len(spawns) - KILONOVA_EJECTA_COUNT)
            budget.event('kilonova', body(ns_a) + body(ns_b), body(remnant) + debris,
                         retained_mass=remnant.mass, ejecta_mass=debris[0],
                         clipped_mass=combined_mass - remnant.mass)

    # ── Removals, wormhole streams, event spawns ──
    if stream_moves:
        # Streamed rows already carry their child-universe position: copy them to their
        # destinations first (indices still valid), then one compaction drops all captured
        # rows — accreted and streamed alike (alive is False for both).
        by_dst = {}
        for row, dst in stream_moves:
            by_dst.setdefault(id(dst), (dst, []))[1].append(row)
        for _, (dst, indices) in by_dst.items():
            if budget:
                budget.transfer('stream', dst.budget, rows(clouds, indices))
            try:
                clouds.copy_rows(dst.clouds, indices)
            except resources.CapacityStop as exc:
                exc.details['world'] = resources.world_id(dst)
                raise
    if not alive.all():
        if budget:
            captured = ~alive
            for k, _ in stream_moves:
                captured[k] = False
            if captured.any():
                budget.event('cloud_capture', before=rows(clouds, captured))
        clouds.keep(alive)
    if budget:
        budget.settle()
    if bh_to_remove:
        universe.black_holes = [bh for bh in universe.black_holes if bh not in bh_to_remove]
    if ns_to_remove:
        universe.neutron_stars = [ns for ns in universe.neutron_stars if ns not in ns_to_remove]
        universe.magnetars = [m for m in universe.magnetars if m not in ns_to_remove]
        universe.white_dwarfs = [wd for wd in universe.white_dwarfs if wd not in ns_to_remove]
    clouds.spawn_batch(spawns)

    # ── Integration (semi-implicit Euler, kick→drift: damp velocity, then move with the new
    # velocity). Not symplectic — that's a property of Hamiltonian systems and this one is
    # dissipative by design: structure comes from damping and attractors, not conserved energy. ──
    if budget:
        before = inventory(universe)
    damping = VELOCITY_DAMPING ** delta_time
    clouds.VX *= damping
    clouds.VY *= damping
    clouds.X += clouds.VX * delta_time
    clouds.Y += clouds.VY * delta_time
    clouds.SHOCK = np.maximum(clouds.SHOCK - delta_time, 0.0)  # shock compression relaxes
    # Absolute anchoring: strong velocity damping so holes act as fixed galactic centers.
    bh_damping = BLACK_HOLE_VELOCITY_DAMPING ** delta_time
    for bh in universe.black_holes:
        bh.vx *= bh_damping * damping
        bh.vy *= bh_damping * damping
        bh.x += bh.vx * delta_time
        bh.y += bh.vy * delta_time
    # Dense compact objects get heavy dynamical friction too — anchored like black holes,
    # just less strongly — so BH kicks and cloud-pull recoil don't fling them across the ring.
    ns_damping = NEUTRON_STAR_VELOCITY_DAMPING ** delta_time
    for ns in (*universe.neutron_stars, *universe.magnetars, *universe.white_dwarfs):
        ns.vx *= ns_damping * damping
        ns.vy *= ns_damping * damping
        ns.x += ns.vx * delta_time
        ns.y += ns.vy * delta_time
    if budget:
        budget.impulse('damping_and_drift', inventory(universe) - before)


# ── Multiverse mechanics ────────────────────────────────────────────────────────────────────

def spawn_universe(center, *, flux=None):
    """Create a fresh universe: a tiny barrier at `center` seeded with a Big-Bang of clouds."""
    cx, cy = center
    ring = Barrier(center, (BARRIER_INITIAL_SIZE, BARRIER_INITIAL_SIZE), BARRIER_POINT_COUNT)
    universe = Universe(ring)
    if flux is not None:
        universe.vacuum = Vacuum(flux=flux)
    universe.vacuum.ignite(universe)

    # Scalar running sums on purpose: bit-identical to the historical init (np.sum's pairwise
    # accumulation differs in the last ulp, enough to flip which weight bucket a draw lands in).
    density_weights = [max(0.0, 1.0 - CMB_DENSITY_CONTRAST * float(p)) for p in ring.perturbation]
    total_weight = sum(density_weights)
    density_weights = [w / total_weight for w in density_weights]
    cumulative = []
    running_sum = 0.0
    for w in density_weights:
        running_sum += w
        cumulative.append(running_sum)
    cumulative = np.array(cumulative)

    step_a = 2 * math.pi / ring.num_points
    for _ in range(MOLECULAR_CLOUD_COUNT):
        r = random.random()
        idx = min(int(np.searchsorted(cumulative, r, side='left')), ring.num_points - 1)
        angle = ring.angles[idx] + random.uniform(0, step_a)
        local_radius = ring.get_radius_at_angle(angle)
        radius = math.sqrt(random.uniform(0, 1)) * local_radius
        universe.clouds.spawn(cx + radius * math.cos(angle), cy + radius * math.sin(angle),
                              MOLECULAR_CLOUD_START_MASS, abundance=SEED_ELEMENTAL_ABUNDANCE)
    return universe


def _clear_of_all(state, x, y, new_radius):
    """Clear if the new barrier keeps UNIVERSE_SPAWN_GAP to each existing barrier's LOCAL
    edge (its radius toward the candidate point, not the global max — a bulge on the far
    side of a deformed neighbour shouldn't push spawns away from this side), so newborn
    universes can nestle into the contours of the cluster."""
    for u in state.universes:
        ucx, ucy = u.barrier.center
        dx, dy = x - ucx, y - ucy
        dist = math.hypot(dx, dy)
        local_r = u.barrier.get_radius_at_angle(math.atan2(dy, dx) % (2 * math.pi))
        if dist <= local_r + new_radius + UNIVERSE_SPAWN_GAP:
            return False
    return True


def _find_spawn_center(state, new_radius, source=None, bh=None):
    """Find a point for a new barrier that doesn't overlap any existing one. Preferred spot: just
    outside the SOURCE barrier in the direction of the ripping black hole."""
    if source is not None and bh is not None:
        scx, scy = source.barrier.center
        angle = math.atan2(bh.y - scy, bh.x - scx)
        edge = source.barrier.get_radius_at_angle(angle % (2 * math.pi))
        for extra in range(0, 800, 10):
            dist = edge + new_radius + UNIVERSE_SPAWN_GAP + extra
            x = scx + dist * math.cos(angle)
            y = scy + dist * math.sin(angle)
            if _clear_of_all(state, x, y, new_radius):
                return (x, y)
    if state.universes:
        cx = sum(u.barrier.center[0] for u in state.universes) / len(state.universes)
        cy = sum(u.barrier.center[1] for u in state.universes) / len(state.universes)
    else:
        cx, cy = SCREEN_WIDTH / 2.0, SCREEN_HEIGHT / 2.0
    for attempt in range(400):
        angle = random.uniform(0, 2 * math.pi)
        dist = 40 + attempt * 8
        x = cx + dist * math.cos(angle)
        y = cy + dist * math.sin(angle)
        if _clear_of_all(state, x, y, new_radius):
            return (x, y)
    return (x, y)  # fallback: accept the last candidate even if tight


def _rip_universe(source, center, birth_site=None):
    """Rip open a new universe by pulling a chunk of the SOURCE universe's clouds through into
    it, keeping the multiverse's total entity count bounded."""
    cx, cy = center
    ring = Barrier(center, (BARRIER_INITIAL_SIZE, BARRIER_INITIAL_SIZE), BARRIER_POINT_COUNT)
    new_u = Universe(ring)
    new_u.clouds.staging = source.clouds.staging
    # The child is built from the parent's matter, so it inherits the parent's chemical age —
    # and the parent's physics, with a small mutation (see LocalPhysics: heredity + variation).
    new_u.metallicity = source.metallicity
    new_u.local = source.local.mutated()
    new_u.vacuum = source.vacuum.offspring(*(birth_site or source.barrier.center))
    new_u.vacuum.ignite(new_u)
    if source.budget:
        source.budget.ledger.register(new_u, newborn=True)
        new_u.budget.event('child_seed', after=inventory(new_u))
    clouds = source.clouds
    move_count = int(clouds.n * UNIVERSE_RIP_TRANSFER_FRACTION)
    if move_count <= 0:
        return new_u
    order = list(range(clouds.n))
    random.shuffle(order)  # same draw count as shuffling the old object list
    clouds.select(np.asarray(order))
    moved_rows = list(range(move_count))
    rr = ring.rest_radius
    if source.budget:
        incoming = rows(clouds, moved_rows)
        source.budget.transfer('rip', new_u.budget, incoming)
    dst_rows = clouds.move_rows(new_u.clouds, moved_rows)
    for k in dst_rows:
        ang = random.uniform(0, 2 * math.pi)
        rad = math.sqrt(random.random()) * rr
        new_u.clouds.x[k] = cx + rad * math.cos(ang)
        new_u.clouds.y[k] = cy + rad * math.sin(ang)
        new_u.clouds.vx[k] = 0.0
        new_u.clouds.vy[k] = 0.0
    if source.budget:
        new_u.budget.impulse('rip_remap', rows(new_u.clouds, dst_rows) - incoming)
    return new_u


def process_universe_spawns(state):
    """For each hole that reached rip mass this step, open a new universe (up to the cap) by
    pulling matter from its source universe, and link the hole to that child."""
    new_radius = BARRIER_INITIAL_SIZE / 2.0
    for src in list(state.universes):
        ripping = src.pending_rip_bhs
        src.pending_rip_bhs = []
        for bh in ripping:
            if src.timeline and src.timeline.run.policy.bounded and bh not in src.black_holes:
                continue
            if bh.child_universe is not None:
                continue
            policy = src.timeline.run.policy if src.timeline else None
            stats = resources.metrics(src)
            if len(state.universes) >= (policy.universes if policy and policy.bounded else UNIVERSE_MAX_COUNT):
                if policy and policy.mode == 'resolved':
                    raise resources.CapacityStop('Universe capacity exhausted', 'universes',
                                                 len(state.universes)+1, policy.universes, resources.world_id(src))
                if stats is not None:
                    stats['blocked_births'] += 1
                if policy and policy.bounded:
                    src.pending_rip_bhs.append(bh)
                    continue
                break
            if stats is not None:
                stats['children'] += 1
            child = _rip_universe(src, _find_spawn_center(state, new_radius, src, bh), (bh.x, bh.y))
            if stats is not None:
                stats['bound_hits'] += sum(getattr(child.local, k) in (UNIVERSE_DIAL_MIN, UNIVERSE_DIAL_MAX)
                                           for k in ('g', 'fusion', 'collapse'))
            if src.timeline:
                src.timeline.spawn(child, (bh.x, bh.y))
            bh.child_universe = child
            state.universes.append(child)
            src.event_log.append(
                f"SPACETIME RIP — child universe opens ({child.vacuum.label} vacuum, "
                f"G x{child.local.g:.2f}, fusion x{child.local.fusion:.2f}, collapse x{child.local.collapse:.2f})")


def _translate_universe(u, dx, dy, cause='overlap'):
    """Move a whole universe rigidly — barrier center and every entity/pulse."""
    if u.budget:
        before = inventory(u)
    bx, by = u.barrier.center
    u.barrier.center = (bx + dx, by + dy)
    u.clouds.X += dx
    u.clouds.Y += dy
    for e in u.black_holes:
        e.x += dx
        e.y += dy
    for e in (*u.neutron_stars, *u.magnetars, *u.white_dwarfs):
        e.x += dx
        e.y += dy
    for p in u.black_hole_pulses:
        p[0] += dx
        p[1] += dy
    front = u.vacuum.front
    if front is not None:
        front.x += dx
        front.y += dy
    if u.budget:
        u.budget.impulse(cause, inventory(u) - before)


def _dent_barrier_toward(barrier, tx, ty, amount):
    """Push the barrier's vertices that face point (tx,ty) inward, flattening that side."""
    contact_angle = math.atan2(ty - barrier.center[1], tx - barrier.center[0])
    align = np.cos(barrier.angles - contact_angle)
    facing = align > 0
    barrier.radii[facing] = np.maximum(2.0, barrier.radii[facing] - amount * align[facing])


def resolve_barrier_overlaps(state, delta_time):
    """Soft-body contact between universes: where two barriers press together they FLATTEN and
    get pushed apart, so they touch and deform but never overlap."""
    universes = state.universes
    if len(universes) < 2:
        return
    means = [float(u.barrier.radii.mean()) for u in universes]
    relax = min(0.9, BARRIER_REPULSION_RATE * delta_time)
    for _ in range(BARRIER_RESOLVE_ITERATIONS):
        for i in range(len(universes)):
            A = universes[i]
            ax, ay = A.barrier.center
            wA = means[i]
            for j in range(i + 1, len(universes)):
                B = universes[j]
                bx, by = B.barrier.center
                wB = means[j]
                dx = bx - ax
                dy = by - ay
                dist = math.hypot(dx, dy)
                if dist < 0.01:
                    dx, dy, dist = random.uniform(-1, 1), random.uniform(-1, 1), 1.0  # unstick coincident
                ang = math.atan2(dy, dx)
                rA_c = A.barrier.get_radius_at_angle(ang % (2 * math.pi))
                rB_c = B.barrier.get_radius_at_angle((ang + math.pi) % (2 * math.pi))
                penetration = (rA_c + rB_c) - dist
                if penetration <= 0:
                    continue
                ux, uy = dx / dist, dy / dist
                total = wA + wB
                # Push apart (smaller universe moves more) resolves part of the penetration...
                push = penetration * BARRIER_SEPARATION_SHARE * relax
                _translate_universe(A, -ux * push * (wB / total), -uy * push * (wB / total))
                _translate_universe(B, ux * push * (wA / total), uy * push * (wA / total))
                ax -= ux * push * (wB / total)
                ay -= uy * push * (wB / total)
                # ...the rest flattens both contact faces (smaller deforms more).
                d = penetration * BARRIER_CONTACT_DEFORM * relax
                _dent_barrier_toward(A.barrier, bx, by, d * (wB / total))
                _dent_barrier_toward(B.barrier, ax, ay, d * (wA / total))


def apply_dark_flow(state, delta_time):
    """Dark flow: every universe drifts toward the multiverse's mass-weighted centroid —
    motion whose cause lies entirely outside any one universe's boundary, which is what the
    real (conjectured) dark flow is. The centroid includes each universe's own mass, so the
    dominant universe barely moves (the centroid already sits near it) while lighter ones
    stream toward it: Great Attractor semantics for free. The rate is weak — barrier contact
    resolution easily absorbs it, so the cluster huddles and flattens instead of overlapping."""
    universes = state.universes
    if len(universes) < 2:
        return
    weights = []
    for u in universes:
        m = float(u.clouds.M.sum()) if u.clouds.n else 0.0
        m += sum(bh.mass for bh in u.black_holes)
        m += sum(ns.mass for ns in u.neutron_stars)
        m += sum(mg.mass for mg in u.magnetars)
        m += sum(wd.mass for wd in u.white_dwarfs)
        weights.append(m)
    total = sum(weights)
    if total <= 0:
        return
    cx = sum(w * u.barrier.center[0] for w, u in zip(weights, universes)) / total
    cy = sum(w * u.barrier.center[1] for w, u in zip(weights, universes)) / total
    pull = min(1.0, DARK_FLOW_RATE * delta_time)
    for u in universes:
        ux, uy = u.barrier.center
        _translate_universe(u, (cx - ux) * pull, (cy - uy) * pull, 'dark_flow')


def _universe_fate(universe):
    """None while living or dissolving, otherwise the terminal fate.
    Contraction is a terminal fate, not a resting state: a barrier ground down below
    UNIVERSE_COLLAPSE_RADIUS is a Big Crunch and takes everything inside with it —
    including a hovering near-max black hole, which closes the old absorbing end-state."""
    if universe.vacuum.escape is not None:
        return "escape" if universe.vacuum.escape >= 1. else None
    if float(universe.barrier.radii.mean()) < UNIVERSE_COLLAPSE_RADIUS:
        return "crunch"
    if not universe.has_matter():
        return "heat" if universe.metallicity >= HEAT_DEATH_Z else "lost"
    return None


def reap_dead_universes(state):
    """Keep the last empty ring during heat death. A final crunch or escape
    removes the ring and returns its events for the ticker during the reset delay."""
    if len(state.universes) == 1 and _universe_fate(state.universes[0]) not in ("crunch", "escape"):
        return
    fates = [(u, _universe_fate(u)) for u in state.universes]
    dead = [(u, f) for u, f in fates if f is not None]
    if not dead:
        return
    state.universes = [u for u, f in fates if f is None]
    events = state.universes[0].event_log if state.universes else []
    for u, f in dead:
        if u.budget:
            u.budget.event('reap_' + f, before=inventory(u))
        events.extend(u.event_log)
        if f == "crunch":
            events.append(f"BIG CRUNCH — {u.vacuum.label} vacuum (Z {u.metallicity:.2f})")
        elif f == "escape":
            events.append(f"DECOMPACTIFICATION — {u.vacuum.label} loses its four-dimensional spacetime")
        elif f == "heat":
            events.append(
                f"HEAT DEATH — a universe completes its chemistry (Z {u.metallicity:.2f}) and goes dark")
        else:
            events.append(
                f"UNIVERSE LOST — the last of its matter is gone (Z {u.metallicity:.2f})")
    if not state.universes:
        return events


def enforce_total_cloud_cap(state):
    """Trim the lowest-mass clouds across the whole multiverse when over the global cap
    (within-universe row order is preserved, as the old identity-filter did)."""
    total = sum(u.clouds.n for u in state.universes)
    if total <= MULTIVERSE_MAX_CLOUDS:
        return
    all_mass = np.concatenate([u.clouds.M for u in state.universes])
    order = np.argsort(-all_mass, kind='stable')
    keep_flat = np.zeros(total, dtype=bool)
    keep_flat[order[:MULTIVERSE_MAX_CLOUDS]] = True
    pos = 0
    for u in state.universes:
        n0 = u.clouds.n
        keep = keep_flat[pos:pos + n0]
        if u.timeline:
            resources.metrics(u)['global_trim'] += float(u.clouds.M[~keep].sum())
        if u.budget and not keep.all():
            u.budget.event('global_trim', before=rows(u.clouds, ~keep))
        u.clouds.keep(keep)
        pos += n0


def prune_child_links(state):
    """Close a hole's wormhole if its child universe no longer exists, freeing the hole to rip
    a new one later."""
    live = set(id(u) for u in state.universes)
    for u in state.universes:
        for bh in u.black_holes:
            if bh.child_universe is not None and id(bh.child_universe) not in live:
                bh.child_universe = None


def initialize_state(*, flux=None):
    state = SimulationState()
    state.universes.append(spawn_universe((SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2), flux=flux))
    return state
