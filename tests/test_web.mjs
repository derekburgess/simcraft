// Run with node --test tests/test_web.mjs. Exercise the actual standalone scripts.
import * as cohort from "../tools/shock_cohorts.mjs";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {runInNewContext} from "node:vm";

for (const file of ["index.html", "deploy.html"]) {
  const html = readFileSync(new URL("../web/" + file, import.meta.url), "utf8");
  const source = html.split("<script>")[1].split("</script>")[0];
  const core = source.slice(0, source.indexOf("const canvas ="));
  const sim = runInNewContext(core + `
    ({forceLookup, universe, body, mergerWaves, advanceVacuum, translate, processRips, reap, serialize,
      waveBounds, cloudWave, swept, localChance, Clouds, collide, preset, byFlux, inheritedWell, nucleate, initialWorlds, stepUniverse, Math, dt: 1 / PHYSICS_HZ})
  `, {navigator: {hardwareConcurrency: 4}, TextEncoder});
  const {dt} = sim;

  test(file + " — bounded pulse blocks preserve order, budget and row motion", () => {
    const {waveBounds, cloudWave, swept} = sim;
    const a = sim.universe(0,0).clouds;
    for (let i=0; i<2051; i++) a.add(i < 1024 ? 300 : 10, 0, 1, 0);
    for (const x of [0, 290]) {
      const b = structuredClone(a);
      const args = [x,0,10,5,600,1.5,dt,.15];
      const remaining = cloudWave(a, ...args, waveBounds(a));
      assert.equal(remaining, cloudWave(b, ...args));
      assert.deepEqual([...a.vx], [...b.vx]);
      assert.deepEqual([...a.shock], [...b.shock]);
      a.x.reverse();
    }
    assert.ok(swept(100, 0, 12000, 0, 1, dt));
    assert.ok(!swept(100, 2, 12000, 0, 1, dt));
  });

  test(file + " — isolated shock groups match per-row budget debits", () => {
    const g = {count: 3, x: 10, y: 0, mass: 1, element: 0, used: 0, age: 0, localTicks: 1,
      shock: 0, vx: 0, vy: 0};
    const groups = [g, {...g, count: 2, x: 0, y: 9}, g];
    const wave = {x: 0, y: 0, radius: 10, width: 5, strength: 600, exponent: 1.5, duration: 1.5};
    const c = sim.universe(0,0).clouds;
    for (const row of groups) for (let i=0; i<row.count; i++) c.add(row.x,row.y,1,0);
    const reference = sim.cloudWave(c,0,0,10,5,600,1.5,dt,.43);
    const result = cohort.pulse(groups, wave, dt, .43);
    assert.equal(result.energy, reference);
    const unpack = key => result.groups.flatMap(r => Array(r.count).fill(r[key]));
    for (const key of ["vx","vy","shock"]) assert.deepEqual(unpack(key), [...c[key].slice(0,c.n)]);
    assert.deepEqual(cohort.domains(result.groups), {ambient: 64, shock: 15});
    assert.equal(cohort.domains(cohort.decay(result.groups, 1.5)).shock, 0);
    const {parents,births} = cohort.emit([{...g, localTicks: 0},g], () => .25, sim.localChance,
      {minimum: 1, count: 10, chance: 1, minMass: 1, maxMass: 4, spread: 14, speed: .6});
    assert.equal(births.length, 3);
    assert.equal(parents[0].used, 0);
    assert.equal(parents[1].used, 1);
    const survivors = cohort.explicitMergers([{...g, shock: 1, used: 4}, {...g, count: 1}], sim, 0, 1);
    assert.equal(survivors.n, 2);
    assert.equal(survivors.emissions[0], 4);
    assert.equal(survivors.mass[0], 3);
  });

  // Keep configuration and seeded randomness isolated from other page tests.
  function experiment(options = "accounting=strict", cores = 4) {
    return runInNewContext(core + `
      let nextRender;
      configurePhysics(params);
      Math.random = () => .5;
      ({universe, body, matterRoot, matterLinks, advanceLifetimes, interactionDuration, collide, ledger,
        stepWorlds, processRips, getAccounting, serialize, Math, initialWorlds, enforceLimits,
        resourceReport, resetResources, history: magneticHistory, drawDue, randomState: () => randomState,
        evolveClouds, forceDraws: fn => { physicalRandom = fn; }})
    `, {navigator: {hardwareConcurrency: cores}, TextEncoder, params: new URLSearchParams(options)});
  }

  test(file + " — committed kicks survive separation and expire without feedback", () => {
    const options = "resources=resolved&seed=43";
    const x = experiment(options+"&historyWindow=3"), y = experiment(options);
    function setup(sim) {
      const u = sim.universe(0,0);
      u.ring.radii.fill(100);
      u.magnetars.push(sim.body("magnetar",-50,0,20));
      u.clouds.add(0,0,2,6);
      u.clouds.add(5,0,2,0);
      u.clouds.emissions.fill(10);
      return u;
    }
    const a = setup(x), b = setup(y), h = x.history, id = a.clouds.matterId[0];
    const key = [h.generation, a.resourceId, a.magnetars[0].id, id];
    b.clouds.reserve(4096);
    function step() {
      x.stepWorlds([a],dt);
      y.stepWorlds([b],dt);
      assert.deepEqual(Buffer.from(x.serialize([a])), Buffer.from(y.serialize([b])));
      assert.equal(x.randomState(),y.randomState());
    }
    step();
    assert.equal(h.pair(...key).count, 1);
    assert.equal(h.edges.get(a.resourceId).size, 1);
    h.kick(...key.slice(1));
    step();
    assert.equal(h.pair(...key).count, 2);
    for (const u of [a,b]) {
      u.clouds.x[0] = 85;
      u.magnetars[0].x = -85;
    }
    for (let i = 0; i < 2; i++) {
      step();
      assert.equal(x.resourceReport([a]).history.worlds[0].without_overlap,1);
      assert.equal(h.pair(...key).last,2);
    }
    step();
    assert.equal(h.expired,1);
    assert.equal(h.pair(...key), undefined);
    x.resetResources();
    assert.notEqual(h.generation, key[0]);
    assert.equal(h.peak,0);
  });

  test(file + " — merger, settlement, slot reuse and transfer keep identities isolated", () => {
    const x = experiment("resources=resolved&seed=9&historyWindow=5");
    const u = x.universe(0,0), v = x.universe(500,0), h = x.history, c = u.clouds;
    u.ring.radii.fill(100);
    u.magnetars.push(x.body("magnetar",-50,0,20));
    for (const px of [0,20]) c.add(px,0,2,6);
    c.emissions.fill(10);
    x.stepWorlds([u],dt);
    const [first, second] = c.matterId;
    assert.equal(h.edges.get(0).size,2);
    c.x[1] = c.x[0];
    c.y[1] = c.y[0];
    c.localTicks.fill(1);
    x.collide(c,1,false,null,u.stats,u.resourceId);
    u.magnetars[0].field = 0;
    x.stepWorlds([u],dt);
    assert.deepEqual([...h.ancestry[0]],[0,first,second]);
    assert.equal(h.edges.get(0).size,1);
    assert.equal(h.pair(h.generation,0,u.pulsars[0].id,first).count,2);
    c.add(30,0,1,0);
    assert.notEqual(c.matterId[1],second);
    c.copyTo(0,v.clouds);
    c.keep(i => i !== 0);
    x.stepWorlds([u,v],dt);
    assert.equal(h.edges.get(0).size+h.edges.get(1).size,0);
    assert.equal(h.retired,2);
  });

  test(file + " — history, universe and total stops roll back the entire tick", () => {
    assert.throws(() => experiment("resources=compact&historyWindow=2"),/history/);
    assert.throws(() => experiment("historyWindow=2&historyLimit=1"),/history/);
    for (const [resource, params] of [["history","historyLimit=1"], ["universes","limitUniverses=1"],
        ["total","limitLocal=2&limitTotal=2"]]) {
      const x = experiment("resources=resolved&seed=9&accounting=strict&historyWindow=2&"+params);
      const u = x.universe(0,0), worlds = [u];
      u.ring.radii.fill(100);
      u.clouds.add(0,0,2,6);
      u.clouds.add(20,0,2,6);
      u.clouds.emissions.fill(10);
      if (resource === "universes") {
        const h = x.body("hole",-50,0,190);
        u.holes.push(h);
        u.ripping.push(h);
      } else u.magnetars.push(x.body("magnetar",-50,0,20));
      if (resource === "total") {
        const v = x.universe(500,0);
        v.clouds.add(500,0,2,0);
        v.clouds.emissions.fill(10);
        worlds.push(v);
      }
      const signature = () => JSON.stringify([Array.from(x.serialize(worlds)), x.randomState(),
        worlds.map(w => [w.clouds.matterId, w.timeline.rate, w.timeline.depth, w.events, w.stats])]);
      const before = signature();
      assert.throws(() => x.stepWorlds(worlds,dt));
      const report = x.resourceReport(worlds);
      assert.equal(report.capacity.resource,resource);
      assert.equal(report.capacity.attempted_tick,1);
      assert.equal(report.completed_ticks,0);
      assert.equal(x.history.pending.size,0);
      assert.equal(x.history.edges.size,0);
      assert.equal(signature(),before);
    }
  });

  test(file + " — shared-site links use live masses and follow matter through transfers", () => {
    const x = experiment("resources=resolved&seed=13");
    const u = x.universe(0,0), child = x.universe(0,0);
    assert.equal(x.matterRoot(u), null);
    u.ring.radii.fill(100);
    for (const px of [0,1,75]) u.clouds.add(px,0,1,0);
    const tag = u.clouds.matterId[1];
    u.holes.push(x.body("hole",4,2,200));
    u.magnetars.push(x.body("magnetar",2,0,45));
    u.timeline.observe(u,0);
    const root = x.matterRoot(u);
    assert.equal(root.kind, "Black hole");
    const hits = [];
    const links = x.matterLinks(u,root,(px,py,w) => hits.push([px,py,w]));
    assert.equal(links.count,3);
    assert.equal(links.mass,47);
    assert.ok(hits.every(([px,py,w]) => px < 75 && w > 0 && w <= 1));
    assert.equal(x.matterRoot(u,null,{x:1,y:0}).id,tag);
    u.clouds.select([2,0,1]);
    assert.equal(x.matterRoot(u,tag).x,1);
    u.clouds.copyTo(2,child.clouds);
    u.clouds.select([0,1]);
    assert.equal(x.matterRoot(child,tag).id,tag);
    assert.equal(x.matterRoot(u,tag).id,root.id);
    u.holes[0].mass = 10;
    assert.equal(x.matterRoot(u).kind,"Magnetar");
    const preview = x.initialWorlds(new URLSearchParams("preview=cosmology"));
    assert.equal(new Set(preview.map(world => x.matterRoot(world).id)).size,4);
  });

  test(file + " — matter feedback is opt-in, bounded and uses the previous field", () => {
    for (const value of ["NaN","-1","1.1"]) assert.throws(() => experiment("matterCoupling="+value));
    function field(query) {
      const x = experiment("resources=resolved&seed=13"+query);
      const u = x.universe(0,0);
      u.ring.radii.fill(100);
      u.clouds.add(1,1,40,0);
      u.clouds.add(6,8,2,0);
      u.timeline.observe(u,0);
      u.timeline.observe(u,dt);
      return u.timeline;
    }
    const base = field(""), zero = field("&matterCoupling=0");
    const half = field("&matterCoupling=0.5"), full = field("&matterCoupling=1");
    assert.deepEqual([...base.depth],[...zero.depth]);
    assert.notDeepEqual([...base.rate],[...full.rate]);
    let weighted = 0;
    for (let i=0; i<base.depth.length; i++) {
      assert.ok(Math.abs(half.depth[i]-(base.depth[i]+full.depth[i])/2)<1e-14);
      if (!base.rho[i]) assert.equal(base.depth[i],full.depth[i]);
      weighted += full.rho[i];
    }
    assert.ok(Math.abs(weighted-42)<1e-12);
  });

  test(file + " — resource settings reject impossible limits and ignore hardware in bounded modes", () => {
    for (const invalid of ["resources=oops", "limitHoles=7", "resources=resolved&limitLocal=NaN",
      "resources=compact&limitTotal=4", "resources=compact&limitHoles=0"]) assert.throws(() => experiment(invalid));
    function replay(mode, cores, draw) {
      const x = experiment("resources=" + mode + "&seed=1337&accounting=strict", cores);
      let worlds = x.initialWorlds(new URLSearchParams("preview=cosmology"));
      for (let i = 0; i < 4; i++) {
        if (draw) x.drawDue(i*33, 33);
        worlds = x.stepWorlds(worlds, dt, 1);
      }
      assert.equal(x.resourceReport(worlds).policy.universes, 8);
      assert.equal(x.getAccounting().resources.completed_ticks, 4);
      return [Buffer.from(x.serialize(worlds)), x.randomState(), ...worlds.map(u => Array.from(u.timeline.years)),
        ...worlds.map(u => Array.from(u.clouds.tau.subarray(0, u.clouds.n)))];
    }
    assert.deepEqual(replay("resolved", 2, false), replay("compact", 64, true));
  });

  test(file + " — overflow restores random draws, bodies, clocks and accounting", () => {
    for (const mode of ["resolved", "compact"]) {
      const x = experiment("resources=" + mode + "&limitLocal=1&seed=19&accounting=strict");
      const u = x.universe(0, 0);
      u.ring.radii.fill(100);
      x.stepWorlds([u], dt, 3);
      u.dwarfs.push(x.body("dwarf", 0, 0, 15), x.body("dwarf", 1, 0, 15));
      function state() {
        return [x.randomState(), Buffer.from(x.serialize([u])), JSON.stringify(x.getAccounting()),
          Array.from(u.timeline.years), u.timeline.elapsed, u.dwarfs.map(d => [d.age, d.tau, d.removed])];
      }
      const before = state();
      for (let i = 0; i < 2; i++) {
        assert.throws(() => x.stepWorlds([u], dt, 3), /Cloud capacity/);
        assert.deepEqual(state(), before);
        assert.equal(u.budget, null);
        assert.equal(x.ledger.active.size, 0);
        assert.equal(x.resourceReport([u]).capacity_stops, 1);
      }
      x.resetResources();
      x.ledger.reset();
      x.stepWorlds([], dt);
      assert.equal(x.resourceReport([]).completed_ticks, 1);
    }
  });

  test(file + " — compaction preserves mass, momentum, position and lifetime", () => {
    const x = experiment("resources=compact&seed=9&limitLocal=1&accounting=strict");
    const u = x.universe(0, 0), c = u.clouds;
    c.add(19, 0, 2, 0, 0, .3);
    c.add(21, 0, 3, 0, 0, -.1);
    c.tau.set([1, 1.01]);
    assert.throws(() => x.enforceLimits([u]), /Cloud capacity/);
    c.emissions.fill(10);
    for (const key of ["star", "shock", "giant", "element", "civ"]) {
      c[key][0] = 1;
      assert.throws(() => x.enforceLimits([u]), /Cloud capacity/);
      c[key][0] = 0;
    }
    x.ledger.begin([u]);
    x.enforceLimits([u]);
    x.ledger.finish([u], dt);
    assert.equal(c.n, 1);
    assert.equal(c.mass[0], 5);
    assert.equal(c.x[0], 20.2);
    assert.ok(Math.abs(c.tau[0]-1.006) < 1e-12);
    assert.ok(Math.abs(c.vy[0]-.06) < 1e-12);
    assert.equal(u.stats.processed_mass, 5);
    assert.ok(x.getAccounting().global_balance.causes.cloud_reduction.kinetic < 0);
  });

  test(file + " — global quotas, blocked births and staged capacity", () => {
    const x = experiment("resources=compact&limitLocal=8&limitTotal=9&limitUniverses=2&seed=14");
    const worlds = [x.universe(0, 0), x.universe(500, 0)];
    for (const [i, u] of worlds.entries()) {
      for (let j = 0; j < (i ? 4 : 8); j++) u.clouds.add(i*500, 0, 2, 0);
      u.clouds.emissions.fill(10);
    }
    x.enforceLimits(worlds);
    assert.deepEqual(worlds.map(u => u.clouds.n), [6, 3]);
    const a = worlds[0], h = x.body("hole", 0, 0, 190);
    a.holes.push(h);
    a.ripping.push(h);
    x.processRips(worlds);
    assert.equal(a.ripping[0], h);
    assert.equal(a.stats.blocked_births, 1);
    assert.equal(h.rip, null);
    worlds.pop();
    x.processRips(worlds);
    assert.equal(h.rip, worlds[1]);
    assert.throws(() => a.clouds.reserve(32769), /staging/);
  });

  test(file + " — a rejected rip restores both endpoints, ledger and random state", () => {
    const x = experiment("resources=resolved&limitLocal=1&limitTotal=3&seed=1&accounting=strict");
    const u = x.universe(0, 0), worlds = [u], h = x.body("hole", 0, 0, 190);
    u.ring.radii.fill(100);
    u.holes.push(h);
    u.ripping.push(h);
    for (const p of [-80, -40, 40, 80]) u.clouds.add(p, 0, 2, 0);
    u.clouds.emissions.fill(10);
    const initial = Buffer.from(x.serialize(worlds)), random = x.randomState();
    assert.throws(() => x.stepWorlds(worlds, dt), /total 4\/3/);
    assert.equal(worlds.length, 1);
    assert.equal(h.rip, null);
    assert.equal(u.ripping[0], h);
    assert.equal(u.budget, null);
    assert.equal(x.ledger.active.size, 0);
    assert.equal(x.randomState(), random);
    assert.deepEqual(Buffer.from(x.serialize(worlds)), initial);
  });

  test(file + " — a sixth hole is allowed and an actual overflow stops", () => {
    function collapse(limit, draws = [0, .99]) {
      const x = experiment("resources=resolved&limitHoles=" + limit + "&seed=1");
      const u = x.universe(0, 0);
      for (let i = 0; i < 5; i++) u.holes.push(x.body("hole", 10*i, 0, 50));
      u.clouds.add(80, 0, 48, 0);
      x.forceDraws(() => draws.shift() ?? .5);
      x.evolveClouds(u, dt);
      return u;
    }
    assert.equal(collapse(6).holes.length, 6);
    assert.equal(collapse(5, [.99, 0]).stats.supernovae, 1);
    assert.throws(() => collapse(5), /Black-hole ceiling/);

    const x = experiment("resources=resolved&limitHoles=5&seed=1&historyWindow=3&accounting=strict");
    const u = x.universe(0,0);
    for (let i = 0; i < 5; i++) u.holes.push(x.body("hole",10*i,0,50));
    u.clouds.add(80,0,48,0);
    u.collapse = 100000;
    const before = Buffer.from(x.serialize([u]));
    x.forceDraws(() => .99);
    assert.throws(() => x.stepWorlds([u],dt),/Black-hole ceiling/);
    assert.deepEqual(Buffer.from(x.serialize([u])),before);
    assert.equal(x.resourceReport([u]).capacity.requested,6);
    assert.equal(x.ledger.active.size,0);
  });

  test(file + " — rejected observations leave grids, ages and budgets ready to retry", () => {
    function run(reject) {
      const x = experiment(), worlds = [x.universe(0, 0), x.universe(500, 0)];
      for (const u of worlds) {
        u.ring.radii.fill(100);
        u.clouds.add(u.ring.x, 0, 5, 0);
        u.timeline.observe(u, 0);
      }
      if (reject) {
        const t = worlds[1].timeline, observe = t.observe;
        t.observe = function(...args) {
          observe.apply(this, args);
          this.rate.fill(-1);
        };
        assert.throws(() => x.stepWorlds(worlds, dt, 10), /duration/);
        delete t.observe;
        assert.equal(x.getAccounting(), null);
        assert.equal(x.ledger.active.size, 0);
        for (const u of worlds) {
          assert.equal(u.budget, null);
          assert.equal(u.timeline.elapsed, 0);
          assert.ok(u.timeline.years.every(y => y === 0));
          assert.equal(u.clouds.tau[0], 0);
        }
      }
      x.stepWorlds(worlds, dt, 10);
      return [Buffer.from(x.serialize(worlds)), JSON.stringify(x.getAccounting()),
        ...worlds.map(u => Array.from(u.timeline.years))];
    }
    assert.deepEqual(run(true), run(false));
  });

  test(file + " — global mass excludes internal transfers and checks each category", () => {
    for (const sign of [-1, 1, 0]) {
      const x = experiment(), u = x.universe(0, 0);
      u.clouds.add(0, 0, 5, 0);
      x.ledger.begin([u]);
      const matter = {mass: 5, px: 0, py: 0, orbital_lz: 0, kinetic: 0};
      if (sign <= 0) u.budget.event("stream", matter, undefined, true);
      if (sign >= 0) u.budget.event("rip", undefined, matter, true);
      u.clouds.mass[0] += sign * 5;
      assert.throws(() => x.ledger.finish([u], dt), /tick 1.*transfer imbalance/);
      const report = x.getAccounting(), global = report.global_balance;
      assert.equal(report.universes[0].breached, false);
      assert.equal(global.first_offending_tick, 1);
      assert.equal(global.residual.mass, sign * 5);
      assert.equal(global.transfer_imbalance, sign * 5);
      assert.ok(global.breached && report.failure_reasons.length);
      if (!sign) {
        assert.equal(global.transfer_by_cause.stream, -5);
        assert.equal(global.transfer_by_cause.rip, 5);
      }
    }
  });

  test(file + " — opposite local faults remain visible when global mass balances", () => {
    const x = experiment(), worlds = [x.universe(0, 0), x.universe(500, 0)];
    for (const u of worlds) u.clouds.add(0, 0, 5, 0);
    x.ledger.begin(worlds);
    worlds[0].clouds.mass[0]++;
    worlds[1].clouds.mass[0]--;
    assert.throws(() => x.ledger.finish(worlds, dt), /tick 1.*local mass residual/);
    const report = x.getAccounting();
    assert.equal(report.global_balance.residual.mass, 0);
    assert.ok(report.universes.every(u => u.breached));
  });

  test(file + " — lifetime follows the path and survives storage changes", () => {
    const x = experiment(), u = x.universe(0, 0), c = u.clouds;
    u.timeline.observe = () => {};
    u.timeline.radius = 100;
    u.timeline.rate.fill(.5);
    u.timeline.rate[0] = 1;
    c.add(-100, -100, 1, 0);
    c.add(100, 100, 1, 0);
    u.dwarfs.push(x.body("dwarf", 0, 0, 10));
    for (let i = 0; i < 120; i++) x.advanceLifetimes([u], dt);
    assert.ok(Math.abs(c.tau[0] - 2) < 1e-12 && Math.abs(c.tau[1] - 1) < 1e-12);
    c.x.subarray(0, 2).reverse();
    c.y.subarray(0, 2).reverse();
    for (let i = 0; i < 60; i++) x.advanceLifetimes([u], dt);
    assert.ok(Math.abs(c.tau[0] - 2.5) < 1e-12 && Math.abs(c.tau[1] - 2) < 1e-12);
    assert.ok(Math.abs(u.dwarfs[0].tau - 1.5) < 1e-12);
    const ages = c.tau.slice();
    u.timeline.rate[0] = -1;
    assert.throws(() => x.advanceLifetimes([u], dt), /duration/);
    assert.deepEqual(c.tau, ages);
    c.reserve(512);
    c.select([1, 0]);
    c.keep(i => i === 1);
    c.add(1, 2, 3, 0);
    assert.equal(c.tau[0], ages[0]);
    assert.equal(c.tau[1], 0);
  });

  test(file + " — symmetric interaction rules, clipping and inelastic losses", () => {
    for (const [rule, value] of Object.entries({arithmetic: 2.5, geometric: 2, harmonic: 1.6, slowest: 1, fastest: 4})) {
      const {interactionDuration: pair} = experiment("interactionRule=" + rule);
      assert.equal(pair(1, 4), value);
      assert.equal(pair(4, 1), value);
      assert.equal(pair(0, 0), 0);
      assert.equal(pair(.31, .31), .31);
    }
    assert.throws(() => experiment("interactionRule=invalid"), /Unknown interaction/);
    for (const shock of [false, true]) {
      const x = experiment(), u = x.universe(0, 0), c = u.clouds;
      c.add(0, 0, 25, 0, 1);
      c.add(0, 0, 25, 0, -1);
      c.tau.set([5, 9]);
      c.shock.fill(1);
      x.ledger.begin([u]);
      x.collide(c, 1, shock, u.budget);
      x.ledger.finish([u], dt);
      const report = x.getAccounting().global_balance;
      assert.equal(c.n, 1);
      assert.equal(c.tau[0], 5);
      assert.equal(report.removed, 2);
      assert.equal(report.causes[shock ? "shock_merge" : "cloud_merge"].kinetic, -25);
      assert.equal(report.residual.mass, 0);
    }
  });

  test(file + " — rip transports five units and preserves ages", () => {
    const x = experiment(), u = x.universe(0, 0), worlds = [u];
    u.ring.radii.fill(120);
    for (const p of [-40, 40]) u.clouds.add(p, 0, 5, 0, 1);
    u.clouds.tau.fill(7);
    const hole = x.body("hole", 0, 0, 190);
    u.holes.push(hole);
    u.ripping.push(hole);
    x.ledger.begin(worlds);
    x.processRips(worlds);
    x.ledger.finish(worlds, dt);
    const report = x.getAccounting();
    assert.equal(report.universes[0].exported, 5);
    assert.equal(report.universes[1].imported, 5);
    assert.equal(report.universes[1].lifetime.mean, 7);
    assert.equal(report.global_balance.residual.mass, 0);
    assert.equal(report.global_balance.opening.mass, report.global_balance.closing.mass);
    assert.ok(Math.abs(report.global_balance.residual.px) < 1e-12);
  });

  test(file + " — streams advance once in either order and strict reports survive reset", () => {
    for (const reverse of [false, true]) {
      const x = experiment(), a = x.universe(0, 0), b = x.universe(600, 0);
      for (const u of [a, b]) {
        u.ring.radii.fill(120);
        u.timeline.observe(u, 0);
      }
      const h = x.body("hole", 0, 0, 70);
      h.rip = b;
      a.holes.push(h);
      a.clouds.add(0, 0, 5, 0);
      a.clouds.tau[0] = 3;
      const worlds = x.stepWorlds(reverse ? [b, a] : [a, b], dt);
      const report = x.getAccounting();
      assert.equal(report.global_balance.causes.stream.imported, 5);
      assert.equal(report.global_balance.causes.stream.exported, 5);
      assert.equal(b.clouds.tau[0], 3 + dt * a.timeline.localRate(a.ring, h));
      assert.equal(report.breached, false);
      report.tick = 99;
      assert.equal(x.getAccounting().tick, 1);
      x.ledger.begin(worlds);
      b.clouds.mass[0] += 3;
      assert.throws(() => x.ledger.finish(worlds, dt), /tick 2/);
      x.ledger.reset();
      assert.equal(x.getAccounting(), null);
      const prior = x.getAccounting(true).global_balance;
      assert.equal(prior.first_offending_tick, 2);
      assert.equal(prior.residual.mass, 3);
    }
  });

  test(file + " — clipping, stellar boosts and universe removal are separate flows", () => {
    const x = experiment(), u = x.universe(0, 0), c = u.clouds;
    c.add(0, 0, 47, 0);
    c.star[0] = 0;
    c.add(1, 1, 51, 0);
    x.ledger.begin([u]);
    c.refresh(u.budget);
    x.ledger.finish([u], dt);
    const first = x.getAccounting().global_balance;
    assert.equal(first.causes.protostar_net_boost.created, 1);
    assert.equal(first.causes.cloud_clip.removed, 3);
    assert.equal(first.residual.mass, 0);
    u.vacuum.escape = 1;
    assert.equal(x.stepWorlds([u], dt).length, 0);
    const final = x.getAccounting();
    assert.equal(final.global_balance.causes.reap.removed, 96);
    assert.equal(final.global_balance.totals.cloud_clip.removed, 3);
    assert.equal(final.universes[0].alive, false);
    assert.equal(final.universes[0].lifetime.mean, null);
  });

  test(file + " — captures and new remnants reconcile at compaction", () => {
    const x = experiment(), u = x.universe(0, 0);
    u.ring.radii.fill(150);
    u.holes.push(x.body("hole", 0, 0, 70));
    u.clouds.add(0, 0, 5, 0);
    u.magnetars.push(x.body("magnetar", 90, 0, 20));
    u.magnetars[0].field = 0;
    u.dwarfs.push(x.body("dwarf", -90, 1, 15), x.body("dwarf", -90, 0, 15));
    x.stepWorlds([u], dt);
    const {causes, residual} = x.getAccounting().global_balance;
    assert.equal(causes.cloud_capture.removed, 5);
    assert.ok(causes.accretion_growth.created > 0);
    assert.ok(causes.hole_decay.removed > 0);
    assert.equal(causes.type_ia.input_mass, 30);
    assert.ok(causes.type_ia.output_mass > 0);
    assert.equal(causes.magnetar_settlement.mass, 0);
    assert.equal(u.pulsars[0].tau, 0);
    assert.ok(u.clouds.tau.subarray(0, u.clouds.n).every(t => t === 0));
    for (const value of Object.values(residual)) assert.ok(Math.abs(value) < 1e-8);
  });

  test(file + " — accounting leaves trajectories and random draws unchanged", () => {
    function run(options) {
      const x = experiment(options);
      let state = 100;
      x.Math.random = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32;
      let worlds = x.initialWorlds(new URLSearchParams("preview=cosmology"));
      for (let i = 0; i < 5; i++) worlds = x.stepWorlds(worlds, dt);
      assert.equal(x.getAccounting()?.breached, options ? false : undefined);
      return [state, Buffer.from(x.serialize(worlds))];
    }
    assert.deepEqual(run(""), run("accounting=strict"));
  });

  test(file + " — Python force snapshots agree for all lookups without moving clocks", () => {
    const fixtures = JSON.parse(readFileSync(new URL("../experiments/force_audit/fixtures.json", import.meta.url)));
    for (const f of fixtures) {
      const u = sim.universe(...f.center), t = u.timeline, c = u.clouds;
      t.radius = f.radius;
      t.depth.set(f.depth.flat());
      t.potential.set(f.weights.flat());
      t.project();
      const rate = t.rate.slice(), gx = t.gx.slice(), gy = t.gy.slice();
      f.mass.forEach((m, i) => c.add(f.x[i], f.y[i], m, 0));
      for (const [label, expected] of Object.entries(f.expected)) {
        const method = label === "direct" ? undefined : sim.forceLookup("sampled", +label);
        c.vx.fill(0);
        c.vy.fill(0);
        t.kick(c, u.ring, dt, method);
        for (const [axis, v] of [c.vx, c.vy].entries()) {
          for (let i = 0; i < c.n; i++) {
            assert.ok(Math.abs(v[i] / dt - expected[axis][i]) < 1e-11, label + " cloud " + i);
          }
        }
        assert.deepEqual(t.rate, rate);
        assert.deepEqual(t.gx, gx);
        assert.deepEqual(t.gy, gy);
      }
    }
  });

  test(file + " — coupled spline and gradients match the Python 19x19 field", () => {
    const u = sim.universe(0, 0), c = u.clouds, t = u.timeline;
    u.ring.radii.fill(100);
    c.add(-21, 14, 23, 0);
    c.add(9, 5, 10, 0);
    c.add(57, -32, 37, 0);
    t.observe(u, 0);
    c.x[1] += 5;
    t.observe(u, dt, 100);
    t.kick(c, u.ring, dt);
    // Reference from Experiment("coupled") after moving the middle cloud one tick.
    const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12,
      actual + " differs from " + expected);
    close(t.meanRate, .9887583447243542);
    close(t.rate[180], .9480883216906022);
    close(t.years[180], t.rate[180] * 100);
    close(t.gx[180], 3.6386794679729717e-6);
    close(t.gy[180], .002529809658367529);
    assert.ok(c.vx[0] < 0 && c.vx[2] > 0);
    for (const v of [c.vx, c.vy]) close(v[0] * 23 + v[1] * 10 + v[2] * 37, 0);
  });

  test(file + " — hidden clocks still affect aging and pair probabilities", () => {
    const u = sim.universe(0, 0), c = u.clouds;
    u.ring.radii.fill(100);
    c.add(0, 0, 12, 0);
    c.add(0, 0, 12, 0);
    c.localTicks.fill(0);
    sim.collide(c, 1, false);
    assert.equal(c.n, 2);
    const dwarf = sim.body("dwarf", 0, 0, 10);
    u.dwarfs.push(dwarf);
    sim.stepUniverse(u, dt, 50);
    assert.ok(dwarf.age > 0 && dwarf.age < dt);
    assert.ok(u.timeline.years[180] > 0 && u.timeline.years[180] < 50);
  });

  test(file + " — grids precede all entities and deployment has no panels", () => {
    assert.doesNotMatch(html, /id="(vacuum|inspector)"|inspectVacuum|toggle\("vacuum"\)|V inspect vacuum/);
    const render = source.slice(source.indexOf("function render(now)"));
    assert.match(render, /drawGrids\(bounds\);[\s\S]*drawClouds\(u.clouds/);
    assert.match(render, /drawMatterLinks\(bounds[\s\S]*drawClouds\(u.clouds[\s\S]*drawMatterMarkers\(markers/);
    if (file === "deploy.html") {
      assert.match(render, /const markers = drawMatterLinks\(bounds\);/);
      assert.doesNotMatch(html, /matter-panel|addEventListener\("keydown"/);
      assert.match(render, /^  drawGrids\(bounds\);/m);
      assert.doesNotMatch(html, /id="(inspector|clock-panel|legend)"|drawClocks\(/);
    } else {
      assert.match(render, /if \(flags.clocks\) drawGrids/);
      assert.match(html, /T grids and clocks/);
      assert.ok(html.indexOf("Decompactification") < html.indexOf("Molecular clouds"));
    }
  });

  test(file + " — an off-center merger hits each moving vertex once", () => {
    const u = sim.universe(0, 0);
    const r = u.ring;
    r.radii.fill(160);
    r.max = 160;
    const wave = [80, 0, 0, 42];
    u.pulses.push(wave);
    for (let i = 0; i < 300 && wave[2] < 100; i++) sim.mergerWaves(u, dt);
    const near = r.velocity[0], far = r.velocity.length / 2;
    assert.ok(near > 0);
    assert.equal(r.velocity[far], 0);
    r.radii.fill(200);
    r.max = 200;
    sim.translate(u, 30, -72);
    for (let i = 0; i < 300 && u.pulses.length; i++) sim.mergerWaves(u, dt);
    assert.equal(u.pulses.length, 0);
    assert.equal(r.velocity[0], near);
    assert.ok(r.velocity[far] > 0 && r.velocity[far] < near);
  });

  test(file + " — a decay front moves with its universe and changes gas locally", () => {
    const u = sim.universe(0, 0);
    u.ring.radii.fill(120);
    u.clouds.add(60, 0, 1, 0);
    u.clouds.add(-60, 0, 1, 0);
    u.clouds.add(60, 0, 40, 0);
    u.vacuum.front = {x: 60, y: 0, radius: 70, target: sim.byFlux.get(79704)};
    sim.translate(u, 11, 32);
    sim.advanceVacuum(u, dt);
    assert.equal(u.vacuum.front.x, 71);
    assert.ok(u.clouds.x[0] < 71);
    assert.equal(u.clouds.x[1], -49);
    assert.equal(u.clouds.x[2], 71);
    assert.ok(u.ring.radii[0] < 120);
    assert.equal(u.ring.radii[120], 120);
    const h = sim.body("hole", 71, 32, 190);
    u.holes.push(h);
    u.ripping.push(h);
    const worlds = [u];
    const original = sim.Math.random;
    try {
      sim.Math.random = () => 0.5; // Suppress mutation at the rip.
      sim.processRips(worlds);
    } finally {
      sim.Math.random = original;
    }
    assert.equal(h.rip.vacuum.well.flux, 79704);
    assert.ok(h.rip.vacuum.theta > 0);
    assert.notEqual(h.rip.timeline, u.timeline);
    assert.ok(h.rip.timeline.radius > 0);
    assert.ok(h.rip.timeline.years.every(age => age === 0));
    assert.equal(h.rip.vacuum.front, null);
    const record = sim.serialize(worlds);
    assert.equal(record[0], 7);
    const view = new DataView(record.buffer);
    const offset = 29 + 24 + 32;
    assert.equal(view.getUint32(offset, true), 79856);
    assert.equal(view.getFloat64(offset + 12, true), -1);
    assert.equal(view.getUint32(offset + 21, true), 79704);
    sim.advanceVacuum(u, 2);
    assert.equal(u.vacuum.well.flux, 79704);
    assert.equal(u.vacuum.front, null);
    assert.equal(record.length - sim.serialize(worlds).length, 28);
    assert.ok(Math.abs(sim.preset(2).speed - 0.26948369536509914) < 1e-12);
  });

  test(file + " — all 97 relaxed wells order energy, escape barrier and drift", () => {
    assert.equal(sim.byFlux.size, 97);
    for (let g = 79432; g <= 80200; g += 8) {
      const well = sim.byFlux.get(g);
      assert.ok(well.escapeVolume > 1 && well.barrier > 0 && well.fusion > 0);
      if (g === 79432) continue;
      const before = sim.byFlux.get(g - 8);
      assert.ok(before.energy < well.energy && before.speed < well.speed);
      assert.ok(before.barrier > well.barrier && before.fusion > well.fusion);
    }
    assert.equal(sim.preset(0).flux, 79856);
    assert.equal(sim.preset(0).speed, 0);
    assert.equal(sim.preset(1).speed, 0.18);
    assert.equal(sim.byFlux.get(79968).energy, 7.0189788e-35);
  });

  test(file + " — local flux, fine mutations and band jumps survive a rip", () => {
    const v = sim.universe(0, 0, sim.byFlux.get(80200)).vacuum;
    v.front = {x: 30, y: 0, radius: 10, target: sim.byFlux.get(79976)};
    const original = sim.Math.random;
    try {
      sim.Math.random = () => 0.5;
      assert.equal(sim.inheritedWell(v, 30, 0).flux, 79976);
      assert.equal(sim.inheritedWell(v, 0, 0).flux, 80200);
      sim.Math.random = () => 0;
      assert.equal(sim.inheritedWell(v, 0, 0).flux, 80192);
      assert.equal(sim.inheritedWell(v, 30, 0).flux, 79968);
      const draws = [0, 0.9, 0, 0];
      sim.Math.random = () => draws.shift();
      assert.equal(sim.inheritedWell(v, 30, 0).flux, 79856);
      assert.equal(v.well.flux, 80200);
    } finally {
      sim.Math.random = original;
    }
  });

  test(file + " — inflation scales loose gas, ends once and preserves orbits", () => {
    const u = sim.universe(0, 0);
    u.ring.radii.fill(60);
    u.vacuum.theta = 2;
    u.clouds.add(30, 0, 1, 0);
    u.clouds.add(0, 30, 40, 0);
    sim.advanceVacuum(u, 4);
    assert.equal(u.vacuum.theta, 0);
    assert.equal(u.clouds.y[1], 30);
    assert.ok(u.clouds.x[0] > 30);
    assert.ok(Math.abs(u.clouds.x[0] / u.ring.max - 0.5) < 1e-12);
    assert.match(u.events.at(-1), /INFLATION ENDS/);
  });

  test(file + " — escape competes with decay and dissolves the last ring", () => {
    const deep = sim.universe(0, 0, sim.preset(1)), shallow = sim.universe(0, 0, sim.byFlux.get(80200));
    const original = sim.Math.random;
    try {
      sim.Math.random = () => 0.05;
      for (const u of [deep, shallow]) {
        u.clouds.add(0, 0, 1, 0);
        sim.advanceVacuum(u, 1);
      }
    } finally {
      sim.Math.random = original;
    }
    assert.equal(deep.vacuum.escape, null);
    assert.equal(shallow.vacuum.escape, 0);
    sim.nucleate(shallow);
    assert.equal(shallow.vacuum.front, null);
    const record = sim.serialize([shallow]);
    for (let i = 0; i < 179; i++) sim.stepUniverse(shallow, dt);
    assert.equal(sim.reap([shallow]).length, 1);
    assert.notDeepEqual(sim.serialize([shallow]), record);
    sim.stepUniverse(shallow, dt);
    const log = [];
    assert.equal(sim.reap([shallow], log).length, 0);
    assert.match(log.at(-1), /DECOMPACTIFICATION/);
    const h = sim.body("hole", 0, 0, 100);
    h.rip = shallow;
    deep.holes.push(h);
    assert.equal(sim.reap([deep, shallow]).length, 1);
    assert.equal(h.rip, null);
  });

  test(file + " — custom Big Bang and preview match the Python presets", () => {
    const [custom] = sim.initialWorlds(new URLSearchParams("flux=80200"));
    assert.equal(custom.vacuum.well.flux, 80200);
    assert.ok(custom.vacuum.theta > 0);
    const [ordinary] = sim.initialWorlds(new URLSearchParams("flux=bad"));
    assert.equal(ordinary.vacuum.well.flux, 79856);
    const [pulse, decay, inflation, escape] = sim.initialWorlds(new URLSearchParams("preview=cosmology"));
    assert.equal(pulse.pulses.length, 1);
    assert.equal(decay.vacuum.front.target.sector, -1);
    assert.ok(inflation.vacuum.theta > 0);
    assert.equal(escape.vacuum.escape, 0);
  });

  test(file + " — the last empty ring lingers unless it crunches", () => {
    const u = sim.universe(0, 0), log = [];
    assert.equal(sim.reap([u]).length, 1);
    u.ring.radii.fill(7);
    assert.equal(sim.reap([u], log).length, 0);
    assert.match(log.at(-1), /BIG CRUNCH/);
  });

  test(file + " — only shocked, overlapping rows merge and conserve momentum", () => {
    const c = sim.universe(0, 0).clouds;
    c.add(0, 0, 2, 0, 4, 0);
    c.add(0, 0, 3, 0);
    c.add(500, 0, 1, 0);
    c.add(0, 0, 2, 0, -2, 0);
    c.shock[0] = c.shock[2] = c.shock[3] = 1;
    sim.collide(c, 1, true);
    assert.equal(c.n, 3);
    assert.deepEqual(Array.from(c.mass.slice(0, c.n)), [4, 3, 1]);
    assert.equal(c.vx[0], 1);
  });
}
