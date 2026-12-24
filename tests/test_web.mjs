// Run with node --test tests/test_web.mjs. Exercise the actual standalone scripts.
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
      collide, preset, byFlux, inheritedWell, nucleate, initialWorlds, stepUniverse, Math, dt: 1 / PHYSICS_HZ})
  `, {navigator: {hardwareConcurrency: 4}, TextEncoder});
  const {dt} = sim;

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
    const render = source.slice(source.indexOf("function render(now)"));
    assert.match(render, /drawGrids\(bounds\);[\s\S]*drawClouds\(u.clouds/);
    if (file === "deploy.html") {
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
