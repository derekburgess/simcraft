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
    ({universe, body, mergerWaves, advanceVacuum, translate, processRips, reap, serialize,
      collide, driftSpeed, Math, dt: 1 / PHYSICS_HZ})
  `, {navigator: {hardwareConcurrency: 4}, TextEncoder});
  const {dt} = sim;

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
    u.vacuum.front = {x: 60, y: 0, radius: 70, target: -1};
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
    assert.equal(h.rip.vacuum.sector, -1);
    assert.equal(h.rip.vacuum.front, null);
    const record = sim.serialize(worlds);
    assert.equal(record[0], 6);
    sim.advanceVacuum(u, 2);
    assert.equal(u.vacuum.sector, -1);
    assert.equal(u.vacuum.front, null);
    assert.equal(record.length - sim.serialize(worlds).length, 25);
    assert.ok(Math.abs(sim.driftSpeed(2) - 1.5656784751189656) < 1e-12);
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
