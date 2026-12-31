// Run against an extracted reference tree. Compare the canvas without encoding HUD time.
const {chromium} = require("playwright-core");
const {readFileSync} = require("node:fs");
const {createHash} = require("node:crypto");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({headless:true});
  try {
    for (const page of ["index", "deploy"]) {
      const runs = {};
      for (const mode of ["reference", "current", "history", "translated"]) {
        const tab = await browser.newPage({viewport:{width:1280,height:720}, deviceScaleFactor:1});
        const root = mode === "reference" ? process.argv[2] : ".";
        let html = readFileSync(root+"/web/"+page+".html","utf8");
        const shift = mode === "translated" ? 64 : 0;
        if (shift) html = html.replace("displayProjection = Object.freeze({x:0,", "displayProjection = Object.freeze({x:64,");
        await tab.route("http://simcraft.test/**", r => r.fulfill({contentType:"text/html",body:html}));
        await tab.addInitScript(() => {window.requestAnimationFrame = () => 0;});
        await tab.goto("http://simcraft.test/?worker=0&resources=resolved&seed=13001" +
          (mode === "history" ? "&historyWindow=60" : ""));
        const hashes = runs[mode] = [];
        async function frame() {
          const data = await tab.evaluate(() => {
            const snapshot = () => JSON.stringify([randomState, Array.from(serialize(universes))]);
            const before = snapshot();
            render(1234);
            if (before !== snapshot()) throw Error("drawing mutated state");
            return [canvas.toDataURL(), before];
          });
          hashes.push(data.map(s => createHash("sha256").update(s).digest("hex")));
        }
        await tab.evaluate(async historyEnabled => {
          universes[0].magnetars.push(body("magnetar",worldX,worldY,20));
          universes[0].clouds.add(worldX+20,worldY,2,6);
          if (historyEnabled) {
            const code = [coreSource, "let universes, ticker, age, emptyTime;", step.toString(),
              "(" + workerMain.toString() + ")();"].join("\n");
            const url = URL.createObjectURL(new Blob([code], {type:"text/javascript"}));
            const worker = new Worker(url);
            const result = new Promise((resolve,reject) => {
              worker.onerror = e => reject(Error(e.message));
              worker.onmessage = ({data}) => data.ready ? worker.postMessage({ticks:1}) : resolve(data);
            });
            worker.postMessage({init:true, params:launchParams.toString(), policy, universes,
              historyGeneration:magneticHistory.generation, age:0, ticker:[], emptyTime, runStats,
              nextBodyId, randomState});
            step(1/PHYSICS_HZ);
            const data = await result;
            worker.terminate();
            URL.revokeObjectURL(url);
            const digest = (worlds, stats, rng) => JSON.stringify([Array.from(serialize(worlds)), stats, rng]);
            if (!runStats.history.peak_edges || digest(universes,runStats,randomState) !==
                digest(data.universes,data.runStats,data.randomState)) throw Error("worker replay mismatch");
          } else step(1/PHYSICS_HZ);
          const u = universe(worldX+410, worldY);
          u.holes.push(body("hole", worldX+410, worldY, 150));
          u.clouds.add(worldX+474,worldY,2,0);
          u.pulses.push([worldX+410,worldY,68,120]);
          u.timeline.observe(u,0);
          universes.push(u);
        }, mode === "history");
        await frame();
        if (page === "index") {
          await tab.mouse.click(1050+shift,360);
          assert.ok(await tab.evaluate(() => selectedMatter === universes[1].holes[0].id));
          await tab.evaluate(() => {flags.clocks = true;});
          await frame();
          await tab.evaluate(() => {flags.matter = false; zoomBy(1.2,950,360);
            Object.assign(view,{x:view.tx,y:view.ty,zoom:view.tz});});
          assert.equal(await tab.evaluate(() => view.x-worldX),310);
          await frame();
        }
        await tab.close();
      }
      assert.deepEqual(runs.current,runs.reference);
      assert.deepEqual(runs.history,runs.current);
      runs.translated.forEach(([pixels,state],i) => {
        assert.notEqual(pixels,runs.current[i][0]);
        assert.equal(state,runs.current[i][1]);
      });
      console.log(page, runs.current.map(row => row[0]));
    }
  } finally {await browser.close();}
})().catch(e => {console.error(e); process.exitCode=1;});
