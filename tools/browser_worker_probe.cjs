// Optional Playwright smoke test for file:// startup, restart and worker fallback.
const {chromium} = require("playwright-core");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({headless: true});
  try {
    for (const name of ["index", "deploy"]) {
      for (const mode of ["default", "inline", "fallback", "worker", "capacity"]) {
        const page = await browser.newPage({viewport: {width: 1280, height: 720}});
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        if (mode === "fallback") await page.addInitScript(() => { window.Worker = undefined; });
        const params = mode === "default" ? "" : mode === "inline" ? "?worker=0" :
          mode === "fallback" ? "" : "?worker=1&profile=1&resources=resolved&historyWindow=60&seed=1&" +
          (mode === "capacity" ? "accounting=strict&limitLocal=1" : "limitLocal=32000&limitTotal=32000&limitHoles=128");
        await page.goto(pathToFileURL("web/"+name+".html").href+params);
        const report = () => page.evaluate(() => window.simcraft.getPerformance());
        await page.waitForFunction(() => {
          const r = window.simcraft.getPerformance();
          return r.completed_ticks >= 5 || r.stop_reason;
        });
        let r = await report();
        assert.equal(r.worker, mode !== "fallback" && mode !== "inline");
        if (mode !== "worker" && mode !== "capacity") assert.equal(r.policy.mode, "legacy");
        if (mode === "capacity") {
          assert.ok(r.stop_reason);
          assert.equal(r.completed_ticks, 0);
          assert.equal(await page.evaluate(() => window.simcraft.getAccounting()), null);
        } else {
          if (mode === "worker") {
            assert.ok(r.profile.passes.length > 0);
            assert.equal(r.history.window, 60);
          }
          assert.equal(await page.evaluate(() => window.simcraft.getCensus()[0].length), 4);
          await page.waitForTimeout(mode === "worker" ? Number(process.env.PROBE_MS || 5000) : 1300);
          r = await report();
          assert.ok(r.completed_ticks > 5);
          if (name === "index" && mode === "default") {
            await page.keyboard.press("Space");
            await page.waitForFunction(() => window.simcraft.getPerformance().paused);
            await page.waitForTimeout(400);
            const paused = await report();
            await page.waitForTimeout(200);
            assert.equal((await report()).completed_ticks, paused.completed_ticks);
            await page.keyboard.press("r");
            await page.waitForFunction(gen => {
              const next = window.simcraft.getPerformance();
              return next.generation > gen && next.completed_ticks > 0 && !next.paused;
            }, r.generation);
            const matter = page.locator("#matter-panel");
            await matter.waitFor({state:"visible"});
            assert.doesNotMatch(await matter.innerText(), /Following|Largest mass|Shared sites/);
            await page.keyboard.press("e");
            await matter.waitFor({state:"hidden"});
            await page.keyboard.press("e");
            await matter.waitFor({state:"visible"});
            await page.mouse.click(640,360);
            assert.ok(await page.evaluate(() => selectedMatter !== null));
            await page.mouse.click(640,360,{button:"right"});
            assert.equal(await page.evaluate(() => selectedMatter), null);
            await page.keyboard.press("t");
            await page.locator("#clock-panel").waitFor({state:"visible"});
            const clock = await page.locator("#clock-panel").boundingBox();
            assert.ok((await matter.boundingBox()).y >= clock.y + clock.height);
            await page.mouse.click(640,360);
            assert.equal(await page.evaluate(() => selectedMatter), null);
          }
          if (name === "deploy") assert.match(await page.evaluate(() => window.simcraft.getRandomNumber()), /^\d{42}$/);
        }
        assert.deepEqual(errors, []);
        console.log(JSON.stringify({name, mode, ticks:r.completed_ticks, pacing:r.pacing,
          age:r.snapshot_ms, transfer:r.transfer_ms, stop:r.stop_reason}));
        await page.close();
      }
    }
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
