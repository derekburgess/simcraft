// Isolated run-length prototype. No imports from the animation loop.
// Local time is in baseline ticks, as in the offline pages.
const keys = ["x","y","vx","vy","mass","element","used","age","localTicks","shock"];

export function pack(groups) {
  const result = [];
  for (const g of groups) {
    if (!Number.isSafeInteger(g.count) || g.count < 1 || !keys.every(k => Number.isFinite(g[k])))
      throw new RangeError("Invalid group");
    const last = result.at(-1);
    if (last && keys.every(k => g[k] === last[k])) last.count += g.count;
    else result.push({...g});
  }
  return result;
}

export function pulse(groups, wave, dt, energy = Infinity) {
  const {x, y, radius, width, strength, exponent, duration} = wave;
  const result = [];
  for (const g of groups) {
    const dx = g.x-x, dy = g.y-y, distance = Math.sqrt(dx*dx+dy*dy);
    const gap = Math.abs(distance-radius);
    if (distance === 0 || gap >= width || energy <= 0) {
      result.push(g);
      continue;
    }
    const kick = strength*(1-gap/width)*dt/(gap+1)**exponent;
    let count = g.count;
    if (Number.isFinite(energy)) {
      count = 0;
      while (count < g.count && energy > 0) {
        energy -= kick*.01;
        count++;
      }
    }
    result.push({...g, count, shock: duration, vx: g.vx+dx/distance*kick, vy: g.vy+dy/distance*kick});
    if (count < g.count) result.push({...g, count: g.count-count});
  }
  return {groups: result, energy};
}

export function decay(groups, dt) {
  return pack(groups.map(g => ({...g, shock: Math.max(0, g.shock-dt)})));
}

// Geometric gaps give independent Bernoulli trials in original member order.
// Births with distinct phase space remain explicit.
export function emit(groups, random, chance, cfg) {
  const parents = [], births = [];
  for (const g of groups) {
    const p = g.used >= cfg.count || g.mass < cfg.minimum ? 0 : chance(cfg.chance, g.localTicks);
    let left = g.count;
    while (left > 0) {
      const miss = !p ? left : p >= 1 ? 0 :
        Math.min(left, Math.floor(Math.log1p(-random()) / Math.log1p(-p)));
      if (miss) parents.push({...g, count: miss});
      left -= miss;
      if (!left) break;
      parents.push({...g, count: 1, used: g.used+1});
      left--;
      const mass = cfg.minMass+random()*(cfg.maxMass-cfg.minMass);
      const angle = random()*2*Math.PI, offset = 2+random()*(cfg.spread-2);
      births.push({...g, count: 1, mass, used: 0, age: 0, shock: 0, localTicks: 1,
        x: g.x+offset*Math.cos(angle), y: g.y+offset*Math.sin(angle),
        vx: g.vx+cfg.speed*Math.cos(angle), vy: g.vy+cfg.speed*Math.sin(angle)});
    }
  }
  return {parents: pack(parents), births};
}

export function domains(groups) {
  let n = 0, k = 0;
  for (const g of groups) {
    n += g.count;
    if (g.shock > 0) k += g.count;
  }
  return {ambient: n*n, shock: k < 2 ? 0 : k*(k-1)/2};
}

// Use the standalone page's actual collision routine for ambiguous encounters.
// Pass an isolated page core with its own random state to this experiment.
export function explicitMergers(groups, core, ambient, shock) {
  const c = new core.Clouds();
  for (const g of groups) {
    for (let j = 0; j < g.count; j++) {
      const i = c.n;
      c.add(g.x, g.y, g.mass, g.element, g.vx, g.vy);
      c.shock[i] = g.shock;
      c.tau[i] = g.age;
      c.localTicks[i] = g.localTicks;
      c.emissions[i] = g.used;
    }
  }
  core.collide(c, ambient, false);
  core.collide(c, shock, true);
  return c;
}
