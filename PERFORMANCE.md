# Resource limits and responsiveness

**Recommendation** — Keep legacy for interactive play. Choose resolved for
small experiments where cloud deletion would bias the outcome. Compact
is experimental. The ordinary 800-row target failed on both test seeds.
A larger configuration finished 600 ticks, at about one third of real time.
It never needed to combine clouds, so that result demonstrates capacity alone.

## Large Python runs

On Linux with GCC, the compiled extension uses up to four OpenMP workers for
Barnes–Hut traversal starting at 2,048 rows. With at least eight simultaneous
merger pulses at that size, workers calculate their cloud kicks independently.
Each pulse spends energy in row order. Kicks are applied in pulse order.
Other builds can run these loops serially.

The original timing survey below predates these changes. For a follow-up,
I restored four snapshots of the 32,000-row compact run (initial seed 5001,
evolution seed 1, CPU tree) and measured the next 20 physics ticks without
drawing. These are single-run means in milliseconds per tick.

| Starting tick | Before | After |
| ---: | ---: | ---: |
| 300 | 29.1 | 22.4 |
| 420 | 77.7 | 59.5 |
| 500 | 112.7 | 87.0 |
| 570 | 174.8 | 126.7 |

Cloud positions, velocities, masses and local ages matched byte for byte
after each window. At tick 420, physics alone still exceeds the 16.7 ms
available for a 60 Hz frame. Lowering the limits can end the run sooner.

## Usage

| Option | Web parameter | Legacy | Resolved | Compact |
| --- | --- | ---: | ---: | ---: |
| `--resources` | `resources` | legacy (default) | resolved | compact |
| `--limit-local` | `limitLocal` | 800 | 4,096 | 800 |
| `--limit-total` | `limitTotal` | 16,000 | 16,000 | 16,000 |
| `--limit-universes` | `limitUniverses` | CPU count, minimum 2 | 8 | 8 |
| `--limit-holes` | `limitHoles` | 5 | 16 | 16 |

Legacy keeps mass-ranked trimming, skipped stellar candidates and kilonova
redirection. Its limits are fixed. The new modes accept positive integers
up to 32,000 rows locally and globally, 8 universes and 128 holes per universe.
Local rows must fit the total. These upper bounds are engineering limits.
The tests did not exhaust every combination. The 32,000/128 profile below
is a stress test and can be expensive.

```bash
simcraft
simcraft --resources resolved --limit-local 8192
python -m sim.hyperspace --runs 1 --experiment coupled --backend tree --seed 5001 --resources compact --limit-local 32000 --limit-total 32000 --limit-holes 128
```

For either standalone page append
`?resources=resolved&limitLocal=8192&seed=5001&accounting=strict`.
Bounded web runs use a replayable xorshift32 physics stream. Supply a seed
from 1 to 4,294,967,295 or inspect the generated seed in
`window.simcraft.getPerformance().policy`. Legacy keeps its existing random
draws. The number display and number API remain independent of this stream.

Python callers can pass `policy=Policy('compact', local=4096)` from
`sim.resources` to `Experiment`. Read `run.summary()` or
`window.simcraft.getPerformance()` for policy, backend, completed ticks,
stop reason and counters. Optional ledger snapshots include the resource
summary for the most recent **completed** tick. Headless JSON includes
`status`, `completed_ticks` and `resources`. Check for `incomplete` before
comparing results. In Python a capacity stop raises `sim.resources.CapacityStop`.
The interactive UI pauses and the headless runner ends that trial. A reset
starts a fresh run with the same policy. Relaunch or reload with different
limits to change them. Deploy uses its page title and console for warnings
and keeps the canvas free of panels.

## What changes under load

The display measures physics and painting separately over one-second windows.
If projected work exceeds one second per second, redraws fall to at most 30 Hz.
After three seconds below 80% load, the target rises by 10 Hz per second.
Input and physics continue on skipped draws. Existing viewport culling, sprite
and background reuse remain in place. Catch-up retains the existing deadline
and step ceiling. Excess whole ticks are discarded, with fractional time
carried forward. No simulated time accrues for discarded ticks. The Python
window title and browser performance report show achieved rates. Headless
stepping ignores this pacing entirely.

In compact mode a blocked rip stays pending while its source hole survives.
Legacy keeps its original birth cap. In resolved mode an eligible child that
would exceed the universe limit rejects the entire tick. This changes the
previous resolved behavior, which deferred the birth. A stop includes a
`capacity` record with the resource, requested and available counts, world
ID (null for a global limit), attempted tick and last committed tick.
The hole ceiling applies to actual hole births. Other stellar fates remain
available. The simulation checks cloud budgets after late ejecta and transfers
and before ledger close. If safe capacity is unavailable, it restores the
pre-tick physics, timelines, events, lineage, accounting and physics random
streams. The stop remains latched until reset. Initial rows can exceed the
final local budget while in staging. Existing stellar boosts, clipping, decay
and other physical source and sink laws remain active. The ledger measures
their effects. A zero residual does not imply constant mass.

- Each universe allows 32,768 staged cloud rows, a burst of at most 32,768
  ejecta or emission rows per phase, 4,096 compact bodies and at most 8,192
  during replacement. Limit checks precede growth. Bounded checkpoints copy
  live columns and mutable physics fields. They share immutable spline data
  and exclude rendered surfaces. The Python live column backup is roughly
  250 bytes per row including the sprite reference. Web cloud backups use
  16 float64 columns. Allocator overhead, bodies, events and rendering are extra.
- The exact and local NumPy paths work on 128 receivers at a time. A dense
  float64 temporary at the staging ceiling is at most 32 MiB. Several such
  arrays can coexist. The accelerated tree, GPU dispatch, explicit local
  backend and sparse Bernoulli collision sampler retain their force and
  sampling laws. `exact_fallbacks` counts compiled tree overflows.
- Compact searches nine neighboring cells of width 20 pixels, at most 16
  candidates per cell and four disjoint passes. Distance must be at most 20
  pixels, relative speed at most 0.6 pixels/s and lifetime difference at most
  1/60 s. Squared normalized distance and speed rank matches. Local requirements
  take priority. Global excess uses proportional shares of remaining pairs
  with largest-remainder rounding. Equal quotas use universe iteration order.
- Eligible pairs share an element and compatible emission history. An
  untouched pair must stay below mass 1, the daughter emission threshold.
  Two clouds with all ten emissions spent must stay below mass 24, the
  barrier threshold, which also keeps them below star formation at 28.
  Stars, giant timers, civilization hosts, shocked rows, invalid masses and
  partially spent emitters are excluded. Matching happens after pending
  transfers settle. Exact physical ties can retain different visual patterns.
  Spatial sorting reduces pairing bias but subsequent physics still uses row order.
- The survivor keeps its element, emission count, inactive flags and visual
  offsets or pattern. Position, velocity, lifetime and web local ticks use
  mass weights. Size is recomputed and stale sprite keys are invalidated.
  An internal `cloud_reduction` entry records the signed kinetic and orbital
  changes. Mass and momentum are checked locally. No heat or spin is added.
  Processed mass can count the same matter more than once. Trim amounts are
  mass removed. Skipped candidates are opportunities, not confirmed births.

Allocation size can exceed the final population budget during a tick.
Cloud columns grow together by doubling up to the bounded staging ceiling.
A rollback may retain unused allocation. Live order, identifiers and random
streams return to the last commit. The compiled tree reserves
`8*n + 4*max_depth + 64` nodes, with a separate depth-bounded traversal stack
per thread and an exact fallback on pool overflow. Those bounds did not
change. Python sends oversized snapshots through its pipe when the 12 MiB
shared slot cannot hold them. Browser workers grow the transferable buffer
to fit all live columns. Neither transport truncates matter. Host allocation
failures outside the configured budgets remain operating-system limits.

## Measurements

Linux x86-64, Intel Core i5-12400, Python 3.12.9, NumPy 2.2.4,
pygame 2.6.1, compiled Barnes–Hut tree, coupled preset, 60 Hz. The baseline
was `9ffcd9c`. Each timed profile used initialization and experiment seed
5001, evolution seeds 1 and 2 separately for Python and NumPy, three runs
per seed after warm-up. Values are medians across runs of each timing
statistic. Setup and first successful tick are separate. Steady-state
columns exclude the first tick. Throughput counts measured steps and draws
without a wall-clock limiter. RSS is peak process memory, rounded to MiB.
Short stopped profiles give little evidence about steady-state performance.

| Python profile | Completed of 600, seeds 1 / 2 | Setup ms | First ms | Physics median / p95 ms | Ticks/s | RSS MiB | Stop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Prior default | 600 / 600 | 20.35 | 6.44 | 4.07 / 5.55 | 248 | 68 | — |
| Legacy | 600 / 600 | 19.78 | 6.36 | 4.03 / 5.49 | 250 | 68 | — |
| Legacy strict | 600 / 600 | 20.94 | 10.07 | 6.95 / 10.01 | 142 | 68 | — |
| Resolved 800 | 0 / 0 | 19.28 | — | — | 0 | 65 | local, 6.50 ms rejected |
| Compact 800 | 0 / 0 | 19.62 | — | — | 0 | 65 | local, 6.53 ms rejected |
| Resolved 1,600 | 0 / 0 | 19.24 | — | — | 0 | 65 | local, 6.46 ms rejected |
| Compact 1,600 | 0 / 0 | 19.22 | — | — | 0 | 65 | local, 6.31 ms rejected |
| Resolved 4,096 | 12 / 12 | 19.95 | 6.38 | 9.66 / 12.13 | 107 | 79 | local |
| Compact 4,096 | 12 / 12 | 19.84 | 6.39 | 9.62 / 12.17 | 107 | 79 | local |
| Compact 16,000, 128 holes | 567 / 570 | 19.94 | 6.47 | 21.73 / 139.79 | 24 | 101 | global / both |
| Compact 32,000, 128 holes | 600 / 600 | 19.97 | 6.51 | 24.80 / 156.89 | 20 | 112 | — |

The first attempted tick needed 1,959 or 1,974 rows. Exploratory 8,192-row
checks also stopped. Resolved seed 1 reached the 16-hole ceiling after 274
ticks. Compact with 64 holes reached the row limit after 445 and 449 ticks.
At 32,000 rows the slowest complete trial averaged 19.79 ticks/s (0.33×).
Peak rows reached 20,604 and 21,703. No reduction was needed in those trials.
A separate resolved replay with the same large limits matched the reported
outcomes. Small differences between legacy and the prior build are within
timing variation. Detailed accounting costs about 72% more median tick time
in this legacy benchmark.

| Legacy scene, SDL dummy at 1280×720 | Steps | Physics median / p95 ms | Draw median / p95 ms | Unpaced ticks/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior ordinary | 180 | 3.44 / 3.87 | 2.30 / 2.61 | 178 | 120 |
| Ordinary | 180 | 3.39 / 3.70 | 2.25 / 2.48 | 183 | 120 |
| Four initial universes | 60 | 13.26 / 13.54 | 3.44 / 3.77 | 58 | 134 |
| 48 additional white dwarfs | 60 | 4.21 / 5.44 | 2.67 / 3.18 | 141 | 119 |

The ordinary Python loop under SDL dummy measured 59.3–60.2 ticks/s with
62–63 redraws/s using the existing millisecond frame limiter. Headless
Chromium at 1280×720 measured 60 ticks/s and 60 redraws/s on both ordinary
pages in a short sample. The four-world web preview at 4,096 local rows
stopped after 21 ticks with seed 5001. Neither the CUDA path nor a physical
display or low-end device was available. These measurements do not predict
performance on a different machine.

## Matched outcomes

| Seed | Mode | Final mass | Median / p95 body mass | Star births | Supernovae | Hole births / final | Child births | Lifetime SD, s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Legacy | 9,601 | 3.81 / 48 | 1,677 | 200 | 19 / 5 | 0 | .4170 |
| 1 | Resolved or compact 32k | 129,413 | 3.29 / 22.39 | 15,354 | 2,356 | 280 / 57 | 1 | .1185 |
| 2 | Legacy | 12,130 | 5.49 / 48 | 1,373 | 151 | 20 / 5 | 0 | .4400 |
| 2 | Resolved or compact 32k | 128,376 | 3.27 / 20.03 | 14,461 | 2,418 | 263 / 52 | 0 | .1207 |

Legacy removed 48,571 and 50,840 cumulative mass units through local trimming.
Changing both hole and cloud limits confounds their individual effects. In
a ten-seed ordinary comparison shortened to ten completed ticks, resolved
and compact at 4,096 matched with no reductions. Legacy ended 8,252–8,674
mass units lower. All ten 800-row compact trials stopped at tick zero.
The exact NumPy and tree resolved runs averaged 11,219.94 and 11,218.24
mass units respectively. No stellar or compact births occurred by that
short horizon.

To exercise actual reductions, a second fixture starts 60 nearby pairs of
gas clouds with emissions exhausted. All ten seeds finished 120 ticks in
strict mode at each budget. The table shows **compact minus resolved**.
Each of the last two columns gives the change in final mass, p95 body
mass, stellar births and lifetime standard deviation in seconds. There
were no supernovae, holes or child births in this small fixture.

| Seed | Reductions at 80 / 100 | 80 rows | 100 rows |
| --- | --- | --- | --- |
| 1 | 39 / 19 | 0, +6.65, 0, +.00024 | 0, +2.00, 0, −.01373 |
| 2 | 40 / 20 | +3, +3.90, +1, +.01864 | 0, +1.90, 0, +.00205 |
| 3 | 40 / 20 | +3, +3.60, +1, +.01267 | +3, +3.00, +1, +.01200 |
| 4 | 40 / 20 | 0, +2.30, 0, +.00802 | +3, +3.50, +1, −.00151 |
| 5 | 40 / 20 | −3, +2.65, −1, +.00497 | −3, +.65, −1, −.00519 |
| 6 | 40 / 20 | 0, +2.65, 0, −.00278 | 0, +1.60, 0, −.01549 |
| 7 | 40 / 20 | 0, +2.20, 0, −.00364 | 0, −1.00, 0, −.01071 |
| 8 | 40 / 20 | 0, +7.70, 0, +.00287 | +3, +1.95, +1, +.00151 |
| 9 | 40 / 20 | 0, +3.00, 0, −.00465 | 0, +1.00, 0, −.00202 |
| 10 | 40 / 20 | −3, +5.55, −1, +.00258 | −6, +3.00, −2, −.00795 |

Mass was preserved during reduction. Later stellar boosts changed final mass.
At 80 rows the reduction itself changed kinetic energy by −1.35 to −1.23
and orbital angular momentum by −3.64 to −2.86 in simulation units.
These comparisons show resolution sensitivity. They cannot establish
physical equivalence.

## Reproduction

Run in a clean copy without a compiled extension for the first suite.
The timing tool uses Linux process RSS. Each line contains one trial.

```bash
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
python -m unittest discover -s tests
python setup_fastphysics.py build_ext --inplace
python -m unittest discover -s tests
node --test tests/test_web.mjs
python -m tools.resource_probe
python -m tools.resource_probe --strict
for mode in compact resolved
do
  for n in 800 1600 4096
  do
    python -m tools.resource_probe --resources "$mode" --limit-local "$n"
  done
done
for n in 16000 32000
do
  python -m tools.resource_probe --resources compact --limit-local "$n" --limit-total "$n" --limit-holes 128
done
python -m tools.resource_probe --draw --steps 180
python -m tools.resource_probe --draw --scene dense --steps 60
python -m tools.resource_probe --draw --scene compact-objects --steps 60
python -m tools.resource_probe --resources resolved --steps 10 --repeat 1 --seeds {1..10}
python -m tools.resource_probe --resources resolved --backend numpy --steps 10 --repeat 1 --seeds {1..10}
python -m tools.resource_probe --scene spent --strict --resources resolved --limit-local 160 --steps 120 --repeat 1 --seeds {1..10}
for n in 80 100
do
  python -m tools.resource_probe --scene spent --strict --resources compact --limit-local "$n" --steps 120 --repeat 1 --seeds {1..10}
done
```

## Relational replay checks

The reference was a clean checkout at `7f79859254058ce36be8e2cecdfca5ffbd7c298d`.
The table compares that build, the updated build with history off and the
updated build with a 60-tick window. All nine strict CPU tree replay
signatures matched across builds, including RNG state, ticker, lineage,
accounting and physical arrays. Mass and elemental counts matched too.
The eight resolved headless reports agreed after excluding elapsed wall time
and the new diagnostics.

| Check | Reference | Updated |
| --- | --- | --- |
| Python legacy, seed 13001 | 120 committed | Same signature, history on or off |
| Resolved, four 120-tick trials | Four complete | Four complete |
| Resolved, four 360-tick trials | Two complete, two local stops | Same stopping ticks and populations |
| Full universe budget | Deferred eligible rip in resolved mode | Resolved rolls back, compact still defers |
| Sixth eligible hole | Legacy skips at five | Legacy unchanged, resolved allows six or rejects at five |
| Interaction after separation | Only current overlap measured | Optional kick history survives until expiry or endpoint loss |
| Python, index, deploy | Three, three and one reference frames | All seven frame hashes identical with history off and on |

### Populations and capacity

The first row uses legacy. All others use 16,000 local rows, 32,000 total
and 128 holes. Stars are live at the last commit. Births and physical mass
clipping are cumulative. Peak rows count clouds including stellar stages.
Edge columns come from the enabled run. Residual is the largest absolute
global mass residual over committed ticks.

| Seed | Weight | Committed / asked | Peak rows | Stars | Births | Clipped mass | Residual | Peak / final edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13001 legacy | 0 | 120/120 | 1800 | 53 | 66 | 21.71 | 2.1e-12 | 0/0 |
| 13001 | 0 | 120/120 | 8660 | 37 | 1360 | 22105.65 | 2.0e-11 | 152/148 |
| 13002 | 0 | 120/120 | 6435 | 22 | 817 | 23323.49 | 1.4e-11 | 0/0 |
| 13001 | 0.5 | 120/120 | 8895 | 22 | 1395 | 30869.19 | 2.3e-11 | 15/0 |
| 13002 | 0.5 | 120/120 | 7364 | 26 | 990 | 13635.95 | 1.4e-11 | 7/5 |
| 13001 | 0 | 360/360 | 8660 | 439 | 5875 | 130585.09 | 2.0e-11 | 3631/2413 |
| 13002 | 0 | 148/360 | 15660 | 18 | 834 | 23550.04 | 1.4e-11 | 0/0 |
| 13001 | 0.5 | 146/360 | 15854 | 13 | 1418 | 31419.77 | 2.3e-11 | 15/0 |
| 13002 | 0.5 | 360/360 | 9779 | 213 | 3518 | 80483.70 | 1.4e-11 | 884/662 |

No run skipped a candidate or trimmed globally. Legacy trimmed 25,134.36
mass locally. All resolved trims were zero. World 0 requested 16,831 rows
at tick 149 for 13002 at weight 0 and 16,987 at tick 147 for 13001 at
weight 0.5. Both stopped incomplete with 16,000 available. Neither seed has
a complete 360-tick pair. At 120 ticks the paired changes in live stars
(weight 0.5 minus 0) were −15 and +4. Two seeds cannot establish an effect.

### Physics cost

Each cell gives milliseconds per committed physics tick and process peak
RSS in MiB. Each trial ran once in its own Linux process with strict
accounting. Time includes an unsuccessful final attempt where applicable
and excludes rendering, startup and the final history report. Timing noise
and host load limit comparisons. These measurements are not display FPS.

| Seed | Weight | Asked | Reference | Updated | Updated with history |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13001 legacy | 0 | 120 | 4.78 / 58.3 | 4.61 / 58.2 | 4.96 / 58.2 |
| 13001 | 0 | 120 | 15.59 / 74.9 | 15.51 / 76.2 | 16.82 / 76.2 |
| 13002 | 0 | 120 | 11.34 / 71.2 | 11.17 / 71.7 | 12.11 / 71.6 |
| 13001 | 0.5 | 120 | 16.35 / 75.9 | 15.94 / 76.5 | 18.41 / 76.4 |
| 13002 | 0.5 | 120 | 14.00 / 72.2 | 13.46 / 72.5 | 13.73 / 72.8 |
| 13001 | 0 | 360 | 26.63 / 76.0 | 27.24 / 76.0 | 27.53 / 76.5 |
| 13002 | 0 | 360 | 12.75 / 86.3 | 12.91 / 87.1 | 13.16 / 86.4 |
| 13001 | 0.5 | 360 | 17.44 / 85.9 | 17.58 / 86.5 | 18.06 / 86.9 |
| 13002 | 0.5 | 360 | 15.97 / 77.1 | 17.02 / 78.1 | 16.28 / 75.9 |

### Presentation and worker checks

The 1280×720 fixtures used a dense seeded world, a magnetar, a second world,
a black hole and a merger pulse. Python and index also covered selection,
clock grids and a zoomed view with links off. Deploy kept the grid and largest
links on. Python hashed RGB pixels with SDL dummy and a fixed animation time.
Headless Chromium hashed the canvas PNG at device scale 1. The first twelve
SHA-256 digits in frame order were as follows.

| Frontend | Default | Selection and clocks | Zoomed, links off |
| --- | --- | --- | --- |
| Python | 67b505bf4b56 | dd54a43c5ff8 | a4ca399c3011 |
| Index | 3a68673408e3 | aaf6bb11a86d | ee62f7ce58b1 |
| Deploy | 79c21ed5054c | — | — |

A test-only 64-unit translation changed all seven images and moved the pick
target in Python and index. Serialized physics and random streams agreed.
Worker and direct execution agreed with live history on all three paths.
The Python display probe completed 60 ticks with five pauses. Chromium
exercised worker startup, inline fallback and capacity stops on both pages,
plus pause, reset, selection and overlay toggles on index. Deploy has no
interactive overlay controls. Frame hashing covers the simulation surface,
excluding browser DOM chrome. No GPU, mobile or cross-browser parity claim
is implied. Compare exact hashes only within the same environment.

### Reproduce the relational checks

Run in the built Python environment with Node, playwright-core and its
Chromium available. The reference uses the same unchanged native extension.

```bash
export PYTHONPATH=. SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=$(mktemp -d)
git archive 7f79859254058ce36be8e2cecdfca5ffbd7c298d | tar -x -C "$ref"
cp sim/fastphysics*.so "$ref/sim/"
python -m unittest discover -s tests
node tests/test_web.mjs
python -m tools.display_probe --strict --steps 60 --pause-every 10
PYTHONPATH="$ref" python tools/relations_frames.py
python tools/relations_frames.py
python tools/relations_frames.py --history
python tools/relations_frames.py --translate
node tools/relations_browser.cjs "$ref"
PROBE_MS=1200 node tools/browser_worker_probe.cjs

for t in 120 360; do
  for w in 0 0.5; do
    args=(--backend tree --runs 2 --seed 13001 --steps "$t" --emergence
          --matter-coupling "$w" --resources resolved --limit-local 16000
          --limit-total 32000 --limit-holes 128)
    (cd "$ref" && python -m sim.hyperspace "${args[@]}")
    python -m sim.hyperspace "${args[@]}"
    python -m sim.hyperspace "${args[@]}" --history-window 60
    for seed in 13001 13002; do
      PYTHONPATH="$ref" python tools/relations_probe.py "$seed" "$w" "$t"
      python tools/relations_probe.py "$seed" "$w" "$t"
      python tools/relations_probe.py "$seed" "$w" "$t" --history-window 60
    done
  done
done
PYTHONPATH="$ref" python tools/relations_probe.py 13001 0 120 --legacy
python tools/relations_probe.py 13001 0 120 --legacy
python tools/relations_probe.py 13001 0 120 --legacy --history-window 60

# Exercise the NumPy fallback without moving the installed extension.
fallback=$(mktemp -d)
cp -a sim tools tests web *.md experiments "$fallback/"
packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
(cd "$fallback" && mkdir compiled && mv sim/*.so compiled/ &&
  PYTHONPATH=".:$packages" python -S -m unittest discover -s tests)
```
