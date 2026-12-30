# Shock exposure and interactive performance

The Python launcher and both offline pages use a physics worker by default.
Use `simcraft --no-worker` or `?worker=0` to run inline. Workers keep input and drawing
available while a physics tick runs. At large populations the displayed
world can be several frames old. **Keep the default run for real-time play.**
The experimental cohort code lives in `tools/` and never runs during play.

## Reproduce

Activate the Simcraft environment in the checkout and build the extension
with `python setup_fastphysics.py build_ext --inplace`. These examples use Bash.

```bash
limits=(--resources compact --limit-local 32000 --limit-total 32000 --limit-holes 128)
simcraft "${limits[@]}"
python -m tools.shock_probe "${limits[@]}" --timing > timing.jsonl
python -m tools.shock_probe "${limits[@]}" > exposure.jsonl
python -m tools.shock_probe "${limits[@]}" --impulses > impulses.jsonl
python -m tools.display_probe "${limits[@]}" --strict --steps 60 --pause-every 10
python -m tools.shock_cohorts
```

- Space pauses or resumes the worker. R starts a new generation. Old replies
  are discarded. The title reports display FPS, committed ticks/s, simulation
  speed, snapshot age and the last command acknowledgement. The worker owns
  the simulation and sends one frozen snapshot at a time. The renderer copies
  the snapshot before releasing the shared slot. Oversized packets travel
  through the pipe. Snapshot capacity never limits the physics population.
- On either standalone HTML page add
  `?profile=1&resources=compact&limitLocal=32000&limitTotal=32000&limitHoles=128&seed=1`.
  Space works on the interactive page when the page body has focus. Deploy
  retains its grid without overlays. Inspect `window.simcraft.getPerformance()`
  and `window.simcraft.getCensus()` in the browser console. The last profile
  describes the last committed tick. A browser without worker support uses
  the inline loop with one tick per frame by default.
  A single costly fallback tick can still delay input.
- Use `node tools/browser_worker_probe.cjs` with Playwright Core and its
  Chromium installed. Set `PROBE_MS=12000` for the longer sample below.
  The probe also checks startup without a Worker, capacity rollback and
  the interactive pause, clock panel and reset.
- The Python trace uses the single-front kernel for attribution. Compare
  costs with `--timing`, which retains the production batch path. Add
  `--numpy-filter` for the original sampled-pair filter or `--strict` for
  strict accounting. Counterfactuals never apply a reduction. Median and
  percentile windows below use the next 20 ticks after each named tick.

## What the measurements establish

Linux, Core i5-12400, Python 3.12.9, NumPy 2.2.4, Pygame 2.6.1, coupled
clocks, compiled CPU tree, GCC with OpenMP and up to four kernel threads.
Initialization and experiment seed 5001, Python and NumPy evolution seed 1,
60 Hz. Base commit `9ffcd9ce31ed72ba8672f883618adc3acce449ab`.
The SHA-256 of the tracked working diff before this follow-up was
`e0aaf22ac438738f8d9452da4b17968be7d1ecff018bd63e299accd130c5a431`.
This excludes untracked files, including the prior resource module.

### Hits and lingering shock

Each row contributes once per pulse phase, even if several fronts hit it.
The following 90-tick windows end at the named tick. Some windows overlap.
Rows born after that phase are absent from its denominator. Live contacts
are measured from writes by the pulse kernel, independently of the timer.
The first sample has unknown contact history.

| Through tick | Row observations | Hit this tick | Hit fraction | Positive timer without a hit |
| ---: | ---: | ---: | ---: | ---: |
| 300 | 188,707 | 188,707 | 100% | 0 |
| 420 | 481,812 | 481,812 | 100% | 0 |
| 500 | 820,980 | 814,721 | 99.24% | 5,324 |
| 570 | 1,160,878 | 1,154,619 | 99.46% | 5,324 |

The merger-wave channel alone reached all the hit rows in these windows.
This channel also carries kilonovae and magnetar flares. A hit says nothing
about its magnitude. At tick 571 the first universe had 143 such fronts,
15,278 rows and 1,404,062 kick applications. Of those, 1,276,778 hit the
same row from the same front on the immediately preceding tick. The band
extends 72 pixels on each side and advances 1.6 pixels per fixed tick.
A stationary cloud can remain in it for many successive steps.
Changing kicks to once per front would change the physics.

The trace records initial timer bins (zero, then positive durations with
edges at 0.25, 0.5, 0.75, 1, 1.25 seconds), first hits from zero, refreshes,
overlapping hits and mass coverage. `expiring` counts rows due to reach zero
at decay if they survive removal. The next-band forecast holds the cloud
and origin fixed, advances the radius and ignores retirement and budget.
A hit resets the timer to 1.5 seconds. Global dt is subtracted at tick end.
Proper time affects the merger draw. No fixed integer expiry is assumed.

### Cloud momentum by front

Use `--impulses` for attribution and a separate `--timing` run for speed.
For each front, the trace multiplies cloud mass by the observed change in
velocity. The four entries of `px`, `py` and `absolute` correspond to 1,
2, 3–9 and 10+ consecutive ticks hit by that front. A gap restarts the count.
Sum the components for net momentum or sum `absolute` for total kick strength
including opposing kicks. These measure clouds only. The histogram uses the
same four rows, with columns for exact zero and positive magnitudes split at
1e-12, 1e-9, 1e-6, 0.001, 0.1 and 1. Boundary values enter the higher bin.

In ticks 481–570 of the seed-1 replay, all 91,847,700 cloud hits produced
a measurable velocity change. Total absolute impulse was 4,760,308 simulation
units, with net momentum change (+227,917, −6,609). Black-hole mergers
contributed 3,409,031 absolute units, kilonovae 1,306,666 and pulsars 44,611.
Repeat hits delivered **95.7%** of absolute impulse, including 60.4% from
streaks of at least ten ticks. Treating repeats as timer refreshes alone
would remove most of the measured kick strength in this window.

### Compaction census

| Tick | Rows | Actual matches | Ignore shock | Ignore emission | Ignore both | Rows passing both-relaxed single-row rules |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 3,076 | 0 | 0 | 0 | 159 | 2,839 |
| 420 | 7,163 | 0 | 0 | 0 | 287 | 6,649 |
| 500 | 9,143 | 0 | 0 | 9 | 145 | 8,361 |
| 570 | 16,621 | 0 | 0 | 0 | 670 | 15,729 |

All 615 unshocked rows at tick 500 failed the emission-history rule.
Ignoring that rule removes the single-row and combined mass restrictions on
emission, retaining equal-credit matching. Element, age, distance, relative
velocity and the general mass ceiling remain. `compatible` counts pairs
examined and passing the bounded search. `matches` counts disjoint choices,
one projected row saved each. The 32,000-row run never triggered compaction.
See [the capacity survey](PERFORMANCE.md) for the smaller runs that stopped.

### Pair work and throughput

Both languages sample the ordered ambient domain and a separate shocked
upper triangle per universe. The Python filter tests a conservative size
bound before clock thinning. JavaScript checks live state and overlap before
the clock draw. Never compare trial counts directly across languages.
In the larger universe at tick 571, 14,883 shocked rows gave 110,744,403
potential pairs. At the actual envelope of 0.00092813 the sampler returned
102,631 trials. Of those, 6,966 passed the spatial bound, 5,371 passed clock
thinning, 1,086 were live and element-compatible and 818 merged.
The peak index counter covers trial, source, destination and mask arrays
only. It excludes RNG temporaries and object overhead.

| Starting tick | Median tick ms | p95 ms | Physics ticks/s | Shock pass mean ms | Hole attraction mean ms | Merger waves mean ms | Extra field force mean ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 18.49 | 19.40 | 54.07 | 2.22 | 3.7 | 1.4 | 3.9 |
| 420 | 60.83 | 64.36 | 16.55 | 5.70 | 19.2 | 6.8 | 10.1 |
| 500 | 85.73 | 97.81 | 11.31 | 4.83 | 30.4 | 17.7 | 12.6 |
| 570 | 127.93 | 131.68 | 7.85 | 8.00 | 31.6 | 29.9 | 22.8 |

One 600-tick instrumented replay had median/p95/p99/max costs of
21.4/127.4/135.7/210.8 ms and peak RSS of 105.6 MiB. Nested phase timings
overlap. The sampler is part of entity updates. Final mass was
129,412.89738115433, with 280,666 emissions adding 701,345.68 mass units,
225,316 shock mergers, 26,430 ambient mergers, first ignition at tick 15,
15,354 star births, 2,356 supernovae, 280 hole births, 57 remaining holes,
one child universe and mean metallicity 0.5849.

The compiled filter preserves the original trial stream. Four saved
windows matched the original position, velocity, mass and proper-age
checksums. In paired NumPy/compiled filter runs, composition, shock timers,
random states, ticker and lineage records also matched. The final 600-tick
trace with the compiled filter and the batched timing run with the NumPy
filter produced identical replay signatures at ticks 300, 320, 420, 440,
500, 520, 570, 590 and 600. These signatures cover the state serializer
plus the additional cloud columns, merger pulses, run records, ticker and
RNG states listed in `tools/shock_probe.py`. Three warm repeats
after one cold run showed mixed total costs. Median shock-stage time at
tick 420 went from 6.31 to 5.61 ms, while tick 570 stayed at 8.51 ms.
No claim of a general speedup. The spatial-first random sampler is deferred.
Wave block bounds are rebuilt for each batch and discarded before the hole
pass. Swept capture checks use current relative velocities. Long-range
gravity is unaffected.

### Python follow-up to `83ac70e`

These runs used the same CPU and package versions listed above. Each entry
is the median of three mean physics times over 20 ticks from the same saved
state, alternating the order of the builds. Times exclude drawing and worker
transfer. End signatures matched for every window.

| Starting tick | Original ms/tick | Updated ms/tick |
| ---: | ---: | ---: |
| 300 | 22.43 | 23.95 |
| 420 | 63.44 | 54.92 |
| 500 | 94.73 | 80.40 |
| 570 | 137.82 | 114.22 |

At 4,096 clouds and above, the compiled hole kernel calculates independent
geometry in parallel and applies recoil in the original order. Direct
hyperspace forces use ordered blocks of 2,048 rows at the same threshold.
Parallel writes in the merger-wave pass slightly increased its measured
cost, so that pass retains its existing update order and implementation.

The probe includes CPU, backend, versions, thread settings, observed OpenMP
team size and run parameters in the first and final records and at signature
checkpoints. The nine replay signatures matched the original 600-tick run.
They also matched when testing `OPENBLAS_NUM_THREADS=1` alone and then adding
`OMP_NUM_THREADS=3`. The kernel explicitly requested four threads and still
used four here. The cause of the different trajectory reported on another
Python and NumPy installation remains open.

### Multiple universes

Use `--timing --worlds 2` or `--timing --worlds 4` with the same limits.
Each initial universe gets a separate Big Bang with 1,800 rows. They are
4,096 pixels apart. The number of live worlds can change during the run.

| Initial worlds | Committed / requested | Last committed rows | p95 ms, ticks 301–320 | p95 ms, completed run | Outcome |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 600 / 600 | 20,455 | 19.4 | 127.4 | Complete |
| 2 | 547 / 600 | 31,916 | 40.7 | 186.1 | Global limit at 32,183 attempted rows |
| 4 | 451 / 600 | 31,685 | 69.9 | 201.7 | Global limit at 32,076 attempted rows |

These are single CPU replays. The local limit was within bounds in both
failed attempts. All three saved zero rows. The last two p95 values
exclude the rejected tick and cover shorter histories.

### Worker measurements

In a dummy SDL 1280×720 replay the final Python window reported 30 redraws/s,
6 committed ticks/s and 0.10 simulated seconds per real second. All 598
published snapshots matched the inline total mass at their corresponding
tick. Median and p95 snapshot delivery times were 11 and 20 ms. In headless
Chromium with the profile enabled, each page showed about 30.5 redraws/s
and 14.8 ticks/s at the end of a 12-second sample (ticks 464 and 460).
These are different workloads and durations. Neither result meets 60 Hz.

A second dummy SDL run with `--pause-every 10` completed 600 ticks in
33.77 seconds. It averaged 31.1 redraws/s and 17.8 ticks/s. Over 59 pauses,
p95 acknowledgement was 103.6 ms, just above the 100 ms goal. Pausing
waits for the running tick to commit. The worker kept the main loop available
while waiting.

### Decision on statistical groups

The isolated Python and JavaScript fixtures combine only consecutive
identical diffuse states. Different timer, age, element, credit, mass,
local rate, position or velocity values preserve separate classes. Internal
spread is zero by construction. Finite budgets debit individual members in
order including the last exhausting hit. Distinct daughters remain explicit.
Ambiguous merger passes expand into the existing collision rules. The
fallback therefore costs memory and scales with logical count.

In a seed-1 fixture, 1,800 identical parents started as one class. A partial
pulse, timer decay and 344 births left 906 groups representing 2,144 rows.
With positions spaced by 0.001 pixels the same fixture saved zero rows.
Both required full resolution for the merger pass. This fails the practical
compression gate. Do not enable grouped shocks in ordinary runs. Wider
phase-space bins still need measured impulse errors, conserved unresolved
moments and independent matched-seed validation. The ten-minute platform
matrix and statistical equivalence study remain unverified. No GPU, multirate, or emission-law changes were made.
