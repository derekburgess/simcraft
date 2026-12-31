# Emergence

## Matter links in Simcraft

The Python and browser simulations show how real entities in each universe share influence on hyperspace. Molecular clouds, stars, black holes, neutron stars, magnetars and white dwarfs distribute their mass across up to four nearby control sites. Two entities sharing a site are neighbors. A link alone tells you nothing about whether the pair will collide or form a bound orbit.

Run `simcraft` and press **E** to toggle the links. The [controls](README.md#emergence-and-matter-links) let you follow an entity as its neighborhood changes. The inspector uses the existing spatial grid, so these measurements cannot establish that geometry emerged on its own.

By default, the links are observational. Run `simcraft --matter-coupling 0.5` to let matter influence how hyperspace depth spreads between sites. The weight ranges from 0 to 1. Hiding the links leaves the selected weight in effect. See [matter-mediated relaxation](HYPERSPACE.md#matter-mediated-relaxation) for the equations and paired runs.

## Interaction history

Use an observation window in committed ticks to ask whether two entities
interacted previously, even when they no longer share any control sites.

```bash
python -m sim.hyperspace --runs 1 --seed 13001 --steps 120 --backend tree \
  --emergence --resources resolved --limit-local 16000 --limit-total 32000 \
  --limit-holes 128 --history-window 60 --history-limit 5000
```

The equivalent options on either page are
`?resources=resolved&limitLocal=16000&limitTotal=32000&limitHoles=128&seed=13001&historyWindow=60&historyLimit=5000`.
Read the optional `history` object in headless JSON or
`window.simcraft.getPerformance()`. The pages keep their existing controls.
The Python API accepts `Experiment(..., history_window=60, history_limit=5000)`.
Read `run.history.report(state.universes, run.ticks)` after attachment.
An explicit edge budget requires resolved mode. Legacy can observe without a
budget. Compact mode rejects history because its reductions combine identities.

- A nonzero magnetar kick to a ferromagnetic cloud or star records an
  undirected pair if both participants survive in that universe. The compact
  endpoint identifies the source and the cloud endpoint the recipient.
  Several kicks in one committed tick add one encounter. Each record stores
  kind, first tick, last tick and count. Proximity alone creates no record.
- A window of N retains the current tick and N−1 previous ticks. A final
  kick at tick 10 with N=3 expires at tick 13 without another kick. Repeated
  kicks keep the original first tick until the entry expires. Pausing adds
  no age. Reset clears the store and changes its generation.
- Python tracks cloud births in a private int64 column with a per-origin
  counter. Browser builds reuse their existing matter IDs. Reordering and
  stellar evolution preserve identity, including the ID change when a
  magnetar settles. Destruction or transfer closes incident edges in the
  source. Only a merger survivor keeps its own history. A new remnant starts
  fresh. The separate ancestry list covers the last committed tick and the
  merger counter is cumulative.
- `active` counts pairs kicked this tick. `retained` includes active pairs.
  `without_overlap` counts retained pairs with no common positive-weight site,
  including kicks that already span separate sites. `oldest_ticks` measures
  age since first encounter. Expirations and retired endpoints are cumulative.
  Tests can inspect `run.history.pair(generation, world, body_id, cloud_id)`.
- Each step stages sparse hits and checks surviving endpoints by ID. Only
  recorded pairs need an overlap test. The budget limits committed edges
  across all worlds. Temporary hit maps, the previous store and its draft
  can coexist during a tick. An overflow rejects that tick without eviction.

The inspector and matter coupling still use current spline weights. No force,
clock, relaxation or drawing reads the history. Coordinates still determine
the kick. Persistent records alone provide no evidence of emergent geometry.
A transport experiment would need a separate control for self-retention.

## Display coordinates

Physical arrays flow through the existing worker snapshots. Python composes
`DisplayProjection` with the world offset once before drawing. The browser
pages use the inverse camera origin for canvas translation, bounds and input.
The production projection is the identity. A translation in world units is
the only alternative exercised by tests. This boundary does not implement a
nonlinear geometry. Entity offsets, the camera and zoom retain their existing
order. Picking returns a stable identity. The isolated EMG-001 scene keeps
its own renderer path.

## Can local interactions generate stable spatial geometry?

The reference experiment **EMG-001** starts with a network that has no coordinates. It asks whether local exchanges and changes in connectivity produce a stable pattern of neighborhood growth. The findings below apply to that isolated network.

**No support in the tested regime.** Coupling strongly changed which nodes
were neighbors. It barely changed how rapidly neighborhoods grew. At 8,192
nodes, exponential growth predicted held-out radii better than polynomial
growth in **all 300 measured snapshots**, including controls and repeated
measurements. The smaller sizes were unresolved. The experiment cannot
rule out different behavior at larger sizes, longer runs or under other rules.

![Paired differences between coupled and neutral graphs](experiments/emg001/differences.png)

## Interactive reference graph

Use `simcraft --emg-001` for the original isolated graph in the Simcraft UI.
It starts with 256 nodes, seed 13001 and coupling β = 2. Cyan and gold show
binary excitation. Bright links mark rewiring and expanding rings mark
exchanges. Hover over a node to inspect its four neighbors. Only graph hops
enter the measurements. The drawing uses its own random stream.

| Control | Action |
|---|---|
| H | Show or hide the controls and entity legend |
| T | Toggle graph measurements and mismatch history |
| Scroll | Zoom around the cursor |
| Space | Pause or resume |
| R | Restart the same seed and reset the camera |
| P / N | Restart with the previous or next seed |
| Left / Right | Decrease or increase coupling live |
| Down / Up | Slow down or speed up, in sweeps per second |
| Click seed | Copy the seed from the bottom row |
| Q | Quit |

One sweep is 256 attempted moves. Mismatch is the fraction of edges joining
unlike states. Excitation should stay at 128. Geometry updates after each
full sweep. The growth window usually reads **Unresolved** at this size
because too few radii fit before saturation. For a paired comparison,
change coupling and press R to start from the same initial graph.

## What ran

The [frozen protocol](sim/emergence/PROTOCOL.md) specifies the transitions,
diagnostics, cutoffs and decision rules. The run started from checkout
`17abdc62fcc4d7ee5a3c47e3d63ec1c8c865041c` with the new experiment and tests
in the working tree. No production engine, web page or launcher changed.

The model supplies nodes, adjacency, connectedness, degree four, binary
excitation and a random scheduler. It gives each graph two independently
shuffled Hamiltonian cycles conditioned on disjoint edges. This particular
ensemble can favor rapid growth. There are no coordinates in the dynamics.
An attempt may exchange neighboring states or replace two edges along a
local three-edge walk. The acceptance rule favors fewer unlike edges at
positive β. Exactly half the nodes remain excited. A sweep counts N attempts.
Neither sweeps nor diffusion steps measure physical time.

| Stage | Completed | Wall time |
|---|---|---:|
| Calibration | Five graph fixtures | 9.4 s |
| Smoke | 256 and 1,024 nodes × three seeds × six settings, 100 sweeps | 1.4 s |
| Pilot | 512, 2,048 and 8,192 nodes × 12 blocks, 500 sweeps | 74.9 s |

The pilot completed **144/144 primary trajectories**, **72/72 shuffled
endpoints** and 24 additional schedule checks at 2,048 nodes. Each shuffle
also saved the halfway point. The pilot used 282,624,000 attempts including
the scheduler checks. Across all shuffles, 5,160,960 of 5,172,411 proposals
succeeded. The second cycle took up to 48 draws. No invariant failed.
Peak worker RSS reached 32.1 MiB in smoke and 44.5 MiB in the pilot.
These Linux timings used Python 3.12.9, NumPy 2.2.4, six smoke processes and
ten pilot processes. The smoke blocks are excluded from all conclusions.

Each block shares its initial graph, excitation and 32 roots across arms.
The initial snapshot appears once. Checkpoints follow 10, 50, 100, 250 and
500 sweeps. The frozen control rejects rewiring proposals and allows
exchanges at β = 2. Neutral accepts every valid change. The two other arms
use β = 0.5 and 2. Shuffling preserves degrees and connectivity on an
analysis copy. An untouched connected spanning subgraph certifies a batch
of swaps. If that check fails, subdivision and single-swap reachability
checks preserve connectivity. The 5E and 10E snapshots share one shuffle
trajectory. Uniform mixing is unproven.

## Calibration

| Fixture | Usable hops | Volume slope | Diffusion slope × −2 | Passes growth screen |
|---|---:|---:|---:|---|
| Cycle, 4,096 | 5–409 | 0.991 | 0.988 | Yes |
| Periodic square, 128² | 2–39 | 1.887 | 2.013 | Yes |
| Periodic cube, 64³ | 2–33 | 2.786 | 3.058 | Yes |
| Random regular, 8,192 | 2–6 | 3.943 | 4.297 | No |
| Two bridged communities, 8,192 | 2–6 | 3.880 | 4.209 | No |

The three known exponents were within the predeclared 0.25 tolerance.
Discrete balls include the root and lower-order terms, so their finite-range
slopes can undershoot the asymptotic exponents. Neither negative fixture
passed. One example of each fixture is a calibration check, with no estimate
of the false-positive rate.

## Geometry versus state ordering

These are medians across 12 blocks at 8,192 nodes. The initial row uses
sweep zero. Other rows use sweep 500. Errors are pooled held-out log RMSE
within each graph, summarized across graphs. The polynomial slope is a
diagnostic of a poor fit. Interpreting it as a dimension near four would
give the same misleading answer for the initial random graphs.

| Arm | Unlike edges / E | B(6) | Polynomial slope | Polynomial error | Exponential error | Diffusion slope × −2 |
|---|---:|---:|---:|---:|---:|---:|
| Initial | .501 | 1338.5 | 3.940 | .3362 | .0345 | 4.292 |
| Frozen | .231 | 1338.5 | 3.940 | .3362 | .0345 | 4.292 |
| Neutral | .500 | 1337.6 | 3.940 | .3356 | .0349 | 4.284 |
| β = 0.5 | .379 | 1336.6 | 3.939 | .3356 | .0343 | 4.275 |
| β = 2 | .119 | 1328.8 | 3.934 | .3347 | .0356 | 4.286 |
| β = 0.5, 5E shuffle | .500 | 1336.0 | 3.938 | .3355 | .0351 | 4.288 |
| β = 0.5, 10E shuffle | .500 | 1337.6 | 3.939 | .3353 | .0351 | 4.290 |
| β = 2, 5E shuffle | .500 | 1334.2 | 3.937 | .3352 | .0349 | 4.290 |
| β = 2, 10E shuffle | .498 | 1338.3 | 3.940 | .3355 | .0349 | 4.292 |

- **Scale limits.** At both 250 and 500 sweeps every primary arm had
  0/12 usable windows at 512 and 2,048 nodes and 12/12 at 8,192. Typical
  eligible radii were 2–3, 2–4 and 2–6 respectively. All 12 seeds
  (13101–13112) failed the joint screen in every arm. Initial and shuffled
  endpoints also had zero passes. No qualifying set exists for the median
  stability or widening tests. The 10% cutoff left no usable final windows.
  The 30% cutoff produced no passes. Median shortest paths were 5, 6 and 8
  hops for every primary arm at the endpoints. Three sizes do not establish
  a path-length scaling law.
- **Curvature.** At β = 2 the median early and late slopes within the fit
  window were 3.20 and 5.22. The local slope rises quickly before saturation.
  Exponential predictions at 250 sweeps already outperformed polynomial
  predictions in both coupled arms. Frozen graph geometry remained identical.
- **Paired changes.** Relative to neutral, β = 2 reduced the mean unlike-edge
  fraction by 0.380 (95% block bootstrap interval 0.378–0.383) and B(6) by
  7.09 nodes (3.64–10.29). At β = 0.5 the reductions were 0.122
  (0.119–0.126) and 0.11 nodes (−2.41 to 3.28). The figure uses 2,000
  resamples of entire paired blocks. These intervals are descriptive.
- **Strongest alternative.** State sorting on a network with short paths
  explains the appearance of order. At β = 2 the largest region of each
  state covered almost half the graph. Unlike edges still amounted to about
  12% of all edges. All 24 large regions at this size had usable internal
  fits and zero passed. At β = 0.5, 18/24 were usable and zero passed.
  Excluding three radii around the potential bottleneck left too little
  range in all 12 blocks per coupled arm. That secondary check is unresolved.
- **Dynamics.** At β = 2 only 0.62% of exchange attempts succeeded, yet
  90.2% of rewire attempts succeeded and 99.95% of original edges had
  turned over. Equilibrium remains uncertain. At 2,048 nodes, shuffling
  starts each sweep gave median mismatch .378 and .122 versus .376 and
  .121 for random starts. Neither scheduler resolved the growth window.
- **Diffusion.** Exact lazy propagation from eight sampled roots reproduced
  small dense-matrix references. Median fitted values for neutral rose
  from 3.00 to 3.73 to 4.28 as N increased. The strong-minus-neutral paired
  difference at 8,192 was 0.006 (−0.004 to 0.019). The size dependence and
  similar control values undermine a stable spectral interpretation. The
  walk estimates have root sampling variability even with exact propagation.

![Growth, local slopes, diffusion, paths, coverage, mismatch and acceptance](experiments/emg001/diagnostics.png)

Several curves coincide at plot resolution. The top row includes the
saturation tail for context. Only eligible radii enter the fits. Path and
coverage panels compare sizes. The remaining panels use 8,192 nodes.

## Reproduction

From the checkout in the Simcraft Conda environment, use a fresh directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=$(mktemp -d)
python -m unittest discover -s tests -p test_emergence.py
python -m sim.emergence calibrate --out "$D/calibration"
python -m sim.emergence run --profile smoke --out "$D/smoke"
python -m sim.emergence run --profile pilot --jobs 10 --out "$D/pilot" --resume
python -m sim.emergence analyze --input "$D/pilot" --out "$D/report"
```

Resume verifies the plan, software versions and each completed block's
digest. Interrupted blocks replay from their seed. In-memory restart tests
preserve neighbor slots and random states. The raw archive uses seed replay
instead of serializing live models.

- [Per-seed measurements](experiments/emg001/per_seed.csv) contain all 1,020
  pilot records, including failed fits.
- [Results archive](experiments/emg001/results.zip) contains the plans,
  run metadata, tests, calibration profiles, smoke and pilot JSONL files,
  paired intervals, summary and rejected seed lists. Each compressed block
  stores shell counts per root. Cumulative sums recover individual balls.
  Counts are cumulative attempts, valid proposals and accepts for exchange,
  then rewiring. Summary triples for internal and cut checks give passing,
  usable and measured counts. Paired triples give mean, lower and upper limits.

To rebuild the analysis without rerunning dynamics, use a fresh directory.

```bash
D=$(mktemp -d)
unzip -q experiments/emg001/results.zip -d "$D"
python -m sim.emergence analyze --input "$D/pilot" --out "$D/rebuilt"
```

Regression checks passed with the compiled extension (128 tests), with
the extension absent (123 passed, five skipped) and in Node (62 tests).
The Python tests cover conservation, reverse moves, relabeling, independent
orders, exact restart, observer isolation, parallel reproducibility, rejected
windows and invalid block detection. No follow-up model was started.
