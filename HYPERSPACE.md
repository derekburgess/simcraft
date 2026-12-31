# Hyperspace — geometry and local clocks in Simcraft

The first two phases investigate how a choice of interpolation changes the geometry an observer sees. **NUIBS** is the project's provisional name for a normalized power transform of tensor B-splines. All calculations here assume an existing two-dimensional Euclidean chart and an external update schedule. The experiment cannot establish that space, time or gravity emerges.

## Try it

Run from the repository root in the Simcraft environment.

```sh
simcraft
python -m sim.hyperspace --experiment local --seed 42
python -m sim.hyperspace --lab --experiment spatial --resolution 25 --grading 1.5 --alpha 1.7 --hz 10
python -m sim.hyperspace --benchmark 20 --seed 42
python -m unittest discover -s tests
```

The usual `simcraft` command runs coupled physics. **T** toggles grids behind the entities in every visible universe and two local clock readings for the selected universe. Both start hidden. Left-click and right-click with the overlay visible to position A and B in the nearest universe. Both probes use the selected universe's moving chart. Moving a probe samples the accumulated age at its new coordinates and clears the difference plot. The panel applies the bottom counter’s changing years-per-second rate to each tick of local elapsed time. Each universe starts at zero years when it forms. The lab and headless measurements use seconds.

### Optional field lab

The separate `--lab` viewer observes one universe at a time while the existing simulation steps all of them. **Space** freezes the simulation so comparisons use exactly the same matter. **M** changes the basis, **F** selects a scalar, **C** toggles the control points, **Tab** cycles through universes and **Q** exits. The viewer exits when the last ring disappears. An empty surviving ring remains available for inspection.

White points show matter. The square spans the largest current barrier radius on either side of the center. The field extends into the square's empty corners. Bright areas mark deeper negative potential or larger values of the other scalars. Each frame rescales its own color range. Compare numerical extrema and slopes when changing modes.

The mesh displays a displacement opposite the sampled gradient. Its peak displacement defaults to 10% of the enclosing radius. Use `--gain 0` to remove displacement. The viewer suppresses displacement at a relative field range below 1e-12 to avoid magnifying roundoff. A folded mesh can result from display gain alone. This construction supplies neither a spacetime metric nor an equation of motion.

## Model and mathematical review

A cubic B-spline curve with control positions $P_i$ has rational form
$C(u)=\sum_i w_i N_i(u)P_i / \sum_i w_i N_i(u)$.
On a rectangular chart, let $B_{ij}=N_i(x)N_j(y)$. For one combined index $k=(i,j)$ define

$$
s_k=w_k B_k^{\alpha_k},\quad Z=\sum_k s_k,\quad R_k=s_k/Z,\qquad F=\sum_k R_k Q_k.
$$

The basis uses clamped cubic knots with simple interior breaks. Endpoints have multiplicity four. Each axis accepts its own strictly increasing breaks. The viewer maps equally spaced breaks $t$ to $\operatorname{sign}(t)|t|^p$ where `--grading` sets $p$. A value above one concentrates knots near the center. The control positions are Greville abscissae, the averages of the next three knots. Moving an abscissa independently of the knots would require defining a new map from world coordinates to parameters.

* Positive finite weights and powers give nonnegative normalized coefficients. At least one polynomial basis is positive everywhere on the closed chart, hence $Z>0$. Constant fields are reproduced, and samples stay in the convex hull of the participating controls. Outside coordinates raise an error. The corners interpolate the corner controls. A general control point need not lie on the interpolant.
* With unit weights and exponents, the Greville coordinates reproduce affine functions. With unit exponents and variable weights we recover ordinary rational splines. Arbitrary powers generally lose affine precision and the usual polynomial refinement identities. Even a common exponent need not retain tensor separability after weighting.
* For fixed controls, knots, weights and exponents, $\nabla R_k=(\nabla s_k-R_k\sum_l\nabla s_l)/Z$, where $\nabla s_k=w_k\alpha_k B_k^{\alpha_k-1}\nabla B_k$ on positive support. The code uses the degree-two recurrence for cubic derivatives. At the chart edges gradients are one-sided. Varying weights or powers **with the query coordinate** would require additional derivative terms. The projection freezes them for each snapshot.
* A cubic entering at a simple interior knot behaves like $t_+^3$, so its transformed contribution behaves like $t_+^{3\alpha}$. Guaranteed continuous first and second derivatives there require $3\alpha>1$ and $3\alpha>2$ respectively. Clamping can introduce simple zeros at the outer boundary, so even $\alpha=0.9$ can give a divergent slope. The gradient API conservatively rejects a sampled zero paired with a subunit exponent. Use `Stencil.value` for any positive power, including at those zeros. The viewer requires $\alpha\ge1$ for the whole closed domain.
* A log-sum-exp shift protects the denominator from common weight scales and simultaneous power underflow. The derivative at a zero with unit power retains its polynomial derivative. Higher powers contribute zero there. Inputs use float64. Extreme knot crowding, very large weight ratios or steep powers can still exceed floating-point derivative range. Large powers can approach winner-take-all behavior and require more samples to resolve gradients.
* Every sample gathers at most 16 control values. Computing a stencil for $S$ queries on $n$ controls per axis costs $O(S\log n)$ for span searches plus $O(16S)$ for fixed-degree recurrences. Repeated weighting and field evaluation use the cached stencil. Storage scales as $O(16S+n^2)$. There is no particle-by-control distance matrix.

### Python interface

```python
import numpy as np
from sim.hyperspace import Lattice

grid = Lattice([-1, -0.25, 1], [-1, 0, 0.4, 1])
sample = grid.stencil([0, 0.5], [0.1, -0.4])
basis = sample.basis(weights=1 + grid.x**2, alpha=np.sqrt(2))
value, dx, dy = basis.field(grid.y[:, None] - grid.x)
```

Control arrays broadcast to `(ny, nx)`. Sample coordinates broadcast together. Reuse a basis for independent scalar fields, or normalize the same stencil with different control parameters for each field. `Lattice` derivatives use the supplied chart units. `Projection.sample` converts them to world pixels.

## Architecture and controls

[The projection](sim/hyperspace/geometry.py) reads cloud and star positions and masses from the live slices in `sim/fields.py` and includes all compact objects in `sim/physics.py`. It deposits each raw mass bilinearly onto four surrounding sites. Positions beyond the enclosing square deposit at the nearest edge. This conserves deposited mass. The resulting control values are **mass per site**, so changing cell sizes can change amplitudes even for uniform physical density. Interpolation itself does not conserve the integral.

The potential diagnostic starts at $\phi_0=-\rho$ and performs twelve sweeps of
$\phi_{k+1}=-\rho+0.23 A\phi_k$ for four-neighbor adjacency $A$ and zero exterior. The iteration has maximum row sum at most 0.92 in its linear part. It approximates a screened inverse on an index graph with limited range. Graph distance ignores unequal physical knot spacings. The boundary and the sweep count both affect the result. This is a deliberately imposed smoothing law. The existing gravity backends compute forces and do not expose a common scalar potential.

| Viewer mode | Weight | Exponent |
| --- | --- | --- |
| polynomial | 1 | 1 |
| rational | $1+\log(1+\rho)$ | 1 |
| 99/70 | same | $99/70$ |
| sqrt2 | same | $\sqrt{2}$ |
| variable | same | $1+(\sqrt{2}-1)\rho/(1+\rho)$ |

The remaining scalar views show deposited mass, interpolated influence weight and vacuum energy. Vacuum controls sample the local side of a decay front in `sim/vacuum.py`. Smoothing a discrete transition can display intermediate energies. Those values never enter the actual landscape or the compactification calculation.

The lab draws snapshots on a separate refresh schedule (default 12 Hz). The live experiment samples the field before each physics tick. The existing trajectory serializer omits local clocks, so its output alone cannot reconstruct an experiment.

Both standalone browser pages use the coupled preset with 19 controls per axis. They precompute cubic basis values and derivatives, then update the weights as mass moves. Each frame draws the visible grids before the first entity. On the interactive page **T** toggles grids and clock probes. Deploy always draws the grids and omits all panels. The other presets and population trials are available through the Python research module.

## Measurements and initial hypotheses

The headless benchmark runs one warmup per mode, then measures deposition, graph relaxation, reweighting and one scalar plus gradient. It excludes stencil construction, rendering and physics. These are local measurements from 20 repetitions on the same seeded 1,800-body Big Bang snapshot. The seed initializes Python and NumPy for this experiment only. Different arithmetic backends can diverge in evolving runs.

| Controls per axis | Samples per axis | Grading | √2 median ms | p95 ms | Peak slope per pixel |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 41 | 1 | 1.32 | 1.40 | 53.20 |
| 19 | 81 | 1 | 3.93 | 4.54 | 29.27 |
| 35 | 81 | 1 | 3.84 | 4.23 | 12.48 |
| 19 | 81 | 1.5 | 3.72 | 4.76 | 29.77 |
| 35 | 161 | 1 | 15.61 | 16.64 | 16.88 |

The largest partition error for √2 was $4.45\times10^{-16}$ or smaller. At 19 controls and 81 samples with uniform breaks, the maximum difference between √2 and 99/70 divided by peak absolute potential was about $4.4\times10^{-6}$. Floating-point values approximate both exponents. This snapshot gives no evidence for a special effect of irrationality. A useful follow-up is to sweep neighboring exponents at multiple precisions.

Peak slopes changed materially under refinement. The 35-control result changed even when only sampling density increased. Before interpreting peaks as structure, hold the source length scale fixed, account for cell area and test convergence away from boundaries. The current graph and deposition scales move with the lattice and the barrier.

## Geometry and clocks (phases 3–6)

Choose a research preset with `python -m sim.hyperspace --experiment local`. For individual switches use, for example, `--features dynamic,local,force,inherit`.

| Preset | What changes |
| --- | --- |
| legacy, spatial | Measure geometry while retaining baseline physics and uniform time. |
| local | Slow local clocks as the instantaneous field deepens. |
| dynamic | Relax the field toward its source and neighboring values, with no feedback on matter. |
| coupled | Combine dynamic geometry and local clocks with an extra acceleration toward increasing depth. |
| evolutionary | Add inheritance of the parent's parameters with independent lognormal mutations (default log standard deviation 0.03). |
| relational | Replace prescribed clock rates in evolutionary mode with increments derived from field changes. |
| async | Stagger relational geometry updates by row using the last measured source. Particle interactions still use the shared physics tick. |

Depth uses logarithmically scaled graph potential modulated by vacuum energy. The extra force samples spline gradients and removes mass-weighted bulk acceleration from the cloud and star population. This does not guarantee energy conservation. Inherited parameters cover gravity, spline exponent, clock exponent, response, density, vacuum influence, sensitivity, connectivity, relaxation and relational scale.

The local rate is $(1+\lambda D)^{-\beta}$ for depth $D$. Accumulated age integrates this rate at fixed chart coordinates. Mean age includes the empty corners of the square. Selected timers and event probabilities use local elapsed time, including stellar evolution, cooling and collisions. Pair probabilities use the mean duration of both participants. A baseline tick probability $p$ becomes $1-(1-p)^{60\Delta\tau}$, with zero probability when a clock stops. Sampling can change the random sequence even with matched seeds.

Relational clocks accumulate the four-neighbor power mean of absolute depth changes with order $2\alpha$, multiplied by `--relational-scale`. The root makes the increment proportional to change under uniform subdivision. Static fields produce no time. Field evolution itself uses an external scheduler, so this is a feedback experiment. The covariance dimension in the run output describes the shape of matter on the imposed plane.

## Entity clocks and matter accounting

Python and both web pages track elapsed simulation seconds on each cloud
or star (`clouds.TAU` in Python, `clouds.tau[i]` on the web) and compact
object (`body.tau`). Each tick samples the local
duration at the starting position, falling back to coordinate time without
a clock field. Transfers and surviving rows keep their history. New objects
start at zero and advance next tick. These passive clocks are independent
of grid age, display years and wall time. They model local history without
assuming relativistic proper time.

Both cloud merger passes use the participants’ current local increments at
collision time. Set `Experiment(interaction_rule='geometric')` to change
the arithmetic default. Other options are `harmonic`, `slowest` and
`fastest`. Local durations also govern stellar event probabilities, giant
countdowns, white dwarf cooling and pulsar timing. Vacuum event trials use
the mean duration. Motion, gravity, barrier dynamics, shock and pulse
lifetimes, compact mass decay, accretion and vacuum front propagation use
coordinate time.

Matter diagnostics are off by default. To inspect a tick in Python, run

```python
from sim import physics
from sim.accounting import Ledger
from sim.hyperspace.evolution import Experiment

state = physics.initialize_state()
run = Experiment('coupled', accounting=Ledger(strict=True))
run.attach(state)
run.step(state, [], 1/60)
report = run.accounting.snapshot()
print(report['global_balance']['residual'], report['universes'][0]['lifetime'])
```

After `run.attach(state)`, both `run.step(state, ticker, dt)` and
`step_multiverse(state, ticker, dt)` use the attached experiment to observe
each timeline once. A failed clock validation leaves ages, timelines and
accounting unchanged. Correct the invalid rate and retry the tick.
For isolated tests with a deliberately prepared timeline, use
`physics.step(u, u.barrier, dt, preobserved=True)`. This single-universe
call uses the supplied durations and skips experiment scheduling and ledger
management. Unclocked standalone calls still use coordinate time.

On either `web/index.html` or `web/deploy.html`, append `?accounting=1`
to enable diagnostics or `?accounting=strict` to stop on a mass breach.
The optional `interactionRule` parameter works independently, for example
`?accounting=1&interactionRule=geometric`. After the first physics tick,
inspect a copy in the browser console with

```js
const report = window.simcraft.getAccounting();
console.log(report.global_balance.residual, report.universes.map(u => u.lifetime));
```

Use `window.simcraft.getAccounting(true)` for the last report before a
reset. An unavailable report returns `null`. Neither page adds an overlay.

The snapshot includes local and global totals, flows by cause, residuals
and peaks. After attaching a fresh state, `snapshot(previous=True)` returns
the prior final report. Strict mode raises on a mass discrepancy above
`1e-9 + 1e-12 * max(1, abs(opening), abs(closing), total absolute flow)`
in simulation mass units. Boosts use net retained mass. Accretion waiting
outside the live inventory leaves at capture and returns as retained mass.
Local balances include imports and exports. Global mass residual equals
closing minus opening minus created plus removed. The ledger checks
`global_balance.transfer_imbalance` (imports minus exports) independently,
both overall and by cause (`transfer_by_cause`). Coordinate remapping is
recorded separately. A breach lists `failure_reasons` in the snapshot and
strict mode reports the tick and reasons before stopping.

Momentum, orbital angular momentum about world pixel (0, 0), and kinetic
energy use simulation masses, pixels and seconds. These budgets are partial.
Solver recoil includes internal exchanges. Gameplay spin lacks consistent
physical units, and the force laws lack a shared potential. Heat, radiation
and field energy are excluded, so kinetic changes cannot establish total
energy conservation.

## Comparing force lookups

The [PR 10 audit](experiments/force_audit/README.md) separates interpolation error from the powered spline's response to a constant gradient. Python and both browser pages now differentiate the spline directly at each particle by default. The 19×19 clock and display grid stays unchanged. To try the previous sampled method, a denser grid or a direct headless run, use one of the following.

```sh
python -m sim.hyperspace --force-method sampled --seed 100
python -m sim.hyperspace --force-samples 73 --seed 100
python -m sim.hyperspace --runs 8 --steps 600 --backend tree --seed 100 --force-method direct
```

The sampled method defaults to the control count per axis. Direct evaluation has no force grid. Headless JSON records `force_method`, `force_samples` (null for direct), `coupling` and the active flags. Only presets with `force` use the extra kick. These options leave deposition, clock sampling and the displayed grid unchanged. The lab's `--samples` sets diagnostic resolution independently.

On either standalone page append `?force=sampled` for the previous lookup or `?forceSamples=73` for a denser grid. The browser accepts 2–512 samples per axis. Invalid options log a warning and retain the default. Combine with other parameters using `&`, for example `?preview=cosmology&force=direct`.

## Population trials (phase 7)

These historical trials used sampled forces. Each command emits one JSON object per run, including parent IDs, formation ages, accumulated times, parameter values and descendant counts. Use the same backend and seeds for comparisons.

```sh
python -m sim.hyperspace --force-method sampled --backend tree --seed 100 --runs 8 --steps 600 --compare legacy local dynamic coupled evolutionary relational async
python -m sim.hyperspace --force-method sampled --backend tree --seed 100 --runs 8 --steps 600 --compare relational async --relational-scale 2.5
python -m sim.hyperspace --force-method sampled --backend tree --seed 100 --runs 8 --steps 600 --compare relational async --relational-scale 25
python -m sim.hyperspace --force-method sampled --backend tree --seed 100 --runs 3 --steps 4200 --compare evolutionary coupled
```

The [94 trial summaries](experiments/hyperspace.csv) use the compiled tree backend, 19 controls per axis, a 60 Hz timestep and the default √2 basis. No run reported numerical divergence. The table gives means over seeds 100–107 after ten simulation seconds. Stars are counts at the end across all surviving universes.

| Preset | Scale | Root mean age (s) | Stars |
| --- | ---: | ---: | ---: |
| legacy, dynamic (each) | — | 10.00 | 200.0 |
| local | — | 7.83 | 117.1 |
| coupled, evolutionary (each) | — | 8.09 | 109.3 |
| relational | 0.25 | 0.10 | 0 |
| async | 0.25 | 0.11 | 0 |
| relational | 2.5 | 10.73 | 167.3 |
| async | 2.5 | 10.86 | 203.8 |
| relational | 25 | 77.41 | 415.5 |
| async | 25 | 96.54 | 390.6 |

Scale 2.5 is a useful starting point for matching elapsed time on this grid. The default 0.25 nearly stops both change-based clocks. Raising the scale changes the matter feeding the next update, so age need not increase linearly with scale. Repeat at other resolutions and event periods before treating the match as robust.

In the 70-second runs (seeds 100–102), roots averaged 6.33 descendants with mutation and 4.33 without. Three pairs can demonstrate multigeneration inheritance but cannot establish a selection advantage. Compare larger populations at matched parent ages and account for differences in local formation time before drawing that conclusion.

## Matter-mediated relaxation

This experiment asks how an existing universe changes when matter helps
determine which parts of its hyperspace field exchange information. It
uses the spatial spline lattice, so the network inherits spatial locality.
The [coordinate-free reference experiment](EMERGENCE.md#can-local-interactions-generate-stable-spatial-geometry) remains a separate test.

Let W[i,s] be the fraction of entity i's mass deposited on site s. Simcraft
already computes these bilinear weights at up to four surrounding Greville
sites. Clouds and stars use their current rows, compact bodies use their
current positions and mass, and each universe uses its own moving chart.
At a fixed field step, an entity samples the site depths D. Sites then
average those samples in proportion to the mass each entity deposited.

```text
sample[i] = sum_s W[i,s] D[s]
rho[s]    = sum_i mass[i] W[i,s]
linked[s] = sum_i mass[i] W[i,s] sample[i] / rho[s]
near[s]   = (1 - weight) ordinary[s] + weight linked[s]
```

Empty sites retain the ordinary reflecting four-neighbor mean. Weight zero
bypasses the graph calculation in physics. Positive weights change the
neighbor input to the existing synchronous relaxation step. Its output
already drives local clock rates and the centered force in the coupled
preset. There is no extra pair force or change to mass-transfer rules.
The linked average alone preserves a constant field and the sum of depth
times deposited mass on a fixed graph. This identity is not a conservation
claim for the full simulation. The asynchronous preset does not support
nonzero matter coupling.

### Reproduce paired measurements

From the checkout, use the existing headless runner with the same backend,
settings and seeds. The example weight is an experimental choice.

```bash
python -m sim.hyperspace --runs 2 --seed 13001 --steps 360 --emergence > control.jsonl
python -m sim.hyperspace --runs 2 --seed 13001 --steps 360 --emergence --matter-coupling 0.5 > linked.jsonl
```

Each line includes the standard simulation results plus `matter_coupling`
and `neighborhoods` at initialization, every 60 committed ticks and the
final committed tick. Each sampled world reports its lineage ID, live
population, mass and occupied site count. The most massive entity at
each sample is the root, with ties resolved by projection order.
Its index is local to that snapshot. The root can change between samples.
The record includes its type, mass and local clock rate plus the total
mass of distinct direct neighbors. The `ball` array counts reachable
entities within zero, one, two and subsequent hops through shared sites.
It ends when the component stops growing. No dense entity-pair matrix
is needed. The inspector uses the same relation on the displayed state.
Cloud selection follows the visual offsets carried with live rows, and
compact objects use their existing IDs. Once an entity disappears, the
inspector falls back to the most massive entity in the first visible universe.

In a CPU tree smoke check at seeds 13001 and 13002, the zero-weight runs
matched the ordinary run records after excluding timing and the added
diagnostics. At weight 0.5 the final star counts changed from 92 to 95
and 105 to 140 respectively. These two paired trajectories verify a
behavioral effect. They do not establish a trend or an optimal weight.
