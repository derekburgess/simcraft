# PR 10 force audit

**Historical baseline:** This audit compared the former 19-sample default with direct differentiation of the existing depth spline. Python and both web versions now default to direct evaluation. It removed a material interpolation error and ran faster here than either large lookup table. It still inherits the powered spline's bias on a constant slope. A change in stellar counts cannot tell us which physical model is right.

This audit starts from `fa026e945048761f5c4d4bcd0442962c34ad5ef6`. The [original trials](../hyperspace.csv) remain separate. All seeds below are exploratory. No independent confirmation seeds were used.

## Two different errors

1. **Spline representation.** Put the x Greville coordinates into the control values with unit weights and radius. The target derivative is one. Increasing controls from 19 to 35, 67 and 131 reduces the maximum central-half scalar error from 0.001252 to 0.000158. The derivative at the center stays at **0.932142**. At 19 controls the core slopes span 0.932142 to 1.057453. Two equal masses at x = 0 and 4/9, y = 0 receive opposite x kicks of approximately −0.062656 and +0.062656 at unit coupling and timestep. Bulk momentum cancels while relative motion persists.
2. **Force lookup.** Hold the controls, depth, weights, exponent and radius fixed. Compare the bilinear lookup with the analytic gradient at the clipped particle position. Both use the same positive force sign, world units and mass-weighted bulk subtraction. Derivatives match finite differences of that spline in the interior. This test makes no assumption that the chosen spline is physically exact.

## Frozen comparison

[Snapshots](snapshots.csv) cover initial conditions and the next force observation after 600 baseline steps for seeds 100–107. The initial snapshots contain 1,800 clouds each. Aged snapshots contain 792–800. Each alternative acts on a scratch velocity array. The root follows the original 19-sample trajectory throughout.

The metric is RMS vector error divided by RMS direct acceleration after centering. Each cloud counts equally in the RMS. The table gives medians of per-seed percentages, with the largest full-snapshot percentage in parentheses. Edge means either normalized coordinate has magnitude at least 0.8. Band results retain the full population's centering. Two aged snapshots have no edge particles, so the aged edge median uses six seeds. The CSV includes absolute RMS and maximum vector errors in world pixels per second squared.

| Force samples per axis | Birth % (worst) | Aged % (worst) | Birth interior / edge % | Aged interior / edge % |
|---|---:|---:|---:|---:|
| 19 | 28.83 (43.83) | 13.07 (26.38) | 12.40 / 37.47 | 12.35 / 14.44 |
| 37 | 16.28 (32.35) | 4.88 (12.94) | 4.77 / 21.75 | 4.59 / 5.83 |
| 73 | 5.86 (20.28) | 1.26 (5.26) | 1.26 / 8.13 | 1.27 / 1.33 |
| 145 | 0.75 (7.93) | 0.33 (1.14) | 0.32 / 0.95 | 0.32 / 0.36 |

For scale, divide the same 19-sample RMS discrepancy by RMS ordinary cloud gravity alone. The median ratio was 126.70% at birth and 3.14% after 600 steps. Other forces also act on particles. Neither ratio measures total trajectory error.

## Cost and decision criteria

The exploratory thresholds set before the runs were at most 1% median lookup error, 5% worst-snapshot lookup error and 16.7 ms for a three-universe frame. No sampled option met all three. Direct evaluation defines the lookup reference and passes the measured CPU budget, with limited headroom. Check complete interactive frames on target hardware before switching defaults.

| Method | Birth kick ms | Aged kick ms | Peak MiB at birth | Frame median ms | Frame p95 ms |
|---|---:|---:|---:|---:|---:|
| 19 | 0.16 | 0.11 | 0.20 | 11.83 | 12.57 |
| 37 | 0.87 | 0.80 | 1.95 | 14.27 | 15.35 |
| 73 | 2.95 | 2.62 | 7.42 | 20.04 | 21.11 |
| 145 | 16.92 | 15.99 | 29.09 | 45.18 | 46.47 |
| Direct | 1.74 | 0.90 | 2.54 | 14.25 | 15.07 |

Kick times are medians over seeds of seven warm calls including scratch velocities. The ordinary 19-grid projection is already needed for clocks and display. Peak is the largest cold per-kick allocation traced by Python, including any new stencil, excluding existing simulation data. It does not measure process RSS. The [frame benchmark](frames.csv) runs a CPU tick and offscreen 1920×1080 world render with grids and the clock panel, seed 444, three rings starting with 600 clouds each, 25 warmups and 175 measured frames. It excludes display swap, entropy processing and the rest of the HUD. Timings depend on the machine and trajectories diverge during the frame test.

## Downstream sensitivity

[Short trials](trials.csv) use 88 runs. The table shows coupled means over eight seeds, keeping dynamic relaxation and local clocks active even for zero coupling. Counts include all surviving universes. Formed holes are cumulative across timelines. Parent checkpoints use the first step reaching the target root mean age, so the overshoot is at most one step for coupled clocks.

| Force | Stars at 600 steps | Root seconds | Live / formed holes | Stars at 7 parent seconds | Live / formed holes at 7 s |
|---|---:|---:|---:|---:|---:|
| 19 | 105.50 | 8.089 | 4.25 / 15.13 | 98.50 | 3.75 / 13.50 |
| 73 | 80.88 | 8.154 | 4.00 / 13.38 | 78.38 | 3.38 / 10.88 |
| Direct | 139.25 | 7.976 | 4.88 / 17.75 | 123.88 | 4.75 / 15.50 |
| Zero coupling | 114.38 | 8.048 | 4.25 / 14.88 | 105.00 | 4.00 / 13.00 |

The repeated coupled baseline matched every recorded outcome at both checkpoints. Individual results differ from the review and historical CSV, including seed 100 with 117 baseline stars here. Direct minus sampled star counts ranged from −31 to +137 at 600 steps. Five of eight pairs increased. A seed is one observation.

No short run produced descendants. Evolutionary therefore matched coupled for the two methods tested. Relational and async ended with zero stars and holes under both lookups at the default scale. Mean absolute paired root-age differences were 0.00239 and 0.00462 seconds respectively. Their parent checkpoint was 0.05 seconds. Legacy, spatial, local and dynamic omit the extra force by default. This audit keeps clock sampling fixed and makes no inference about clock accuracy.

[Long trials](long.csv) add 12 coupled runs on seeds 100–102. Each pair of values below shows the mean at **70 scheduler seconds / 40 root seconds**. The two checkpoints occur at different ticks.

| Force | Stars | Live holes | Formed holes | Descendants |
|---|---:|---:|---:|---:|
| 19 | 603.33 / 504.67 | 27.33 / 17.00 | 313.00 / 163.67 | 5.00 / 2.67 |
| 73 | 573.33 / 386.33 | 24.67 / 13.33 | 246.33 / 111.67 | 4.67 / 2.33 |
| Direct | 504.67 / 481.33 | 17.67 / 16.00 | 197.67 / 136.67 | 3.67 / 2.67 |
| Zero coupling | 661.67 / 493.00 | 27.33 / 18.33 | 285.67 / 156.67 | 4.67 / 2.67 |

The apparent descendant gap between direct and the 19-sample baseline vanishes in these means at matched parent age. Three seeds cannot establish selection or even a consistent direction of effect.

## Affine correction experiment

[Manufactured planes](affine.csv) use direct evaluation throughout. Compare unit-power splines, the powered spline and a local first-order fit using the powered weights. Test four orientations with equal weights and with frozen nonuniform weights. With equal weights the ordinary cubic reproduces affine fields. Changing weights alone can break that property. Tests also translate and rescale the chart, and check the corrected derivative on a nonlinear field.

The fit solves a weighted 3×3 moment system using offsets in knot spacings. It includes the derivative of the weights. Accepted plane fits had gradient error below 6×10⁻¹⁴, but at x = 0.99999999 the condition number exceeded 2×10¹⁰. On a clamped boundary the normal direction loses rank. Blank errors indicate rejection above 10¹⁰, including singular systems. This research-only fit adds a solve per particle and needs a boundary policy before any live trial. Changing control count also changes the source smoothing scale and is a separate experiment.

## Reproduce

Linux x86-64, Intel i5-12400, Python 3.12.9, NumPy 2.2.4, pygame 2.6.1, compiled Barnes–Hut tree, 60 Hz. The existing extension was used as installed. Standalone scripts were tested with Node 22.14.0 and Chromium. The [shared fixtures](fixtures.json) use seed 100 at both ages, ten actual particles plus four probes including out-of-chart points. Python and both browser pages check centered accelerations at all five settings to absolute tolerance 10⁻¹¹. Browser timings were outside the CPU benchmark.

Run from the repository root with the compiled extension. The measurement scripts replace the corresponding audit files. The original population CSV is untouched.

```sh
export OPENBLAS_NUM_THREADS=1
python -m tools.force_snapshots
python -m tools.force_frames
python -m tools.force_trials > experiments/force_audit/trials.csv
python -m tools.force_trials --long > experiments/force_audit/long.csv
python -m tools.force_affine
python -m unittest discover -s tests
node tests/test_web.mjs
```
