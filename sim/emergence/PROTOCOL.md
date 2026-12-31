# EMG-001 v1

Use the union of two edge-disjoint shuffled Hamiltonian cycles. Redraw the
second on overlap up to 10,000 times. Independently shuffle equal numbers of
zeros and ones. Uniform starts with replacement, fair family coin, uniform
neighbor, nonbacktracking walk. Reject invalid proposals. Frozen rewires count
as rejected attempts. One acceptance uniform per proposal. Accept ΔH ≤ 0
or U < exp(−β ΔH). One sweep = N attempts. No physical time.

Use Python Random seeded by the little-endian 128 bits from NumPy SeedSequence
[N, block, key]. Keys 0 graph, 1 q, 2 proposals, 3 acceptance, 4 permutation
schedule, 5 roots, 6 endpoint swaps, 7 reserved for layout, 8 bootstrap.
Pair all arms within size and block. Compare a fresh permutation of starts
each sweep in both coupled arms at N=2048 in the pilot, using the same blocks.
The primary arms are frozen β=2, neutral β=0 and coupled β=0.5 and 2.
Measure the initial graph once per block. Shuffle each primary coupled
endpoint separately for 5E then 10E successful swaps. No mixing guarantee.

Sample 32 distinct shared roots. Distances exclude self for quantiles
(10,25,50,75,90%, nearest rank). Fit log mean ball on log radius and on
radius with intercepts. Use r≥2, 10≤B≤0.20N, ≥5 points spanning ≥3×.
Sensitivity cutoffs 0.10 and 0.30. Predict alternating positions in both
directions, pool squared residuals. Overlap the middle radius for odd halves.
Use adjacent log slopes and population SD. Measure largest same-state regions
per state at late checkpoints and endpoints with the subset of shared roots
inside each. Secondary sensitivity removes the radius nearest half the
smaller largest region's size and its immediate neighbors if both regions
cover ≥25% of N. Keep the primary fit unchanged. Lazy diffusion uses exact
sparse propagation from the first eight roots, steps 1,2,3,4,6,8,12,16,24,
32,48,64,96,128,192,256, fit log return at ≥4 and ≥5/N over ≥5 points
spanning ≥4×. Report root SD. No Monte Carlo walk error.

Calibrate cycles and periodic square/cubic lattices within 0.25 of their
known volume exponents. Inspect false positives on random and bridged
controls. Stop interpretation on failed invariants or calibration.
At 2048 and 8192 require ≥9/12 of the same seeds within each size passing
at both 250 and 500 (polynomial RMSE ≤80% of exponential and strictly
smaller, half slopes within 25% of full slope). Median slopes of passing
pairs must change ≤20% relative to earlier/smaller across time and size.
Require median radius span to increase with size at both times. Apply the
same tests to neutral and frozen, single snapshots to initial and shuffles.
Use 2,000 paired whole-block bootstrap draws for descriptive percentile
95% intervals on mean differences. No candidate without control separation,
diffusion, bottleneck and scheduler checks. Inadequate scales, precision,
mixing or completion imply unresolved. Resolved alternatives or equivalent
controls imply no support. No tuning or automatic follow-up.
