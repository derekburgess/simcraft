# simcraft
![hehe](/assets/cmb.jpg)

A zero-player universe simulator, and a small piece of applied metaphysics.

**The math.** Simcraft is not a physics code in the validation sense — it is a designed dynamical system: dissipative, driven, and hybrid (a continuous gravity flow punctuated by discrete events — collisions, ignitions, stellar fates — whose odds depend on the state; formally, a piecewise-deterministic Markov process). There are no conserved quantities, on purpose. The barrier breaks translation symmetry, damping breaks time symmetry, and by Noether's theorem nothing is owed. Structure comes from attractors instead of invariants: galaxies form *because* energy is lost, not despite it.

**The metaphysics.** Runs are unrepeatable by design. Floating-point addition is not associative, each gravity backend sums in its own order, and chaos amplifies every last-bit difference into a different history — so no universe can be re-run, and none exists before it happens. Rounding is many-to-one, so the arrow of time is built into the arithmetic: the map cannot be inverted, the universe cannot be rewound. Each run is an event, not an object. When it ends it is gone completely, leaving one 42-digit number — the whole trajectory folded through an entropy pool that never forgets — as proof that this particular universe occurred. Nobody plays. The universe records itself, says one unrepeatable thing on the way out, and that's the point.

---

2026 CE //

**The vacuum landscape (Python and web).** Two cyan rings can share a color and have different expansion rates. Simcraft tracks 97 flux values beneath the four colors. A black hole can pass that exact value to its child. A golden front changes the flux where it passes. Seven pink contours appear when the extra dimensions unfold and the universe disappears. [Try the four-universe preview](#vacuum-energy-and-wave-motion-python).

Vacuum energy and decay pass using `Codex/6.3 Astra Ultra`. We first adapted the potential in [De Luca, Silverstein and Torroba’s paper, A Frontier de Sitter model in M theory, §4](https://arxiv.org/pdf/2612.30255) to give Simcraft four vacuum states in both Python and the browser. Their relative energies set how fast a universe expands or contracts. The height of the energy barrier helps determine how long each state lasts. A child universe inherits the vacuum at the black hole that opened it, with a 15% chance of mutation. So two black holes on opposite sides of a golden decay front can pass different vacua to their children, even in the same parent universe.

Spectral taxonomy pass using `Claude Fable 5`. The three star tiers are now seven spectral classes (M/K/G/F/A/B/O — the real main sequence) plus flavors: Cepheids pulse in the F-band instability strip, cool carbon stars burn ruby-red, the heaviest O stars shed Wolf-Rayet shells in their last moments, and failed stars smolder as brown-dwarf embers. Retiring stars now swell into red giants — engulfing their civilizations, as ours will — before shedding their nebulae. The trick that made it safe: the display ladder is fully decoupled from the fate thresholds and collision sizes, which do not move — mass 42 still decides who dies violently, and the merge pipeline sees the exact same universe it always did. The ticker now names the dead by class.

Math & metaphysics pass using `Claude Fable 5`. Universes now evolve: a child ripped from a parent inherits its parent's local physics (gravity, fusion, collapse dials) with a small mutation, so under the multiverse's carrying capacity, physics that makes more black holes leaves more descendants — Smolin's cosmological natural selection, with heredity this time. Star formation quenches as Z ratchets up, so a chemically completed universe dies quietly of heat death; a universe ground down below half its natal radius dies in a Big Crunch, taking everything inside with it; dead universes leave epitaphs in the ticker. Black holes now feel an Eddington throttle — fed holes hover just under the mass cap instead of pinning at it forever, and a starved hole evaporates: Hawking wins in the end, as the event log always promised. The whole cluster drifts toward its mass-weighted centroid — dark flow, honoring the original inspiration. The quit number is now 42 digits, for obvious reasons.

Astrophysics realism pass using `Claude Fable 5`. Stellar fate now follows mass (red dwarf → sun-like → blue giant, the real temperature sequence), with metallicity biasing ignition size and neutron-star-vs-black-hole outcomes. Sub-massive stars retire as white dwarfs via planetary nebulae (WD-WD collisions detonate as Type Ia supernovae); pulsars spin down and cross the death line instead of exploding; kilonova remnants are mass-dependent (magnetar or black hole, per GW170817). Each universe chemically ages: a metallicity Z ratchets up with every enrichment event and blends ejecta composition metal-rich over stellar generations. Supernova/pulsar shockwaves now trigger star formation in the clouds they compress. New HUD: a live event ticker with real-physics glosses, a Z stat, and an entity/element legend on `[L]`.

Full performance refactor using `Claude Fable 5`. Split the sim into modules around a numpy structure-of-arrays core; cloud gravity now has swappable backends (Taichi GPU, a new Cython Barnes-Hut quadtree, numpy brute-force) computing the same physics rules — never the same bits; float addition isn't associative and each backend sums in its own order, which is embraced: runs are unrepeatable by design. Much faster.

Huge refactor using `Claude Code Opus 4.6`
The "Ring" concept has been changed to a dynamic manifold barrier that is manipulated by gravity and gravitational events.
Many other little improvements and bug fixes. Improved RNG and now output number on quit.

2025 CE // 

As the project has grown and AI models have become more capable, agentic IDE's more user friendly, this project has shifted to function as a sort of test. Models that have contributed: `Github Copilot/GPT-3`, `GPT-4`, `GPT-4o`, `GPT-4o-mini`, `Claude 3.5 Sonnet`, `Claude 3.7 Sonnet`, `Gemini 2.5 Pro`, `Grok-2`

Added a RNG for fun...

2023 CE //

A "blocky" (like minecraft) 2D Universe Simulator (Simcraft). Original base structure was written with OpenAI GPT3.5/4 and VSCode Copilot. Enhanced, tested, and debugged by Derek. Used https://www.pygame.org/

## Original Context

Inspired by: 

https://en.m.wikipedia.org/wiki/Zero-player_game

https://en.m.wikipedia.org/wiki/Great_Attractor

https://en.m.wikipedia.org/wiki/Dark_flow

https://www.bbc.com/news/science-environment-67950749


## Usage

[Hyperspace](HYPERSPACE.md) runs by default in Python and both browser versions. The simulation evaluates the extra gravitational force directly at each cloud and star. Each universe has a local clock field that affects stellar evolution, collisions and vacuum decay. In Python and the interactive browser page, press **T** to show or hide the grids and clock panel. Left-click and right-click to place probes A and B in the nearest universe. Hiding the panel leaves the physics running.

Run `python -m pip install .` then `simcraft`. From the repository root, `python -m sim.sim` runs the working copy.

For development, activate the environment you use to run `simcraft` and install with `python -m pip install -e .` from the repository root. The command will then load Python edits from this checkout on restart. After changing `sim/fastphysics.pyx`, rebuild the compiled extension with `python setup_fastphysics.py build_ext --inplace`.

### Emergence and matter links

Run `simcraft` or open [web/index.html](web/index.html) to see matter links. Two entities are neighbors when they contribute mass to the same hyperspace control site. Each visible universe marks its most massive entity in cyan. The readout shows the selected entity’s type, mass and clock rate, along with its neighbor count and their combined mass.

| Control | Action |
|---|---|
| E | Toggle matter links and the readout |
| Left-click with clocks hidden | Follow the nearest entity, marked in gold |
| Right-click with clocks hidden | Return to the most massive entity |
| T | Show or hide the grid and A/B clocks above the matter readout |

The default coupling is zero, so inspecting links leaves physics unchanged. Use `simcraft --matter-coupling 0.5` to try feedback or `simcraft --no-emergence` to start without the inspector.

For headless experiments, [interaction history](EMERGENCE.md#interaction-history) records magnetic kicks after the participants separate. It is off by default. The [replay checks](PERFORMANCE.md#relational-replay-checks) cover capacity stops and rendering across Python and both browser pages.

[Emergence](EMERGENCE.md) explains how the links work and how to run the separate graph experiment with `simcraft --emg-001`. The experiment found that matching states clustered together, but neighborhoods still grew much like those in random graphs.

### Resource modes

Plain `simcraft` runs physics in a separate process so the window can respond
while a tick is still running. Space pauses or resumes physics. R resets the run.
Use `simcraft --no-worker` to compare with the single-process loop. Both
offline pages also use a worker by default. Add `?worker=0` to run inline. The interactive page also
supports Space and R. A responsive display can show an older state.
See [shock measurements, worker tests and limits](SHOCKS.md).

Plain `simcraft` and both offline pages keep legacy physics. The renderer can drop
to 30 redraws/s under load. Physics retains its fixed step. Slow machines may
advance fewer simulated seconds per wall second.

For a short comparison without cloud trimming, try
`simcraft --resources resolved --limit-local 8192` or append
`?resources=resolved&limitLocal=8192` to either page. A capacity stop preserves
the last complete tick. Relaunch with higher limits to run longer. The experimental
`compact` mode only combines compatible gas. Its 800-row default **stops on the
first ordinary tick** because newly created clouds still have emission opportunities.
The 32,000-row, 128-hole configuration is a stress test. Those limits control
when the run stops or tries to combine gas. They do not keep frame time steady.
Use plain `simcraft` for interactive play.
See [resource settings and measured tradeoffs](PERFORMANCE.md) before choosing a budget.

### Browser simulation

Both pages work offline. On [web/index.html](web/index.html), press **E** or select **Matter** to toggle links. **T** or **Clocks** stacks the clock panel above the matter readout and gives the mouse buttons to the A/B probes. With clocks hidden, click to follow an entity or right-click to restore automatic selection.

[web/deploy.html](web/deploy.html) automatically shows the most massive entity and its links in each visible universe. The grid and links stay behind the entities. There are no panels, buttons or hotkeys.

Both pages start with observational links. Append `?matterCoupling=0.5` to try experimental feedback. Use `?preview=cosmology&matterCoupling=0.5` to try it across four universes.

Append `?preview=cosmology` to either page URL for the four-universe preview. On the interactive page, use `?flux=80200` to start in the shallowest well. Resets return to the usual neutral Big Bang.

Both pages embed the 97 wells and event settings. After changing the Python landscape or tuning the vacuum settings, run `python -m tools.sync_web_landscape` to refresh both files. Run `node --test tests/test_web.mjs` to check both simulation scripts.

### Vacuum energy and wave motion (Python)

Run `python -m tools.stability_probe --cosmology` from the repository root to see a merger pulse at upper left, a decay front at upper right, inflation at lower left and decompactification at lower right. The last two effects start immediately and last a few seconds. For the original pulse comparison, use `python -m tools.stability_probe --preview`.

**H** toggles the key, **L** shows events, **R** returns to an ordinary Big Bang and **Q** exits.

| Preview position | Ring | Starting vacuum | Unforced radial drift |
| --- | --- | --- | ---: |
| Upper left | Orange | Negative | −0.292 px/s |
| Upper right | Blue | Neutral | 0 px/s |
| Lower left | Cyan | Positive | +0.180 px/s |
| Lower right | Violet | Strongly positive | +0.269 px/s |

These are four presets. A normal Big Bang starts at g = 79,856, the sample closest to zero energy. After a brief period of inflation, the ring drifts at a speed proportional to the square root of the absolute energy difference from that baseline. Loose gas follows the change in scale. Stars and compact objects keep their orbital motion.

* **Inheritance.** A child takes the flux at the black hole that opened it. A mutation occurs at 15% of births. Half of mutations change the flux by eight. The rest pick a value in a neighboring color band.
* **Flux decay.** An amber bubble converts its surroundings to a vacuum in the next lower band. The mean waiting time is 600 physics seconds in each eligible band. The negative band can still end in a Big Crunch.
* **Decompactification.** A positive vacuum can escape toward larger internal volume at fixed flux. A lower barrier makes escape more likely. At g = 79,968 the escape rate is one per 1,800 physics seconds, competing with ordinary decay. During dissolution matter stops evolving and incoming wormhole transfers cease. After three seconds the ring disappears.

#### What comes from the paper

[De Luca, Silverstein and Torroba, §§4–5](https://arxiv.org/pdf/2612.30255#page=33) give the potential, the flux spacing, and a [fixed-flux escape path](https://arxiv.org/pdf/2612.30255#page=64). [The table builder](tools/build_landscape.py) follows a minimum and a saddle in seven internal lengths, three shears and one wall field. It checks the signs of the eleven static Hessian eigenvalues at both points. At g = 79,968 the calculated energy is about 7.02 × 10⁻³⁵ M₄⁴ and the saddle has 2.19 times the internal volume of the minimum. These internal lengths are separate from the visible ring.

Simcraft samples g = 79,432 through 80,200 in steps of eight. These are numerical solutions of the homogeneous approximation with a truncated winding sum. The paper's full stability analysis covers a specific example. The game reads [precomputed values](sim/landscape.py) so the solver stays outside the physics loop.

The visible speeds, mutation and decay rules, and terminal animation are simulation choices. [Section 6](https://arxiv.org/pdf/2612.30255#page=73) motivates two experiments. A Wilson angle rolls down a periodic potential at birth and briefly accelerates expansion. After a transition settles, a larger six-dimensional wall weakens cloud fusion. Both rules are speculative. In [sim/config.py](sim/config.py), set `INFLATION_H` or `WALL_FUSION_RESPONSE` to zero to disable the corresponding experiment. `VACUUM_DECAY_RATE` and `VACUUM_ESCAPE_RATE` independently control the two spontaneous events.

* `python -m tools.stability_probe --landscape` lists all 97 samples.
* `python -m tools.stability_probe --flux 80200` starts a Big Bang with the shallowest escape barrier. Use any sampled flux. Resets return to the ordinary neutral start.
* `python -m tools.compactification_probe` checks the long-axis Fourier profile, reference masses, expansion scale, and first-order changes in the escape barrier from bulk curvature and wall interactions. These diagnostics do not change the simulation.
* `python -m tools.build_landscape` regenerates the Python table with NumPy.

#### Merger waves

Merger waves strike each moving vertex once, including the far side of an off-center event. The remaining energy, launch size and distance determine the impulse. `BARRIER_PULSE_EXPANSION` controls the change in mean radius and `BARRIER_PULSE_RIPPLE` controls the local variation. Setting either to zero isolates the other effect. At the default gains, the displacement from one wave is capped at 35% of its launch ring's mean radius.

Run `python -m tools.stability_probe` for the numerical reference check and 12 comparisons against unpulsed rings. Use `--mass 80 --seconds 10` to vary the pulse strength and observation time. Run `python -m unittest discover -s tests` for regression tests.
