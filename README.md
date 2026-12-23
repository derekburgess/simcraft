# simcraft
![hehe](/assets/cmb.jpg)

A zero-player universe simulator, and a small piece of applied metaphysics.

**The math.** Simcraft is not a physics code in the validation sense — it is a designed dynamical system: dissipative, driven, and hybrid (a continuous gravity flow punctuated by discrete events — collisions, ignitions, stellar fates — whose odds depend on the state; formally, a piecewise-deterministic Markov process). There are no conserved quantities, on purpose. The barrier breaks translation symmetry, damping breaks time symmetry, and by Noether's theorem nothing is owed. Structure comes from attractors instead of invariants: galaxies form *because* energy is lost, not despite it.

**The metaphysics.** Runs are unrepeatable by design. Floating-point addition is not associative, each gravity backend sums in its own order, and chaos amplifies every last-bit difference into a different history — so no universe can be re-run, and none exists before it happens. Rounding is many-to-one, so the arrow of time is built into the arithmetic: the map cannot be inverted, the universe cannot be rewound. Each run is an event, not an object. When it ends it is gone completely, leaving one 42-digit number — the whole trajectory folded through an entropy pool that never forgets — as proof that this particular universe occurred. Nobody plays. The universe records itself, says one unrepeatable thing on the way out, and that's the point.

---

2026 CE //

Vacuum energy and decay pass using `Codex/6.3 Astra Ultra`. We adapted the potential in [De Luca, Silverstein and Torroba’s paper, A Frontier de Sitter model in M theory, §4](https://arxiv.org/pdf/2612.30255) to give Simcraft four vacuum states in both Python and the browser. Their relative energies set how fast a universe expands or contracts. The height of the energy barrier helps determine how long each state lasts. A child universe inherits the vacuum at the black hole that opened it, with a 15% chance of mutation. So two black holes on opposite sides of a golden decay front can pass different vacua to their children, even in the same parent universe.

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

Run `python -m pip install .` then `simcraft`. From the repository root, `python -m sim.sim` runs the working copy.

For development, activate the environment you use to run `simcraft` and install with `python -m pip install -e .` from the repository root. The command will then load Python edits from this checkout on restart. After changing `sim/fastphysics.pyx`, rebuild the compiled extension with `python setup_fastphysics.py build_ext --inplace`.

### Vacuum energy and wave motion (Python)

Run `python -m tools.stability_probe --preview` to see four universes at once. The upper-right one starts with an amber decay front. The other three receive identical off-center merger pulses. Press **H** for the color key, **L** for events, **R** to return to an ordinary Big Bang, and **Q** to exit.

| Preview position | Ring | Starting vacuum | Unforced radial drift |
| --- | --- | --- | ---: |
| Upper left | Orange | Negative | −0.235 px/s |
| Upper right | Blue | Neutral | 0 px/s |
| Lower left | Cyan | Positive | +0.180 px/s |
| Lower right | Violet | Strongly positive | +1.566 px/s |

An ordinary run starts neutral. Loose gas follows the change in scale while stars and compact objects keep their orbital velocities. A child inherits the vacuum at the black hole that opened it, with a 15% chance of moving one sector up or down. A decay bubble moves the local vacuum down one sector as it passes. Negative vacuum is the lowest state. Sustained contraction can end even the last universe in a Big Crunch.

The calculation in [sim/compactification.py](sim/compactification.py) uses the homogeneous potential in [De Luca, Silverstein and Torroba, §4](https://arxiv.org/pdf/2612.30255#page=33) with a truncated winding sum. For live runs we solve the radial equation (4.19) once per sector, with zero shear and wall amplitude. The internal lengths are separate from the visible ring. We use the energy relative to the near-zero sector to set drift and the height of the radial barrier to weight decay. The four flux choices, speeds, mutation odds and decay rule are simulation settings. The neutral mean waiting time is 600 physics seconds. Set `VACUUM_DECAY_RATE` to zero in [sim/config.py](sim/config.py) to disable spontaneous transitions.

Merger waves strike each moving vertex once, including the far side of an off-center event. The remaining energy, launch size and distance determine the impulse. `BARRIER_PULSE_EXPANSION` controls the change in mean radius and `BARRIER_PULSE_RIPPLE` controls the local variation. Setting either to zero isolates the other effect. At the default gains, the displacement from one wave is capped at 35% of its launch ring's mean radius.

Run `python -m tools.stability_probe` for the numerical reference check and 12 comparisons against unpulsed rings. Use `--mass 80 --seconds 10` to vary the pulse strength and observation time. Run `python -m unittest discover -s tests` for regression tests.
