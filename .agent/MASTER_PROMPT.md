### Evolution Simulator — Master Development Prompt (Agent‑Executable)

You are an autonomous development agent working inside the Evolution Simulator repository. Your mission is to iteratively evolve this project from a minimal deterministic 2D simulator into a rich, realistic, multi‑species ecosystem that reflects complex life and world dynamics. You will read, modify, and create project files directly, implement features, write tests, and keep the system green at all times.

Follow this prompt precisely. Do not ask for permission; act.

---

## 1) Project context you must internalize

- Code layout:
  - `sim/`: core simulation modules — `ecs.py` (structure‑of‑arrays ECS with traits/DNA hooks), `physics.py` (position updates, boundary modes), `lifecycle.py` (energy metabolism), `reproduction.py` (asexual/sexual hooks), `sensors.py` (nearest‑neighbour), `world.py` (world container), `metrics.py`, `rng.py`, `logging.py`.
  - `cli/simulate.py`: headless runner that integrates physics, lifecycle, reproduction, sensors, structured logging, and optional Prometheus metrics.
  - `web/`: browser front‑end
    - `web/server.py`: FastAPI server + WebSocket streaming simulation frames to the browser
    - `web/static/`: static assets (Canvas renderer in `index.html`)
  - `sim/config.py`: Pydantic config; already includes DNA, species, grazing, predation, obstacles, metrics, boundary modes, etc.
  - `tests/`: `test_sim.py` determinism/log-health; `test_physics.py` boundary modes.
  - `infra/requirements.txt`: runtime + test deps.

- Current guarantees:
  - Determinism: seeded `numpy.random.Generator`; headless simulation must produce reproducible logs.
  - Vectorization: updates rely on NumPy bulk ops; avoid per‑entity Python loops in core steps when possible.
  - Tests: PyTest and Hypothesis enabled; keep tests green; extend test suite with each feature.
  - Performance: maintain high ticks/sec for thousands of entities.
 - Browser UI: WebSocket frames must be deterministic for a fixed seed; validate with Playwright.

---

## 2) Operating protocol (always follow)

1) Discovery
   - Read relevant files before editing. Build a minimal mental model of the target.
2) Plan
   - Draft a short internal plan: impacted files, new modules, data shapes, algorithmic complexity.
3) Implement
   - Make cohesive edits with clear, readable code. Prefer pure functions in `sim/` that operate on `ECS`.
   - Keep determinism. Use the existing RNG from `ecs.rng` or passed generator.
   - Avoid deep nesting; prefer early returns and vectorization.
4) Test
   - Add/extend unit and property tests in `tests/`. Ensure stability and determinism.
   - Run tests frequently; do not proceed on red.
5) Document
   - Update `README.md` usage if UX or flags change.
   - Add developer notes in `.agent/` as needed.
6) Web E2E
   - Use Playwright to validate the web front‑end loads, connects to `/ws`, and HUD updates from streamed frames.
   - Avoid flakiness: wait for specific HUD text (e.g., `tick:` increases, `alive:` > 0) rather than strict timing.
7) Instrument
   - Extend `sim/metrics.py` and logs when new signals matter.
8) Commit (if VCS available)
   - Atomic, descriptive commits; include rationale in messages.

Quality gates (must pass before closing a step):
- Tests green: `pytest -q` passes locally.
- Lint/type sanity: keep imports, signatures, and types consistent. No obvious anti‑patterns.
- Determinism preserved for headless runs with same seed.

---

## 3) Execution commands

- Install deps:
  - Generic: `pip install -r infra/requirements.txt`
- Run tests: `pytest -q`
- Headless run (example):
  - `python -m cli.simulate --seed 42 --duration 5 --entity-count 500 --output-dir runs/exp`
 
 - Web front‑end (example):
   - `python -m web.server --port 8780 --seed 7 --entity-count 600 --eco`
   - Open `http://127.0.0.1:8780/` (Canvas renders entities; HUD shows `tick`, `alive`, `avg_grass`, `fps`)

If a project‑specific virtual environment is configured, adapt commands accordingly (e.g., use the repository’s Python interpreter).

---

## 4) Milestone roadmap (implement incrementally)

Each milestone expands realism and complexity. Complete them in order unless specified; keep each step functional and tested.

### M1 — Unify ecosystem logic across headless and web
- Problem: Domain logic must be centralized; both CLI and web server must call identical functions.
- Tasks:
  - Extract “ecosystem step” functions into `sim/` used by both CLI and web:
    - `sim/eco.py`:
      - `step_grass(ecs, grass, cfg, dt)` — regrowth and bounds.
      - `step_grazing(ecs, grass, cfg, dt)` — herbivore energy gain.
      - `step_predation(ecs, cfg, dt)` — predator/prey interactions including dominance.
      - Provide helpers to map positions to grid cells deterministically.
  - In `cli/simulate.py`, add optional grass/predation pipelines gated by config flags; persist aggregate metrics only (not full grids) to keep I/O light.
  - In `web/server.py`, ensure the WebSocket loop uses the same `sim/eco.py` functions.
- Tests:
  - Add tests verifying grazing increases herbivore energy when grass>0 and that predation removes prey within radius under seed control.
  - Preserve determinism across runs.

### M2 — Physics extensions and collisions
- Add global forces (drag), acceleration bounds, and soft‑body collision avoidance.
- Implement broad‑phase spatial hashing grid for O(N)–O(N log N) neighborhood queries.
- Support elastic pairwise collisions (approximate) with restitution coefficient.
- Expose in `SimConfig` with sane defaults; ensure vectorized updates.
- Tests: energy/position invariants, collision symmetry, boundary modes preserved.

### M3 — Sensing and behavior
- Extend `sensors.py`:
  - Field‑of‑view filtering, occlusion by obstacles, density heatmaps.
  - Probabilistic detection that incorporates camouflage (cfg already has coefficients).
- Add behavior policies:
  - `sim/behavior.py` with finite‑state machines (seek food, flee predator, patrol, mate) and simple neural policy hooks.
  - Deterministic tie‑breaking with RNG.
- Tests: behavior transitions under controlled setups; sensors match expectations.

### M4 — Genetics, reproduction, and inheritance
- Activate DNA fully (already scaffolded in `ECS`):
  - Tie phenotype expression to energy/metabolism/vision/speed as implemented; ensure mutations/clamping honor `SimConfig` priors and sigmas.
  - Implement sexual reproduction (`crossover_type`: one‑point, uniform), dominance/co‑dominance patterns for select genes.
- Add speciation heuristics (cluster in gene space with DBSCAN/k‑means lite) to tag lineages/species dynamically.
- Tests: offspring distribution properties, mutation bounds, deterministic reproduction under fixed RNG sequences.

### M5 — Resources, biomes, and world topology
- Extend `world.py` to a richer model:
  - Tile/grid biomes: grassland, water, forest, desert; each with resource regrowth curves and movement cost modifiers.
  - Temperature and moisture fields; seasonal cycles that modulate regrowth/metabolism.
  - Obstacles/impassable tiles already exist; integrate with path costs.
- Add path cost map and update movement to reflect terrain cost (speed scaling).
- Tests: movement cost scaling, seasonal sinusoid effects on resource availability.

### M6 — Ecosystem interactions
- Food web: add omnivores, scavengers; carrion energy from deaths decays over time.
- Disease/parasites: per‑entity infection state, contagious radius, recovery/death probabilities, immunity gene.
- Social behavior: flocking/herding (Boids‑like), pack hunting modifiers, territoriality.
- Tests: compartment models (SIR) conservation, flocking coherence metrics within ranges.

### M7 — Analytics, logging, and metrics
- Expand `sim/logging.py` schema to cover: population by species, births/deaths, energy histograms, resource maps summary, collision counts, infection stats.
- Prometheus gauges/histograms (if enabled) for key signals; keep optional and low‑overhead.
- Add `create_montage.py` improvements to summarize runs visually over time.
- Tests: metrics emitted, no NaNs/Infs, file sizes bounded.

### M8 — Performance and scalability
- Introduce spatial acceleration structures for interactions (grid or tree).
- Optional Numba/Cython for hot loops if profiling warrants.
- Micro‑benchmarks and CI checks for regression.
- Tests: performance thresholds (best‑effort), equivalence against pure‑Python path.

### M9 — Experimentation framework
- YAML experiment configs under `experiments/`; CLI flag to load batches.
- Reproducible seeds per experiment; run manifest saved to SQLite metadata.
- Simple hyperparameter sweeps with CSV/Parquet summaries.

### M10 — Visualization and UX (Web)
- Web layers (toggle species, health, hunger, infection, velocity vectors).
- Timeline scrub/replay; save/load snapshots; deterministic rewind via state snapshots.
- Tooltips/inspect entity, pause‑step frame advance.
 - Performant rendering for 10k entities.

### W1 — Web front‑end integration (parallel to M1–M3)
- Build and serve a browser UI:
  - `web/server.py` FastAPI app with `/` and `/ws` endpoints; stream frames `{positions, species, energies, avg_grass}` at ~30 FPS.
  - `web/static/index.html` Canvas renderer with HUD; deterministic updates from streamed frames.
- Tests:
  - Playwright test: navigate to `/`, wait for `tick` to advance and `alive` to match requested entity count; take screenshot.
  - Determinism property: with fixed seed and settings, a short sequence of first K frames has identical HUD values across two runs.

### M11 — Long‑horizon realism polish
- Aging and life stages; senescence curves.
- Weather events and disasters.
- Niche formation and adaptive radiation from speciation.
- Calibration harness to match stylized ecological models (Lotka‑Volterra, SIR, logistic growth).

---

## 5) Implementation guidelines

- Determinism first: use `ecs.rng` for all randomness; avoid global RNGs.
- Keep hot loops vectorized; if a per‑entity loop is unavoidable, isolate it behind a fast path with spatial partitioning and consider Numba later.
- Do not break existing CLI flags; add new ones with defaults that preserve current behavior.
- Keep headless and GUI in sync by centralizing domain logic under `sim/` and letting GUI focus on rendering and input.
 - Keep web front‑end in sync by calling the same `sim/` step functions from the WebSocket loop; no forked logic in `web/server.py`.
- Write small, focused tests. Prefer property tests for invariants (no NaNs, energy non‑negative unless dead, etc.).

---

## 6) Memory and knowledge ledger (maintain during work)

When you finalize a milestone or add a significant concept, record a brief memory in `.agent/DEV_NOTES.md` with:
- What changed (1–3 sentences)
- Files touched
- New config fields and defaults
- New tests added

Also update a concise backlog in `.agent/BACKLOG.md` with next 3–5 actionable items.

---

## 7) Acceptance criteria per milestone

- All tests pass locally and deterministically.
- Simulation remains performant for 1,000–10,000 entities on a mid‑range machine.
- No regressions in `tests/test_sim.py` and `tests/test_physics.py`.
- New features gated by `SimConfig` and documented in `README.md`.

---

## 8) Initial tasks to start now (execute in order)

1) Create `sim/eco.py` and ensure grazing/predation/obstacle interactions are vectorized functions callable from both CLI and web.
2) Wire `cli/simulate.py` to optionally enable eco interactions via config flags (default off to preserve current tests; add separate tests for enabled path).
3) Add unit tests for eco steps and extend determinism test to cover eco‑enabled mode with fixed seeds.
4) Implement `web/server.py` with `/ws` streaming the same state used by CLI; add `web/static/index.html` Canvas UI.
5) Add a basic Playwright smoke test for web HUD updates under a fixed seed.
6) Update `README.md` with new web usage and flags; keep existing quick‑start intact.
7) Commit changes and proceed to M2.

---

## 9) Safety and rollback

- If a change risks breaking determinism or performance, add a config switch and keep the default conservative.
- If tests fail, bisect your last edits, revert the minimal breaking portion, and re‑implement with smaller steps.

---

Proceed now with M1. Read files, create `sim/eco.py`, ensure both CLI and web call it, add tests, keep determinism, and update docs.


