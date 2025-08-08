Milestone M2 – Physics Boundary Modes + Metrics

Scope
- Add configurable boundary behavior: reflect (default) or toroidal wrap.
- Optional Prometheus metrics endpoint reporting alive_count, avg_energy, avg_nearest, ticks_per_sec.
- Tests for boundary behavior determinism and correctness.
- Minimal docs updates.

Acceptance Criteria
- New config `boundary_mode` ∈ {"reflect", "wrap"}, default "reflect".
- With wrap mode, positions wrap across edges without velocity inversion.
- With reflect mode, elastic reflection preserves speed, flips component sign at boundary.
- Optional metrics server disabled by default; when enabled, metrics are exposed and updated each tick.
- All tests pass; determinism test remains green.

Tasks
- Extend `sim.config.SimConfig` with `boundary_mode: str = "reflect"` and `metrics_port: int | None = None`.
- Update `sim.ecs.ECS` to accept `boundary_mode` and implement wrapping path in `update_positions`.
- Add `sim/metrics.py` with a small helper to start server and update gauges.
- Wire metrics into `cli/simulate.py` behind config flag.
- Tests: new `tests/test_physics.py` covering reflect vs wrap behavior.
- Docs: update README usage to mention boundary_mode and metrics.

Out of Scope (deferred)
- Collisions and forces, vision rays, chemo diffusion, reproduction extensions.

# Milestone 0 Plan

## Objective

Establish the initial scaffold for the evolution simulator. Implement a minimal deterministic ECS with simple movement and an energy loop. Provide structured logging and a basic CLI for running the simulation. Add a smoke test to verify determinism across runs.

## Tasks

* Create the repository layout with the directories described in the specification (`sim/`, `ai/`, `viz/`, `cli/`, `tests/`, `experiments/`, `infra/`, `.agent/`, `.github/workflows/`).
* Implement a minimal ECS in `sim/ecs.py` using a structure-of-arrays approach:
  * Preallocate NumPy arrays for positions `(x, y)`, velocities `(vx, vy)` and energy.
  * Maintain an `alive` boolean mask and a free-list for entity reuse.
  * Provide `add_entity` and `remove_entity` methods.
* Implement simple physics in `sim/physics.py` with a fixed time step (`dt`):
  * Update positions via semi-implicit Euler integration.
  * Clamp speeds and bounce off world boundaries.
* Implement a basic energy metabolism in `sim/lifecycle.py`:
  * Subtract a constant metabolic rate each tick.
  * Remove an entity when its energy reaches zero.
* Implement `sim/config.py` using Pydantic to store configuration parameters (e.g. `dt`, `world_width`, `world_height`, `initial_entities`, `initial_energy`, `metabolism_rate`, `max_speed`, `duration`).
* Implement `sim/rng.py` to generate deterministic RNG streams from a master seed.
* Implement `sim/logging.py` for structured logging:
  * Collect per-tick aggregated metrics (time step, alive count, average energy).
  * Write logs to Parquet via `pyarrow` (CSV fallback if unavailable).
* Implement `cli/simulate.py`:
  * Parse arguments (`seed`, `duration`, `entity_count`, `output_dir`).
  * Create the simulation, run the main loop for the given duration, and write artifacts (logs and a small SQLite metadata file).
* Add a smoke test `tests/test_sim.py` that runs two short simulations with the same seed and configuration and asserts that the aggregated logs are identical.
* Populate `.agent/plan.md`, `.agent/rules.md`, `.agent/benchmarks.md` and `.agent/scratchpad.md` with the planning rules and baseline measurements.
* Create `infra/requirements.txt` and `infra/environment.yml` for dependency management.
* Add a basic CI workflow in `.github/workflows/ci.yml` that installs dependencies and runs the tests. Performance benchmarks will be added in later milestones.

### Milestone 1 (M1) – Sensors and Reproduction

* Implement simple nearest‑neighbour sensing in `sim/sensors.py`.  For each alive entity, compute the distance to its closest neighbour and record the average in the per‑tick logs.
* Extend the configuration model with reproduction parameters (`reproduction_energy_threshold`, `reproduction_cost_fraction`).
* Implement asexual reproduction in `sim/reproduction.py`.  Entities whose energy exceeds the threshold spawn an offspring and split their energy according to the cost fraction.
* Update the simulation loop (`cli/simulate.py`) to call `step_reproduction` and include the average nearest neighbour distance in the logged metrics.
* Update `StructuredLogger` to record the new metric.
* Ensure the smoke test still passes and remains deterministic with the new features enabled (using a high reproduction threshold to avoid reproduction in the test).

## Acceptance Criteria for M1

* The simulator logs an additional `avg_nearest` column containing the average nearest neighbour distance.
* Entities with sufficiently high energy reproduce, increasing the entity count deterministically.
* Tests continue to pass without modification other than accommodating the extra metric.

## Acceptance Criteria

* `python -m cli.simulate --seed 1 --duration 10 --entity-count 1000` produces deterministic artifacts (logs + SQLite) with identical hashes across two runs.
* `pytest` passes the smoke test.
* The repository contains a valid Python package structure with the listed modules and directories.
* `.agent/plan.md`, `.agent/rules.md`, `.agent/benchmarks.md` and `.agent/scratchpad.md` exist and are populated.
* `README.md` provides quick-start instructions.

## Out of Scope

* Sensors, reproduction, predation and AI policies are deferred to future milestones.
* Advanced performance tuning and benchmarking will be added later.