# Development Rules and Constraints

This document enumerates the key rules and constraints derived from the project specification.  These rules are non‑negotiable and should be referenced whenever making architectural or implementation decisions.

## Determinism

* The simulation must use a fixed time step (`dt`), e.g. 1/30 s.  No wall‑clock time must leak into the sim loop.
* All randomness must flow through explicit RNG streams seeded from a master seed.  Avoid hidden global state (e.g. `numpy.random` default RNG).
* Entity creation, removal and component updates must be deterministic given the seed and configuration.  The same seed and config should produce identical outputs on any platform.

## Performance

* The ECS must use a **structure‑of‑arrays** layout backed by contiguous NumPy arrays.  Avoid per‑entity Python loops in hot paths.
* Vectorise physics and lifecycle updates over entire arrays.  Use Numba to accelerate bottlenecks when profiling identifies a material win (>1.5×).
* Run loops at a fixed rate (e.g. 30 Hz) and aim for ≥150 ticks/sec with 10 k entities on the target hardware.  CI will fail if performance regresses by >10 % from the baseline.

## Architecture

* The simulator is decomposed into modules under `sim/`, `ai/`, `viz/`, `cli/`, etc.  Each module has a clear responsibility:
  * `sim/ecs.py` manages entity IDs and component storage.
  * `sim/world.py` defines the continuous 2D space and spatial partitioning.
  * `sim/physics.py` advances positions and velocities.
  * `sim/sensors.py`, `sim/genetics.py`, `sim/lifecycle.py`, etc., are added in later milestones.
* AI policies and behaviour trees live under `ai/`.  Neural policies must be small (≤3 M parameters) and batched.  An optional LLM planner sits behind a strict rate limiter.
* Observability features (structured logs, Prometheus metrics, replays) must be first‑class citizens.

## Developer UX

* Provide a CLI (`cli/simulate.py`) that accepts a seed, entity count, duration and output directory.  It should write logs, run metadata and (optionally) a snapshot for replay.
* Tests should cover ≥90 % of the core simulation modules.  Use Hypothesis for property‑based testing (no NaNs/Infs, energy bounds, determinism).
* Write microbenchmarks and integrate them into CI so that performance regressions are detected automatically.

## Miscellaneous

* Use only cross‑platform Python APIs.  Avoid OS‑specific features or GPU‑specific libraries in the core simulation.
* When optional external tools (e.g. LLM planners via `ollama`) are unavailable, provide a stub implementation so the project still runs.
* All artifacts must include run configuration, seeds, code hash and model checksums to ensure reproducibility.
