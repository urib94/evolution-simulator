- Add unit tests for grazing increases herbivore energy under controlled grid setups (isolated from full sim loop)
- Add tests for predation removing prey within radius with fixed RNG, and dominance interaction symmetry
- Wire obstacle avoidance into movement (planned in M2 collisions)
- Instrument Prometheus with optional `avg_grass` gauge when eco is enabled
- Expose CLI flag `--eco` to override config boolean (optional)
### Short Backlog (Next 3–5 actions)

1) Create `sim/eco.py` with:
   - `step_grass(ecs, grass, cfg, dt)`
   - `step_grazing(ecs, grass, cfg, dt)`
   - `step_predation(ecs, cfg, dt)` (include dominance)
   - Deterministic cell mapping helpers

2) Refactor `viz/gui.py` to use `sim/eco.py`; keep GUI code focused on rendering/input.

3) Wire `cli/simulate.py` to optionally run eco steps (off by default). Add aggregate eco metrics to structured logs.

4) Tests:
   - New file `tests/test_eco.py` for grazing and predation determinism.
   - Extend `test_sim.py` to an eco‑enabled mode.

5) README updates: document eco flags, examples, and performance tips.


