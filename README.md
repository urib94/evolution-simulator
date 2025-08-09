## Evolution Simulator

This repository contains the initial scaffold for a deterministic, high‑performance 2D evolution simulator.

## Quick start

1. **Create a Python environment**.  The project targets Python ≥3.10.  You can use `venv`, Conda or Poetry.  For Conda:

   ```sh
   conda env create -f infra/environment.yml
   conda activate evolution-simulator
   ```

   Or install dependencies directly:

   ```sh
   pip install -r infra/requirements.txt
   ```

2. **Run a short simulation**.  The CLI entry point lives under `cli/`.  Use the `simulate.py` script to run a headless simulation:

   ```sh
   python -m cli.simulate --seed 1 --duration 5 --entity-count 1000 --output-dir runs/exp1
   ```

   Boundary behavior and metrics can be configured:

   ```sh
   # Toroidal wrapping
   python -m cli.simulate --output-dir runs/wrap --boundary-mode wrap

   # Expose Prometheus metrics on port 9108
   python -m cli.simulate --output-dir runs/metrics --metrics-port 9108
   ```

   The simulator writes structured logs (Parquet or CSV) and a small SQLite metadata database into the specified output directory.

    To enable ecosystem interactions (grass, grazing, predation) in headless mode, set `eco_enabled: true` in a YAML config and pass it via `--config`. This adds an `avg_grass` column to metrics while preserving determinism and keeping the default off.

3. **Run tests**.  The test suite uses `pytest` and `hypothesis` for unit and property tests.  Execute:

   ```sh
   pytest -q
   ```

4. **Benchmarks**.  A lightweight benchmark script will be added in a later milestone.  For now you can measure ticks per second by enabling debug logging in `cli.simulate`.

## Repository layout

```
sim/            # Core simulation modules (ECS, world, physics, genetics, etc.)
ai/             # Behaviour trees, neural policies and optional LLM planner (stubbed in M0)
 web/            # Web front-end (FastAPI + WebSocket + Canvas UI)
cli/            # Command‑line interfaces: simulate, replay, benchmark
tests/          # Unit and property tests
experiments/    # Example YAML configurations
infra/          # Environment, Dockerfile and build scripts
.agent/         # Planning documents, benchmarks and scratchpad for the development agent
.github/        # Continuous integration workflows
```

## Roadmap

This initial commit (`M0`) implements a minimal deterministic ECS with simple movement, an energy loop and structured logging. A web-based front-end streams frames over WebSocket for visualization.

### Web UI (2D)

Run the web server and open the browser UI:

```sh
python -m web.server --port 8786 --seed 7 --entity-count 600 --eco
```

Then open `http://127.0.0.1:8786/` in your browser. The HUD shows `tick`, `alive`, `avg_grass`, and `fps`.

### 3D Game Client (Three.js)

Requirements:
- Python venv `.venv313` and repo Python deps (see `infra/requirements.txt`)
- Node.js only for headless visual tests (not required to play)

Setup vendor and assets:

```sh
python tools/fetch_assets.py
```

Run server and open the 3D client:

```sh
python -m web.server --port 8000 --seed 1 --entity-count 800 --eco
# Visit http://127.0.0.1:8000/3d
```

Controls:
- Orbit: right‑drag / wheel zoom
- Pan: middle‑drag
- Adjust FOV and sensitivity in the right panel

Save/Load:
- POST `/save` stores a JSON snapshot with config/seed to `runs/gui/save.json`
- POST `/load` returns the saved JSON. Full ECS restore is planned via binary snapshots.

Headless visual test (screenshot):

```sh
python tools/test_visual.py
```

Artifacts are stored under `artifacts/`.

Engine decision and assets:
- See `docs/adr/0001-engine-selection.md`
- See `docs/ASSETS.md`

### Painterly UI skin
- New stylesheet `web/static/skin.css` adds ornate panels and gold-trim buttons inspired by HoMM3 while prioritizing readability.
- `web/static/index.html` references this skin and keeps structure compatible with existing code.

## Asset pipeline (creatures)

Generate painterly spiders and insectoids with spritesheets and JSON metadata:

```sh
npm run assets:creatures
```

Outputs under `assets/creatures/<family>/<tier>/<variant>/...` with 1×/2× exported sheets and individual frames named `action_dir_frame.png`.