"""Web server to run the evolution simulator in a browser via WebSockets.

Usage:
  python -m web.server --port 8000 --seed 1 --entity-count 800 --eco

Serves static files under / and provides a websocket endpoint /ws that streams
simulation frames (positions, species, energy, optional grass average).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Optional, Any, Dict

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from sim.config import SimConfig, load_config
from sim.ecs import ECS
from sim.lifecycle import step_lifecycle
from sim.physics import step_physics
from sim.behavior import step_behavior
from sim.reproduction import step_reproduction
from sim.rng import create_rng
from sim.eco import init_grass, init_obstacles, init_terrain, step_grass, step_grazing, step_predation, place_circles_into_grid


SERVER_VERSION = "ws-0.1.0-3"


def build_app(static_dir: Path, cfg: SimConfig, seed: int, entity_count: int) -> FastAPI:
    app = FastAPI(title="Evolution Simulator Web")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Attach config to app state
    app.state.cfg = cfg
    app.state.seed = seed
    app.state.entity_count = entity_count
    app.state.paused = False
    app.state.version = SERVER_VERSION
    app.state.speed_scale = 1.0  # speed multiplier for simulation pacing (UI control)
    # Serve index explicitly to avoid overshadowing other routes like /ws
    @app.get("/")
    async def index() -> FileResponse:  # type: ignore[override]
        return FileResponse(static_dir / "index.html")
    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:  # type: ignore[override]
        return FileResponse(static_dir / "index.html")
    app.mount("/static", StaticFiles(directory=str(static_dir), html=False), name="static")
    # 3D client static mount
    static3d_dir = static_dir.parent / "static3d"
    if static3d_dir.exists():
        app.mount("/static3d", StaticFiles(directory=str(static3d_dir), html=False), name="static3d")
        @app.get("/3d")
        async def index3d() -> FileResponse:  # type: ignore[override]
            return FileResponse(static3d_dir / "index.html")
    # Serve generated art/sprites under /assets for the web UI
    assets_dir = (static_dir.parent.parent / "assets").resolve()
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir), html=False), name="assets")
    # Vendor JS modules (three.js and loaders)
    vendor_dir = (static_dir.parent / "vendor").resolve()
    if vendor_dir.exists():
        app.mount("/vendor", StaticFiles(directory=str(vendor_dir), html=False), name="vendor")
    @app.get("/ws-check")
    async def ws_check() -> Dict[str, str]:  # type: ignore[override]
        return {"status": "ok", "version": app.state.version}
    @app.get("/version")
    async def version() -> Dict[str, str]:  # type: ignore[override]
        return {"version": app.state.version}
    # Minimal save/load endpoints (demo): save current config seed/entity_count
    save_path = (static_dir.parent.parent / "runs" / "gui" / "save.json").resolve()
    @app.post("/save")
    async def save_state(payload: Dict[str, Any] = Body(None)) -> Dict[str, Any]:  # type: ignore[override]
        data: Dict[str, Any] = {
            "version": app.state.version,
            "cfg": app.state.cfg.dict(),
            "seed": int(app.state.seed),
            "entity_count": int(app.state.entity_count),
        }
        if payload and isinstance(payload, dict):
            data.update({"meta": payload})
        save_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return {"ok": True, "path": str(save_path)}
    @app.post("/load")
    async def load_state() -> Dict[str, Any]:  # type: ignore[override]
        import json
        if not save_path.exists():
            return {"ok": False, "error": "no_save"}
        with open(save_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # For now, just reflect current server state; full ECS restore requires binary snapshots.
        return {"ok": True, "data": data}
    @app.post("/control")
    async def control(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:  # type: ignore[override]
        action = str(payload.get("action", "")).lower()
        if action == "pause":
            app.state.paused = True
        elif action == "play":
            app.state.paused = False
        elif action == "toggle":
            app.state.paused = not app.state.paused
        elif action == "speed":
            try:
                value = float(payload.get("value", 1.0))
                app.state.speed_scale = max(0.25, min(4.0, value))
            except Exception:
                pass
        return {
            "paused": bool(app.state.paused),
            "version": app.state.version,
            "speed_scale": float(getattr(app.state, "speed_scale", 1.0)),
        }
    @app.get("/routes")
    async def list_routes() -> Dict[str, Any]:  # type: ignore[override]
        out = []
        for r in app.router.routes:
            try:
                out.append({"path": r.path, "type": r.__class__.__name__})
            except Exception:
                pass
        return {"routes": out}
    # Websocket endpoint
    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:  # type: ignore[override]
        await simulation_stream(websocket, app.state.cfg, app.state.seed, app.state.entity_count, app_state=app.state)
    return app


async def simulation_stream(
    websocket: WebSocket,
    cfg: SimConfig,
    seed: int,
    entity_count: int,
    app_state: Optional[Any] = None,
) -> None:
    rng = create_rng(seed)
    ecs = ECS(
        max_entities=entity_count,
        rng=rng,
        world_width=cfg.world_width,
        world_height=cfg.world_height,
        boundary_mode=cfg.boundary_mode,
        gene_count=cfg.gene_count,
        gene_means=np.array(cfg.gene_means[: cfg.gene_count], dtype=np.float32) if cfg.gene_count > 0 else None,
        gene_stds=np.array(cfg.gene_stds[: cfg.gene_count], dtype=np.float32) if cfg.gene_count > 0 else None,
        gene_mins=np.array(cfg.gene_mins[: cfg.gene_count], dtype=np.float32) if cfg.gene_count > 0 else None,
        gene_maxs=np.array(cfg.gene_maxs[: cfg.gene_count], dtype=np.float32) if cfg.gene_count > 0 else None,
        gene_mutation_sigma=np.array(cfg.gene_mutation_sigma[: cfg.gene_count], dtype=np.float32) if cfg.gene_count > 0 else None,
        sexual_reproduction_prob=cfg.sexual_reproduction_prob,
        crossover_type=cfg.crossover_type,
        size_to_strength=cfg.size_to_strength,
        size_to_metabolism=cfg.size_to_metabolism,
        speed_to_metabolism=cfg.speed_to_metabolism,
    )
    # Spawn entities with species and DNA/traits
    positions = rng.random((entity_count, 2), dtype=np.float32)
    positions[:, 0] *= cfg.world_width
    positions[:, 1] *= cfg.world_height
    angles = rng.random(entity_count) * 2 * np.pi
    speeds = rng.random(entity_count) * cfg.max_speed
    velocities = np.column_stack((np.cos(angles) * speeds, np.sin(angles) * speeds)).astype(np.float32)
    predator_cutoff = int(entity_count * cfg.predator_fraction)
    use_dna = ecs.dna is not None and ecs.gene_count > 0
    if use_dna:
        means = np.array(cfg.gene_means[: ecs.gene_count], dtype=np.float32)
        stds = np.array(cfg.gene_stds[: ecs.gene_count], dtype=np.float32)
        gmins = np.array(cfg.gene_mins[: ecs.gene_count], dtype=np.float32)
        gmaxs = np.array(cfg.gene_maxs[: ecs.gene_count], dtype=np.float32)
        for i in range(entity_count):
            species = 1 if i < predator_cutoff else 0
            g = rng.normal(means, stds).astype(np.float32)
            if species == 1:
                g[2] += 0.5  # strength boost for predators
                g[3] *= 0.4  # less camouflage for predators
            g = np.clip(g, gmins, gmaxs)
            ecs.add_entity(
                (positions[i, 0], positions[i, 1]),
                (velocities[i, 0], velocities[i, 1]),
                cfg.initial_energy,
                species,
                dna=g,
            )
    else:
        # Legacy traits without DNA
        sizes = np.clip(rng.normal(cfg.size_mean, cfg.size_std, size=entity_count).astype(np.float32), 0.2, 3.0)
        strengths = np.clip(rng.normal(cfg.strength_mean, cfg.strength_std, size=entity_count).astype(np.float32), 0.1, 10.0)
        camo = np.clip(rng.normal(cfg.camouflage_mean, cfg.camouflage_std, size=entity_count).astype(np.float32), 0.0, 1.0)
        for i in range(entity_count):
            species = 1 if i < predator_cutoff else 0
            camo_i = float(max(0.0, camo[i] * (0.4 if species == 1 else 1.0)))
            ecs.add_entity(
                (positions[i, 0], positions[i, 1]),
                (velocities[i, 0], velocities[i, 1]),
                cfg.initial_energy,
                species,
                size=float(sizes[i]),
                strength=float(strengths[i]),
                camouflage=camo_i,
            )
    # Optional ecosystem
    grass = init_grass(cfg) if cfg.eco_enabled else None
    obstacles = init_obstacles(cfg, rng) if cfg.eco_enabled else None
    # World objects: trees and rocks (stored as positions and radii)
    trees = None
    rocks = None
    if cfg.eco_enabled:
        num_trees = int(getattr(cfg, "num_trees", 0))
        num_rocks = int(getattr(cfg, "num_rocks", 0))
        if num_trees > 0:
            t_pos = rng.random((num_trees, 2), dtype=np.float32)
            t_pos[:, 0] *= cfg.world_width
            t_pos[:, 1] *= cfg.world_height
            t_rad = rng.uniform(cfg.tree_min_radius, cfg.tree_max_radius, size=num_trees).astype(np.float32)
            trees = (t_pos, t_rad)
        if num_rocks > 0:
            r_pos = rng.random((num_rocks, 2), dtype=np.float32)
            r_pos[:, 0] *= cfg.world_width
            r_pos[:, 1] *= cfg.world_height
            r_rad = rng.uniform(cfg.rock_min_radius, cfg.rock_max_radius, size=num_rocks).astype(np.float32)
            rocks = (r_pos, r_rad)
        # Merge trees/rocks into obstacle grid for occlusion/pathing if obstacle grid exists
        if obstacles is not None:
            if trees is not None:
                place_circles_into_grid(trees[0], trees[1], cfg.world_width, cfg.world_height, obstacles)
            if rocks is not None:
                place_circles_into_grid(rocks[0], rocks[1], cfg.world_width, cfg.world_height, obstacles)
    terrain_speed, terrain_vision = init_terrain(cfg, rng) if cfg.eco_enabled else (None, None)
    # Stream frames
    tick = 0
    target_fps = min(30, int(1.0 / cfg.dt))
    base_delay = 1.0 / max(1, target_fps)
    await websocket.accept()
    try:
        while True:
            # Handle incoming lightweight control text messages (optional)
            if app_state is not None:
                try:
                    msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.0)
                    m = (msg or "").strip().lower()
                    if m == "pause":
                        app_state.paused = True
                    elif m == "play":
                        app_state.paused = False
                    elif m == "toggle":
                        app_state.paused = not getattr(app_state, "paused", False)
                    elif m.startswith("speed:"):
                        try:
                            val = float(m.split(":", 1)[1])
                            app_state.speed_scale = max(0.25, min(4.0, val))
                        except Exception:
                            pass
                except Exception:
                    pass
            # Simple behavior steering before physics integration
            if not getattr(app_state, "paused", False):
                if cfg.eco_enabled:
                    step_behavior(
                        ecs,
                        cfg,
                        cfg.dt,
                        grass,
                        trees=trees if trees is not None else None,
                        rocks=rocks if rocks is not None else None,
                    )
                # Core updates
                step_physics(ecs, cfg.dt, cfg.max_speed)
                step_lifecycle(
                    ecs,
                    cfg.dt,
                    cfg.metabolism_rate,
                    cfg.movement_cost_coeff,
                )

            # Metrics placeholders
            kills_this_tick = 0
            births_this_tick = 0
            grazed_this_tick = 0.0

            if cfg.eco_enabled and grass is not None and not getattr(app_state, "paused", False):
                if ecs.active_indices().size > 0:
                    # Grass regrowth
                    step_grass(grass, cfg, cfg.dt)
                    # Grazing
                    grass_before = float(np.sum(grass))
                    step_grazing(ecs, grass, cfg, cfg.dt)
                    grass_after_graze = float(np.sum(grass))
                    grazed_this_tick = max(0.0, grass_before - grass_after_graze)
                    # Predation
                    alive_before_pred = ecs.active_indices().size
                    step_predation(ecs, cfg, cfg.dt, obstacles)
                    alive_after_pred = ecs.active_indices().size
                    kills_this_tick = max(0, alive_before_pred - alive_after_pred)
            # Reproduction
            alive_before_repro = ecs.active_indices().size
            step_reproduction(
                ecs,
                cfg.dt,
                cfg.reproduction_energy_threshold,
                cfg.reproduction_cost_fraction,
                ecs.rng,
                cfg.max_speed,
            )
            alive_after_repro = ecs.active_indices().size
            births_this_tick = max(0, alive_after_repro - alive_before_repro)

            idx = ecs.active_indices()
            alive = idx.size
            # Prepare a compact payload
            positions_payload = ecs.positions[idx].astype(np.float32)
            energies_payload = ecs.energy[idx].astype(np.float32)
            species_payload = ecs.species[idx].astype(np.uint8)
            sizes_payload = ecs.size[idx].astype(np.float32)
            camo_payload = ecs.camouflage[idx].astype(np.float32)
            heading_payload = (
                ecs.heading[idx].astype(np.float32)
                if hasattr(ecs, "heading") and ecs.heading.shape[0] >= ecs.capacity
                else np.zeros(alive, dtype=np.float32)
            )
            body_len_payload = (
                ecs.body_length[idx].astype(np.float32)
                if hasattr(ecs, "body_length") and ecs.body_length.shape[0] >= ecs.capacity
                else np.ones(alive, dtype=np.float32)
            )
            body_w_payload = (
                ecs.body_width[idx].astype(np.float32)
                if hasattr(ecs, "body_width") and ecs.body_width.shape[0] >= ecs.capacity
                else np.ones(alive, dtype=np.float32)
            )
            vision_payload = (
                ecs.vision_radius[idx].astype(np.float32)
                if hasattr(ecs, "vision_radius") and ecs.vision_radius.shape[0] >= ecs.capacity
                else np.zeros(alive, dtype=np.float32)
            )

            # Aggregate species/traits statistics for panel
            species_stats = []
            if alive > 0:
                unique_species = np.unique(species_payload)
                for s in unique_species:
                    mask = species_payload == s
                    count_s = int(np.count_nonzero(mask))
                    if count_s == 0:
                        continue
                    # Gather per-species means for key traits
                    mean_energy = float(np.mean(energies_payload[mask]))
                    mean_size = float(np.mean(ecs.size[idx][mask]))
                    mean_strength = float(np.mean(ecs.strength[idx][mask]))
                    mean_camouflage = float(np.mean(ecs.camouflage[idx][mask]))
                    mean_vision = float(np.mean(ecs.vision_radius[idx][mask])) if hasattr(ecs, "vision_radius") else 0.0
                    mean_aggr = float(np.mean(ecs.aggression[idx][mask])) if hasattr(ecs, "aggression") else 0.0
                    mean_speed_cap = float(np.mean(ecs.max_speed_local[idx][mask])) if hasattr(ecs, "max_speed_local") else 0.0
                    mean_metab = float(np.mean(ecs.metabolism_local[idx][mask])) if hasattr(ecs, "metabolism_local") else 0.0
                    species_stats.append({
                        "id": int(s),
                        "name": "predator" if int(s) == 1 else "herbivore",
                        "count": count_s,
                        "avg_energy": mean_energy,
                        "avg_size": mean_size,
                        "avg_strength": mean_strength,
                        "avg_camouflage": mean_camouflage,
                        "avg_vision": mean_vision,
                        "avg_aggression": mean_aggr,
                        "avg_speed_cap": mean_speed_cap,
                        "avg_metabolism": mean_metab,
                    })

            frame: Dict[str, Any] = {
                "tick": tick,
                "time_s": tick * cfg.dt,
                "alive": int(alive),
                "paused": bool(getattr(app_state, "paused", False)),
                "version": str(getattr(app_state, "version", SERVER_VERSION)),
                "width": float(cfg.world_width),
                "height": float(cfg.world_height),
                "positions": positions_payload.tolist(),
                "energies": energies_payload.tolist(),
                "species": species_payload.tolist(),
                "sizes": sizes_payload.tolist(),
                "camouflage": camo_payload.tolist(),
                "vision": vision_payload.tolist(),
                "heading": heading_payload.tolist(),
                "body_length": body_len_payload.tolist(),
                "body_width": body_w_payload.tolist(),
            }
            # Non-breaking UI hints to enlarge map and shrink side panel (UI may ignore)
            frame["ui_hints"] = {"map_scale": 1.15, "panel_width_frac": 0.22}
            if species_stats:
                frame["species_stats"] = species_stats
            if grass is not None:
                frame["avg_grass"] = float(np.mean(grass))
                # Stream full grass grid and obstacles for richer rendering
                frame["grass_grid"] = grass.tolist()
                if obstacles is not None:
                    frame["obstacles"] = obstacles.astype(bool).tolist()
                if terrain_speed is not None and terrain_vision is not None:
                    frame["terrain_speed"] = terrain_speed.tolist()
                    frame["terrain_vision"] = terrain_vision.tolist()
            else:
                # Even when eco disabled, still send trees/rocks if configured
                pass
            # Stream world objects for UI rendering
            if trees is not None:
                frame["trees"] = {"positions": trees[0].tolist(), "radii": trees[1].tolist()}
            if rocks is not None:
                frame["rocks"] = {"positions": rocks[0].tolist(), "radii": rocks[1].tolist()}
            # Eco metrics
            frame["eco_metrics"] = {
                "grazed": float(grazed_this_tick),
                "kills": int(kills_this_tick),
                "births": int(births_this_tick),
            }
            await websocket.send_json(frame)
            if not getattr(app_state, "paused", False):
                tick += 1
            # Apply speed scale to pacing
            speed_scale = float(getattr(app_state, "speed_scale", 1.0))
            eff_delay = base_delay / max(0.25, min(4.0, speed_scale))
            await asyncio.sleep(eff_delay)
    except WebSocketDisconnect:
        return


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run web server for Evolution Simulator")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--entity-count", type=int, default=None)
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file")
    parser.add_argument("--eco", action="store_true", help="Enable ecosystem interactions regardless of config")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.entity_count is not None:
        cfg.initial_entities = args.entity_count
    if args.eco:
        cfg.eco_enabled = True
    entity_count = cfg.initial_entities

    static_dir = Path(__file__).resolve().parent / "static"
    app = build_app(static_dir, cfg, args.seed, entity_count)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


