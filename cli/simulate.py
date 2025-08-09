"""Run a deterministic evolution simulation.

This script is the main entry point for running headless simulations.  It
parses command‑line arguments, constructs the simulation state, runs the main
loop and writes logs and metadata to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from sim.config import SimConfig, load_config
from sim.ecs import ECS
from sim.logging import StructuredLogger, write_metadata, HAS_PYARROW
from typing import Optional, Any

try:
    from sim.metrics import start_metrics_server  # type: ignore
except Exception:  # pragma: no cover - metrics are optional
    start_metrics_server = None  # type: ignore
from sim.reproduction import step_reproduction
from sim.sensors import update_nearest_neighbor_distance
from sim.physics import step_physics
from sim.lifecycle import step_lifecycle
from sim.rng import create_rng
from sim.eco import init_grass, init_obstacles, step_grass, step_grazing, step_predation


def compute_code_hash(paths: list[Path]) -> str:
    """Compute a SHA256 hash of the specified files.

    This is used to record which code version produced a run.  Only the
    contents of Python files under the project root are hashed.  If any
    provided path does not exist it is skipped.
    """
    hasher = hashlib.sha256()
    for path in paths:
        if path.exists() and path.is_file():
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(8192)
                    if not chunk:
                        break
                    hasher.update(chunk)
    return hasher.hexdigest()


def simulate(cfg: SimConfig, seed: int, entity_count: int, output_dir: Path) -> None:
    """Run the simulation with the given configuration and seed.

    Parameters
    ----------
    cfg : SimConfig
        Simulation configuration.
    seed : int
        Random seed for initialisation.
    entity_count : int
        Number of entities to spawn at t=0.
    output_dir : Path
        Directory where logs and metadata will be written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = create_rng(seed)
    ecs = ECS(
        max_entities=entity_count,
        rng=rng,
        world_width=cfg.world_width,
        world_height=cfg.world_height,
        boundary_mode=cfg.boundary_mode,
        gene_count=cfg.gene_count,
    )
    # Spawn initial entities with random positions and velocities
    positions = rng.random((entity_count, 2), dtype=np.float32)
    positions[:, 0] *= cfg.world_width
    positions[:, 1] *= cfg.world_height
    angles = rng.random(entity_count) * 2 * np.pi
    speeds = rng.random(entity_count) * cfg.max_speed
    velocities = np.column_stack((np.cos(angles) * speeds, np.sin(angles) * speeds)).astype(np.float32)
    for i in range(entity_count):
        ecs.add_entity((positions[i, 0], positions[i, 1]), (velocities[i, 0], velocities[i, 1]), cfg.initial_energy)

    logger = StructuredLogger()
    metrics: Optional[Any] = None
    if cfg.metrics_port is not None and start_metrics_server is not None:
        try:
            metrics = start_metrics_server(cfg.metrics_port)
        except Exception:
            metrics = None
    total_ticks = int(cfg.duration / cfg.dt)
    # Optional ecosystem state
    grass = init_grass(cfg) if cfg.eco_enabled else None
    obstacles = init_obstacles(cfg, rng) if cfg.eco_enabled else None
    start_time = time.perf_counter()
    for tick in range(total_ticks):
        # Physics step
        step_physics(ecs, cfg.dt, cfg.max_speed)
        # Lifecycle step (energy consumption)
        step_lifecycle(
            ecs,
            cfg.dt,
            cfg.metabolism_rate,
            movement_cost_coeff=cfg.movement_cost_coeff,
            rest_metabolism_reduction_coeff=getattr(cfg, "rest_metabolism_reduction_coeff", 0.0),
        )
        # Ecosystem interactions (optional)
        if cfg.eco_enabled:
            if ecs.active_indices().size > 0 and grass is not None:
                step_grass(grass, cfg, cfg.dt)
                step_grazing(ecs, grass, cfg, cfg.dt)
                step_predation(ecs, cfg, cfg.dt)
        # Aggregate metrics
        alive_idx = ecs.active_indices()
        alive_count = int(alive_idx.size)
        if alive_count > 0:
            avg_energy = float(np.mean(ecs.energy[alive_idx]))
        else:
            avg_energy = 0.0
        avg_nearest = 0.0
        # Compute sensors: nearest neighbour distance
        if alive_count > 1:
            nearest = update_nearest_neighbor_distance(ecs)
            avg_nearest = float(np.mean(nearest))
        # Log; keep schema stable by omitting extra fields unless eco is enabled
        if cfg.eco_enabled and grass is not None:
            # Record avg grass level (bounded 0..1) as additional signal by piggybacking via logger records
            # We cannot change signature; attach via monkey-patched dict append
            logger.log_tick(tick, tick * cfg.dt, alive_count, avg_energy, avg_nearest)
            logger.records[-1]["avg_grass"] = float(np.mean(grass))
        else:
            logger.log_tick(tick, tick * cfg.dt, alive_count, avg_energy, avg_nearest)
        if metrics is not None:
            metrics.alive_count.set(alive_count)
            metrics.avg_energy.set(avg_energy)
            metrics.avg_nearest.set(avg_nearest)
        # Reproduction step
        step_reproduction(
            ecs,
            cfg.dt,
            cfg.reproduction_energy_threshold,
            cfg.reproduction_cost_fraction,
            rng,
            cfg.max_speed,
        )
    end_time = time.perf_counter()
    elapsed = end_time - start_time
    ticks_per_sec = total_ticks / elapsed if elapsed > 0 else float("inf")
    # Print performance summary
    print(f"Simulation complete: {total_ticks} ticks in {elapsed:.3f}s = {ticks_per_sec:.2f} ticks/s")
    if metrics is not None:
        metrics.ticks_per_sec.set(ticks_per_sec)

    # Write metrics
    # Choose file extension based on pyarrow availability
    if HAS_PYARROW:
        metrics_path = output_dir / "metrics.parquet"
    else:
        metrics_path = output_dir / "metrics.csv"
    logger.flush(metrics_path)
    # Write metadata
    # Compute code hash for all Python files in project root
    project_root = Path(__file__).resolve().parents[1]
    py_files = [p for p in project_root.rglob("*.py")]
    code_hash = compute_code_hash(py_files)
    # Use model_dump for Pydantic v2 and dict for v1 compatibility
    try:
        config_dict = cfg.model_dump()  # type: ignore[attr-defined]
    except AttributeError:
        config_dict = cfg.dict()
    write_metadata(output_dir, {"seed": seed, "config": config_dict, "code_hash": code_hash})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a deterministic evolution simulation")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for the simulation")
    parser.add_argument("--duration", type=float, default=None, help="Override simulation duration [s]")
    parser.add_argument("--entity-count", type=int, default=None, help="Override initial entity count")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for logs and artifacts")
    parser.add_argument(
        "--boundary-mode",
        type=str,
        choices=["reflect", "wrap"],
        default=None,
        help="Boundary behavior: 'reflect' (default) or 'wrap' (toroidal)",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=None,
        help="If provided, start a Prometheus metrics server on this port",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    # Override config with CLI parameters if provided
    if args.duration is not None:
        cfg.duration = args.duration
    if args.entity_count is not None:
        cfg.initial_entities = args.entity_count
    if args.boundary_mode is not None:
        cfg.boundary_mode = args.boundary_mode
    if args.metrics_port is not None:
        cfg.metrics_port = args.metrics_port
    # Use overridden initial_entities for spawning
    entity_count = cfg.initial_entities
    simulate(cfg, args.seed, entity_count, Path(args.output_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())