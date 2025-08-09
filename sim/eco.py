"""Ecosystem interactions shared by GUI and headless simulation.

This module centralises grass regrowth, grazing, predation, and predator
dominance so both the GUI and CLI can call identical logic. Determinism is
preserved by:

- Using `ecs.rng` for any stochastic decisions
- Iterating entities in ascending index order when loops are necessary
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .ecs import ECS
from .config import SimConfig


def init_grass(cfg: SimConfig) -> np.ndarray:
    """Initialise a square grass grid with values in [0, 1]."""
    gsz = max(2, int(cfg.grass_grid_size))
    return np.ones((gsz, gsz), dtype=np.float32)


def init_obstacles(cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Initialise a square boolean obstacle grid with given density."""
    osz = max(2, int(cfg.obstacle_grid_size))
    obstacles = np.zeros((osz, osz), dtype=bool)
    obstacle_cells = int(cfg.obstacle_density * osz * osz)
    if obstacle_cells > 0:
        picks = rng.choice(osz * osz, size=obstacle_cells, replace=False)
        obstacles.flat[picks] = True
    return obstacles


def place_circles_into_grid(
    centers: np.ndarray,
    radii: np.ndarray,
    world_w: float,
    world_h: float,
    grid: np.ndarray,
) -> None:
    """Rasterize world-space circles into a boolean grid in-place.

    Each circle at centers[k] with radius radii[k] will set grid[y, x] = True
    for any cell whose center falls within the circle.
    """
    if centers.size == 0:
        return
    gh, gw = grid.shape
    for cx, cy, r in zip(centers[:, 0], centers[:, 1], radii):
        if r <= 0:
            continue
        # Compute affected cell bounds
        minx = int(np.clip(np.floor((cx - r) / world_w * gw), 0, gw - 1))
        maxx = int(np.clip(np.ceil((cx + r) / world_w * gw), 0, gw - 1))
        miny = int(np.clip(np.floor((cy - r) / world_h * gh), 0, gh - 1))
        maxy = int(np.clip(np.ceil((cy + r) / world_h * gh), 0, gh - 1))
        for gy in range(miny, maxy + 1):
            for gx in range(minx, maxx + 1):
                # Cell center in world coords
                wx = (gx + 0.5) / gw * world_w
                wy = (gy + 0.5) / gh * world_h
                if (wx - cx) ** 2 + (wy - cy) ** 2 <= r * r:
                    grid[gy, gx] = True


def init_terrain(cfg: SimConfig, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Initialise terrain speed and vision scale grids in [min,max].

    Returns (speed_scale, vision_scale) arrays of shape (T, T).
    """
    tsz = max(2, int(cfg.terrain_grid_size))
    speed = rng.uniform(cfg.terrain_min_speed_scale, cfg.terrain_max_speed_scale, size=(tsz, tsz)).astype(
        np.float32
    )
    vision = rng.uniform(cfg.terrain_min_vision_scale, cfg.terrain_max_vision_scale, size=(tsz, tsz)).astype(
        np.float32
    )
    return speed, vision


def map_positions_to_grid(
    ecs: ECS, grid_shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Map entity positions to grid cell indices (x, y) deterministically.

    Returns two int arrays of shape (N_active,) for gx and gy.
    """
    idx = ecs.active_indices()
    if idx.size == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    gw = int(grid_shape[1])
    gh = int(grid_shape[0])
    gx = np.clip((ecs.positions[idx, 0] / ecs.world_width * gw).astype(int), 0, gw - 1)
    gy = np.clip((ecs.positions[idx, 1] / ecs.world_height * gh).astype(int), 0, gh - 1)
    return gx, gy


def step_grass(grass: np.ndarray, cfg: SimConfig, dt: float) -> None:
    """Regrow grass towards 1.0 at a per-second rate.

    Operates in-place on the provided grid.
    """
    grass += cfg.grass_regrowth_rate * dt * (1.0 - grass)
    np.clip(grass, 0.0, 1.0, out=grass)


def step_grazing(ecs: ECS, grass: np.ndarray, cfg: SimConfig, dt: float) -> None:
    """Herbivores consume grass and gain energy.

    For each herbivore, consume up to graze_rate * dt units from the cell the
    entity occupies, adding `graze_energy_per_unit * consumed` to its energy.
    """
    idx = ecs.active_indices()
    if idx.size == 0:
        return
    herb_idx = idx[ecs.species[idx] == 0]
    if herb_idx.size == 0:
        return
    # Map only herbivore positions to grid
    gw = grass.shape[1]
    gh = grass.shape[0]
    gx = np.clip((ecs.positions[herb_idx, 0] / ecs.world_width * gw).astype(int), 0, gw - 1)
    gy = np.clip((ecs.positions[herb_idx, 1] / ecs.world_height * gh).astype(int), 0, gh - 1)
    # Iterate in ascending entity index order for determinism
    order = np.argsort(herb_idx)
    for k in order:
        gi = int(gx[k])
        gj = int(gy[k])
        gval = grass[gj, gi]
        if gval <= 0.0:
            continue
        consume = min(gval, cfg.graze_rate * dt)
        if consume <= 0.0:
            continue
        grass[gj, gi] = gval - consume
        ecs.energy[int(herb_idx[k])] += consume * cfg.graze_energy_per_unit


def step_predation(ecs: ECS, cfg: SimConfig, dt: float, obstacles: Optional[np.ndarray] = None) -> None:
    """Predator-prey interactions and predator dominance.

    - Predators attempt to detect and hunt nearest prey within vision/radius
    - Successful hunts remove prey and grant energy to the predator
    - Strong predators can dominate weaker ones at close range
    """
    idx = ecs.active_indices()
    if idx.size == 0:
        return
    pred_idx = idx[ecs.species[idx] == 1]
    prey_idx = idx[ecs.species[idx] == 0]
    # Hunt prey
    if pred_idx.size > 0 and prey_idx.size > 0:
        # Iterate in ascending order for determinism
        for pi in np.sort(pred_idx):
            # Youth: predators do not hunt during youth period
            if getattr(cfg, "youth_duration", 0.0) > 0.0:
                if hasattr(ecs, "age") and float(ecs.age[int(pi)]) < float(cfg.youth_duration):
                    continue
            # Find nearest prey
            diff = ecs.positions[prey_idx] - ecs.positions[int(pi)]
            if diff.size == 0:
                continue
            dist2 = np.sum(diff * diff, axis=1)
            nearest_local = int(np.argmin(dist2))
            prey_id = int(prey_idx[nearest_local])
            # Vision radius (use per-entity if available, else default)
            vision = 0.0
            if hasattr(ecs, "vision_radius") and ecs.vision_radius.shape[0] >= ecs.capacity:
                vision = float(ecs.vision_radius[int(pi)])
            if vision <= 0.0:
                vision = float(cfg.gene_means[5]) if hasattr(cfg, "gene_means") and len(cfg.gene_means) > 5 else 12.0
            # Detection with camouflage effect
            detected = dist2[nearest_local] <= (vision * vision)
            if detected:
                base_detect = 1.0 - cfg.detection_camouflage_coeff * float(ecs.camouflage[prey_id])
                detected = ecs.rng.random() < float(np.clip(base_detect, 0.0, 1.0))
            # Attempt hunt if within predation radius
            if detected and dist2[nearest_local] <= (cfg.predation_radius ** 2):
                # Optional occlusion by obstacles: block if line-of-sight intersects an obstacle cell
                if obstacles is not None and obstacles.size > 0:
                    if _los_blocked(ecs, int(pi), prey_id, obstacles):
                        continue
                base = cfg.predation_success_prob
                camo_factor = 1.0 - cfg.camouflage_effect * float(ecs.camouflage[prey_id])
                size_factor = 1.0 / max(0.5, float(ecs.size[prey_id]))
                str_factor = min(2.0, max(0.5, float(ecs.strength[int(pi)])))
                p_succ = float(np.clip(base * camo_factor * size_factor * (0.5 + 0.5 * (str_factor - 0.5)), 0.0, 1.0))
                if ecs.rng.random() < p_succ:
                    ecs.energy[int(pi)] += cfg.predation_energy_gain
                    ecs.remove_entity(prey_id)
    # Predator dominance
    if pred_idx.size > 1:
        p_sorted = np.sort(pred_idx)
        for i in range(p_sorted.size):
            pi = int(p_sorted[i])
            for j in range(i + 1, p_sorted.size):
                pj = int(p_sorted[j])
                diff = ecs.positions[pj] - ecs.positions[pi]
                if float(diff.dot(diff)) <= (0.5 * cfg.predation_radius) ** 2:
                    s_pi = float(ecs.strength[pi])
                    s_pj = float(ecs.strength[pj])
                    if s_pi - s_pj >= cfg.predator_dominance_margin:
                        ecs.energy[pi] += 0.5 * cfg.predation_energy_gain
                        ecs.remove_entity(pj)
                    elif s_pj - s_pi >= cfg.predator_dominance_margin:
                        ecs.energy[pj] += 0.5 * cfg.predation_energy_gain
                        ecs.remove_entity(pi)


def _los_blocked(ecs: ECS, src: int, dst: int, obstacles: np.ndarray) -> bool:
    """Return True if the line between src and dst crosses any obstacle cell.

    Coarse sampling along the segment in grid space.
    """
    if obstacles.size == 0:
        return False
    osz = obstacles.shape[0]
    x0, y0 = ecs.positions[src]
    x1, y1 = ecs.positions[dst]
    steps = 8
    for s in range(1, steps):
        t = s / steps
        x = (1 - t) * x0 + t * x1
        y = (1 - t) * y0 + t * y1
        gx = int(np.clip(x / ecs.world_width * osz, 0, osz - 1))
        gy = int(np.clip(y / ecs.world_height * osz, 0, osz - 1))
        if obstacles[gy, gx]:
            return True
    return False


__all__ = [
    "init_grass",
    "init_obstacles",
    "init_terrain",
    "map_positions_to_grid",
    "step_grass",
    "step_grazing",
    "step_predation",
]



