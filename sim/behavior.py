"""Simple behavior policies to make entities react to sensors and resources.

This module implements a minimal seek/flee behavior so that:
- Herbivores (species==0) avoid nearby predators and seek higher grass.
- Predators (species==1) pursue nearby prey within vision.

The intent is to make interactions visible in the web UI while keeping
determinism and vectorized operations where reasonable for clarity.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .ecs import ECS
from .config import SimConfig


def _nearest_of_species(
    ecs: ECS, sources: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each source index, find nearest target index and vector.

    Returns (nearest_idx, vec_to_nearest) where vec points from source to target.
    If no targets exist, returns empty arrays.
    """
    if sources.size == 0 or targets.size == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, 2), dtype=np.float32)
    src_pos = ecs.positions[sources]
    tgt_pos = ecs.positions[targets]
    # Compute pairwise differences (S x T x 2)
    diff = tgt_pos[None, :, :] - src_pos[:, None, :]
    dist2 = np.sum(diff * diff, axis=2)
    # Argmin per source
    nearest_j = np.argmin(dist2, axis=1)
    nearest_idx = targets[nearest_j].astype(np.int32)
    vec = diff[np.arange(sources.size), nearest_j]
    return nearest_idx, vec.astype(np.float32)


def _grass_seek_direction(
    ecs: ECS, indices: np.ndarray, grass: Optional[np.ndarray]
) -> np.ndarray:
    """Compute a coarse direction towards higher grass around each entity.

    Uses an 8-neighborhood around the current cell and picks the max.
    Returns a (len(indices), 2) array of unit direction vectors (or zeros).
    """
    if grass is None or indices.size == 0:
        return np.zeros((indices.size, 2), dtype=np.float32)
    gh, gw = grass.shape
    # Map positions to grid
    gx = np.clip((ecs.positions[indices, 0] / ecs.world_width * gw).astype(int), 0, gw - 1)
    gy = np.clip((ecs.positions[indices, 1] / ecs.world_height * gh).astype(int), 0, gh - 1)
    dirs = np.zeros((indices.size, 2), dtype=np.float32)
    # Neighborhood offsets
    offs = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    for k in range(indices.size):
        x0 = int(gx[k])
        y0 = int(gy[k])
        best_val = -1.0
        best_dir = (0.0, 0.0)
        for dx, dy in offs:
            x = min(max(0, x0 + dx), gw - 1)
            y = min(max(0, y0 + dy), gh - 1)
            v = float(grass[y, x])
            if v > best_val:
                best_val = v
                best_dir = (float(dx), float(dy))
        # Normalize
        norm = np.hypot(best_dir[0], best_dir[1])
        if norm > 0:
            dirs[k, 0] = best_dir[0] / norm
            dirs[k, 1] = best_dir[1] / norm
    return dirs


def _obstacle_avoidance(
    ecs: ECS,
    indices: np.ndarray,
    circles_pos: Optional[np.ndarray],
    circles_rad: Optional[np.ndarray],
    margin: float = 1.2,
    gain: float = 1.0,
) -> np.ndarray:
    """Compute repulsive unit vectors away from nearest obstacle circle.

    - indices: entity indices to compute for
    - circles_pos: (M,2) positions; circles_rad: (M,) radii
    - margin: expand circle by this factor to start avoidance a bit earlier
    - gain: scales strength; actual magnitude returned is in [0, 1]
    """
    if indices.size == 0 or circles_pos is None or circles_rad is None or circles_pos.size == 0:
        return np.zeros((indices.size, 2), dtype=np.float32)
    out = np.zeros((indices.size, 2), dtype=np.float32)
    # Iterate deterministically; number of obstacles is small so simple search is fine
    for k, i in enumerate(indices.tolist()):
        pos = ecs.positions[int(i)]
        # Find nearest obstacle
        d = circles_pos - pos
        dist2 = np.sum(d * d, axis=1)
        j = int(np.argmin(dist2))
        nearest = d[j]
        dist = float(np.hypot(nearest[0], nearest[1]))
        rad = float(circles_rad[j]) * margin
        if dist <= max(1e-6, rad * 1.8):
            # Repel strength increases as inside influence radius
            strength = float(np.clip((rad * 1.2 - dist) / (rad * 1.2), 0.0, 1.0)) * gain
            if dist > 1e-6:
                repel = -nearest / dist
            else:
                repel = np.array([0.0, 0.0], dtype=np.float32)
            out[k] = repel * strength
    return out


def step_behavior(
    ecs: ECS,
    cfg: SimConfig,
    dt: float,
    grass: Optional[np.ndarray] = None,
    trees: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    rocks: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> None:
    """Adjust velocities based on simple seek/flee rules.

    - Herbivores flee nearest predator within vision radius; otherwise seek grass.
    - Predators seek nearest prey within vision radius.
    """
    idx = ecs.active_indices()
    if idx.size == 0:
        return

    herb = idx[ecs.species[idx] == 0]
    pred = idx[ecs.species[idx] == 1]

    # Per-entity speed caps
    default_speed = cfg.max_speed
    speed_caps = np.full(idx.size, default_speed, dtype=np.float32)
    if hasattr(ecs, "max_speed_local") and ecs.max_speed_local.shape[0] >= ecs.capacity:
        ms = ecs.max_speed_local[idx]
        use_ms = ms > 0.0
        if np.any(use_ms):
            speed_caps[use_ms] = ms[use_ms]

    # Herbivores: flee predator or seek grass, avoid obstacles, scaled by rest/youth
    if herb.size > 0:
        nearest_pred_idx, vec_to_pred = _nearest_of_species(ecs, herb, pred)
        flee = np.zeros((herb.size, 2), dtype=np.float32)
        if vec_to_pred.size > 0:
            # Flee only if within vision
            vision_h = np.zeros(herb.size, dtype=np.float32)
            if hasattr(ecs, "vision_radius"):
                vision_h = ecs.vision_radius[herb]
            else:
                vision_h.fill(float(cfg.gene_means[5]) if len(cfg.gene_means) > 5 else 12.0)
            dist_pred = np.linalg.norm(vec_to_pred, axis=1)
            close = dist_pred <= vision_h
            if np.any(close):
                d = vec_to_pred[close]
                # Flee: opposite direction
                d = -d
                # Normalize
                norms = np.linalg.norm(d, axis=1)
                d[norms > 0] = d[norms > 0] / norms[norms > 0][:, None]
                flee[close] = d
        # Seek grass when not fleeing
        seek = _grass_seek_direction(ecs, herb, grass)
        desired = flee
        # Where not fleeing, use seek
        not_flee = np.all(flee == 0.0, axis=1)
        desired[not_flee] = seek[not_flee]
        # Obstacle avoidance (trees and rocks)
        tpos = trees[0] if trees is not None else None
        trad = trees[1] if trees is not None else None
        rpos = rocks[0] if rocks is not None else None
        rrad = rocks[1] if rocks is not None else None
        avoid_t = _obstacle_avoidance(ecs, herb, tpos, trad, margin=1.3, gain=0.9)
        avoid_r = _obstacle_avoidance(ecs, herb, rpos, rrad, margin=1.2, gain=0.8)
        desired += avoid_t + avoid_r
        # Apply to velocities with activity scaling due to rest tendency and youth
        if desired.size > 0:
            speeds = speed_caps[: herb.size]
            # Activity scale: higher rest_tendency -> less movement drive
            rest = ecs.rest_tendency[herb] if hasattr(ecs, "rest_tendency") else 0.0
            activity_scale = 1.0 - cfg.rest_activity_scale_coeff * rest
            # Youth scaling
            if cfg.youth_duration > 0.0:
                youth_mask = ecs.age[herb] < cfg.youth_duration
                if np.any(youth_mask):
                    speeds = speeds.copy()
                    speeds[youth_mask] *= cfg.youth_speed_scale
            # Ensure per-entity scaling is a column vector (N,1)
            accel_1d = np.asarray(speeds * (0.5 * activity_scale), dtype=np.float32).reshape(-1)
            accel = accel_1d.reshape((-1, 1))
            ecs.velocities[herb] += desired * accel * dt

    # Predators: seek nearest prey within vision with non-hungry hunting likelihood and youth effects; avoid obstacles
    if pred.size > 0 and herb.size > 0:
        nearest_prey_idx, vec_to_prey = _nearest_of_species(ecs, pred, herb)
        if vec_to_prey.size > 0:
            vision_p = np.zeros(pred.size, dtype=np.float32)
            if hasattr(ecs, "vision_radius"):
                vision_p = ecs.vision_radius[pred]
            else:
                vision_p.fill(float(cfg.gene_means[5]) if len(cfg.gene_means) > 5 else 12.0)
            dist_prey = np.linalg.norm(vec_to_prey, axis=1)
            pursue_mask = dist_prey <= vision_p
            # Apply non-hungry hunting likelihood: when energy above threshold, only hunt with some prob scaled by aggression
            if hasattr(ecs, "energy"):
                hungry = ecs.energy[pred] < cfg.hunger_energy_threshold
                if np.any(~hungry):
                    aggr = ecs.aggression[pred] if hasattr(ecs, "aggression") else np.zeros(pred.size, dtype=np.float32)
                    probs = np.clip(cfg.predator_non_hungry_hunt_prob_base * (0.5 + 0.5 * aggr), 0.0, 1.0)
                    rand = ecs.rng.random(probs.shape[0])
                    pursue_mask[~hungry] &= rand[~hungry] < probs[~hungry]
            # Youth: predators do not hunt when young
            if cfg.youth_duration > 0.0:
                young = ecs.age[pred] < cfg.youth_duration
                if np.any(young):
                    pursue_mask[young] = False
            d = vec_to_prey.copy()
            norms = np.linalg.norm(d, axis=1)
            d[norms > 0] = d[norms > 0] / norms[norms > 0][:, None]
            # Obstacle avoidance
            tpos = trees[0] if trees is not None else None
            trad = trees[1] if trees is not None else None
            rpos = rocks[0] if rocks is not None else None
            rrad = rocks[1] if rocks is not None else None
            avoid_t = _obstacle_avoidance(ecs, pred, tpos, trad, margin=1.3, gain=1.1)
            avoid_r = _obstacle_avoidance(ecs, pred, rpos, rrad, margin=1.2, gain=1.0)
            d += avoid_t + avoid_r
            d[~pursue_mask] = 0.0
            speeds = speed_caps[-pred.size :]
            # Youth scaling of speed for predators too
            if cfg.youth_duration > 0.0:
                youth_mask_p = ecs.age[pred] < cfg.youth_duration
                if np.any(youth_mask_p):
                    speeds = speeds.copy()
                    speeds[youth_mask_p] *= cfg.youth_speed_scale
            # Rest tendency reduces activity
            rest = ecs.rest_tendency[pred] if hasattr(ecs, "rest_tendency") else 0.0
            activity_scale = 1.0 - cfg.rest_activity_scale_coeff * rest
            accel_p_1d = np.asarray(speeds * (0.7 * activity_scale), dtype=np.float32).reshape(-1)
            accel_p = accel_p_1d.reshape((-1, 1))
            ecs.velocities[pred] += d * accel_p * dt

    # Optional damping to avoid runaway speeds; physics will clamp too
    ecs.velocities[idx] *= 0.98


