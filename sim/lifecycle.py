"""Lifecycle management for entities.

This module implements basic metabolic energy consumption.  Entities lose
energy at a constant rate per tick.  When energy reaches zero they are
removed from the ECS.
"""

from __future__ import annotations

from .ecs import ECS
import numpy as np


def step_lifecycle(
    ecs: ECS,
    dt: float,
    metabolism_rate: float,
    movement_cost_coeff: float = 0.0,
    rest_metabolism_reduction_coeff: float = 0.0,
) -> None:
    """Advance the lifecycle for one time step.

    Parameters
    ----------
    ecs : ECS
        The entity component system containing energy levels.
    dt : float
        The time step in seconds.
    metabolism_rate : float
        Energy consumed per second.
    """
    # Base metabolism with rest-efficiency linkage: reduce metabolism for high rest tendency
    idx = ecs.active_indices()
    if idx.size == 0:
        return
    # Age increment
    ecs.age[idx] += float(dt)
    rest = ecs.rest_tendency[idx] if hasattr(ecs, "rest_tendency") else np.zeros(idx.size, dtype=np.float32)
    # Compute per-entity metabolism scaling
    metab_scale = 1.0 - float(rest_metabolism_reduction_coeff) * rest
    # Apply per-entity metabolism by temporarily writing into metabolism_local (per-element)
    if hasattr(ecs, "metabolism_local"):
        # Save current values to restore later
        prev_ml = ecs.metabolism_local[idx].copy()
        base_ml = np.where(prev_ml > 0.0, prev_ml, float(metabolism_rate))
        ecs.metabolism_local[idx] = base_ml * metab_scale
        ecs.update_energy(dt, metabolism_rate)
        ecs.metabolism_local[idx] = prev_ml
    else:
        ecs.update_energy(dt, metabolism_rate)
    # Additional movement cost proportional to speed
    # Additional movement cost proportional to speed
    idx = ecs.active_indices()
    if idx.size > 0:
        speeds = np.linalg.norm(ecs.velocities[idx], axis=1)
        move_cost = speeds * dt * float(movement_cost_coeff)
        if np.any(move_cost > 0):
            ecs.energy[idx] -= move_cost.astype(np.float32)