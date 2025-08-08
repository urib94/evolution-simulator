"""Reproduction logic for the evolution simulator.

This module implements a simple asexual reproduction mechanism.  When an
entity's energy exceeds a configured threshold it reproduces, creating a new
entity at the same position with random velocity.  The parent's energy is
divided between parent and offspring according to a cost fraction.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .ecs import ECS


def step_reproduction(ecs: ECS, dt: float, energy_threshold: float, cost_fraction: float, rng: np.random.Generator, max_speed: float) -> None:
    """Perform reproduction for entities whose energy exceeds the threshold.

    For each eligible entity, spawn one offspring with energy equal to
    `parent_energy * cost_fraction`.  The parent's energy is reduced by the
    same amount.  The offspring's position is jittered slightly to avoid
    exact overlap, and its velocity is randomised up to `max_speed`.
    """
    # Identify candidates
    idx = ecs.active_indices()
    if idx.size == 0:
        return
    candidates = idx[ecs.energy[idx] >= energy_threshold]
    for i in candidates:
        parent_energy = float(ecs.energy[i])
        offspring_energy = parent_energy * cost_fraction
        if offspring_energy <= 0.0:
            continue
        # Reduce parent energy
        ecs.energy[i] -= offspring_energy
        # Jitter position by small random offset
        pos = ecs.positions[i].copy()
        offset = (rng.random(2) - 0.5) * 0.1  # small jitter
        new_pos = pos + offset
        # Random velocity
        angle = rng.random() * 2 * np.pi
        speed = rng.random() * max_speed
        new_vel = np.array([np.cos(angle) * speed, np.sin(angle) * speed], dtype=np.float32)
        # Add offspring
        ecs.add_entity((new_pos[0], new_pos[1]), (new_vel[0], new_vel[1]), offspring_energy)