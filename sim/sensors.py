"""Sensor computations for the evolution simulator.

This module provides functions to compute sensory inputs for entities.  For
M1 the only sensor implemented is the distance to the nearest neighbour for
each alive entity.  Future milestones will add vision rays, chemotaxis and
other modalities.
"""

from __future__ import annotations

import numpy as np

from .ecs import ECS


def update_nearest_neighbor_distance(ecs: ECS) -> np.ndarray:
    """Compute the distance to the nearest neighbour for each alive entity.

    Returns an array of shape (num_alive,) containing the distance to the
    nearest other entity for each alive entity.  If only one entity is
    present, the distance is set to infinity.
    """
    idx = ecs.active_indices()
    n = idx.size
    if n == 0:
        return np.empty(0, dtype=np.float32)
    # Positions of alive entities
    pos = ecs.positions[idx]
    # Compute pairwise squared distances
    diff = pos[:, None, :] - pos[None, :, :]
    dist_sq = np.sum(diff ** 2, axis=2)
    # Ignore self distances by setting diagonal to inf
    np.fill_diagonal(dist_sq, np.inf)
    # Take the minimum distance per row
    min_sq = np.min(dist_sq, axis=1)
    return np.sqrt(min_sq, dtype=np.float32)