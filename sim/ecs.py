"""Entity–Component–System (ECS) core.

This module implements a simple structure‑of‑arrays ECS.  Entities are indexed by
integer IDs.  For M0 the only components are position (x, y), velocity (vx, vy)
and energy.  Additional components (e.g. genetics, age, sensors) will be added
in later milestones.

Determinism is achieved by avoiding per‑entity Python loops in the update
functions.  Array operations are performed using NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class ECS:
    """Structure‑of‑arrays ECS for entities with position, velocity and energy."""

    max_entities: int
    rng: np.random.Generator
    world_width: float
    world_height: float
    initial_capacity: int = 1024
    boundary_mode: str = "reflect"  # 'reflect' or 'wrap'

    # Arrays are created in __post_init__
    positions: np.ndarray = field(init=False)  # shape (N, 2)
    velocities: np.ndarray = field(init=False)  # shape (N, 2)
    energy: np.ndarray = field(init=False)  # shape (N,)
    alive: np.ndarray = field(init=False)  # shape (N,), dtype=bool
    _free_indices: List[int] = field(init=False, default_factory=list)
    _next_index: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        # Preallocate arrays.  We allocate slightly more than max_entities to
        # reduce resizing; capacity will grow as needed.
        capacity = max(self.initial_capacity, self.max_entities)
        self._allocate(capacity)

    def _allocate(self, capacity: int) -> None:
        """Allocate backing arrays of the given capacity."""
        self.positions = np.zeros((capacity, 2), dtype=np.float32)
        self.velocities = np.zeros((capacity, 2), dtype=np.float32)
        self.energy = np.zeros((capacity,), dtype=np.float32)
        self.alive = np.zeros((capacity,), dtype=bool)
        self._free_indices = []
        self._next_index = 0

    @property
    def capacity(self) -> int:
        return self.positions.shape[0]

    def add_entity(self, pos: Tuple[float, float], vel: Tuple[float, float], energy: float) -> int:
        """Add an entity with the given position, velocity and energy.

        Returns the entity ID (index) used.
        """
        if self._free_indices:
            idx = self._free_indices.pop()
        else:
            idx = self._next_index
            if idx >= self.capacity:
                # Double capacity when full
                new_capacity = max(int(self.capacity * 2), idx + 1)
                self._resize(new_capacity)
            self._next_index += 1

        self.positions[idx] = pos
        self.velocities[idx] = vel
        self.energy[idx] = energy
        self.alive[idx] = True
        return idx

    def _resize(self, new_capacity: int) -> None:
        """Resize internal arrays to accommodate more entities."""
        self.positions = np.resize(self.positions, (new_capacity, 2))
        self.velocities = np.resize(self.velocities, (new_capacity, 2))
        self.energy = np.resize(self.energy, (new_capacity,))
        self.alive = np.resize(self.alive, (new_capacity,))

    def remove_entity(self, idx: int) -> None:
        """Remove an entity by marking it as not alive and pushing its index to the free list."""
        if 0 <= idx < self.capacity and self.alive[idx]:
            self.alive[idx] = False
            self._free_indices.append(idx)

    def active_indices(self) -> np.ndarray:
        """Return an array of indices for alive entities."""
        return np.nonzero(self.alive)[0]

    def update_positions(self, dt: float, max_speed: float) -> None:
        """Update positions using semi‑implicit Euler integration.

        Positions are clamped to world boundaries with elastic reflections.  Velocity
        magnitudes are clamped to `max_speed`.
        """
        idx = self.active_indices()
        if idx.size == 0:
            return
        # Clamp velocity magnitude
        speed = np.linalg.norm(self.velocities[idx], axis=1)
        mask = speed > max_speed
        if np.any(mask):
            factors = max_speed / speed[mask]
            self.velocities[idx[mask]] *= factors[:, None]
        # Update positions
        self.positions[idx] += self.velocities[idx] * dt
        if self.boundary_mode == "wrap":
            # Toroidal wrapping: positions modulo world size; velocities unchanged
            # X
            w = self.world_width
            h = self.world_height
            # Use floor_mod that works for negative values deterministically
            self.positions[idx, 0] = np.mod(self.positions[idx, 0], w)
            self.positions[idx, 1] = np.mod(self.positions[idx, 1], h)
        else:
            # Elastic boundary reflection (default)
            # Reflect X
            over = self.positions[idx, 0] > self.world_width
            if np.any(over):
                self.positions[idx[over], 0] = 2 * self.world_width - self.positions[idx[over], 0]
                self.velocities[idx[over], 0] *= -1
            under = self.positions[idx, 0] < 0.0
            if np.any(under):
                self.positions[idx[under], 0] = -self.positions[idx[under], 0]
                self.velocities[idx[under], 0] *= -1
            # Reflect Y
            over_y = self.positions[idx, 1] > self.world_height
            if np.any(over_y):
                self.positions[idx[over_y], 1] = 2 * self.world_height - self.positions[idx[over_y], 1]
                self.velocities[idx[over_y], 1] *= -1
            under_y = self.positions[idx, 1] < 0.0
            if np.any(under_y):
                self.positions[idx[under_y], 1] = -self.positions[idx[under_y], 1]
                self.velocities[idx[under_y], 1] *= -1

    def update_energy(self, dt: float, metabolism_rate: float) -> None:
        """Decrease energy by metabolism_rate per unit time.  Dead entities are removed."""
        idx = self.active_indices()
        if idx.size == 0:
            return
        self.energy[idx] -= metabolism_rate * dt
        dead = idx[self.energy[idx] <= 0.0]
        for d in dead:
            self.remove_entity(int(d))
