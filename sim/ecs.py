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
from typing import List, Tuple, Optional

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
    # Genetics configuration (optional; when gene_count == 0 DNA is disabled)
    gene_count: int = 0
    gene_means: Optional[np.ndarray] = None
    gene_stds: Optional[np.ndarray] = None
    gene_mins: Optional[np.ndarray] = None
    gene_maxs: Optional[np.ndarray] = None
    gene_mutation_sigma: Optional[np.ndarray] = None
    sexual_reproduction_prob: float = 0.0
    crossover_type: str = "one_point"  # or 'uniform'
    # Trade-off weights for expression
    size_to_strength: float = 0.4
    size_to_metabolism: float = 0.3
    speed_to_metabolism: float = 0.15

    # Arrays are created in __post_init__
    positions: np.ndarray = field(init=False)  # shape (N, 2)
    velocities: np.ndarray = field(init=False)  # shape (N, 2)
    energy: np.ndarray = field(init=False)  # shape (N,)
    alive: np.ndarray = field(init=False)  # shape (N,), dtype=bool
    species: np.ndarray = field(init=False)  # shape (N,), 0=herbivore, 1=predator
    size: np.ndarray = field(init=False)  # shape (N,), scalar size multiplier
    strength: np.ndarray = field(init=False)  # shape (N,), combat metric
    camouflage: np.ndarray = field(init=False)  # shape (N,), [0..1] visibility reduction
    max_speed_local: np.ndarray = field(init=False)  # shape (N,), per-entity speed cap; <=0 means unused
    metabolism_local: np.ndarray = field(init=False)  # shape (N,), per-entity metabolism; <=0 means use global
    vision_radius: np.ndarray = field(init=False)  # shape (N,), detection radius
    aggression: np.ndarray = field(init=False)  # shape (N,), [0..1]
    rest_tendency: np.ndarray = field(init=False)  # shape (N,), [0..1] probability-like trait
    libido: np.ndarray = field(init=False)  # shape (N,), [0..1] desire to mate
    attractiveness: np.ndarray = field(init=False)  # shape (N,), [0..1] perceived attractiveness
    sex: np.ndarray = field(init=False)  # shape (N,), 0=female, 1=male
    age: np.ndarray = field(init=False)  # shape (N,), time alive
    last_rest_factor: np.ndarray = field(init=False)  # shape (N,), [0..1] recent rest scaling for metabolism
    offspring_count: np.ndarray = field(init=False)  # shape (N,), number of offspring
    dna: Optional[np.ndarray] = field(init=False, default=None)  # shape (N, G) when enabled
    # Orientation and morphology
    heading: np.ndarray = field(init=False)  # shape (N,), radians pointing where the head faces
    leg_length: np.ndarray = field(init=False)  # shape (N,), derived from speed trait
    body_length: np.ndarray = field(init=False)  # shape (N,), derived from size
    body_width: np.ndarray = field(init=False)  # shape (N,), derived from size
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
        self.species = np.zeros((capacity,), dtype=np.uint8)
        self.size = np.ones((capacity,), dtype=np.float32)
        self.strength = np.ones((capacity,), dtype=np.float32)
        self.camouflage = np.zeros((capacity,), dtype=np.float32)
        self.max_speed_local = np.zeros((capacity,), dtype=np.float32)
        self.metabolism_local = np.zeros((capacity,), dtype=np.float32)
        self.vision_radius = np.zeros((capacity,), dtype=np.float32)
        self.aggression = np.zeros((capacity,), dtype=np.float32)
        self.rest_tendency = np.zeros((capacity,), dtype=np.float32)
        self.libido = np.zeros((capacity,), dtype=np.float32)
        self.attractiveness = np.zeros((capacity,), dtype=np.float32)
        self.sex = np.zeros((capacity,), dtype=np.uint8)
        self.age = np.zeros((capacity,), dtype=np.float32)
        self.last_rest_factor = np.ones((capacity,), dtype=np.float32)
        self.offspring_count = np.zeros((capacity,), dtype=np.int32)
        if self.gene_count and self.gene_count > 0:
            self.dna = np.zeros((capacity, self.gene_count), dtype=np.float32)
        else:
            self.dna = None
        self._free_indices = []
        self._next_index = 0
        # Orientation and morphology arrays
        self.heading = np.zeros((capacity,), dtype=np.float32)
        self.leg_length = np.ones((capacity,), dtype=np.float32)
        self.body_length = np.ones((capacity,), dtype=np.float32)
        self.body_width = np.ones((capacity,), dtype=np.float32)

    @property
    def capacity(self) -> int:
        return self.positions.shape[0]

    def add_entity(
        self,
        pos: Tuple[float, float],
        vel: Tuple[float, float],
        energy: float,
        species: int = 0,
        size: float | None = None,
        strength: float | None = None,
        camouflage: float | None = None,
        dna: Optional[np.ndarray] = None,
    ) -> int:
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
        self.species[idx] = 0 if species == 0 else 1
        # Initial heading from velocity
        v = self.velocities[idx]
        sp = float(np.linalg.norm(v))
        self.heading[idx] = float(np.arctan2(v[1], v[0])) if sp > 1e-6 else 0.0
        # Assign sex randomly (0=female, 1=male)
        if hasattr(self, "sex") and self.sex.shape[0] >= self.capacity:
            self.sex[idx] = self.rng.integers(0, 2, dtype=np.uint8)
        # Genetics-aware initialisation
        if self.dna is not None and self.gene_count > 0:
            # Clamp provided dna or sample from priors
            if dna is not None:
                g = np.asarray(dna, dtype=np.float32)
                if g.shape != (self.gene_count,):
                    raise ValueError(f"dna must have shape ({self.gene_count},)")
            else:
                means = self.gene_means if self.gene_means is not None else np.zeros(self.gene_count, dtype=np.float32)
                stds = self.gene_stds if self.gene_stds is not None else np.ones(self.gene_count, dtype=np.float32)
                g = self.rng.normal(loc=means, scale=stds).astype(np.float32)
            gmins = self.gene_mins if self.gene_mins is not None else np.full(self.gene_count, -np.inf, dtype=np.float32)
            gmaxs = self.gene_maxs if self.gene_maxs is not None else np.full(self.gene_count, np.inf, dtype=np.float32)
            g = np.clip(g, gmins, gmaxs)
            self.dna[idx, :] = g
            self._express_dna_into(idx)
        else:
            # Legacy trait overrides without DNA
            if size is not None:
                self.size[idx] = float(size)
            if strength is not None:
                self.strength[idx] = float(strength)
            if camouflage is not None:
                self.camouflage[idx] = float(camouflage)
            # Approximate morphology from legacy traits/velocity
            speed_now = float(np.linalg.norm(self.velocities[idx]))
            self.leg_length[idx] = float(np.clip(0.5 + 0.05 * speed_now, 0.4, 3.0))
            self.body_length[idx] = float(np.clip(1.0 * self.size[idx], 0.3, 3.5))
            self.body_width[idx] = float(np.clip(0.6 * self.size[idx], 0.2, 2.5))
        return idx

    def _resize(self, new_capacity: int) -> None:
        """Resize internal arrays to accommodate more entities."""
        self.positions = np.resize(self.positions, (new_capacity, 2))
        self.velocities = np.resize(self.velocities, (new_capacity, 2))
        self.energy = np.resize(self.energy, (new_capacity,))
        self.alive = np.resize(self.alive, (new_capacity,))
        self.species = np.resize(self.species, (new_capacity,))
        self.size = np.resize(self.size, (new_capacity,))
        self.strength = np.resize(self.strength, (new_capacity,))
        self.camouflage = np.resize(self.camouflage, (new_capacity,))
        self.max_speed_local = np.resize(self.max_speed_local, (new_capacity,))
        self.metabolism_local = np.resize(self.metabolism_local, (new_capacity,))
        self.vision_radius = np.resize(self.vision_radius, (new_capacity,))
        self.aggression = np.resize(self.aggression, (new_capacity,))
        self.age = np.resize(self.age, (new_capacity,))
        self.offspring_count = np.resize(self.offspring_count, (new_capacity,))
        self.libido = np.resize(self.libido, (new_capacity,))
        self.attractiveness = np.resize(self.attractiveness, (new_capacity,))
        self.sex = np.resize(self.sex, (new_capacity,))
        self.rest_tendency = np.resize(self.rest_tendency, (new_capacity,))
        self.last_rest_factor = np.resize(self.last_rest_factor, (new_capacity,))
        if self.dna is not None:
            self.dna = np.resize(self.dna, (new_capacity, self.gene_count))
        self.heading = np.resize(self.heading, (new_capacity,))
        self.leg_length = np.resize(self.leg_length, (new_capacity,))
        self.body_length = np.resize(self.body_length, (new_capacity,))
        self.body_width = np.resize(self.body_width, (new_capacity,))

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
        # Clamp velocity magnitude (prefer per-entity max_speed_local when > 0)
        speed = np.linalg.norm(self.velocities[idx], axis=1)
        allowed = np.full_like(speed, fill_value=max_speed, dtype=np.float32)
        if hasattr(self, "max_speed_local") and self.max_speed_local.shape[0] >= self.capacity:
            ms = self.max_speed_local[idx]
            # Use positive values; non-positive means fall back to global max_speed
            use_ms = ms > 0.0
            if np.any(use_ms):
                allowed[use_ms] = ms[use_ms]
        mask = speed > allowed
        if np.any(mask):
            factors = allowed[mask] / speed[mask]
            self.velocities[idx[mask]] *= factors[:, None]
        # Update positions
        self.positions[idx] += self.velocities[idx] * dt
        # Update heading from velocity where speed is significant
        speed = np.linalg.norm(self.velocities[idx], axis=1)
        nonzero = speed > 1e-6
        if np.any(nonzero):
            sel = idx[nonzero]
            self.heading[sel] = np.arctan2(self.velocities[sel, 1], self.velocities[sel, 0])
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
        # Prefer per-entity metabolism if positive
        metab = np.full(idx.size, metabolism_rate, dtype=np.float32)
        if hasattr(self, "metabolism_local") and self.metabolism_local.shape[0] >= self.capacity:
            ml = self.metabolism_local[idx]
            use_ml = ml > 0.0
            if np.any(use_ml):
                metab[use_ml] = ml[use_ml]
        self.energy[idx] -= metab * dt
        dead = idx[self.energy[idx] <= 0.0]
        for d in dead:
            self.remove_entity(int(d))

    # --- DNA expression ---
    def _express_dna_into(self, i: int) -> None:
        """Map genotype to phenotype for entity i using non-linear trade-offs.

        Gene semantics (indices):
        0=size, 1=speed, 2=strength, 3=camouflage, 4=metabolism, 5=vision, 6=aggression, 7=spare
        """
        if self.dna is None:
            return
        g = self.dna[i]
        # Base traits
        size = float(g[0])
        base_speed = float(g[1])
        base_strength = float(g[2])
        camo = float(np.clip(g[3], 0.0, 1.0))
        base_metab = float(g[4])
        vision = float(max(0.0, g[5]))
        aggression = float(np.clip(g[6], 0.0, 1.0))
        libido = float(np.clip(g[7], 0.0, 1.0)) if g.shape[0] > 7 else 0.3
        # Derive a rest tendency from spare gene and metabolism (higher spare/low metab -> more rest)
        rest_tendency = float(np.clip(0.5 * (1.0 - np.tanh(abs(base_metab - 1.0))) + 0.5 * libido, 0.0, 1.0))
        # Trade-offs
        strength = base_strength + self.size_to_strength * size
        # Size slows speed; faster genetics extend legs to help speed a bit
        max_speed_local = max(0.1, base_speed / (1.0 + 0.2 * max(0.0, size - 1.0)))
        metabolism = max(0.0, base_metab + self.size_to_metabolism * size + self.speed_to_metabolism * max_speed_local)
        # Assign
        self.size[i] = size
        self.strength[i] = strength
        self.camouflage[i] = camo
        self.max_speed_local[i] = max_speed_local
        self.metabolism_local[i] = metabolism
        self.vision_radius[i] = vision
        self.aggression[i] = aggression
        self.rest_tendency[i] = rest_tendency
        # Perceived attractiveness (blend of size, strength, and visibility)
        self.attractiveness[i] = float(np.clip(0.4 * size + 0.3 * (strength / 3.0) + 0.3 * (1.0 - camo), 0.0, 1.0))
        self.libido[i] = libido
        # Morphology derived from traits
        self.leg_length[i] = float(np.clip(0.5 + 0.12 * self.max_speed_local[i], 0.4, 3.0))
        self.body_length[i] = float(np.clip(1.0 * self.size[i], 0.3, 3.5))
        self.body_width[i] = float(np.clip(0.6 * self.size[i], 0.2, 2.5))
