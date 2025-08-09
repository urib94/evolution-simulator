"""Reproduction logic for the evolution simulator.

Implements DNA‑based reproduction. When an entity's energy exceeds a threshold
it reproduces asexually by default, producing a child with mutated DNA. If
sexual reproduction is enabled probabilistically, a nearby compatible mate is
selected and crossover is applied before mutation.
"""

from __future__ import annotations

from typing import Tuple, Optional

import numpy as np

from .ecs import ECS
from .genome import Genome
from .development import develop
from .phenotype import PhenotypeSpec, instantiate_entity
from .serialization import genome_from_bytes, genome_to_bytes, stable_genome_id


def _mutate_dna(ecs: ECS, dna: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if ecs.gene_count <= 0 or ecs.dna is None:
        return dna
    sigma = ecs.gene_mutation_sigma if ecs.gene_mutation_sigma is not None else np.zeros(ecs.gene_count, dtype=np.float32)
    mutated = dna + rng.normal(0.0, sigma, size=dna.shape).astype(np.float32)
    if ecs.gene_mins is not None and ecs.gene_maxs is not None:
        mutated = np.clip(mutated, ecs.gene_mins, ecs.gene_maxs)
    return mutated


def _crossover(ecs: ECS, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if ecs.crossover_type == "uniform":
        mask = rng.random(a.shape[0]) < 0.5
        child = np.where(mask, a, b)
    else:
        # one_point
        point = int(rng.integers(1, a.shape[0]))
        child = np.concatenate([a[:point], b[point:]]).astype(np.float32)
    return child


def _pick_mate(ecs: ECS, i: int, radius: float = 5.0) -> Optional[int]:
    idx = ecs.active_indices()
    if idx.size <= 1:
        return None
    pos_i = ecs.positions[i]
    # naive search for nearest within radius
    best_j = None
    best_d2 = float("inf")
    for j in idx:
        if int(j) == int(i) or ecs.species[j] != ecs.species[i]:
            continue
        # Require opposite sex when sex array present
        if hasattr(ecs, "sex") and ecs.sex.shape[0] >= ecs.capacity:
            if int(ecs.sex[int(j)]) == int(ecs.sex[int(i)]):
                continue
        # Simple willingness using attractiveness and libido
        will = 1.0
        if hasattr(ecs, "attractiveness") and hasattr(ecs, "libido"):
            will = float(ecs.attractiveness[int(j)] * ecs.libido[int(i)] * ecs.libido[int(j)])
            if will < 0.1:
                continue
        d = ecs.positions[j] - pos_i
        d2 = float(d.dot(d))
        if d2 < best_d2 and d2 <= radius * radius:
            best_d2 = d2
            best_j = int(j)
    return best_j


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
        # DNA-based offspring
        if ecs.dna is not None and ecs.gene_count > 0:
            use_sex = rng.random() < float(ecs.sexual_reproduction_prob)
            if use_sex:
                mate = _pick_mate(ecs, int(i))
                if mate is not None:
                    base_child = _crossover(ecs, ecs.dna[int(i)], ecs.dna[int(mate)], rng)
                    # Extra mating energy cost scaled by libido
                    extra = 0.0
                    if hasattr(ecs, "libido"):
                        extra = float(ecs.libido[int(i)])
                    # Attach factor via attribute if present else 0
                    factor = float(getattr(ecs, "mate_energy_extra_cost_factor", 0.0))
                    ecs.energy[i] -= float(extra * factor * parent_energy)
                else:
                    base_child = ecs.dna[int(i)].copy()
            else:
                base_child = ecs.dna[int(i)].copy()
            child_dna = _mutate_dna(ecs, base_child, rng)
            ecs.add_entity(
                (new_pos[0], new_pos[1]),
                (new_vel[0], new_vel[1]),
                offspring_energy,
                int(ecs.species[i]),
                dna=child_dna,
            )
        else:
            # Legacy trait inheritance
            parent_size = float(ecs.size[i])
            parent_strength = float(ecs.strength[i])
            parent_camouflage = float(ecs.camouflage[i])
            size_off = max(0.2, parent_size * (1.0 + (rng.random() - 0.5) * 0.1))
            strength_off = max(0.1, parent_strength * (1.0 + (rng.random() - 0.5) * 0.1))
            camo_off = float(np.clip(parent_camouflage + (rng.random() - 0.5) * 0.05, 0.0, 1.0))
            ecs.add_entity(
                (new_pos[0], new_pos[1]),
                (new_vel[0], new_vel[1]),
                offspring_energy,
                int(ecs.species[i]),
                size=size_off,
                strength=strength_off,
                camouflage=camo_off,
            )