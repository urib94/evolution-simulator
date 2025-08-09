"""Phenotype specification and ECS instantiation bridge.

Defines typed dataclasses for component recipes and a `PhenotypeSpec` that
summarizes the complete phenotype produced by development. Also provides a
deterministic bridge to instantiate a phenotype into the existing ECS arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - for type hints only
    from .ecs import ECS  # noqa: F401


@dataclass(frozen=True)
class SensorSpec:
    """Declarative specification of a sensor instance.

    The minimal set includes a name and strength/scale. Concrete sensors
    are interpreted by systems; here we primarily use `vision` for tests.
    """

    kind: str  # e.g., "vision", "proximity", "chemotaxis"
    scale: float


@dataclass(frozen=True)
class EffectorSpec:
    """Declarative specification of an effector.

    For M1 we support a velocity drive effector affecting per-entity
    max speed via local cap.
    """

    kind: str  # e.g., "velocity", "bite", "graze"
    strength: float


@dataclass(frozen=True)
class ControllerSpec:
    """Simple controller node with affine transform from sensors to effectors.

    The wiring is represented by a weight matrix mapping sensor outputs to
    effector activations. This enables emergence of new paths when development
    creates new controller instances or rewires edges.
    """

    name: str
    weights: np.ndarray  # shape (num_effectors, num_sensors)
    bias: np.ndarray  # shape (num_effectors,)


@dataclass(frozen=True)
class MetabolismSpec:
    base_rate: float


@dataclass(frozen=True)
class ReproductionSpec:
    sexual_probability: float


@dataclass(frozen=True)
class PhysicsSpec:
    max_speed_cap: float


@dataclass(frozen=True)
class TraitGrammarProduction:
    """Atomic production in the trait grammar.

    Productions compose into `PhenotypeSpec`. This structured form avoids
    string parsing while remaining compositional for evolution.
    """

    action: str  # e.g., "add_sensor", "add_controller", "add_effector", "set_param"
    params: Dict[str, float | int | str]


@dataclass(frozen=True)
class PhenotypeSpec:
    """Complete phenotype recipe produced by development.

    Fields map to ECS arrays deterministically in `instantiate_entity`.
    """

    sensors: List[SensorSpec] = field(default_factory=list)
    controllers: List[ControllerSpec] = field(default_factory=list)
    effectors: List[EffectorSpec] = field(default_factory=list)
    metabolism: MetabolismSpec = field(default_factory=lambda: MetabolismSpec(base_rate=1.0))
    reproduction: ReproductionSpec = field(default_factory=lambda: ReproductionSpec(sexual_probability=0.0))
    physics: PhysicsSpec = field(default_factory=lambda: PhysicsSpec(max_speed_cap=0.0))
    trait_productions: List[TraitGrammarProduction] = field(default_factory=list)
    # Scalar phenotype parameters commonly used by ECS
    size: float = 1.0
    strength: float = 1.0
    camouflage: float = 0.0
    vision_radius: float = 10.0
    aggression: float = 0.0
    rest_tendency: float = 0.0


def instantiate_entity(
    ecs: "ECS",
    phenotype: PhenotypeSpec,
    rng: np.random.Generator,
    pos: Tuple[float, float],
    vel: Tuple[float, float],
    energy: float,
    species: int = 0,
) -> int:
    """Instantiate a phenotype into the ECS and return the entity id.

    This function bridges the phenotype recipe to the existing ECS arrays.
    It uses only deterministic operations and respects per-entity local caps.
    """

    # Defer import to avoid circular dep at module import time
    from .ecs import ECS  # noqa: WPS433

    assert isinstance(ecs, ECS)

    # Map physics and core traits
    idx = ecs.add_entity(
        pos,
        vel,
        energy,
        species=species,
    )
    # Assign phenotype-derived locals
    # Size/strength/camouflage
    ecs.size[idx] = float(phenotype.size)
    ecs.strength[idx] = float(phenotype.strength)
    ecs.camouflage[idx] = float(np.clip(phenotype.camouflage, 0.0, 1.0))
    # Per-entity caps/params
    if hasattr(ecs, "max_speed_local"):
        if phenotype.physics.max_speed_cap > 0.0:
            ecs.max_speed_local[idx] = float(phenotype.physics.max_speed_cap)
    if hasattr(ecs, "metabolism_local"):
        ecs.metabolism_local[idx] = float(max(0.0, phenotype.metabolism.base_rate))
    if hasattr(ecs, "vision_radius"):
        ecs.vision_radius[idx] = float(max(0.0, phenotype.vision_radius))
    if hasattr(ecs, "aggression"):
        ecs.aggression[idx] = float(np.clip(phenotype.aggression, 0.0, 1.0))
    if hasattr(ecs, "rest_tendency"):
        ecs.rest_tendency[idx] = float(np.clip(phenotype.rest_tendency, 0.0, 1.0))

    return int(idx)


def instantiate_entity_simple(ecs: "ECS", phenotype: PhenotypeSpec, rng: np.random.Generator) -> int:
    """Convenience wrapper matching the requested API signature.

    Spawns at a random position and velocity with default energy taken from
    the global average of existing alive entities (or 10.0 if none).
    """
    from .ecs import ECS  # noqa: WPS433

    assert isinstance(ecs, ECS)
    alive = ecs.active_indices()
    if alive.size > 0:
        energy = float(np.mean(ecs.energy[alive]))
    else:
        energy = 10.0
    # Random position and small velocity
    x = float(rng.random() * ecs.world_width)
    y = float(rng.random() * ecs.world_height)
    ang = float(rng.random() * 2.0 * np.pi)
    spd = float(rng.random() * 0.25)
    vx = float(np.cos(ang) * spd)
    vy = float(np.sin(ang) * spd)
    return instantiate_entity(ecs, phenotype, rng, (x, y), (vx, vy), energy)


def instantiate_entity_world(world: "ECS", phenotype_spec: PhenotypeSpec) -> int:
    """Instantiate using the ECS' own RNG for determinism.

    Matches the required simplified API: instantiate_entity(world, phenotype_spec) -> entity_id.
    """
    rng = world.rng
    return instantiate_entity_simple(world, phenotype_spec, rng)


