"""Simulation configuration management using Pydantic.

Configurations can be loaded from YAML/JSON files or constructed programmatically.
All fields have sensible defaults for the M0 milestone.  Future milestones
will extend this model with parameters for sensors, genetics, reproduction, etc.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class SimConfig(BaseModel):
    # Time step in seconds
    dt: float = Field(1.0 / 30.0, description="Fixed simulation time step [s]")
    # Dimensions of the world
    world_width: float = Field(100.0, description="Width of the world [units]")
    world_height: float = Field(100.0, description="Height of the world [units]")
    # Initial number of entities
    initial_entities: int = Field(1000, description="Number of entities at simulation start")
    # Initial energy per entity
    initial_energy: float = Field(100.0, description="Initial energy per entity")
    # Energy consumed per second
    metabolism_rate: float = Field(1.0, description="Energy consumed per second")
    # Maximum speed [units/s]
    max_speed: float = Field(5.0, description="Maximum speed per entity")
    # Simulation duration [s]
    duration: float = Field(10.0, description="Total simulation duration [s]")
    # Reproduction settings
    reproduction_energy_threshold: float = Field(200.0, description="Energy threshold above which an entity reproduces")
    reproduction_cost_fraction: float = Field(0.5, description="Fraction of parent's energy given to offspring during reproduction")
    # Boundary behavior: 'reflect' or 'wrap'
    boundary_mode: str = Field("reflect", description="Boundary behavior: 'reflect' or 'wrap'")
    # Optional Prometheus metrics port (None disables)
    metrics_port: Optional[int] = Field(None, description="Prometheus metrics port; None disables metrics server")
    # Ecosystem parameters (used by GUI; headless sim keeps defaults to preserve tests)
    eco_enabled: bool = Field(False, description="Enable ecosystem interactions (grass, grazing, predation) in headless sim")
    predator_fraction: float = Field(0.2, description="Fraction of initial entities that are predators [0..1]")
    grass_grid_size: int = Field(64, description="Grass field resolution (grid is square)")
    grass_regrowth_rate: float = Field(0.5, description="Grass regrowth per second (units towards 1.0)")
    graze_rate: float = Field(5.0, description="Max grass units consumed per second per herbivore")
    graze_energy_per_unit: float = Field(1.0, description="Energy gained per unit of grass consumed")
    predation_radius: float = Field(2.0, description="Predation interaction radius [world units]")
    predation_energy_gain: float = Field(50.0, description="Energy gained by predator per successful hunt")
    predation_success_prob: float = Field(0.5, description="Base probability of successful hunt when within radius")
    # Hunger and behavior modifiers
    hunger_energy_threshold: float = Field(30.0, description="Energy below which an entity is considered hungry")
    predator_non_hungry_hunt_prob_base: float = Field(
        0.2, description="Base probability a non-hungry predator will choose to hunt; scaled by aggression"
    )
    # Movement energy cost per unit speed (energy/sec per (unit/s))
    movement_cost_coeff: float = Field(0.05, description="Energy cost coefficient per unit speed")
    # DNA / genetics
    gene_count: int = Field(8, description="Number of genes per entity")
    # Priors for initialisation (length == gene_count). Defaults are sensible ranges.
    gene_means: list[float] = Field(
        default_factory=lambda: [
            1.0,   # g0: size base
            5.0,   # g1: speed base
            1.0,   # g2: strength base
            0.2,   # g3: camouflage base
            1.0,   # g4: metabolism base
            12.0,  # g5: vision radius base
            0.5,   # g6: aggression
            0.0,   # g7: spare / behavior weight seed
        ],
        description="Per-gene mean values for initial DNA sampling",
    )
    gene_stds: list[float] = Field(
        default_factory=lambda: [
            0.2,  # size
            1.5,  # speed
            0.4,  # strength
            0.15, # camouflage
            0.2,  # metabolism
            4.0,  # vision
            0.2,  # aggression
            0.1,  # spare
        ],
        description="Per-gene std deviations for initial DNA sampling",
    )
    gene_mins: list[float] = Field(
        default_factory=lambda: [
            0.2,   # min size
            0.5,   # min speed
            0.1,   # min strength
            0.0,   # min camouflage
            0.2,   # min metabolism
            2.0,   # min vision
            0.0,   # min aggression
            -1.0,  # spare
        ],
        description="Per-gene lower bounds",
    )
    gene_maxs: list[float] = Field(
        default_factory=lambda: [
            3.0,   # max size
            12.0,  # max speed
            10.0,  # max strength
            1.0,   # max camouflage
            5.0,   # max metabolism
            40.0,  # max vision
            1.0,   # max aggression
            1.0,   # spare
        ],
        description="Per-gene upper bounds",
    )
    # DNA mutation parameters (per-gene Gaussian sigma)
    gene_mutation_sigma: list[float] = Field(
        default_factory=lambda: [
            0.03,  # size
            0.4,   # speed
            0.2,   # strength
            0.05,  # camouflage
            0.05,  # metabolism
            1.0,   # vision
            0.05,  # aggression
            0.05,  # spare
        ],
        description="Per-gene mutation standard deviation",
    )
    sexual_reproduction_prob: float = Field(0.0, description="Probability an eligible reproduction event is sexual")
    crossover_type: str = Field("one_point", description="'one_point' or 'uniform' crossover for sexual reproduction")
    # Expression trade-offs
    size_to_strength: float = Field(0.4, description="Contribution of size to expressed strength")
    size_to_metabolism: float = Field(0.3, description="Contribution of size to metabolism cost")
    speed_to_metabolism: float = Field(0.15, description="Contribution of speed to metabolism cost")
    # Detection/vision factors
    detection_camouflage_coeff: float = Field(0.7, description="How strongly camouflage reduces detection probability [0..1]")
    # Traits (size, strength, camouflage)
    size_mean: float = Field(1.0, description="Mean entity size (affects render size and protection)")
    size_std: float = Field(0.2, description="Std dev for initial size")
    strength_mean: float = Field(1.0, description="Mean entity strength (combat effectiveness)")
    strength_std: float = Field(0.4, description="Std dev for initial strength")
    camouflage_mean: float = Field(0.2, description="Mean camouflage level for herbivores [0..1]")
    camouflage_std: float = Field(0.15, description="Std dev for initial camouflage")
    # Mutation rates (fractional) applied on reproduction
    mutation_rate_size: float = Field(0.05, description="Relative mutation rate for size per reproduction")
    mutation_rate_strength: float = Field(0.05, description="Relative mutation rate for strength per reproduction")
    mutation_rate_camouflage: float = Field(0.05, description="Relative mutation rate for camouflage per reproduction")
    # Predation modifiers
    predator_dominance_margin: float = Field(0.5, description="Strength margin required for predator-vs-predator dominance kill")
    camouflage_effect: float = Field(0.7, description="How much camouflage reduces predation success [0..1]")
    # Obstacles
    obstacle_grid_size: int = Field(64, description="Obstacle grid resolution (square)")
    obstacle_density: float = Field(0.05, description="Fraction of grid cells that are obstacles [0..0.5]")
    # Static world objects
    num_trees: int = Field(40, description="Number of trees to place in the world")
    num_rocks: int = Field(25, description="Number of rocks to place in the world")
    tree_min_radius: float = Field(0.8, description="Minimum tree canopy radius [world units]")
    tree_max_radius: float = Field(2.5, description="Maximum tree canopy radius [world units]")
    rock_min_radius: float = Field(0.6, description="Minimum rock radius [world units]")
    rock_max_radius: float = Field(1.8, description="Maximum rock radius [world units]")
    # Terrain affecting speed and vision
    terrain_grid_size: int = Field(64, description="Terrain grid resolution (square)")
    terrain_min_speed_scale: float = Field(0.6, description="Minimum speed scale due to terrain")
    terrain_max_speed_scale: float = Field(1.2, description="Maximum speed scale due to terrain")
    terrain_min_vision_scale: float = Field(0.7, description="Minimum vision scale due to terrain")
    terrain_max_vision_scale: float = Field(1.1, description="Maximum vision scale due to terrain")
    # Mating parameters
    mate_radius: float = Field(5.0, description="Search radius for selecting a mate")
    mate_energy_extra_cost_factor: float = Field(0.1, description="Extra energy fraction spent on mating effort scaled by libido")
    # Rest and efficiency linkage
    rest_activity_scale_coeff: float = Field(
        0.5,
        description="Scale for reducing activity (movement drive) as rest_fraction increases [0..1]",
    )
    rest_metabolism_reduction_coeff: float = Field(
        0.4,
        description="How strongly resting tendency reduces metabolism (higher rest -> lower metabolism)",
    )
    # Youth period effects
    youth_duration: float = Field(0.0, description="Duration [s] of juvenile period with reduced stats; 0 disables")
    youth_speed_scale: float = Field(0.6, description="Speed multiplier during youth [0..1]")
    youth_strength_scale: float = Field(0.6, description="Strength multiplier during youth [0..1]")
    # Evolvable genome/GRN system toggle
    enable_genome_system: bool = Field(False, description="Enable new genome/GRN developmental system")
    # Mutation configuration (subset; advanced per-operator in sim.genome.MutationRates)
    mutation_point_prob: float = Field(0.1, description="Point mutation probability (placeholder for advanced system)")
    mutation_duplicate_module_prob: float = Field(0.03, description="Probability of duplicating a regulatory module")
    mutation_add_edge_prob: float = Field(0.05, description="Probability of adding a regulatory edge")
    mutation_remove_edge_prob: float = Field(0.02, description="Probability of removing a regulatory edge")
    mutation_edge_sigma: float = Field(0.3, description="Stddev for regulatory edge weight reweighting")

    class Config:
        arbitrary_types_allowed = True


def load_config(path: Optional[str]) -> SimConfig:
    """Load configuration from a YAML or JSON file.

    If `path` is `None` the default configuration is returned.
    """
    if path is None:
        return SimConfig()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return SimConfig.parse_obj(data or {})