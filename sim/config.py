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