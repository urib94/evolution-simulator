"""Physics integration for the evolution simulator.

This module defines functions that operate on the ECS to update positions and
velocities according to simple Newtonian rules.  In M0 the physics consists of
semi‑implicit Euler integration with speed clamping and elastic boundary
reflections.  Future milestones will add forces, collisions and more complex
dynamics.
"""

from __future__ import annotations

from .ecs import ECS
import numpy as np


def step_physics(ecs: ECS, dt: float, max_speed: float) -> None:
    """Advance the physics state by one time step.

    Parameters
    ----------
    ecs : ECS
        The entity component system containing positions and velocities.
    dt : float
        The time step in seconds.
    max_speed : float
        Maximum allowed speed for any entity.  Velocities are clamped to this
        magnitude.
    """
    # Apply simple terrain speed scaling by modifying velocities pre-integration
    # Note: Terrain data is not part of ECS; handled at server layer for now.
    ecs.update_positions(dt, max_speed)