"""Lifecycle management for entities.

This module implements basic metabolic energy consumption.  Entities lose
energy at a constant rate per tick.  When energy reaches zero they are
removed from the ECS.
"""

from __future__ import annotations

from .ecs import ECS


def step_lifecycle(ecs: ECS, dt: float, metabolism_rate: float) -> None:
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
    ecs.update_energy(dt, metabolism_rate)