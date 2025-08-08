"""Core simulation package for the evolution simulator.

This package exposes the public API for the simulator core.  At this stage the API
is minimal; future milestones will add additional submodules.
"""

from .ecs import ECS  # noqa: F401
from .config import SimConfig  # noqa: F401