"""World definition.

For M0 the world is a continuous 2D rectangle defined by width and height.  The
world is bounded and entities bounce elastically against the walls.  Later
milestones may introduce toroidal wrapping or spatial partitioning.
"""

from dataclasses import dataclass


@dataclass
class World:
    width: float
    height: float

    def bounds(self) -> tuple[float, float]:
        return self.width, self.height