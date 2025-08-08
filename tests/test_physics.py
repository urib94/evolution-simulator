import unittest

import numpy as np

from sim.ecs import ECS


class TestBoundaryModes(unittest.TestCase):
    def test_reflect_boundary(self) -> None:
        rng = np.random.default_rng(0)
        ecs = ECS(max_entities=4, rng=rng, world_width=10.0, world_height=10.0, boundary_mode="reflect")
        # Place an entity close to the right boundary moving right
        idx = ecs.add_entity((9.5, 5.0), (2.0, 0.0), 10.0)
        ecs.update_positions(dt=0.5, max_speed=10.0)
        self.assertTrue(ecs.positions[idx, 0] <= 10.0)
        # Velocity x should invert
        self.assertLess(ecs.velocities[idx, 0], 0.0)

    def test_wrap_boundary(self) -> None:
        rng = np.random.default_rng(0)
        ecs = ECS(max_entities=4, rng=rng, world_width=10.0, world_height=10.0, boundary_mode="wrap")
        idx = ecs.add_entity((9.5, 5.0), (2.0, 0.0), 10.0)
        ecs.update_positions(dt=0.5, max_speed=10.0)
        # Position should wrap to left side: 9.5 + 1.0 wraps to 0.5
        self.assertAlmostEqual(float(ecs.positions[idx, 0]), 0.5, places=6)
        # Velocity unchanged in wrap mode
        self.assertGreater(ecs.velocities[idx, 0], 0.0)


if __name__ == "__main__":
    unittest.main()


