import unittest

import numpy as np

from sim.ecs import ECS
from sim.config import SimConfig
from sim.eco import step_grazing, step_grass, step_predation


class TestEco(unittest.TestCase):
    def test_grazing_increases_energy(self) -> None:
        cfg = SimConfig(
            world_width=10.0,
            world_height=10.0,
            graze_rate=0.25,
            graze_energy_per_unit=2.0,
        )
        rng = np.random.default_rng(0)
        ecs = ECS(max_entities=1, rng=rng, world_width=cfg.world_width, world_height=cfg.world_height)
        # One herbivore at center
        i = ecs.add_entity((5.0, 5.0), (0.0, 0.0), 1.0, species=0)
        grass = np.ones((4, 4), dtype=np.float32)
        # One step
        before = float(ecs.energy[i])
        step_grazing(ecs, grass, cfg, dt=1.0)
        after = float(ecs.energy[i])
        # Consumed 0.25 units -> +0.5 energy
        self.assertAlmostEqual(after - before, 0.25 * cfg.graze_energy_per_unit, places=6)

    def test_predation_removes_prey_within_radius(self) -> None:
        cfg = SimConfig(
            world_width=10.0,
            world_height=10.0,
            predation_radius=3.0,
            predation_energy_gain=10.0,
            predation_success_prob=1.0,  # base prob
            detection_camouflage_coeff=0.0,
            camouflage_effect=0.0,
        )
        rng = np.random.default_rng(1)
        ecs = ECS(max_entities=2, rng=rng, world_width=cfg.world_width, world_height=cfg.world_height)
        # Predator at (1,1) with strong strength and good vision
        p = ecs.add_entity((1.0, 1.0), (0.0, 0.0), 5.0, species=1, strength=2.0)
        # Ensure vision sufficient
        ecs.vision_radius[p] = 10.0
        # Prey nearby with no camouflage
        q = ecs.add_entity((2.0, 2.0), (0.0, 0.0), 5.0, species=0, camouflage=0.0)
        alive_before = ecs.active_indices().size
        energy_before = float(ecs.energy[p])
        step_predation(ecs, cfg, dt=1.0)
        alive_after = ecs.active_indices().size
        # One entity should be removed (prey)
        self.assertEqual(alive_before - 1, alive_after)
        # Predator energy increased
        self.assertAlmostEqual(float(ecs.energy[p]), energy_before + cfg.predation_energy_gain, places=6)


if __name__ == "__main__":
    unittest.main()



