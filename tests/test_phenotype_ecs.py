import unittest
import numpy as np

from sim.ecs import ECS
from sim.genome import create_minimal_seed_genome, MutationRates
from sim.development import develop
from sim.phenotype import instantiate_entity_world
from sim.mutation import mutate


class TestPhenotypeECSIntegration(unittest.TestCase):
    def test_instantiate_sets_ecs_fields(self) -> None:
        rng = np.random.default_rng(1)
        ecs = ECS(max_entities=10, rng=rng, world_width=50.0, world_height=50.0, boundary_mode="reflect", gene_count=0)
        g = create_minimal_seed_genome()
        p = develop(g, np.random.default_rng(2))
        eid = instantiate_entity_world(ecs, p)
        self.assertTrue(ecs.alive[eid])
        self.assertGreaterEqual(ecs.max_speed_local[eid], 0.0)
        self.assertAlmostEqual(ecs.vision_radius[eid], p.vision_radius, places=5)

    def test_mutation_changes_ecs_local_caps(self) -> None:
        rng = np.random.default_rng(5)
        ecs = ECS(max_entities=10, rng=rng, world_width=50.0, world_height=50.0, boundary_mode="reflect", gene_count=0)
        base = create_minimal_seed_genome()
        mut = mutate(base, rng, MutationRates(duplicate_module_prob=1.0, add_edge_prob=1.0, edge_reweight_prob=1.0))
        p0 = develop(base, np.random.default_rng(10))
        p1 = develop(mut, np.random.default_rng(10))
        e0 = instantiate_entity_world(ecs, p0)
        e1 = instantiate_entity_world(ecs, p1)
        # Expect at least one local cap to differ (max_speed or metabolism)
        self.assertNotEqual(ecs.max_speed_local[e0], ecs.max_speed_local[e1])


if __name__ == "__main__":
    unittest.main()


