import unittest
import numpy as np

from sim.genome import create_minimal_seed_genome, genome_signature, MutationRates
from sim.development import develop
from sim.recombination import compatibility_distance, recombine
from sim.mutation import mutate
from sim.serialization import genome_to_bytes, genome_from_bytes, stable_genome_id


class TestGenomeSystem(unittest.TestCase):
    def test_serialization_roundtrip(self) -> None:
        g = create_minimal_seed_genome()
        b = genome_to_bytes(g)
        g2 = genome_from_bytes(b)
        self.assertEqual(genome_signature(g), genome_signature(g2))
        self.assertEqual(stable_genome_id(g), stable_genome_id(g2))

    def test_develop_deterministic(self) -> None:
        g = create_minimal_seed_genome()
        rng = np.random.default_rng(123)
        p1 = develop(g, rng)
        rng2 = np.random.default_rng(123)
        p2 = develop(g, rng2)
        self.assertEqual(p1.size, p2.size)
        self.assertEqual(p1.physics.max_speed_cap, p2.physics.max_speed_cap)

    def test_mutation_and_recombination_ids(self) -> None:
        g = create_minimal_seed_genome()
        rng = np.random.default_rng(7)
        rates = MutationRates(point_mutation_prob=0.0)
        g_mut = mutate(g, rng, rates)
        self.assertNotEqual(stable_genome_id(g), stable_genome_id(g_mut))
        # Recombine with itself is idempotent under determinism when rng seeded same
        rng2 = np.random.default_rng(11)
        child = recombine(g_mut, g_mut, rng2)
        self.assertGreaterEqual(len(child.genes), len(g_mut.genes))
        self.assertGreaterEqual(len(child.edges), len(g_mut.edges))


if __name__ == "__main__":
    unittest.main()


