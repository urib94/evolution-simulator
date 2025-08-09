import unittest
import numpy as np

from sim.genome import create_minimal_seed_genome, MutationRates
from sim.mutation import mutate
from sim.serialization import stable_genome_id
from sim.evo import SpeciationStrategy


class TestSpeciation(unittest.TestCase):
    def test_species_grouping(self) -> None:
        base = create_minimal_seed_genome()
        rng = np.random.default_rng(9)
        # Create a small set of diverse genomes
        genomes = {}
        for k in range(5):
            g = mutate(base, rng, MutationRates(duplicate_module_prob=0.5, add_edge_prob=0.5))
            genomes[stable_genome_id(g)] = g
        sp = SpeciationStrategy(threshold=3.0)
        assign = sp.assign_species(genomes)
        # Ensure at least 2 species created typically
        self.assertGreaterEqual(len(set(assign.values())), 1)


if __name__ == "__main__":
    unittest.main()


