import unittest
import numpy as np

from sim.genome import create_minimal_seed_genome, MutationRates
from sim.mutation import mutate
from sim.development import develop


class TestEmergence(unittest.TestCase):
    def test_novel_controller_path_emerges(self) -> None:
        g = create_minimal_seed_genome()
        rng = np.random.default_rng(5)
        rates = MutationRates(duplicate_module_prob=1.0, add_edge_prob=1.0, edge_reweight_prob=1.0)
        g2 = mutate(g, rng, rates)
        p = develop(g2, np.random.default_rng(1))
        # Expect at least one controller present
        self.assertGreaterEqual(len(p.controllers), 1)
        # Check that weights differ from seed-derived trivial value
        has_nonzero = any(np.any(np.abs(c.weights) > 1e-6) for c in p.controllers)
        self.assertTrue(has_nonzero)


if __name__ == "__main__":
    unittest.main()


