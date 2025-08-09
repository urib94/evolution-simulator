"""Gene Regulatory Network (GRN) activation dynamics.

Implements a simple discrete-time GRN step function with leaky integrator
nodes. Inputs from environmental hooks can be injected by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Callable

import numpy as np

from .genome import Genome, RegulatoryGene, RegulatoryEdge, InnovationId


ActivationMap = Dict[InnovationId, float]


@dataclass
class GRN:
    genome: Genome

    def build_topology(self) -> tuple[List[InnovationId], np.ndarray]:
        """Return ordered node IDs and weight matrix W[i,j]=w from j->i.

        Nodes are sorted by innovation ID for determinism.
        """

        nodes = sorted([iid for iid, g in self.genome.genes.items() if isinstance(g, RegulatoryGene)])
        node_index = {iid: k for k, iid in enumerate(nodes)}
        W = np.zeros((len(nodes), len(nodes)), dtype=np.float32)
        for e in self.genome.iter_edges():
            if not e.enabled or e.source_gene not in node_index or e.target_gene not in node_index:
                continue
            i = node_index[e.target_gene]
            j = node_index[e.source_gene]
            W[i, j] = e.weight
        return nodes, W

    def step(
        self,
        state: ActivationMap,
        env_inputs: Dict[str, float],
        steps: int,
    ) -> ActivationMap:
        """Iteratively update activations with leaky tanh units.

        a_{t+1} = (1 - decay) * a_t + tanh(basal + W @ a_t + env)
        """

        nodes, W = self.build_topology()
        a = np.array([state.get(iid, 0.0) for iid in nodes], dtype=np.float32)
        basal = np.array([
            float(self.genome.genes[iid].basal_activity) for iid in nodes
        ], dtype=np.float32)
        decay = np.array([
            float(self.genome.genes[iid].decay) for iid in nodes
        ], dtype=np.float32)
        # Precompute environmental drive per node from sensor hooks
        env_drive = np.zeros_like(a)
        for k, iid in enumerate(nodes):
            g = self.genome.genes[iid]
            if isinstance(g, RegulatoryGene) and g.sensor_hook:
                env_drive[k] = float(env_inputs.get(g.sensor_hook, 0.0))
        for _ in range(max(0, int(steps))):
            z = basal + W @ a + env_drive
            a = (1.0 - decay) * a + np.tanh(z, dtype=np.float32)
        # Return as dict
        return {iid: float(a[k]) for k, iid in enumerate(nodes)}


