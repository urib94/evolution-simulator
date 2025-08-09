"""Genome and gene schemas for evolvable developmental system.

The genome consists of typed genes with cis-regulatory regions and a regulatory
graph (GRN). Innovation IDs are used for NEAT-like alignment. All randomness is
externalized via injected `rng`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np


InnovationId = int


@dataclass(frozen=True)
class RegulatoryEdge:
    """Directed regulatory edge in the GRN: source -> target with weight.

    Positive weight activates; negative weight represses.
    """

    innovation_id: InnovationId
    source_gene: InnovationId
    target_gene: InnovationId
    weight: float
    enabled: bool = True


@dataclass(frozen=True)
class Gene:
    """Base class for all gene types with shared fields."""

    innovation_id: InnovationId
    name: str
    # Cis-regulatory parameters controlling expressibility
    basal_activity: float
    decay: float


@dataclass(frozen=True)
class RegulatoryGene(Gene):
    """Gene that contributes a node in the GRN with optional sensor hooks."""

    sensor_hook: Optional[str] = None  # e.g., "vision", "density"


@dataclass(frozen=True)
class MorphGene(Gene):
    """Encodes contributions to morphological parameters (size, etc.)."""

    size_delta: float = 0.0
    strength_delta: float = 0.0
    camouflage_delta: float = 0.0


@dataclass(frozen=True)
class NeuralGene(Gene):
    """Encodes controller parameters for wiring sensors to effectors.

    We store a compact representation; development expands into matrices.
    """

    controller_name: str = "core"
    gain: float = 1.0


@dataclass(frozen=True)
class DevelopmentalGene(Gene):
    """Encodes trait grammar productions and CPPN-like field seeds.

    The grammar actions are produced during development. This gene provides
    seeds that affect counts and thresholds.
    """

    module_seed: int = 0
    duplication_bias: float = 0.0


@dataclass(frozen=True)
class Genome:
    """Container for genes and regulatory edges with innovation tracking."""

    genes: Dict[InnovationId, Gene]
    edges: Dict[InnovationId, RegulatoryEdge]
    next_innovation_id: InnovationId
    # User-visible version to allow forward-compatible decoding
    version: int = 1

    def get_gene(self, iid: InnovationId) -> Gene:
        return self.genes[iid]

    def iter_genes(self) -> List[Gene]:
        return list(self.genes.values())

    def iter_edges(self) -> List[RegulatoryEdge]:
        return list(self.edges.values())


@dataclass(frozen=True)
class MutationRates:
    """Configurable mutation probabilities and magnitudes per operation."""

    point_mutation_prob: float = 0.1
    edge_reweight_prob: float = 0.05
    add_edge_prob: float = 0.05
    remove_edge_prob: float = 0.02
    duplicate_module_prob: float = 0.03
    delete_gene_prob: float = 0.01
    invert_subsequence_prob: float = 0.01
    transpose_subsequence_prob: float = 0.01
    weight_sigma: float = 0.3


def create_minimal_seed_genome() -> Genome:
    """Construct a minimal viable genome with trivial phenotype potential.

    Includes one regulatory, one morph, one neural and one developmental gene
    linked weakly, enabling immediate reproduction of default-like phenotypes.
    """

    next_iid = 1
    g_reg = RegulatoryGene(next_iid, "reg0", basal_activity=0.2, decay=0.1, sensor_hook=None)
    next_iid += 1
    g_morph = MorphGene(next_iid, "morph0", basal_activity=0.2, decay=0.05, size_delta=0.0)
    next_iid += 1
    g_neur = NeuralGene(next_iid, "neur0", basal_activity=0.2, decay=0.05, controller_name="core", gain=0.5)
    next_iid += 1
    g_dev = DevelopmentalGene(next_iid, "dev0", basal_activity=0.3, decay=0.05, module_seed=1, duplication_bias=0.0)
    next_iid += 1
    # Weak edges among them
    e1 = RegulatoryEdge(next_iid, g_reg.innovation_id, g_morph.innovation_id, weight=0.2, enabled=True)
    next_iid += 1
    e2 = RegulatoryEdge(next_iid, g_reg.innovation_id, g_neur.innovation_id, weight=0.2, enabled=True)
    next_iid += 1
    genes: Dict[int, Gene] = {
        g_reg.innovation_id: g_reg,
        g_morph.innovation_id: g_morph,
        g_neur.innovation_id: g_neur,
        g_dev.innovation_id: g_dev,
    }
    edges: Dict[int, RegulatoryEdge] = {e1.innovation_id: e1, e2.innovation_id: e2}
    return Genome(genes=genes, edges=edges, next_innovation_id=next_iid)


def genome_signature(genome: Genome) -> Tuple[int, int]:
    """Return a compact signature (gene_count, edge_count) for metrics/tests."""
    return (len(genome.genes), len(genome.edges))


