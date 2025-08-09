"""Genome mutation operators with deterministic RNG injection."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict

import numpy as np

from .genome import Genome, Gene, RegulatoryEdge, InnovationId, MutationRates


def _next_iid(genome: Genome) -> InnovationId:
    return int(genome.next_innovation_id)


def mutate(genome: Genome, rng: np.random.Generator, rates: MutationRates) -> Genome:
    """Return a mutated deep-copied genome.

    Includes edge reweighting, adding/removing edges, and duplicating a random
    module (subset around a regulatory gene) with new innovation IDs.
    """

    # Start with shallow copies of dicts (we create new objects for edited entries)
    genes: Dict[int, Gene] = dict(genome.genes)
    edges: Dict[int, RegulatoryEdge] = dict(genome.edges)
    next_id = int(genome.next_innovation_id)

    # Edge reweight
    for eid, e in list(edges.items()):
        if rng.random() < rates.edge_reweight_prob:
            new_w = float(e.weight + rng.normal(0.0, rates.weight_sigma))
            edges[eid] = replace(e, weight=new_w)

    # Add edge between two random genes
    if rng.random() < rates.add_edge_prob:
        src = rng.choice(list(genes.keys()))
        tgt = rng.choice(list(genes.keys()))
        if src != tgt:
            e = RegulatoryEdge(next_id, int(src), int(tgt), weight=float(rng.normal()), enabled=True)
            edges[next_id] = e
            next_id += 1

    # Remove a random edge
    if edges and rng.random() < rates.remove_edge_prob:
        del_id = int(rng.choice(list(edges.keys())))
        edges.pop(del_id, None)

    # Duplicate a module: pick a random gene, duplicate connected subgraph depth 1
    if genes and rng.random() < rates.duplicate_module_prob:
        pivot = int(rng.choice(list(genes.keys())))
        # Gather target genes (outgoing neighbors)
        neighbors = {e.target_gene for e in edges.values() if e.source_gene == pivot and e.enabled}
        mapping: Dict[int, int] = {}
        # Duplicate pivot and neighbors with new innovation ids
        for gid in [pivot] + list(neighbors):
            mapping[gid] = next_id
            g = genes[gid]
            genes[next_id] = replace(g, innovation_id=next_id, name=f"{g.name}_dup")
            next_id += 1
        # Duplicate edges among duplicated set
        for e in list(edges.values()):
            if e.source_gene in mapping and e.target_gene in mapping:
                new_e = RegulatoryEdge(next_id, mapping[e.source_gene], mapping[e.target_gene], weight=e.weight, enabled=e.enabled)
                edges[next_id] = new_e
                next_id += 1

    return Genome(genes=genes, edges=edges, next_innovation_id=next_id, version=genome.version)


