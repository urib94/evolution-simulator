"""Recombination with innovation alignment and compatibility distance."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

import numpy as np

from .genome import Genome, Gene, RegulatoryEdge, InnovationId


def compatibility_distance(a: Genome, b: Genome, c1: float = 1.0, c2: float = 1.0, c3: float = 0.4) -> float:
    """NEAT-like compatibility distance between genomes.

    d = c1*E/N + c2*D/N + c3*W, where E=excess, D=disjoint, W=avg weight diff on matches.
    """

    a_ids = sorted(a.edges.keys())
    b_ids = sorted(b.edges.keys())
    i = j = 0
    matches = 0
    wdiff = 0.0
    disjoint = 0
    excess = 0
    max_a = a_ids[-1] if a_ids else 0
    max_b = b_ids[-1] if b_ids else 0
    while i < len(a_ids) and j < len(b_ids):
        if a_ids[i] == b_ids[j]:
            matches += 1
            wdiff += abs(a.edges[a_ids[i]].weight - b.edges[b_ids[j]].weight)
            i += 1
            j += 1
        elif a_ids[i] < b_ids[j]:
            if a_ids[i] > max_b:
                excess += 1
            else:
                disjoint += 1
            i += 1
        else:
            if b_ids[j] > max_a:
                excess += 1
            else:
                disjoint += 1
            j += 1
    # Remaining are excess
    excess += (len(a_ids) - i) + (len(b_ids) - j)
    N = max(len(a_ids), 1)
    W = (wdiff / max(matches, 1)) if matches > 0 else 0.0
    return c1 * (excess / N) + c2 * (disjoint / N) + c3 * W


def recombine(a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
    """Align by innovation IDs; take matching edges by random parent; inherit disjoint/excess from fitter randomly.

    We do not require fitness here; random parent is chosen for unmatched.
    Genes are unioned similarly. All new objects are copies; next innovation id is advanced.
    """

    genes: Dict[int, Gene] = {}
    for gid in set(list(a.genes.keys()) + list(b.genes.keys())):
        if gid in a.genes and gid in b.genes:
            parent = a if rng.random() < 0.5 else b
            g = parent.genes[gid]
            genes[gid] = replace(g)
        elif gid in a.genes:
            genes[gid] = replace(a.genes[gid])
        else:
            genes[gid] = replace(b.genes[gid])

    edges: Dict[int, RegulatoryEdge] = {}
    for eid in set(list(a.edges.keys()) + list(b.edges.keys())):
        if eid in a.edges and eid in b.edges:
            parent = a if rng.random() < 0.5 else b
            e = parent.edges[eid]
            edges[eid] = replace(e)
        elif eid in a.edges:
            edges[eid] = replace(a.edges[eid])
        else:
            edges[eid] = replace(b.edges[eid])

    next_id = max([0] + list(genes.keys()) + list(edges.keys())) + 1
    return Genome(genes=genes, edges=edges, next_innovation_id=next_id, version=max(a.version, b.version))


