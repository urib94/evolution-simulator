"""Deterministic serialization for genomes with stable hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Dict

from .genome import Genome, Gene, RegulatoryEdge


def genome_to_dict(genome: Genome) -> Dict[str, Any]:
    """Stable, versioned dictionary suitable for JSON serialization."""
    return {
        "version": genome.version,
        "next_innovation_id": genome.next_innovation_id,
        "genes": [asdict(g) for _, g in sorted(genome.genes.items())],
        "edges": [asdict(e) for _, e in sorted(genome.edges.items())],
    }


def genome_from_dict(data: Dict[str, Any]) -> Genome:
    """Re-create Genome from a dict produced by `genome_to_dict`. Keeps types."""
    from .genome import RegulatoryGene, MorphGene, NeuralGene, DevelopmentalGene

    version = int(data.get("version", 1))
    genes_list = data["genes"]
    edges_list = data["edges"]
    genes = {}
    for gd in genes_list:
        # Infer concrete class by available fields
        if "controller_name" in gd:
            g = NeuralGene(**gd)
        elif "size_delta" in gd:
            g = MorphGene(**gd)
        elif "module_seed" in gd:
            g = DevelopmentalGene(**gd)
        else:
            g = RegulatoryGene(**gd)
        genes[g.innovation_id] = g
    edges = {}
    for ed in edges_list:
        e = RegulatoryEdge(**ed)
        edges[e.innovation_id] = e
    next_iid = int(data.get("next_innovation_id", max([0] + list(genes.keys()) + list(edges.keys())) + 1))
    return Genome(genes=genes, edges=edges, next_innovation_id=next_iid, version=version)


def genome_to_bytes(genome: Genome) -> bytes:
    return json.dumps(genome_to_dict(genome), separators=(",", ":"), sort_keys=True).encode("utf-8")


def genome_from_bytes(data: bytes) -> Genome:
    return genome_from_dict(json.loads(data.decode("utf-8")))


def stable_genome_id(genome: Genome) -> str:
    """SHA256 hash over canonical JSON serialization."""
    h = hashlib.sha256()
    h.update(genome_to_bytes(genome))
    return h.hexdigest()


