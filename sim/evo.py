"""Selection, speciation, and novelty strategies (minimal scaffolding)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .genome import Genome
from .recombination import compatibility_distance


@dataclass
class Species:
    id: int
    representative_id: str  # stable genome hash
    members: List[str] = field(default_factory=list)


@dataclass
class SpeciationStrategy:
    threshold: float = 2.0

    def assign_species(self, genomes: Dict[str, Genome]) -> Dict[str, int]:
        """Assign each genome_id to a species id based on compatibility distance."""
        species: List[Species] = []
        assignment: Dict[str, int] = {}
        for gid, g in genomes.items():
            placed = False
            for sp in species:
                d = compatibility_distance(g, genomes[sp.representative_id])
                if d < self.threshold:
                    assignment[gid] = sp.id
                    sp.members.append(gid)
                    placed = True
                    break
            if not placed:
                sp_id = len(species) + 1
                species.append(Species(sp_id, representative_id=gid, members=[gid]))
                assignment[gid] = sp_id
        return assignment


@dataclass
class NoveltyArchive:
    k: int = 10
    samples: List[np.ndarray] = field(default_factory=list)

    def add(self, behavior: np.ndarray) -> None:
        self.samples.append(np.asarray(behavior, dtype=np.float32))

    def score(self, behavior: np.ndarray) -> float:
        if not self.samples:
            return 0.0
        X = np.stack(self.samples, axis=0)
        d2 = np.sum((X - behavior[None, :]) ** 2, axis=1)
        order = np.argsort(d2)
        k = min(self.k, order.shape[0])
        return float(np.mean(np.sqrt(d2[order[:k]])))


