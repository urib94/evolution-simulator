"""Developmental engine converting genome + RNG to a PhenotypeSpec.

Combines a simple GRN with a compositional trait grammar and a CPPN-like
parameter generator (implemented as a deterministic MLP seeded by gene ids).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .genome import Genome, RegulatoryGene, MorphGene, NeuralGene, DevelopmentalGene
from .grn import GRN
from .phenotype import (
    PhenotypeSpec,
    SensorSpec,
    EffectorSpec,
    ControllerSpec,
    MetabolismSpec,
    ReproductionSpec,
    PhysicsSpec,
    TraitGrammarProduction,
)


def _seeded_linear(in_dim: int, out_dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.6, size=(out_dim, in_dim)).astype(np.float32)
    b = rng.normal(0.0, 0.2, size=(out_dim,)).astype(np.float32)
    return W, b


def _cppn_like(inputs: np.ndarray, seed: int) -> np.ndarray:
    """A tiny deterministic MLP used as a CPPN-like field generator."""
    W1, b1 = _seeded_linear(inputs.shape[0], 8, seed * 101 + 7)
    h = np.tanh(W1 @ inputs + b1)
    W2, b2 = _seeded_linear(8, 4, seed * 313 + 3)
    y = np.tanh(W2 @ h + b2)
    return y.astype(np.float32)


@dataclass
class DevelopmentEngine:
    steps: int = 3

    def develop(self, genome: Genome, rng: np.random.Generator) -> PhenotypeSpec:
        """Deterministically map genome to phenotype spec.

        - Run GRN for a small number of steps using zero env inputs
        - Use GRN activations to modulate morphological sums
        - Use development genes to emit trait productions and neural controllers
        """

        grn = GRN(genome)
        # Initial activations zero
        state: Dict[int, float] = {}
        a = grn.step(state, env_inputs={}, steps=self.steps)
        # Aggregate morph contributions weighted by corresponding regulator activity if available
        size = 1.0
        strength = 1.0
        camouflage = 0.0
        vision = 8.0
        aggression = 0.0
        rest = 0.0
        for gene in genome.iter_genes():
            if isinstance(gene, MorphGene):
                # Modulate by mean regulator activity
                mod = 0.0
                for e in genome.iter_edges():
                    if e.target_gene == gene.innovation_id and e.enabled:
                        mod += a.get(e.source_gene, 0.0) * e.weight
                size += gene.size_delta * (1.0 + 0.5 * np.tanh(mod))
                strength += gene.strength_delta * (1.0 + 0.5 * np.tanh(mod))
                camouflage += gene.camouflage_delta * (1.0 + 0.5 * np.tanh(mod))
            if isinstance(gene, RegulatoryGene) and gene.sensor_hook == "vision":
                vision += 2.0 * np.tanh(a.get(gene.innovation_id, 0.0))
            if isinstance(gene, RegulatoryGene) and gene.sensor_hook == "aggression":
                aggression += 0.5 * (1.0 + np.tanh(a.get(gene.innovation_id, 0.0)))
        # Clamp
        size = float(np.clip(size, 0.3, 3.0))
        strength = float(np.clip(strength, 0.1, 10.0))
        camouflage = float(np.clip(camouflage, 0.0, 1.0))
        vision = float(np.clip(vision, 2.0, 40.0))
        aggression = float(np.clip(aggression, 0.0, 1.0))
        rest = float(np.clip(rest, 0.0, 1.0))

        sensors = [SensorSpec(kind="vision", scale=vision)]
        effectors = [EffectorSpec(kind="velocity", strength=1.0)]

        # Controllers from NeuralGenes via CPPN-like mapping
        controllers: list[ControllerSpec] = []
        for gene in genome.iter_genes():
            if isinstance(gene, NeuralGene):
                inp = np.array([a.get(gene.innovation_id, 0.0), gene.gain, 1.0, 0.0], dtype=np.float32)
                y = _cppn_like(inp, seed=int(gene.innovation_id))
                # Map to weights (num_effectors x num_sensors) and bias
                weights = np.zeros((len(effectors), len(sensors)), dtype=np.float32)
                weights[0, 0] = float(y[0])
                bias = np.array([float(y[1])], dtype=np.float32)
                controllers.append(
                    ControllerSpec(name=gene.controller_name, weights=weights, bias=bias)
                )

        # Trait grammar productions from DevelopmentalGenes
        productions: list[TraitGrammarProduction] = []
        for gene in genome.iter_genes():
            if isinstance(gene, DevelopmentalGene):
                # Deterministically decide module duplication count from CPPN-like output
                inp = np.array([a.get(gene.innovation_id, 0.0), gene.duplication_bias, 1.0, 0.0], dtype=np.float32)
                y = _cppn_like(inp, seed=int(gene.module_seed) + 17)
                k = 1 + int(np.floor(np.clip((y[0] + 1.0) * 0.5 * 2.0, 1.0, 3.0)))
                for _ in range(k):
                    productions.append(
                        TraitGrammarProduction(action="add_controller", params={"name": f"mod_{gene.module_seed}", "scale": float(y[2])})
                    )

        phenotype = PhenotypeSpec(
            sensors=sensors,
            controllers=controllers,
            effectors=effectors,
            metabolism=MetabolismSpec(base_rate=1.0 + 0.2 * size),
            reproduction=ReproductionSpec(sexual_probability=0.0),
            physics=PhysicsSpec(max_speed_cap=2.0 + 0.5 * size),
            trait_productions=productions,
            size=size,
            strength=strength,
            camouflage=camouflage,
            vision_radius=vision,
            aggression=aggression,
            rest_tendency=rest,
        )
        return phenotype


def develop(genome: Genome, rng: np.random.Generator) -> PhenotypeSpec:
    """Functional wrapper to create phenotype spec from genome."""
    return DevelopmentEngine().develop(genome, rng)


