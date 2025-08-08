"""Random number generation utilities.

Provides a master RNG and the ability to create substream RNGs for different
modules.  Using explicit RNG streams ensures determinism and makes it easy to
trace the origin of randomness in the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class MasterRNG:
    seed: int
    _rng: np.random.Generator = None
    _streams: Dict[str, np.random.Generator] = None

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._streams = {}

    def get_stream(self, name: str) -> np.random.Generator:
        """Return a deterministic RNG stream for the given module name."""
        if name not in self._streams:
            # Derive a new seed from the master RNG in a deterministic way
            sub_seed = self._rng.integers(0, 2**32 - 1, dtype=np.uint32).item()
            self._streams[name] = np.random.default_rng(sub_seed)
        return self._streams[name]


def create_rng(seed: int) -> np.random.Generator:
    """Convenience function to create a single RNG from a seed."""
    return np.random.default_rng(seed)