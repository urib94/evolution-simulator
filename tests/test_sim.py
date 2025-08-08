"""Smoke test for the evolution simulator using unittest.

This test verifies that running the simulation with the same seed and
configuration produces identical aggregated logs across runs.  It also checks
that the logs contain no NaNs or Infs and that average energy remains
non‑negative.
"""

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from sim.config import SimConfig
from cli.simulate import simulate


def load_metrics(path: Path) -> pd.DataFrame:
    """Load metrics from a Parquet or CSV file into a DataFrame."""
    for name in ["metrics.parquet", "metrics.csv"]:
        f = path / name
        if f.exists():
            if f.suffix == ".parquet":
                return pd.read_parquet(f)
            return pd.read_csv(f)
    raise FileNotFoundError("No metrics file found in output dir")


class TestSimulation(unittest.TestCase):
    def test_determinism_and_no_nans(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            cfg = SimConfig(
                duration=1.0,
                dt=1.0 / 10.0,
                initial_entities=50,
                metabolism_rate=0.5,
                max_speed=2.0,
                initial_energy=10.0,
            )
            # First run
            out1 = base / "run1"
            # Use model_copy for Pydantic v2 compatibility; fall back to copy for v1
            try:
                cfg1 = cfg.model_copy()  # type: ignore[attr-defined]
            except AttributeError:
                cfg1 = cfg.copy()
            simulate(cfg1, seed=42, entity_count=cfg.initial_entities, output_dir=out1)
            # Second run
            out2 = base / "run2"
            try:
                cfg2 = cfg.model_copy()  # type: ignore[attr-defined]
            except AttributeError:
                cfg2 = cfg.copy()
            simulate(cfg2, seed=42, entity_count=cfg.initial_entities, output_dir=out2)
            # Load metrics
            m1 = load_metrics(out1)
            m2 = load_metrics(out2)
            # Ensure frames are equal
            pd.testing.assert_frame_equal(m1.reset_index(drop=True), m2.reset_index(drop=True))
            # Check for NaNs or Infs and non‑negative energies
            self.assertFalse(m1["avg_energy"].isnull().any())
            self.assertTrue(np.isfinite(m1["avg_energy"]).all())
            self.assertTrue((m1["avg_energy"] >= 0.0).all())


if __name__ == "__main__":
    unittest.main()