"""Structured logging and metadata recording.

This module provides utilities for collecting per‑tick aggregated metrics and
writing them to Parquet (via pyarrow) or CSV.  It also provides a function to
write run metadata to a SQLite database for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any
import json
import sqlite3
import time

import pandas as pd


try:
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


@dataclass
class StructuredLogger:
    """Collects aggregated metrics per tick and flushes them to disk."""

    records: List[Dict[str, Any]] = field(default_factory=list)

    def log_tick(
        self,
        tick: int,
        time_s: float,
        alive_count: int,
        avg_energy: float,
        avg_nearest: float | None = None,
    ) -> None:
        """Append a record for a simulation tick.

        Parameters
        ----------
        tick : int
            Tick index.
        time_s : float
            Simulation time in seconds.
        alive_count : int
            Number of alive entities.
        avg_energy : float
            Average energy of alive entities.
        avg_nearest : float | None
            Average nearest neighbour distance.  Optional; if None the field is omitted.
        """
        record = {
            "tick": tick,
            "time_s": time_s,
            "alive_count": alive_count,
            "avg_energy": avg_energy,
        }
        if avg_nearest is not None:
            record["avg_nearest"] = avg_nearest
        self.records.append(record)

    def flush(self, path: Path) -> None:
        """Flush the collected records to a Parquet or CSV file."""
        if not self.records:
            return
        df = pd.DataFrame(self.records)
        if HAS_PYARROW and path.suffix == ".parquet":
            table = pa.Table.from_pandas(df)
            pq.write_table(table, path)
        else:
            df.to_csv(path, index=False)


def write_metadata(path: Path, run_info: Dict[str, Any]) -> None:
    """Write run metadata to a SQLite database.

    The metadata is stored in a table named `runs` with columns: timestamp,
    seed, config_json and code_hash.  If the database does not exist it is
    created.
    """
    db_path = path / "metadata.db"
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER,
                seed INTEGER,
                config_json TEXT,
                code_hash TEXT
            )
            """
        )
        cur.execute(
            "INSERT INTO runs (timestamp, seed, config_json, code_hash) VALUES (?, ?, ?, ?)",
            (
                int(time.time()),
                run_info.get("seed"),
                json.dumps(run_info.get("config")),
                run_info.get("code_hash", "unknown"),
            ),
        )
        conn.commit()
    finally:
        conn.close()