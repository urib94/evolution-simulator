"""Prometheus metrics endpoint utilities.

This module exposes a minimal interface to create and update gauges for the
simulation. It is optional and only imported when enabled via config.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from prometheus_client import start_http_server, Gauge


@dataclass
class Metrics:
    alive_count: Gauge
    avg_energy: Gauge
    avg_nearest: Gauge
    ticks_per_sec: Gauge


def start_metrics_server(port: int) -> Metrics:
    """Start the Prometheus HTTP server on the specified port and return gauges."""
    start_http_server(port)
    return Metrics(
        alive_count=Gauge("evo_alive_count", "Alive entity count"),
        avg_energy=Gauge("evo_avg_energy", "Average energy of alive entities"),
        avg_nearest=Gauge("evo_avg_nearest", "Average nearest neighbour distance"),
        ticks_per_sec=Gauge("evo_ticks_per_sec", "Simulation ticks per second"),
    )


