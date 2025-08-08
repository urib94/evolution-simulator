# Benchmarks

This file records performance measurements for the simulator.  Each entry should include the configuration used (entity count, duration, hardware), the ticks per second achieved and any other relevant metrics.

## Baseline (M0)

After implementing the minimal ECS and energy loop, a short simulation was run on the provided hardware (Intel i7, 32 GB RAM).  The configuration used `entity_count=1000`, `duration=5` seconds, and `dt=1/30` s.

| Metric | Value |
|-------:|:------|
| Entities | 1000 |
| Duration | 5 s |
| Ticks per second | 4624 ticks/s |
| Mean alive entities | 1000.0 |
| Mean energy | 97.48 |

The `ticks per second` is calculated as `total ticks / total wall clock time`.  A value well above 30 Hz indicates headroom for additional features to be added in later milestones.

Future benchmarks will include microbenchmarks for ECS operations, neighbour searches, ray casts and policy inference, with pass/fail gates in CI.