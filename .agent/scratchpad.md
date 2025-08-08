# Scratchpad

Use this document to jot down design ideas, profiling notes and open questions.  This file is not intended to be polished; it's a working area for the development agent.

## Notes

- Initial design chooses a structure‑of‑arrays ECS with contiguous NumPy arrays.  Resizing will be handled by doubling the capacity when full.
- For M0, the world is bounded (0,0)–(width,height) with elastic boundary reflections.  A toroidal world will be considered later.
- Energy metabolism subtracts a constant rate per tick.  More sophisticated scaling (mass, speed) will be added later.
- Logging aggregates alive count and average energy to reduce log volume.

## Open Questions

- What is the optimal grid size for spatial partitioning?  This will affect neighbour queries and ray casting performance.
- How to structure mutation and recombination in a vectorised manner?  Likely via broadcasting and JIT compilation.
- How to integrate a small neural policy efficiently?  Could use batch inference with PyTorch.
