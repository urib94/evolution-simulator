M1: Unified ecosystem logic (grass, grazing, predation)

- Added `sim/eco.py` with `init_grass`, `init_obstacles`, `step_grass`, `step_grazing`, `step_predation`, and a helper to map positions deterministically.
- Refactored `viz/gui.py` to call shared eco functions.
- Wired `cli/simulate.py` to optionally enable eco via new config flag `eco_enabled` (default: false); logs `avg_grass` when enabled.
- Extended tests in `tests/test_sim.py` with an eco-enabled determinism check and value bounds for `avg_grass`.
- Updated `README.md` to document the `eco_enabled` flag.
### Development Notes (Milestone Ledger)

Use this file to record concise notes whenever you land a meaningful change.

Template (copy for each entry):

---
Date: YYYY‑MM‑DD
Milestone: Mx — Short title
Summary: 1–3 sentences on what changed and why

Files touched:
- path/to/file1
- path/to/file2

Config changes:
- `SimConfig.field_name` (default=X): What it controls

Tests added/updated:
- `tests/test_foo.py::TestBar::test_baz`

Notes:
- Any caveats, follow‑ups, or perf observations
---

Initial entry
Date: (fill when executed)
Milestone: M1 — Unify ecosystem logic across headless and GUI
Summary: Introduced `.agent/MASTER_PROMPT.md` and scaffolding for notes/backlog to drive iterative development.

Files touched:
- `.agent/MASTER_PROMPT.md`
- `.agent/DEV_NOTES.md`
- `.agent/BACKLOG.md`

Config changes:
- None yet

Tests added/updated:
- None yet

Notes:
- Next action: create `sim/eco.py` and refactor `viz/gui.py` to call shared eco steps.


