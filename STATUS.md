# Status

| Gate | State | Evidence |
|---|---|---|
| Reduced model | pass | `tests/test_model.py`: power balance for the rotary and the CAD linear leg; pin distance matches all.STEP (157.4 mm) |
| Certificate | pass | `tests/test_ocp.py`: verified push inside the bound; heat budget binds; gap ≈ 0 when voltage is slack; linear actuator certified (synthetic motor) |
| Cycle and count | pass | `tests/test_cycle.py`: slow crouch = static hold; adiabatic and two-node budgets; more jumps lower the apex |
| R100 version sweep | done | `results/ishiyama_r100_sweep_K120` (78 cases, max gap 1.3e-3, 3 numerical errors in the speed-limited region), grid check `_K60`, `ishiyama_r100_grid_K120` |
| Linear motor version | blocked | motor constants not supplied (PLAN open decision 2) |
| Two-node thermal | blocked | R100 measurement of 2026-12-06 not yet entered; adiabatic copper used |

`results/r100_n16_K60`, `_K120` are from commit 3a7eb8f (old objective, 4-link masses) and are kept for history.

Next bounded task: enter the measured R100 two-node values and the linear motor constants, rerun both versions with the same counts.
