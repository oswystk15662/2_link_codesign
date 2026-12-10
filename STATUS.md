# Status

| Gate | State | Evidence |
|---|---|---|
| Reduced model | pass | `tests/test_model.py`: power balance for the rotary and the CAD linear leg; pin distance matches all.STEP (157.4 mm) |
| Certificate | pass | `tests/test_ocp.py`: verified push inside the bound; heat budget binds; gap ≈ 0 when voltage is slack; linear actuator certified (synthetic motor) |
| Cycle and count | pass | `tests/test_cycle.py`: slow crouch = static hold; adiabatic and two-node budgets; more jumps lower the apex |
| R100 version sweep | done | `results/ishiyama_r100_sweep_K120` (78 cases, all bounded, max gap 1.3e-3), grid check `_K60`, `ishiyama_r100_grid_K120` |
| Linear motor version | computed, not measured | self-wound tubular motor from the user's magnets: `scripts/tubular_motor.py`, `configs/linear_tube/L01..L12`; `results/linear_tube_small_n_K120` (n 1-5, gap <= 1e-3), grid check `_K60`; `results/linear_tube_K60`: n >= 10 infeasible (crouch heat) |
| Crouch on a stop | done (K60) | `--crouch-on-stop` (no crouch heat/energy, same period), `tests/test_cycle.py`; `results/r100_twonode_est_on_stop_K60`, `r100_adiabatic_on_stop_K60`, `linear_tube_on_stop_K60` |
| Two-node thermal | measured: blocked; estimated: done | R100 measurement of 2026-12-06 not yet entered. Network estimated from `MOTOR R100 ASSY.STEP` (all `assumed`): `configs/ishiyama_r100_twonode_{est,worst,best}.toml`, `results/ishiyama_r100_twonode_est_K120` (91/91, max gap 5.7e-3), grid check `_est_K60`, bounds `_worst_K60`, `_best_K60` |

`results/r100_n16_K60`, `_K120` are from commit 3a7eb8f (old objective, 4-link masses) and are kept for history.

Next bounded task: enter the measured R100 two-node values (replacing the STEP estimate) and, once a coil is wound, the measured linear motor Kt and R, rerun both versions with the same counts.
