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
| Motor shape, continuous (user 2026-12-10) | R100 stack done (K60, gap <= 1.1%); tube layers not converged for n >= 2 | `tests/test_shape.py`; `results/shape_r100_stack_K60` (n 1, 100), `_K60_n300` (n 300, 1000, 120 nodes); `results/shape_tube_layers_K60` (layers, gap 2.6-36% for n >= 2); adiabatic only |
| Thigh link, heat-sinking (user 2026-12-10) | done (K60); elastic stress open | `tests/test_link.py`; `results/thigh_link_K60`: R100 on the thigh gives 0.44-0.46 m against 0.83 m on the slider; heat does not bind there, the lightest plate wins |

`results/r100_n16_K60`, `_K120` are from commit 3a7eb8f (old objective, 4-link masses) and are kept for history.

Next bounded task (user to choose): (a) the measured R100 two-node values and the wound coil's Kt and R, rerun both versions; (b) two-node thermal in the shape mode and more nodes for heat-limited counts; (c) heat sink on the slider side (R100 kept on the slider) instead of the thigh, or the R100 position along the thigh as a variable; (d) turn a link design into a manufacturable plate and check it by FE.
