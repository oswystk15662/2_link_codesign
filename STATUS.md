# Status

| Gate | State | Evidence |
|---|---|---|
| Reduced model | pass | `tests/test_model.py`: rail and link lengths, power balance d(T+V)/dt = τ ṡ to 1e-4 |
| Certificate | pass | `tests/test_ocp.py`: gap brackets an exactly verified push for 3 objectives; gap ≈ 0 when voltage is slack; infeasible body reported |
| Thermal count | software pass, inputs missing | `tests/test_thermal.py` closed-form single-node check. R100 two-node values not yet measured |
| Single design R100 N=16 | done | `results/r100_n16_K60`, `results/r100_n16_K120` (grid change ≤ 0.1%) |
| Design sweep | not started | needs the large-test gate (AGENTS.md) |

Next bounded task: enter the measured R100 two-node values into `[thermal]`, rerun N=16, then a sweep over N (gate first).
Open blockers: PLAN.md open decisions 1–3.
