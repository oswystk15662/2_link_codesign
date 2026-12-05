# Working rules (carried over from 4_link_codesign, 2026-12-06)

- Read `PLAN.md` (question, model, open decisions) and the top of `STATUS.md` before any change. Work only the next bounded task in `STATUS.md`.
- Environment: `uv run --locked ...` from the repository root.
- Provenance: SI internally. Every numeric config input is `{value, source}` with source `user | catalog | measured | derived | assumed`; `assumed` carries a bound and a reason. Do not mix the two R100 data variants (product page vs 2023 catalogue); configs here use the product-page lumped variant.
- Never invent a measured value. A missing input stays missing and the run says so.
- Large-test gate: before any sweep or search, each element test must pass with a captured log, and a reviewer who did not write the change (a fresh Claude session given only the diff, tests and logs) must approve. Sweeps show a progress bar with count, percent, elapsed and remaining time.
- Synthetic or assumed-input runs prove software, not a design. A certificate holds for the discretised problem of one config; report the grid check with it.
- `STATUS.md` is the only status file; keep it short. Requirement or scope changes go into `PLAN.md` with date and source.
- Commit each meaningful unit with the check command and its result in the body.
- 日本語の「全」と英単語「suite」を連結した呼び方は使わない。「全テスト」と書く。
