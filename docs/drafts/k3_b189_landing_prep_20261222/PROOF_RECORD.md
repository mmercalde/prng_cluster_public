# K3 digits + B189: landing proof record (lead, 2026-12-22)

Nothing here measures hit rate.

**Package:** `package_s531a.diff` (landing prep s531a; K3 built by Codex cx-k3d, attacked by Claude s485a; B189 built by Codex cx-b189, attacked by Claude s529a). Six paths: `scripts/stage_release.py`, four test files, `docs/TODO_CONSOLIDATED.md`. Codex-built, so no Beta round (project rule). The to-do edit was refit by the lead on main after B143+B144 (`019c162` filled into rows B143 and B144).

**Proof, approved by the owner 2026-12-22 (10:50 AM block; again 11:42 AM for the order):** list `PROOF_LIST_K3_B189.md` (`be4865ab`), runner `run_k3b189_proof.sh` (`0e7573b4`), only the base line changed.

| Run | Machine | Base | NEW tree | Files | Red |
|---|---|---|---|---|---|
| 1 | VM101, ended 11:34 AM | `1cf593d` | `45ccb5f7` | 36 of 36 ended | 2: `test_registry_ll_register::test_ll_argv_behaviour`; `todo_landing_check` (C2 on rows B78, B192, C25, fixed since by B143's to-do edit) |
| 2 (after B143+B144 landed; 11 of the 36 files name paths that landing changed) | Kamrui, fresh clone, 1:30 to 1:37 PM | `64f4242` | `f1ab615599d3` | 36 of 36 ended | 2: `test_registry_ll_register` (1 failed, 8 passed); `test_step23_auto_proof` (13 failed, 8 passed) |

**Each red of run 2 alone in both trees (Kamrui, 1:39 PM):** `test_registry_ll_register`: NEW 1 failed, BASE `64f4242` 1 failed, same name. `test_step23_auto_proof`: NEW 13 failed, BASE 13 failed, same 13 names (this file is bound to VM101's host name; it was green on VM101 in run 1). `todo_landing_check` passes in run 2 and in the staging.

The five code and test files in the staging are byte-equal to the ones proved in run 2 (`k3b_paths.sha256`). Main moved from `64f4242` to `83751cb` after run 2 by one exchange commit (three files under `docs/exchange/` only); the cache rule covers it, and `todo_landing_check` was run again in the staging.

**Limits:** as stated in `READY_K3_B189.md` and `NOTES_s531a.md` (same folder). Proof folders: Kamrui `~/ppproof-k3b-20261222`, VM101 `~/tfm_worktrees/ppproof-k3b189-20261222` and the stagings `k3b189-land-20261222`, `k3b189-land2-20261222`: removed after the landing's byte check.
