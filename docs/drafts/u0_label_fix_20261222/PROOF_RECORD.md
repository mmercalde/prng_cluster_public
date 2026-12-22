# U0-label (staged-version label function): landing proof record (lead, 2026-12-22)

Nothing here measures hit rate.

**Package:** `package_s539a.diff` (Gemini build g909a; Claude attack s526a; Beta R1 on thread X-U0-LABEL; test fix s539a, tests only; module unchanged since Beta read it, `96e9c1d0`). One new module `utils/staged_label.py`, two test files, the to-do edit (row B201). Nothing calls the module yet.

**Proof, approved by the owner 2026-12-22 11:42 AM (11:50 AM block; machine rule changed by the 1:40 PM block):** list `PROOF_LIST_U0_label.md` (`ebec61fc`), runner `run_u0label_proof.sh` (`79ed3007`), only the base line changed. VM101, fresh clone, NEW only, 2:07 to 2:17 PM, base `e891dc3`, NEW `41639b8b2a96` (the to-do edit was left out of the proof tree: it did not apply on that main, which carried merge-marker lines from the lead's slip, fixed by `8c2aabe`). 24 of 24 lines ended, 2 not zero.

| Not zero | In the proof | Alone in both trees (VM101, 2:27 PM) |
|---|---|---|
| `tests/test_registry_ll_register.py` | 1 failed, 8 passed | NEW 1 failed, BASE `e891dc3` 1 failed (the known red on main, `test_ll_argv_behaviour`) |
| `tests/test_step3_stale_chunk_repro.py` | 14/15 gates: `Z.dev_shm_prng_unchanged` ("/dev/shm/prng listing before == after") | NEW 15/15, BASE 15/15. The gate compares a host folder before and after; a Claude agent's tests (s551a) were running on VM101 during the proof. Not caused by the package |

Main moved `e891dc3` to `8c2aabe` after the proof by the to-do fix only (one file, `docs/TODO_CONSOLIDATED.md`). The to-do check was run in this staging on `8c2aabe`: todo landing check: pass against base HEAD. The module and the two test files in the staging are byte-equal to the proved tree.

**Limits:** as in `READY_U0_label.md` (same folder). Proof folder `~/tfm_worktrees/ppproof-u0-20261222` and this staging are removed after the landing's byte check.
