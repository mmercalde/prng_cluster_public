# B179 landing: targeted proof list on `b11ce2f` (s656a)

Base: b11ce2f. **53 lines, 52 test files. The proof was not run**: it is the lead's. Rule: CLAUDE.md proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form).
BASE results must be those of `b11ce2f`.

Changed paths: `pool_contract.py`, `tests/test_b179_no_final_before_target.py` (new), `tests/test_grading_code_gates.py`, `docs/TODO_CONSOLIDATED.md`.

## How the list was made

- **A**: `/bin/grep -rlE 'pool_contract|test_grading_code_gates|test_b179_no_final|_hold_until_target'` over `.py`, `.sh`, `.txt`, `.json` outside `docs/`. Two hits are not test files: `tests/fixtures/loop_replay/loop_harness.py` and `observer/sitecustomize.py`; the loop suites use them.
- **A2**: six attack tests that do not name `pool_contract.py` but import a test helper that does. No earlier B179 record names them. Read strictly, the rule does not ask for them; I advise keeping them (seconds each).
- **B**: `docs/PROOF_CORE_LIST.md`.
- **C**: `/bin/grep -rlE 'TODO_CONSOLIDATED|todo_landing_check' tests scripts --include=*.py`, because the to-do changes. `tests/attack_s387a/test_s387a_attacks.py` names the script in a docstring only; left out, as in earlier lists.
- `land_defaults`: not run. Step 5 and the landing path do not change.
- `scripts/proof_select.py` answers `FULL` (shared path `pool_contract.py`). The shared-path list is retired as a gate (owner 2026-12-15), so this list follows the rule.
- Counts are from `pytest --collect-only` on a tree with the landing package.

**VM101 only: `tests/test_loop_wiring.py`, `tests/test_loop_entry_replay.py`, `tests/test_step23_auto_proof.py`.**

| # | Group | File | Form | Collected | Notes |
|---|---|---|---|---|---|
| 1 | A | `tests/test_b179_no_final_before_target.py` | pytest | 13 | new; also run `--mutants` (8) |
| 2 | A | `tests/test_grading_code_gates.py` | script | — | changed. `--out <OUT>/gcg`, not under /tmp. Runs its 13 mutants too |
| 3 | A | `tests/attack_s439a/test_attack_s439a.py` | pytest | 178 |  |
| 4 | A | `tests/attack_s445a/test_attack_s445a.py` | pytest | 240 |  |
| 5 | A | `tests/attack_s450a/test_attack_s450a.py` | pytest | 50 |  |
| 6 | A | `tests/test_attack_s474a.py` | pytest | 13 |  |
| 7 | A | `tests/test_b183_ledger_header.py` | pytest | 18 | `B183_SELFTEST_DIR` under OUT |
| 8 | A | `tests/test_b183_reader_survey.py` | pytest | 14 |  |
| 9 | A | `tests/test_b189_attack_s529a.py` | pytest | 59 |  |
| 10 | A | `tests/test_c13_audit_result_g.py` | pytest | 10 | `G_BASE_ROOT` = a tree of `2eb65de`, else GA2 is red |
| 11 | A | `tests/test_grading_link.py` | pytest | 62 | red on main: G61 |
| 12 | A | `tests/test_k4_outcome_known_backfill.py` | pytest | 75 |  |
| 13 | A | `tests/test_loop_entry_replay.py` | pytest | 12 | **VM101 only**. Alone: timing-sensitive. Red on main: E09, E28 |
| 14 | A | `tests/test_loop_wiring.py` | pytest | 10 | **VM101 only** (host-name check) |
| 15 | A | `tests/test_lost_receipt_b193.py` | pytest | 14 |  |
| 16 | A | `tests/test_outcome_known_k125.py` | pytest | 11 |  |
| 17 | A | `tests/test_owner_notice_attack_s572a.py` | pytest | 19 | imports `pool_contract.py`; new on main since the attack. Short TMPDIR (60 characters at most) |
| 18 | A | `tests/test_seal_damaged_b133.py` | pytest | 56 |  |
| 19 | A | `tests/test_stage_release_k3.py` | pytest | 13 |  |
| 20 | A | `tests/test_u1_attack_s483a.py` | pytest | 29 |  |
| 21 | A | `tests/test_u1_attack_s489a.py` | pytest | 71 |  |
| 22 | A | `tests/test_u2_walk.py` | pytest | 17 |  |
| 23 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | 17 |  |
| 24 | A | `tests/test_watcher_loop_lane_a.py` | script | — | no mutants needed for the gate |
| 25 | A | `tests/test_ll6_inference_bundle.py` | script | — | names a changed test file in a comment (`:283`). `--out` under `<NEW>/data/`. Alone |
| 26 | A2 | `tests/test_attack_s490a.py` | pytest | 8 |  |
| 27 | A2 | `tests/test_attack_s495a.py` | pytest | 6 |  |
| 28 | A2 | `tests/test_attack_s503a.py` | pytest | 8 |  |
| 29 | A2 | `tests/test_attack_s514a.py` | pytest | 15 | `S514A_BASE_TREE` = a tree of `913e4e9` |
| 30 | A2 | `tests/test_attack_s519a.py` | pytest | 7 |  |
| 31 | A2 | `tests/test_attack_s534a.py` | pytest | 3 |  |
| 32 | B | `scripts/todo_landing_check.py` | script | — | `--base <base> --include-untracked`. Always NEW |
| 33 | B | `tests/test_why_report_flags.py` | pytest | 32 |  |
| 34 | B | `tests/test_switch_check.py` | pytest | 15 | `E2E_SELFTEST_DIR` under OUT |
| 35 | B | `tests/test_registry_repair.py` | pytest | 5 |  |
| 36 | B | `tests/test_registry_ll_register.py` | pytest | 9 | red on main: `test_ll_argv_behaviour` |
| 37 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | 4 |  |
| 38 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | 20 |  |
| 39 | B | `tests/test_b107_trial_end_flush.py` | pytest | 26 |  |
| 40 | B | `tests/test_step23_auto_proof.py` | pytest | 21 | **VM101 only** (host name) |
| 41 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | 35 |  |
| 42 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | 32 |  |
| 43 | B | `tests/test_benching_switch.py` | pytest | 30 | alone; needs a clone with history (count from the notice writer's list) |
| 44 | B | `tests/test_r19_score_carryover.py` | pytest | 17 |  |
| 45 | B | `tests/test_walk_forward_gate_core.py` | pytest | 28 |  |
| 46 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | 210 |  |
| 47 | C | `tests/test_proof_select.py` | pytest | 287 | also names `pool_contract.py` |
| 48 | C | `tests/test_proof_select_measured.py` | pytest | 34 |  |
| 49 | C | `tests/test_s81b_stale_chunk_off.py` | script | — | `--out <NEW>/logs/...`. Alone |
| 50 | C | `tests/test_selfplay_trend_record.py` | script | — |  |
| 51 | C | `tests/test_step3_stale_chunk_repro.py` | script | — | `--out logs/...` (relative). Alone |
| 52 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | 7 | alone (LightGBM) |
| 53 | C | `tests/test_todo_landing_check.py` | pytest | 23 | always NEW |

## Known reds, to compare with BASE

- `test_grading_link.py` G61; `test_registry_ll_register.py::test_ll_argv_behaviour`; `test_loop_entry_replay.py` E09 and E28 (`docs/drafts/b183_landing_prep_20261222/PROOF_RECORD.md`).
- Red only when the setting or machine in the notes is missing: `test_c13_audit_result_g.py` GA2, `test_attack_s514a.py` AT13, `test_step23_auto_proof.py`.

Memory: each file under the machine's limit (CLAUDE.md section 3a). Lines 1, 2 and A2 peaked at 605 MB or less here.
Nothing here measures hit rate.
