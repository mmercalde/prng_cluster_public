# Documents set 2: the targeted proof list

Base `53f2404`, nothing beneath. s861a ran no test on this list; s865a ran the landing check and `tests/test_todo_landing_check.py` (23 passed), `tests/test_proof_select.py` (287 passed), on this set alone with made-up late files. The rule: `CLAUDE.md`, proof routine item 1. The set changes no test file, no Step 5 file and no landing path, so land_defaults does not run.

**The to-do:** `scripts/todo_landing_check.py` (script), `tests/test_todo_landing_check.py` (pytest).

**Test files that name a changed path** (`git grep -l -- <name> tests scripts '*.py'`):

| Changed path | Test files |
|---|---|
| `docs/TODO_CONSOLIDATED.md` | in code: `tests/test_proof_select.py`, `tests/test_proof_select_measured.py` (pytest). In a docstring only (as s845a read them on `e08f9ba`): `tests/test_selfplay_trend_record.py`, `tests/test_s81b_stale_chunk_off.py`, `tests/test_step3_stale_chunk_repro.py` (script), `tests/test_step6_open_items_h2_s5_a6.py`, `tests/test_b136_step5_all_families_failed.py` (pytest) |
| the Stage 4 `SESSION_RUNBOOK.md` | `tests/test_stage4_miner_launch.py` (script; reads it), `tests/test_pwc_backup_stage3.py` (script; docstring only) |
| the netconsole runbook, the two installer scripts, the five older records, item 59's note, this folder, the practice record | none |

Whether the docstring-only files run is the lead's call.

**The core list** (`docs/PROOF_CORE_LIST.md`): `tests/test_why_report_flags.py`, `tests/test_switch_check.py`, `tests/test_registry_repair.py`, `tests/test_registry_ll_register.py`, `tests/test_b39_s149_no_alias_write.py`, `tests/test_b106_finalizer_alias_guard.py`, `tests/test_b107_trial_end_flush.py`, `tests/test_step23_auto_proof.py`, `tests/test_watcher_dispatch_nollm_notify.py`, `tests/test_watcher_retries_zero_r18.py`, `tests/test_benching_switch.py`, `tests/test_r19_score_carryover.py`, `tests/test_walk_forward_gate_core.py`.

Count: 11 named files and 13 from the core list: 24. This set lands first, so the counts are those of `53f2404`.

**By hand, if `gate12_launch.sh` or the kept Stage 4 diff moved before this landing:** `patch -s --fuzz=0` of the one onto the other must give `57919d39…`, the sum in the runbook (true on `53f2404`).
