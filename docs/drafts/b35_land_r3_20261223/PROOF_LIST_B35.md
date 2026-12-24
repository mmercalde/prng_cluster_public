# B35 landing: targeted proof list on `d1ec02e` (s652a; s657a; r3 by s679a)

Base: d1ec02ecf90452ad57f00c345e705af469f375f8

**r3 (s679a): still 91 files, 85 for the Kamrui and 6 for VM101.** `tests/test_watcher_b109_loopback.py` was to be added; it was already on
the list (row 62) and in the runner's job table, so it stands once. What is new is its reason: it is now a file the package changes, like
`tests/test_attack_s467a_b143_b144.py` (row 13). Outside `docs/`, two test files name either of them: row 13 itself and
`tests/test_b136_step5_all_families_failed.py` (row 16). Both were on the list. From `b11ce2f` to `d1ec02e` only files under `docs/` changed, none of them the
to-do file or the core list, so a BASE cache made for `b11ce2f` still stands (proof routine item 2). Below, "the new base" means `b11ce2f`, as s657a wrote it.

**The new base adds no test file to this list** (s657a). From `6a0613e` to `b11ce2f` main got the owner-notice writer: `utils/owner_notice.py`, its three
test files (`tests/test_owner_notice.py`, `tests/test_owner_notice_attack_s572a.py`, `tests/test_owner_notice_attack_s581a.py`), documents and a to-do edit.
None of the four new files imports or names one of B35's nine paths or the to-do file, they are not on `docs/PROOF_CORE_LIST.md`, and none of the 91 files
below changed. So the 91 files, forms and hosts stand as s652a wrote them.

**91 files: 85 for the Kamrui, 6 for VM101.** NEW only, one form per file. For the lead, before anything runs. Nothing here was
run as a proof. Runner: `run_b35_proof.sh`. It replaces s574a's list of 88 (base `7e99095`).

## What changed against s574a's list

Three test files name a changed path and were missing. They are added:

1. `tests/test_b150_nn_nan_fill.py` (names `agents/watcher_applied_types.py`)
2. `tests/test_b150_r2c_s481a.py` (names `agents/watcher_applied_types.py`)
3. `tests/test_step1_b123_d4_s409a_lock.py` (names `agents/watcher_agent.py`)

No file left the list, and no form changed.

## How the list was made

Rule: CLAUDE.md proof routine item 1: every test file that imports or names a changed path, every test file the package adds or
changes, and `docs/PROOF_CORE_LIST.md`. s574a's search patterns were run again over every `.py` and `.sh` file under the tree of `6a0613e` plus
the package, outside `docs/`, `logs/` and `data/` (s657a searched the names below again on `b11ce2f` plus the package: no new hit). The search reads text; a file that reads all manifests by a folder pattern without
naming one is not caught (`tests/test_ll8_attribution_cycle.py`, `tests/test_why_report_runner.py`; both only check that the manifests do not change
during their own run).

Names: `WA` watcher_agent, `MAN` scorer_meta.json, `REC` watcher_applied_record, `TYP` watcher_applied_types, `PIN` watcher_step2_pin, `SH`
run_scorer_meta_optimizer.sh, `WRF` test_why_report_flags, `B35` the two new test files, `TODO` TODO_CONSOLIDATED.
Marks: `D` starts child processes; `git` calls git; `coord` names a coordinator file.

Form: `py` = pytest, `sc` = script. For 87 files the form agrees with the B143, B150 and B166 (d4) lists on main, which were checked by collection. The other four
were checked here: `test_watcher_agent.py` (9 tests collected) and the two B35 files (run) are `py`; `tests/test_step2_launcher_c1.py` collects nothing (rc 5), so `sc`.

Groups: A 72 (names a changed code path, or is the package's own), B 13 (core list), C 6 (names only the to-do file; the owner may drop C).

## What the clone needs

- **A full clone**, not shallow and not an archive. 13 tests read commit `ffdec6d` (six in `tests/test_b35_attack_s566a.py`, seven in `tests/test_b35_step2_pin_default.py`)
  and fail with exit 128 without it. The runner refuses a clone that lacks `ffdec6d`, `7f28109` or `2eb65de`.
- `package_b35_land.diff` (r3) and the lead's to-do edit applied.
- The dataset files, copied in by the lead, for the two files marked so below. Without them those two are INCOMPLETE, not red.
- On VM101, the two loop files in a fresh clone. The runner puts them first; do not reuse a clone that ran another suite.

## Host-dependent or too big

- **VM101 only (6):** `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, `tests/test_gate12_cleantree_admission.py`, `tests/test_step2_launcher_c1.py`, `tests/test_item4_step2_reach.py`, `tests/test_step23_auto_proof.py`.
- **`tests/test_discovery_boundary.py` is not on this list.** It names none of the changed paths and is not a core file. It is VM101-only (stopped at the 4 GB limit on the
  Kamrui in the B161 proof), so if the lead adds it, it goes to VM101.
- **Nothing on the Kamrui part is known to pass 4 GB.** The highest peak read is 2,299 MB (`tests/test_step1_random_screen.py`). Peaks are from the B161 and notice-writer proofs
  on the Kamrui, 2026-12-23. "-" means no peak was read.
- The four `test_f9_*` tests in `tests/test_step2_b17_results_tree.py` ran on the Kamrui in the B150 proof (16 passed), so that file is not VM101-only. Check that its log says
  16 passed with none skipped.

A red is compared by name with the BASE cache for `b11ce2f`. That commit added code and test files, so a cache made for `aafa0c0` or `6a0613e` does not stand in for it; a red not in the cache is rerun alone in both.
The "red on main" notes come from the B143, B150 and B161 records; they are not a result on this base.

## The list

| # | Grp | File | Form | Where | Names | Marks | Arguments | Peak MB | Note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_b35_attack_s566a.py` | py | Kamrui | WA,MAN,REC,PIN,SH | D,git | - | - | 6 tests read commit `ffdec6d`: full clone |
| 2 | A | `tests/test_b35_step2_pin_default.py` | py | Kamrui | WA,MAN,REC,TYP,PIN,SH,B35 | D,git | - | - | 7 tests read commit `ffdec6d`: full clone |
| 3 | A | `tests/test_why_report_flags.py` | py | Kamrui | WA,PIN,WRF | D,git | - | 72 | reads commit `7f28109`: full clone; also core list |
| 4 | A | `tests/test_loop_entry_replay.py` | py | VM101 | WA | D,git | - | - | all 12 stop in set-up on the Kamrui; on VM101 E09 and E28 are red on main. Fresh clone |
| 5 | A | `tests/test_loop_wiring.py` | py | VM101 | WA | D,git | - | - | 5 of 10 stop in set-up on the Kamrui; 10 passed on VM101. Fresh clone |
| 6 | A | `test_watcher_agent.py` | py | Kamrui | WA | - | - | - | - |
| 7 | A | `tests/attack2_item7/test_gate_core.py` | py | Kamrui | WA | - | - | - | - |
| 8 | A | `tests/attack_s299a/test_s299a_attacks.py` | py | Kamrui | WA | D | - | - | red on main (B143 record, 7; the retargeted form is green) |
| 9 | A | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | py | Kamrui | WA | D | - | - | - |
| 10 | A | `tests/attack_s404a/test_attack_s404a.py` | py | Kamrui | WA | D,git,coord | - | - | - |
| 11 | A | `tests/attack_s433a/test_s433a_f2_attack.py` | py | Kamrui | WA | D | - | - | - |
| 12 | A | `tests/test_attack_s451a_b143_b144.py` | py | Kamrui | WA | D | - | - | - |
| 13 | A | `tests/test_attack_s467a_b143_b144.py` | py | Kamrui | WA,WRF | D,git | - | - | **changed by the package in r3**; expect 26 passed |
| 14 | A | `tests/test_attack_s478a_b143_b144.py` | py | Kamrui | WA | - | - | - | - |
| 15 | A | `tests/test_attack_s488a_b143_b144.py` | py | Kamrui | WA | - | - | - | - |
| 16 | A | `tests/test_b136_step5_all_families_failed.py` | py | Kamrui | WA,TODO | D,git | - | 547 | uses the rig of row 62; expect 210 passed |
| 17 | A | `tests/test_b150_nn_nan_fill.py` | py | Kamrui | TYP | D,git | - | 805 | **ADDED** (missing from the s574a list) |
| 18 | A | `tests/test_b150_r2c_s481a.py` | py | Kamrui | TYP | D | - | 664 | **ADDED** (missing from the s574a list) |
| 19 | A | `tests/test_b94_held_sidecar.py` | py | Kamrui | WA | D | - | 404 | - |
| 20 | A | `tests/test_c13_audit_result_g.py` | py | Kamrui | WA | D | - | 89 | `G_BASE_ROOT` = a plain copy of `2eb65de` (made by the runner) |
| 21 | A | `tests/test_f2_r1_beside_pointer.py` | py | Kamrui | WA | - | - | - | - |
| 22 | A | `tests/test_flag_model_binding.py` | py | Kamrui | WA | D,git | - | - | - |
| 23 | A | `tests/test_gate12_cleantree_admission.py` | sc | VM101 | WA | D,git | - | - | reads `~/gate12_attempt3_20260810_200824/`, not on the Kamrui |
| 24 | A | `tests/test_gate12_gpu_gate.py` | sc | Kamrui | WA | D | - | - | - |
| 25 | A | `tests/test_miner_skip_switch.py` | sc | Kamrui | WA | D,git,coord | - | 293 | - |
| 26 | A | `tests/test_owner_land.py` | sc | Kamrui | WA | D,git,coord | - | - | - |
| 27 | A | `tests/test_owner_land_cwd_guard.py` | py | Kamrui | WA | D,git,coord | - | - | - |
| 28 | A | `tests/test_preflight_cleanup_r1_fixes.py` | sc | Kamrui | WA | D,git | - | - | - |
| 29 | A | `tests/test_proof_select.py` | py | Kamrui | WA,TODO | D,git,coord | - | 54 | - |
| 30 | A | `tests/test_pwc_backup_stage3.py` | sc | Kamrui | WA | D,git | - | 146 | red on main |
| 31 | A | `tests/test_registry_diaglevel.py` | sc | Kamrui | REC,TYP | D | - | - | - |
| 32 | A | `tests/test_s172_admission_binding.py` | sc | Kamrui | WA | D,git,coord | - | - | red on main (B143 record, 9) |
| 33 | A | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | sc | Kamrui | WA | D | - | 163 | red on main |
| 34 | A | `tests/test_s172_d6_liveness_gate.py` | sc | Kamrui | WA | D,git | - | - | one check is UNAVAILABLE without `~/d6_dryrun2_riglogs_20260814` (not on the Kamrui) |
| 35 | A | `tests/test_s172_phase4_coordinator.py` | sc | Kamrui | WA | D,git,coord | - | 746 | - |
| 36 | A | `tests/test_s172_phase6_p05_dataset_authority.py` | sc | Kamrui | WA | D,git | - | 142 | reads the clone's `daily3.json`, version file and pointer: the lead copies them in |
| 37 | A | `tests/test_s172_resolved_execution_set.py` | sc | Kamrui | WA | D,coord | - | - | - |
| 38 | A | `tests/test_s172_run4_routing_patch.py` | sc | Kamrui | WA | D,git | - | 125 | red on main (25/26) |
| 39 | A | `tests/test_s172_staging_backpressure.py` | sc | Kamrui | WA | D,git,coord | - | - | - |
| 40 | A | `tests/test_s172_staging_partb.py` | sc | Kamrui | WA | coord | - | - | - |
| 41 | A | `tests/test_s295a_lock_and_trap.py` | py | Kamrui | WA | coord | - | - | - |
| 42 | A | `tests/test_s297a_run_dir.py` | py | Kamrui | SH | coord | - | - | - |
| 43 | A | `tests/test_s57f_step23_fixup.py` | py | Kamrui | SH | D,coord | - | - | - |
| 44 | A | `tests/test_seed_domain_cursor_amendment.py` | sc | Kamrui | WA | D,coord | - | 137 | red on main |
| 45 | A | `tests/test_step0_switches_item6c.py` | sc | Kamrui | WA | D,git | - | 240 | - |
| 46 | A | `tests/test_step0_trse_repair.py` | sc | Kamrui | WA | D,git | - | 233 | - |
| 47 | A | `tests/test_step1_b123_d4_s409a_lock.py` | py | Kamrui | WA | D | - | - | **ADDED** (missing from the s574a list) |
| 48 | A | `tests/test_step1_b123_published_trial_config.py` | py | Kamrui | WA | coord | - | 427 | - |
| 49 | A | `tests/test_step1_random_screen.py` | sc | Kamrui | WA | D,git | - | 2299 | - |
| 50 | A | `tests/test_step1_search_record_stage1.py` | sc | Kamrui | WA | D,coord | - | 298 | reads the clone's `daily3.json`: the lead copies the dataset files in, else 41 of 46 fail |
| 51 | A | `tests/test_step23_runtree_endpoints_build.py` | py | Kamrui | WA,SH | D,git,coord | - | - | - |
| 52 | A | `tests/test_step23_runtree_endpoints_proof.py` | py | Kamrui | SH | D,git | - | - | - |
| 53 | A | `tests/test_step2_b17_results_tree.py` | py | Kamrui | SH | D,git,coord | - | - | - |
| 54 | A | `tests/test_step2_launcher_c1.py` | sc | VM101 | SH | D,coord | - | - | needs `~/skipsw_run_thr3030`, which is not on the Kamrui: INCOMPLETE there |
| 55 | A | `tests/test_step2_recheck_inputs_s109f.py` | sc | Kamrui | WA,MAN,SH | D,git,coord | - | - | one check is UNAVAILABLE without `~/run06r1b_20261205` (not on the Kamrui) |
| 56 | A | `tests/test_step3_history_guard.py` | py | Kamrui | WA | D,git,coord | - | - | - |
| 57 | A | `tests/test_step5_old_vmap_guard.py` | py | Kamrui | WA | D,git | - | - | - |
| 58 | A | `tests/test_walk_forward_gate_apply.py` | py | Kamrui | WA,REC,TYP | D | - | - | - |
| 59 | A | `tests/test_walk_forward_gate_blind.py` | py | Kamrui | WA,REC | D,git | - | - | `WF_GATE_BLIND_ROOT` under OUT |
| 60 | A | `tests/test_walk_forward_gate_loop_hook.py` | py | Kamrui | WA,REC | D | - | 611 | - |
| 61 | A | `tests/test_watcher_applied_record.py` | py | Kamrui | WA,MAN,REC,TYP | D,git | - | 148 | - |
| 62 | A | `tests/test_watcher_b109_loopback.py` | py | Kamrui | WA | D | - | 401 | **changed by the package in r3**; expect 219 passed |
| 63 | A | `tests/test_watcher_b143_b144.py` | py | Kamrui | WA | D | - | - | - |
| 64 | A | `tests/test_watcher_b143_b144_proposal.py` | py | Kamrui | WA | D | - | - | - |
| 65 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | py | Kamrui | WA,WRF | D | - | - | - |
| 66 | A | `tests/test_watcher_followup_repairs.py` | sc | Kamrui | WA | D,git | - | - | - |
| 67 | A | `tests/test_watcher_llm_integration.py` | py | Kamrui | WA | - | - | - | - |
| 68 | A | `tests/test_watcher_loop_lane_a.py` | sc | Kamrui | WA | D,git | - | 605 | `WL_SELFTEST_DIR` under OUT |
| 69 | A | `tests/test_watcher_safety_repairs.py` | sc | Kamrui | WA | D,git | - | - | - |
| 70 | A | `tests/test_1b_step6_nn_refusal.py` | sc | Kamrui | WA | D | `--out @OUTF@/s6nn` | 650 | - |
| 71 | A | `tests/test_item4_step2_reach.py` | sc | VM101 | SH | D,git,coord | `--out @NEW@/logs/proof_b35/item4_reach` | - | runs c1 and c2 (no `--skip-c1c2`); c1 needs `~/skipsw_run_thr3030`. 78/80 on the Kamrui in the B143 and B150 proofs, `G1.step5_off_log_identical` red on main |
| 72 | A | `tests/test_why_report_auto.py` | sc | Kamrui | WA,WRF | D,git | `--out @NEW@/data/proof_b35/why_auto` | - | - |
| 73 | B | `tests/test_b106_finalizer_alias_guard.py` | py | Kamrui | - | - | - | 129 | - |
| 74 | B | `tests/test_b107_trial_end_flush.py` | py | Kamrui | - | - | - | 168 | - |
| 75 | B | `tests/test_b39_s149_no_alias_write.py` | py | Kamrui | - | D,git | - | 131 | - |
| 76 | B | `tests/test_benching_switch.py` | py | Kamrui | - | D,git | - | 119 | - |
| 77 | B | `tests/test_r19_score_carryover.py` | py | Kamrui | - | D,git | - | 99 | - |
| 78 | B | `tests/test_registry_ll_register.py` | py | Kamrui | WA | D,git | - | 69 | red on main: `test_ll_argv_behaviour` |
| 79 | B | `tests/test_registry_repair.py` | py | Kamrui | - | D,git | - | 40 | - |
| 80 | B | `tests/test_step23_auto_proof.py` | py | VM101 | WA,SH | D,git,coord | - | 612 | the rig map names VM101's host name: 13 of 21 red on the Kamrui, 21 passed on VM101 |
| 81 | B | `tests/test_switch_check.py` | py | Kamrui | WA | D,git | - | 49 | `E2E_SELFTEST_DIR` under OUT |
| 82 | B | `tests/test_walk_forward_gate_core.py` | py | Kamrui | WA | - | - | 224 | - |
| 83 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | Kamrui | WA | D | - | 54 | - |
| 84 | B | `tests/test_watcher_retries_zero_r18.py` | py | Kamrui | WA | D | - | 72 | - |
| 85 | B | `scripts/todo_landing_check.py` | sc | Kamrui | - | D,git | `--base @BASE@ --include-untracked` | 18 | - |
| 86 | C | `tests/test_proof_select_measured.py` | py | Kamrui | TODO | D,git | - | 81 | - |
| 87 | C | `tests/test_selfplay_trend_record.py` | sc | Kamrui | TODO | D,git | - | 286 | - |
| 88 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | Kamrui | TODO | D,git | - | 672 | - |
| 89 | C | `tests/test_todo_landing_check.py` | py | Kamrui | TODO | D,git | - | 152 | - |
| 90 | C | `tests/test_s81b_stale_chunk_off.py` | sc | Kamrui | TODO | D,git,coord | `--out @NEW@/logs/proof_b35/s81b` | 384 | - |
| 91 | C | `tests/test_step3_stale_chunk_repro.py` | sc | Kamrui | TODO | D,git,coord | `--out logs/proof_b35/step3_stale_chunk_repro` | 262 | - |

## Named a changed path, but not test files (15)

Helpers, fixtures and mutant runners, used by other tests or by hand: `tests/attack_s418a/s418a_writes.py`, `tests/b123_d4_lock_probe.py`, `tests/capture_run4_clean_control.py`, `tests/capture_run4_search_control.py`, `tests/fixtures/l5_fresh_process_probe.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py`, `tests/fixtures/run4_launch.sh`, `tests/fixtures/run4_pin_harness.py`, `tests/fixtures/run4_search_fixture.py`, `tests/mutate_e2e_grader.py`, `tests/run4_prelaunch_provenance_check.py`, `tests/s109b_watcher_fixes_mutants.py`, `tests/s109h_dispatch_nollm_notify_mutants.py`, `tests/why_flags_mutants.py`.
