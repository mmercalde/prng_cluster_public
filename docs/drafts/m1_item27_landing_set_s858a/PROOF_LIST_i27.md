# M1 item 27 landing: targeted proof list (s858a, from s853a's list)

## Prior record

- Searches (s858a, on `7e81968` + the three diffs + `package_i27_land.diff`): `grep -lE 'watcher_loop|watcher_policies|test_b140_loop_staged_name|test_loop_entry_replay|test_practice_loop_item54|watcher_trigger_approval|watcher_dispatch|run_practice_loop'` over the tracked test files (the relays' two left out), compared with s853a's list.
- Labels: s853a's 66 lines ALREADY RECORDED (its list, never landed); lines 67 and 68 and the results of s858a NEW. Changes a ruling: none.
- Not searched: the BASE cache of main, VM101, SER8, the private repository.

NEW = main at the landing (items 20 part b, 26 and the join on it) plus `package_i27_land.diff`, the to-do edit and this folder.

**68 lines.** Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file.

## Must run again because of the join

Results from before the join do not count for the files that load what the join changes (`agents/watcher_loop.py`, `agents/watcher_trigger_approval.py`, `scripts/practice/run_practice_loop.py`, and the two test files it changes).

- **Run again by s858a on this tree, green:** lines 1, 2, 4, 5, 6, 7, 53, 55. `CLAUDE.md`'s gate still wants them on the landing clone.
- **Still owed:** line 3 (VM101 only), 9, 17, 19, 20, 26, 32, 33, 37, 42, 43, 44, 50, 66, and the two new lines 67 and 68.
- The other lines do not name a file that the join changes; for them the join changes nothing.

## Needed first: green before the landing

Lines 1 to 7, each alone, on NEW, in a fresh clone (not an archive tree: Lane A's G21 and `test_stage_release_k3` need git). A red here stops the landing, except the reds named as main's own.

1. `tests/test_watcher_loop_lane_a.py`, whole, G21 included.
2. `tests/test_b140_loop_staged_name.py`.
3. `tests/test_loop_entry_replay.py`, **VM101 only**. No run with this package is known to s853a or s858a. Red on main: E09 and E28. Any other red stops the landing.
4. `tests/test_practice_loop_item54.py`: 73 passed is the mark behind the join (46 before it). Needs a tree with a git HEAD, and `tests` on `PYTHONPATH` when it is run from the root; about 330 s in one piece.
5. `tests/test_retrain_histories.py`: 240 passed.
6. `tests/test_item50a_step6_same_bytes.py`: 55 passed.
7. `tests/test_stage_release_k3.py`: with `K3_BASELINE_REV=cbe9799` all 15 and the control KX0 pass; with the default baseline KX0 is red on main too.

**The gate's hook test**, `tests/test_walk_forward_gate_loop_hook.py`, wants its scratch under `/var/tmp`. Under `/tmp` or `/dev/shm` ten of its 17 go red for the place alone (`STATE_ROOT_REFUSED`).

## How the list was made

- **N** needed first (7). **P** the package's test files (5; the fifth, line 32, since s863a). **A** every test file that names a changed path. **B** `docs/PROOF_CORE_LIST.md`. **C** the test files that name the to-do list or its check. **D** three files that load `agents/watcher_loop.py` through another module and do not name it.
- Left out, not test files: `tests/fixtures/loop_replay/loop_harness.py` and `observer/sitecustomize.py` (helpers of line 3); two attack probes under `docs/drafts/`. Left out of D: `tests/test_selfplay_nn.py` (a comment only) and `tests/test_step0_switches_item6c.py` (a test's name only).
- A mark such as "[54's list]" gives that landing list's own words, from the day it was made; "CHANGED by the package" behind such a mark means that list's package. Items 54 and 59 are on main now.
- Items 26 and 20 part b bring two new test files that name a path of this set: lines 67 and 68.
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only**: `tests/test_loop_entry_replay.py` and the lines marked so.
- **Need git history** (a clone): Lane A, `tests/test_stage_release_k3.py`, `scripts/todo_landing_check.py`, and the lines whose notes say so.
- Every other line: VM101, the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most five jobs, 8 GB available at start) or SER8 (`~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs). No line needs a GPU; run with `CUDA_VISIBLE_DEVICES=`. l180a's highest use was 558 MB.

## The list

| # | Group | File | Form | Machine | Last result | Notes and known red on main |
|---|---|---|---|---|---|---|
| 1 | N,P,A | `tests/test_watcher_loop_lane_a.py` | script | 40 of 40, G21 included (s858a, behind the join, 557 MB, 108 s); before: any | 40 of 40 (l180a, final files) | **NEEDED FIRST.** CHANGED by the package; whole, G21 included (needs git: a clone, not an archive tree); MA57 finds no text, also on main (limit 14); G03 unsteady on both trees (limit 22) |
| 2 | N,P,A | `tests/test_b140_loop_staged_name.py` | pytest | 38 passed (s858a, behind the join); before: any | 38 passed (l180a, final files) | **NEEDED FIRST.** CHANGED by the package (item 17's count map); alone |
| 3 | N,P,A | `tests/test_loop_entry_replay.py` | pytest | VM101 only | red on main: E09, E28; 10 passed, 2 failed (item 17, VM101) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | **NEEDED FIRST.** CHANGED by the package; no run with it in the papers given to s853a; red on main E09, E28 (item 17, VM101: 10 passed, 2 failed); alone (timing) |
| 4 | N,P,A | `tests/test_practice_loop_item54.py` | pytest | 65 passed (s858a, behind the join, 602 MB); before: any | 46 passed (l180a, final files, 557 MB); 4 red with item 27 before l180a | **NEEDED FIRST.** CHANGED by the package (l180a); imports Lane A as `lane`; one file at a time |
| 5 | N,A | `tests/test_retrain_histories.py` | pytest | 234 passed (s858a, behind the join); before: any | 120 passed (cx-lo59, l123a; without item 27) | **NEEDED FIRST.** Item 59's; writes a `watcher_policies.json` of its own under `tmp_path`; loads `agents/watcher_dispatch.py`. Item 26 changes the switches around it: take the count of that landing |
| 6 | N,A | `tests/test_item50a_step6_same_bytes.py` | pytest | 55 passed (s858a, behind the join); before: any | 55 passed (item 50's proof record; without item 27) | **NEEDED FIRST.** Loads `agents/watcher_loop.py` (`:624`): the loop's Step 6 carries the switch |
| 7 | N,A | `tests/test_stage_release_k3.py` | script | 15 of 15 and KX0, `K3_BASELINE_REV=cbe9799` (s858a, behind the join); before: any (needs git history: a clone) | its 15 gates pass, control KX0 red, as on main (card setting's proof record, VM101; without item 27) | **NEEDED FIRST.** Names the loop in KE8 (`:1065-1088`). Run with `K3_BASELINE_REV=cbe9799` and `K3_SELFTEST_DIR` under the clone (item 6's list) |
| 8 | A | `test_phase_8_soak.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 9 | A | `tests/attack2_item7/test_io_apply.py` | pytest | any | no run found in the inputs or the model list [54's list; without item 27] | **not run by l146a** (on s819a's list of what was still to run) |
| 10 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 11 | A | `tests/ch14_wave2_mutants.py` | script | any | no run found in the inputs [without items 54 and 27] |  |
| 12 | A | `tests/s109b_watcher_fixes_mutants.py` | script (mutant runner) | any | no run found in the inputs or the model list [54's list; without item 27] |  |
| 13 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script (mutant runner) | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 14 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | any | RA [59's list; without item 54] [54's list; without item 27] |  |
| 15 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | any | `-k undo`: 1 passed, 25 deselected (cx-lr54); whole file 26 passed (l115a, round 3) [54's list; without item 27] | [54's list] needed first for item 54. CHANGED by the package (one undo line, `:238`); item 59 changes this file too (its undo step); 59's last results are with item 59, not item 54 |
| 16 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | any | RA [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] round A list: s749a, s756a: 27 passed, 1 expected failure |
| 17 | A | `tests/test_attack_s519a.py` | pytest | any | no run found in the inputs or the model list [54's list; without item 27] | **not run by l146a** (on s819a's list of what was still to run) |
| 18 | A,C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 210 passed (item 17, VM101) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | **not run by l146a** (on s819a's list of what was still to run) |
| 19 | A | `tests/test_b179_no_final_before_target.py` | pytest | any | 13 passed (l146a) |  |
| 20 | A | `tests/test_b183_ledger_header.py` | pytest | any | 16 passed, 2 failed, the same two on main (l146a) |  |
| 21 | A,B | `tests/test_benching_switch.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] Alone; needs a clone with history |
| 22 | A | `tests/test_c13_lineage_ll13.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 23 | A | `tests/test_ch14_diag_land_defaults.py` | pytest | VM101 (Optuna) | no run found in the inputs [without items 54 and 27] | land_defaults: **not run** (Step 5 and the landing path do not change) |
| 24 | A | `tests/test_ch14_diag_wave1.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 25 | A | `tests/test_ch14_diag_wave2.py` | pytest | any | RA [59's list; without item 54] [54's list; without item 27] |  |
| 26 | A | `tests/test_dataset_histories.py` | pytest | any | 60 passed (s819a, l146a) |  |
| 27 | A | `tests/test_flag_model_binding.py` | pytest | any | 60 passed (l102a, round 2) [54's list; without item 27] | [54's list] needed first for item 54 (WATCHER's preflight block changed; 60 passed (l102a)). |
| 28 | A | `tests/test_g2_grade_scope_fix.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 29 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 30 | A | `tests/test_ll8_attribution_cycle.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 31 | A | `tests/test_loop_wiring.py` | pytest | VM101 only | 10 passed (item 17, VM101) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] **VM101 only** (host-name check); round A list: OWED (brief). B119: 10 passed on VM101; fresh clone, second |
| 32 | P,D | `tests/test_practice_streams.py` | script | any | 33 of 33 in 1 s, 94 MB (s863a, the Kamrui, on 26 + join + 27); before: `--only test_opt_in_no_importer`: 1 of 1 (cx-lr54); whole file 33 passed (l115a, round 3) [54's list; without item 27] | loads `agents/watcher_loop.py` through `agents/watcher_dispatch.py:495` or `scripts/practice/run_practice_loop.py:20` [54's list] needed first for item 54. CHANGED by the package. Script form (`--only`); `PRACTICE_SELFTEST_DIR` under NEW. `test_format_and_loader` needs CuPy (l115a) |
| 33 | A,C | `tests/test_proof_select.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | **not run by l146a** (on s819a's list of what was still to run) [54's list] [59's list] Also in C |
| 34 | C | `tests/test_proof_select_measured.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 35 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] `--out <NEW>/logs/...`. Alone |
| 36 | C | `tests/test_selfplay_trend_record.py` | script | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 37 | A | `tests/test_step3_history_guard.py` | pytest | any | RA [59's list; without item 54] [54's list; without item 27] | **not run by l146a** (on s819a's list of what was still to run) |
| 38 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] `--out logs/...` (relative). Alone |
| 39 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] Alone (LightGBM) |
| 40 | A,B | `tests/test_switch_check.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] `E2E_SELFTEST_DIR` under the NEW copy |
| 41 | C | `tests/test_todo_landing_check.py` | pytest | any | 23 passed (item 41, VM101) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] Always NEW |
| 42 | A | `tests/test_walk_forward_gate_apply.py` | pytest | any | 77 passed, 1 skipped (l146a) | [54's list] [59's list] Loads `agents/watcher_dispatch.py` through the program only |
| 43 | A | `tests/test_walk_forward_gate_blind.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | **not run by l146a** (on s819a's list of what was still to run) |
| 44 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | any | 17 passed (l180a, final files, scratch on `/var/tmp`) | **Scratch under `/var/tmp`** (`U3_TEST_TMP`, the file's own default): under `/tmp` 10 of 17 red, `STATE_ROOT_REFUSED` (l180a); also refused in `/dev/shm` (l146a) |
| 45 | A | `tests/test_watcher_b109_loopback.py` | pytest | VM101 (Optuna) | 219 passed (l146a) | [54's list] needed first for item 54 (the loop and WATCHER's step path changed; 219 passed (l115a, with Optuna)). VM101 (Optuna). Two parts did not end after their last test on both trees (l102a); [59's list] round A list: s749a: 219 passed; s756a ran it in four parts, one after the other; item 45 changed it too; round A's hunks applied with offset only |
| 46 | A | `tests/test_watcher_b109_round_a.py` | pytest | any | 139 passed (l180a, final files) | [54's list] [59's list] round A list: s749a, s756a: 139 passed |
| 47 | A,B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | 35 passed (l146a) | [54's list] [59's list] Also in B |
| 48 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any | RA [59's list; without item 54] [54's list; without item 27] |  |
| 49 | D | `tests/test_watcher_followup_repairs.py` | script | any | 17/17 (l123a; with item 59) [59's list; without item 54] [54's list; without item 27] | loads `agents/watcher_loop.py` through `agents/watcher_dispatch.py:495` or `scripts/practice/run_practice_loop.py:20` [54's list] [59's list] Needs git history: a clone |
| 50 | A | `tests/test_watcher_halt_persistence.py` | pytest | any | 59 passed (s819a, l146a) | [54's list] needed first for item 54 (the loop's stop look changed; red 2 of 59 in round 3 (l115a GAP 1), 59 passed after the fix (cx-lr54)). Red 2 of 59 with round 3 (l115a GAP 1), closed; [59's list] Not on part a's list (landed after it, `8b4c015`); round A list: item 45's new file; names `gate12_launch.sh` (`:153`) and `watcher_agent` (`:157`); host needs not read |
| 51 | A,B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | 32 passed (l146a) |  |
| 52 | D | `tests/test_watcher_safety_repairs.py` | script | any | **21 passed** with the correction (cx-lo59; with item 59); 20/21 without it (l123a GAP 1) [59's list; without item 54] [54's list; without item 27] | loads `agents/watcher_loop.py` through `agents/watcher_dispatch.py:495` or `scripts/practice/run_practice_loop.py:20` [54's list] [59's list] CHANGED by the package (R3-SCAN 4 -> 7). Compare with 21/21. Needs git history: a clone. Not changed by part b |
| 53 | A | `tests/test_watcher_trigger_approval.py` | pytest | 248 passed (s858a, behind the join); before: any | 88 passed (s819a, l146a) | [54's list] [59's list] Part b's file, not changed by item 59. Compare with 232 passed; CHANGED by the package. Compare with 232 passed, not with BASE (BASE has part a's file, 88 passed in item 17's VM101 run). Files under `tmp_path`; round A list: item 25's new file; names `watcher_agent` (`:355`) |
| 54 | A | `tests/test_why_report_auto.py` | script | any | RA [59's list; without item 54] [54's list; without item 27] |  |
| 55 | A,B | `tests/test_why_report_flags.py` | pytest | 32 passed (s858a, behind the join); before: any | 32 passed (l180a, final files) | [54's list] needed first for item 54. CHANGED by the package (`LP54_HUNKS`, `_lp54_undo`). Core list. l148a R3: alone after items 54 and 59 both land; REFIT_BEHIND_59.md; item 59 changes this file too (its undo step); 59's last results are with item 59, not item 54 |
| 56 | A | `tests/test_why_report_runner.py` | pytest | any | no run found in the inputs [without items 54 and 27] |  |
| 57 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any (needs git history: a clone) | passes on the staged tree (item 41) [59's list; without item 54] [54's list; without item 27] | always NEW; the cache never stands in [54's list] Always NEW; the cache never stands in (proof routine item 2) |
| 58 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 59 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 60 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 61 | B | `tests/test_r19_score_carryover.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 62 | B | `tests/test_registry_ll_register.py` | pytest | any | red on main: `test_ll_argv_behaviour` (part a; item 41) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] [59's list] round A list: B119: red without B119 too: `test_ll_argv_behaviour`, same assertion text (run here) |
| 63 | B | `tests/test_registry_repair.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 64 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 21 passed (item 41, VM101, `8b4c015`) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] | [54's list] needed first for item 54 (`step23_endpoints.py` changed (the partial set's node names); core list). [59's list] **VM101 only** (host name); red elsewhere; round A list: B119: 21 passed on VM101; 13 red on the Kamrui (host name) |
| 65 | B | `tests/test_walk_forward_gate_core.py` | pytest | any | green (part a, SER8) [part b's list; without item 59] [59's list; without item 54] [54's list; without item 27] |  |
| 66 | A | `tests/test_item54_inputs.py` | pytest | any | 67 passed (item 6's proof record, VM101; without item 27) | imports `tests/test_practice_loop_item54.py` (`:159`), which the package changes |
| 67 | A | `tests/test_retrain_swap.py` | pytest | any | not run by s858a | new with item 26; names `watcher_policies.json` |
| 68 | A | `tests/test_chapter13_storage_errors.py` | pytest | any | not run by s858a | new with item 20 part b; names `watcher_policies.json` |

## Not run by l146a (its list, "Not run")

`tests/test_loop_entry_replay.py` (VM101 only), `tests/test_walk_forward_gate_blind.py`, `tests/test_proof_select.py`, `tests/test_attack_s519a.py`, `tests/attack2_item7/test_io_apply.py`, `tests/test_b136_step5_all_families_failed.py`, `tests/test_step3_history_guard.py`. Each is a line above, marked.

## Not run plainly

- `tests/test_preflight_cleanup_r1_fixes.py`: its fake ssh runs `rm -rf ~/.cache/hip_* /tmp/rocm_*` on the machine that runs it. Not on this list (it names no changed path); if it is run at all, only with `HOME` and `/tmp` pointed at a throwaway folder.
- The relay's two test files under `tests/`: not opened and not searched by this job; not on this list. Auto mode refuses them for agents; the owner runs them or leaves them.
- `tests/test_ll_feature_settings.py`: names no changed path; not on this list.
- `scripts/diagnostics/e2e_walk_forward_selftest.py`: names no changed path; not on this list. It leaves `data/` behind in the tree it runs in.

Nothing here measures hit rate.
