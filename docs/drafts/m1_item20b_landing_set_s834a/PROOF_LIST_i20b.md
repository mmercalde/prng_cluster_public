# M1 item 20 part b landing: targeted proof list (s834a)

## Prior record

- Searches (s834a, on a `git archive e08f9ba` tree with items 6, 59, 47 and 27 and then this package applied; the relay's two test files left out by name, not opened): `grep -rlE 'chapter_13_(diagnostics|orchestrator|triggers)|test_chapter13_(previous_result|storage_errors)'` over all `.py` files; `grep -rlwE` for the names of 19 changed or neighbouring functions and classes; `grep -rlE 'TODO_CONSOLIDATED|todo_landing_check'`; `docs/PROOF_CORE_LIST.md`.
- Labels: last results ALREADY RECORDED (`records/`, the proof records of items 20 and 54, the lists of items 54 and 27); the list NEW. Changes a ruling: none.
- Not searched: the BASE cache of main (not given), the hosts, the private repository.

Base: `e08f9ba`; if items 6, 59, 47 and 27 land first, main as it then is. NEW = that plus `package_i20b_land.diff`, the to-do edit and this folder. **62 lines.** s834a ran none of them.

## Needed first: green before the landing

Lines 1 to 4, each alone, in a clone with history, not an archive tree. A red there stops the landing and is not compared away against BASE. They also are the first run of this package together with item 59, if that is on main.

**`tests/test_b161_sealed_write_back.py`: 18 of its 52 cases are not run.** Fourteen run Step 6: `test_g1_seal_bound`, `test_g2_seal_disagree`, `test_g3_seal_no_step2`, `test_g4_seal_intersection`, `test_g5_seal_config_cases` (7 cases), `test_g5_config_not_an_object_is_refused_as_today`, `test_g6_one_config_read`, `test_g7_one_sidecar_read`. Four run Step 1's publication route: `test_g24_w6_run_id`, `test_g15_cumulative_chain`, `test_g26_no_credit_to_another_studys_trial` (2 cases). I matched these names to s831a's count of 18 by reading the file; its READY gives the count only. To leave them out:

`-k "not test_g1_ and not test_g2_ and not test_g3_ and not test_g4_ and not test_g5_ and not test_g6_ and not test_g7_ and not test_g15_ and not test_g24_ and not test_g26_"`

## How the list was made

- **N** needed first (4), **P** the package's own test files (2). **A** every other test file that names a changed path (29). **D** files that reach Chapter 13 only through a WATCHER module (6). **B** the core list (14). **C** files that name the to-do list (9).
- The search by function name added no line: `test_attack_s467a_b143_b144`, `test_watcher_b109_loopback`, `test_watcher_rig_power_m47`, `test_why_report_flags` and `test_watcher_safety_repairs` only name WATCHER's own `run_daemon`. The last two are on the list for other reasons.
- By text, no string that a test file takes from the three programs has vanished from them, on either base. So planted faults written as plain strings still find their text; whether they are caught is for the run.
- Left out, not test files: the helpers under `tests/fixtures/loop_replay/`, and old copies and probes under `docs/drafts/`.
- One form per file. Not checked with `--collect-only`. "Any" means VM101, the Kamrui or SER8 under the limits of `CLAUDE.md` section 3a. No line needs a GPU. `land_defaults` is not run: neither Step 5 nor the landing path changes.

## The list

| # | Group | File | Form | Machine | Last result | Notes and known red on main |
|---|---|---|---|---|---|---|
| 1 | N,P | `tests/test_chapter13_storage_errors.py` | pytest | any | 180 passed (s831a; s832a: 161 s, 81 MB) | **NEEDED FIRST.** NEW, the package's; never run behind item 59 |
| 2 | N,P | `tests/test_chapter13_previous_result.py` | pytest | any | 89 passed (s831a; s832a: 35 s, 61 MB) | **NEEDED FIRST.** CHANGED by the package (one wait, one stand-in stop file); never run behind item 59 |
| 3 | N,A | `tests/test_outcome_known_k125.py` | pytest | any, a clone | 10 of 11 (s831a) | **NEEDED FIRST.** KB2 calls `git show d1dfa3f:chapter_13_orchestrator.py`; red in an archive tree, on plain `e08f9ba` too; must be green in a clone |
| 4 | N,A | `tests/test_b161_sealed_write_back.py` | pytest | any, a clone | 32 of 34 (s831a) | **NEEDED FIRST.** g8 and g9 call `git show 7e99095:chapter_13_orchestrator.py`; red in an archive tree, on plain `e08f9ba` too; must be green in a clone. 18 cases not run, below |
| 5 | A | `test_phase_8_soak.py` | pytest | any | not named by itself in item 20's record | repository root |
| 6 | A | `test_task_8_4.py` | script | any | not named by itself in item 20's record | repository root; no `def test_`; writes in a temporary folder of its own |
| 7 | A | `tests/attack_s386a/test_attack_s386a_b160.py` | pytest | any | 5 passed, 1 skipped (s831a) |  |
| 8 | A | `tests/attack_s388a/test_attack_s388a_b160.py` | pytest | any | 10 passed (s831a) |  |
| 9 | A | `tests/test_b160_step1_run_identity.py` | pytest | any | 20 passed (s831a) |  |
| 10 | A | `tests/test_b179_no_final_before_target.py` | pytest | any | item 27's list (s828a): 13 passed (l146a) |  |
| 11 | A | `tests/test_c13_audit_result_g.py` | pytest | any | 10 of 10 with a tree of `2eb65de` (s831a) | `G_BASE_ROOT` = that tree, else GA2 is red |
| 12 | A | `tests/test_e2e_vote_ll5.py` | script | any | green in item 20's SER8 run (2026-12-24, part a; without part b) | `--out-root` under NEW |
| 13 | A | `tests/test_grading_code_gates.py` | script | any | green in item 20's SER8 run (2026-12-24, part a; without part b) | needs `--out` |
| 14 | A | `tests/test_grading_link.py` | pytest | VM101 | 61 passed, 1 failed (item 20, VM101) | red on main: G61 (Step 5's sidecar), same words |
| 15 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | VM101, alone, a clone | 7 of 7 gates, 41 of 41 mutants (item 20, VM101) | needs `--out`; compares Chapter 13's output with commit `75dc413` |
| 16 | A | `tests/test_ll6_inference_bundle.py` | script | VM101, a clone | 16 of 16 gates, 17 of 17 mutants (item 20, VM101) | needs `--out` |
| 17 | A | `tests/test_ll7_signed_attribution.py` | script | any, a clone | green in item 20's SER8 run (2026-12-24, part a; without part b) | needs `--out` |
| 18 | A | `tests/test_loop_entry_replay.py` | pytest | VM101 only, alone | 10 passed, 2 failed (items 20 and 54, VM101) | red on main: E09, E28; item 27 changes this file |
| 19 | A | `tests/test_loop_wiring.py` | pytest | VM101 only | 10 passed (items 20 and 54, VM101) | checks the host name |
| 20 | A | `tests/test_practice_loop_item54.py` | pytest | VM101 | 46 passed (item 54, VM101) | `tests/` on the path; one file at a time |
| 21 | A | `tests/test_practice_streams.py` | script | any | 33 passed (l115a) | `PRACTICE_SELFTEST_DIR` under NEW; one test needs CuPy |
| 22 | A | `tests/test_retrain_histories.py` | pytest | any | no result in the inputs | item 59's new file: only if item 59 is on main |
| 23 | A | `tests/test_s172_run4_routing_patch.py` | script | any | 25 of 26 (item 54, SER8) | red on main, same text; names Chapter 13 in a comment only; holds the path of the real `daily3.json` (`:221`, `:225`) |
| 24 | A | `tests/test_seal_damaged_b133.py` | pytest | any | green in item 20's SER8 run (2026-12-24, part a; without part b) | `B133_SELFTEST_DIR` under NEW |
| 25 | A | `tests/test_stage_release_k3.py` | pytest | any, a clone | green in item 20's SER8 run (2026-12-24, part a; without part b) | `K3_SELFTEST_DIR` under NEW |
| 26 | A | `tests/test_step0_switches_item6c.py` | script | any | item 54's list (s825a): 16 of 16 (l123a) |  |
| 27 | A | `tests/test_u5_grading_output.py` | pytest | any | 42 passed (l139a, on the round before) |  |
| 28 | A | `tests/test_walk_forward_gate_blind.py` | pytest | any | item 27's list (s828a): green (SER8) | keep its scratch on disk |
| 29 | A | `tests/test_watcher_b143_b144.py` | pytest | any | item 54's list (s825a): 61 passed (l115a) |  |
| 30 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | any | item 54's list (s825a): 3 passed (l115a) |  |
| 31 | A | `tests/test_watcher_halt_persistence.py` | pytest | any | 59 passed (the lead, 2026-12-24, on the round before) |  |
| 32 | A | `tests/test_watcher_loop_lane_a.py` | script | any, a clone | item 27's list (s828a): 40 of 40 (s819a) | G03 unsteady on main too; MA57 finds no text on main; item 27 changes this file |
| 33 | A | `tests/test_watcher_trigger_approval.py` | pytest | any | 232 passed (s831a) |  |
| 34 | D | `tests/test_attack_s519a.py` | pytest | any | green in item 20's SER8 run (2026-12-24, part a; without part b) | through `agents/watcher_loop.py` |
| 35 | D | `tests/test_b183_ledger_header.py` | pytest | any | item 27's list (s828a): 16 passed, 2 failed (l146a) | red on main: the same two |
| 36 | D | `tests/test_walk_forward_gate_apply.py` | pytest | any | item 27's list (s828a): 77 passed, 1 skipped (l146a) |  |
| 37 | D | `tests/test_walk_forward_gate_loop_hook.py` | pytest | any | item 27's list (s828a): 17 passed (l146a) | its scratch must not be in `/dev/shm` |
| 38 | D | `tests/test_watcher_followup_repairs.py` | script | any, a clone | item 27's list (s828a): 17 of 17 (l123a) | `agents/watcher_dispatch.py` imports `chapter_13_triggers` |
| 39 | D | `tests/test_watcher_safety_repairs.py` | script | any, a clone | item 27's list (s828a): 21 passed (cx-lo59, with item 59) | the same import; item 59 changes this file |
| 40 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any, a clone | item 27's list (s828a): passes on the staged tree (item 41) | always NEW; `@HASH@` and `@DATE@` filled in first |
| 41 | B | `tests/test_why_report_flags.py` | pytest | any, a clone | 32 passed (item 54, VM101) | items 59 and 47 change this file |
| 42 | B | `tests/test_switch_check.py` | pytest | any | item 27's list (s828a): green (SER8) | `E2E_SELFTEST_DIR` under NEW; item 59 changes this file |
| 43 | B | `tests/test_registry_repair.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 44 | B | `tests/test_registry_ll_register.py` | pytest | any | red (items 20 and 54, SER8) | red on main: `test_ll_argv_behaviour` |
| 45 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 46 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 47 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 48 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 21 passed (item 54, VM101) | checks the host name |
| 49 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | item 27's list (s828a): 35 passed (l146a) |  |
| 50 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | item 27's list (s828a): 32 passed (l146a) |  |
| 51 | B | `tests/test_benching_switch.py` | pytest | any, a clone | item 27's list (s828a): green (SER8) | alone |
| 52 | B | `tests/test_r19_score_carryover.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 53 | B | `tests/test_walk_forward_gate_core.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 54 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 55 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | item 27's list (s828a): 210 passed (item 17, VM101) |  |
| 56 | C | `tests/test_proof_select.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 57 | C | `tests/test_proof_select_measured.py` | pytest | any | item 27's list (s828a): green (SER8) |  |
| 58 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | item 27's list (s828a): green (SER8) | `--out <NEW>/logs/...`; alone |
| 59 | C | `tests/test_selfplay_trend_record.py` | script | any | item 27's list (s828a): green (SER8) |  |
| 60 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | item 27's list (s828a): green (SER8) | `--out logs/...` (relative); alone |
| 61 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | item 27's list (s828a): green (SER8) | alone (LightGBM) |
| 62 | C | `tests/test_todo_landing_check.py` | pytest | any | 23 passed (item 54, VM101) | always NEW |

## Not run plainly

- `tests/test_preflight_cleanup_r1_fixes.py`: its stand-in for ssh deletes cache folders on the machine that runs it. It names no changed path.
- The relay's two test files under `tests/`: not opened and not searched.
- `tests/test_ll_feature_settings.py` and `scripts/diagnostics/e2e_walk_forward_selftest.py`: they name no changed path.

Nothing here measures hit rate.
