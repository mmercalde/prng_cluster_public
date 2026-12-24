# M1 item 25 landing: targeted proof list (s757a)

Base: 231006a0f438aaa69a759aff390ee8e0b2982b51. **70 lines. Not run here**: s757a runs no test. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE results must be those of `231006a` (or of a docs-only commit after it, such as the exchange commit; proof routine item 2).

**No test has ever run on a base after `b6f5e60`.** The builder's runs, both attacks and their logs are on `b6f5e60` trees; Gemini ran nothing. This proof is the first run of the package on a later main.

Changed paths: `agents/watcher_dispatch.py`, `agents/watcher_trigger_approval.py` (new), `chapter_13_orchestrator.py`, `chapter_13_triggers.py`, `docs/WATCHER_POLICIES_REFERENCE.md`, `tests/test_watcher_safety_repairs.py`, `tests/test_watcher_trigger_approval.py` (new), `watcher_policies.json`, and `docs/TODO_CONSOLIDATED.md`.

## How the list was made (on a `git archive 231006a` tree with the package applied)

- **A**, every test file that imports or names a changed path: `/bin/grep -rlE 'watcher_dispatch|watcher_trigger_approval|chapter_13_orchestrator|chapter_13_triggers|WATCHER_POLICIES_REFERENCE|watcher_policies\.json|watcher_policies|test_watcher_safety_repairs' --include='*.py' --include='*.sh' .`, kept to `tests/` and root `test_*.py`. 53 hits; left out: `docs/drafts/step5_b94_20261210/probe_s272a/test_attack4_s272a.py` (a probe kept in docs) and two helpers that are not test files, `tests/fixtures/loop_replay/loop_harness.py` and `tests/fixtures/loop_replay/observer/sitecustomize.py` (their only users, `test_loop_entry_replay.py` and `test_loop_wiring.py`, are in A). 50 files. No test file names `docs/WATCHER_POLICIES_REFERENCE.md`.
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries; 5 are already in A, so 9 lines.
- **C**, because the to-do changes, every test file under `tests/` that names `TODO_CONSOLIDATED` or `todo_landing_check`: 9; 2 already in A, so 7 lines. (Earlier lists left `tests/attack_s387a/test_s387a_attacks.py` out as naming the script in a docstring only; the item 5 record ran it. Kept here.)
- **D**, existing end-to-end tests that reach a changed module through a program they start. The programs that run changed functions are `agents/watcher_agent.py`, `chapter_13_orchestrator.py`, `chapter_13_triggers.py` and `agents/watcher_dispatch.py`; every test found that starts one of them (`/bin/grep` for `--process-requests`, `--approve`, `--reject`, `--once`, `--daemon` and the program names next to `subprocess`) is already in A (`test_c13_audit_result_g.py:792`, `test_loop_wiring.py:341`, the loop harness). One more route exists: `scripts/walk_forward_gate.py:53` imports `agents`, whose `agents/__init__.py:32` imports `agents/watcher_agent.py`, which imports `agents/watcher_dispatch.py` (`agents/watcher_agent.py:544`). Tests that start that program load the changed module but, by reading, call none of its changed functions. The four of them not already in A are lines 67 to 70 (each starts it: `test_walk_forward_gate_apply.py:914`, `test_walk_forward_gate_attack_apply.py:370`, `test_walk_forward_gate_e2e.py:426`, `test_walk_forward_gate_owner_s104a.py:74`).
- **Not listed:** 41 further test files import the `agents` package in the same process and so load `agents/watcher_dispatch.py`. They neither name a changed path nor start a program; the rule does not ask for them. The lead decides.
- `land_defaults`: not run. Step 5 and the landing path do not change.
- Forms are by reading (a file with `def test_` is pytest; otherwise the script form). Counts are not given: collecting is running a program of the repository, which this job does not do.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only:** lines marked so below (4).
- Every other file: VM101, the Kamrui (`MemoryMax=4G`, at most four test jobs, 6 GB free at start) or SER8 (a fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together). Peaks are not measured here except the package's own test (about 82 MB, l020a). A file killed at the limit on the Kamrui is told to the owner at once and may be rerun on VM101 alone.
- `tests/test_watcher_safety_repairs.py` and `tests/test_benching_switch.py` need git history: run them in a clone, not an archive tree.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=` as the builder did.

| # | Group | File | Form | Notes |
|---|---|---|---|---|
| 1 | A | `test_phase_8_soak.py` | pytest | Repository root, outside tests/; earlier landing lists left root files out. Named by the rule's letter |
| 2 | A | `tests/attack_s386a/test_attack_s386a_b160.py` | pytest |  |
| 3 | A | `tests/attack_s388a/test_attack_s388a_b160.py` | pytest |  |
| 4 | A | `tests/ch14_wave2_mutants.py` | script |  |
| 5 | A | `tests/s109b_watcher_fixes_mutants.py` | script |  |
| 6 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script |  |
| 7 | A | `tests/test_attack_s451a_b143_b144.py` | pytest |  |
| 8 | A | `tests/test_attack_s467a_b143_b144.py` | pytest |  |
| 9 | A | `tests/test_attack_s478a_b143_b144.py` | pytest |  |
| 10 | A | `tests/test_b136_step5_all_families_failed.py` | pytest |  |
| 11 | A | `tests/test_b160_step1_run_identity.py` | pytest |  |
| 12 | A | `tests/test_b161_sealed_write_back.py` | pytest |  |
| 13 | A | `tests/test_b179_no_final_before_target.py` | pytest |  |
| 14 | A | `tests/test_benching_switch.py` | pytest | Alone; needs a clone with history |
| 15 | A | `tests/test_c13_audit_result_g.py` | pytest | G_BASE_ROOT = a tree of 2eb65de, else GA2 is red |
| 16 | A | `tests/test_c13_lineage_ll13.py` | pytest |  |
| 17 | A | `tests/test_ch14_diag_land_defaults.py` | script |  |
| 18 | A | `tests/test_ch14_diag_wave1.py` | pytest |  |
| 19 | A | `tests/test_ch14_diag_wave2.py` | pytest |  |
| 20 | A | `tests/test_e2e_vote_ll5.py` | script |  |
| 21 | A | `tests/test_flag_model_binding.py` | pytest |  |
| 22 | A | `tests/test_g2_grade_scope_fix.py` | pytest |  |
| 23 | A | `tests/test_grading_link.py` | pytest | Red on main: G61 |
| 24 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | **VM101 only** (killed at 4 GB on the Kamrui, s577a) |
| 25 | A | `tests/test_ll6_inference_bundle.py` | script | --out under <NEW>/data/. Alone, and last (its out dir reds brief-I mutants) |
| 26 | A | `tests/test_ll7_signed_attribution.py` | script |  |
| 27 | A | `tests/test_ll8_attribution_cycle.py` | script |  |
| 28 | A | `tests/test_loop_entry_replay.py` | pytest | **VM101 only**, alone (timing). Red on main: E09, E28 |
| 29 | A | `tests/test_loop_wiring.py` | pytest | **VM101 only** (host-name check) |
| 30 | A | `tests/test_outcome_known_k125.py` | pytest |  |
| 31 | A | `tests/test_proof_select.py` | pytest |  |
| 32 | A | `tests/test_s172_run4_routing_patch.py` | script |  |
| 33 | A | `tests/test_selfplay_nn.py` | pytest |  |
| 34 | A | `tests/test_step0_switches_item6c.py` | script |  |
| 35 | A | `tests/test_switch_check.py` | pytest | E2E_SELFTEST_DIR under OUT |
| 36 | A | `tests/test_walk_forward_gate_blind.py` | pytest |  |
| 37 | A | `tests/test_watcher_b109_loopback.py` | pytest |  |
| 38 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest |  |
| 39 | A | `tests/test_watcher_b143_b144.py` | pytest |  |
| 40 | A | `tests/test_watcher_dispatch_nollm_notify.py` | pytest |  |
| 41 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest |  |
| 42 | A | `tests/test_watcher_followup_repairs.py` | script |  |
| 43 | A | `tests/test_watcher_loop_lane_a.py` | script |  |
| 44 | A | `tests/test_watcher_retries_zero_r18.py` | pytest |  |
| 45 | A | `tests/test_watcher_safety_repairs.py` | script | CHANGED in the package. Needs git history (R3-SCAN and RED gates read git): a clone, not an archive tree |
| 46 | A | `tests/test_watcher_trigger_approval.py` | pytest | NEW in the package. Peak about 82 MB (l020a) |
| 47 | A | `tests/test_why_report_auto.py` | script |  |
| 48 | A | `tests/test_why_report_flags.py` | pytest |  |
| 49 | A | `tests/test_why_report_runner.py` | script |  |
| 50 | A | `test_task_8_4.py` | script | Repository root; no test functions and no main guard: runs as a script. Earlier landing lists left root files out |
| 51 | B | `scripts/todo_landing_check.py` | script, --base <base> --include-untracked |  |
| 52 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest |  |
| 53 | B | `tests/test_b107_trial_end_flush.py` | pytest |  |
| 54 | B | `tests/test_b39_s149_no_alias_write.py` | pytest |  |
| 55 | B | `tests/test_r19_score_carryover.py` | pytest |  |
| 56 | B | `tests/test_registry_ll_register.py` | pytest | Red on main: test_ll_argv_behaviour |
| 57 | B | `tests/test_registry_repair.py` | pytest |  |
| 58 | B | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** (host name) |
| 59 | B | `tests/test_walk_forward_gate_core.py` | pytest |  |
| 60 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest |  |
| 61 | C | `tests/test_proof_select_measured.py` | pytest |  |
| 62 | C | `tests/test_s81b_stale_chunk_off.py` | script | --out <NEW>/logs/... Alone |
| 63 | C | `tests/test_selfplay_trend_record.py` | script |  |
| 64 | C | `tests/test_step3_stale_chunk_repro.py` | script | --out logs/... (relative). Alone |
| 65 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | Alone (LightGBM) |
| 66 | C | `tests/test_todo_landing_check.py` | pytest | Always NEW |
| 67 | D | `tests/test_walk_forward_gate_apply.py` | pytest | loads `agents/watcher_dispatch.py` through the program only |
| 68 | D | `tests/test_walk_forward_gate_attack_apply.py` | pytest | loads `agents/watcher_dispatch.py` through the program only |
| 69 | D | `tests/test_walk_forward_gate_e2e.py` | pytest | loads `agents/watcher_dispatch.py` through the program only |
| 70 | D | `tests/test_walk_forward_gate_owner_s104a.py` | pytest | loads `agents/watcher_dispatch.py` through the program only |

## Known reds, to compare with BASE

- From earlier records on main: `test_grading_link.py` G61; `test_registry_ll_register.py::test_ll_argv_behaviour`; `test_loop_entry_replay.py` E09 and E28 (`docs/drafts/b179_landing_set_20261223/PROOF_LIST_B179.md`). Red only when the setting or machine in the notes is missing: `test_c13_audit_result_g.py` GA2, `test_step23_auto_proof.py`.
- `tests/test_watcher_safety_repairs.py`: the package version is red on a tree without the package (R3-SCAN wants four halt call sites; l020a section 6). Compare it only in NEW.

Nothing here measures hit rate.
