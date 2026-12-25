# M1 item 59 landing: targeted proof list (s820a)

Base: `7569cf91bf116aca399faae009f5898c01c10da6` plus item 25 part b (`package_i25b_land.diff`); NEW = that plus `package_i59_land.diff`, `todo_edit.diff`, `ledger_edit.diff` and the documents. The BASE cache is main's commit at the landing (proof routine item 2).

**123 lines. Not run here**: s820a runs no test and no program of the repository. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form).

**What has run with item 59:** only the files of READY_la59 "Verification", READY_lo59 and l123a "Test runs", on `cbe9799`/`a2341e6`/`7569cf9` with the package (the three package files touched since `cbe9799`: none; R2 request S7). Every other "last result" below is from a run **without** item 59: part b's list (`i59/model/PROOF_LIST_i25b.md`, mostly part a's SER8 proof or l109a) or round A's proof. **RA** = round A's landing proof, SER8, on `c72540e` plus round A, 104 files, 84 green and 20 red, 18 of the 20 red on BASE too (`docs/drafts/b129_round_a_refit_s798a/PROOF_RECORD.md`); it does not name the file's own result, so RA is "in that run", not "green".

Changed paths: `agents/watcher_agent.py`, `agents/watcher_dispatch.py`, `agents/watcher_trigger_approval.py`, `chapter_13_orchestrator.py`, `chapter_13_triggers.py`, `watcher_policies.json`, `tests/test_attack_s467a_b143_b144.py`, `tests/test_retrain_histories.py` (new), `tests/test_watcher_safety_repairs.py`, `tests/test_why_report_flags.py`; `docs/TODO_CONSOLIDATED.md`, `docs/exchange/GEMINI_LEDGER.md` and new documents.

## How the list was made (on a `git archive 7569cf9` tree with part b and the package applied)

- **A** (107 lines), every test file that imports or names a changed path: `/bin/grep -rlE 'watcher_agent|watcher_dispatch|watcher_trigger_approval|chapter_13_orchestrator|chapter_13_triggers|watcher_policies|test_attack_s467a_b143_b144|test_retrain_histories|test_watcher_safety_repairs|test_why_report_flags|test_watcher_trigger_approval' tests/` (118 hits) kept to `test_*.py`, plus the five mutant runners among the hits (`ch14_wave2_mutants.py`, `mutate_e2e_grader.py`, `s109b_watcher_fixes_mutants.py`, `s109h_dispatch_nollm_notify_mutants.py`, `why_flags_mutants.py`), and the same pattern over every `*.py` and `*.sh` outside `tests/` kept to root `test_*.py` (3: `test_phase_8_soak.py`, `test_task_8_4.py`, `test_watcher_agent.py`). `tests/test_preflight_cleanup_r1_fixes.py` is a hit and is under "Not run plainly". The pattern `watcher_agent` is why the list is long: round A's list, made the same way for the same file, had 113 lines.
- **B** (6 lines), `docs/PROOF_CORE_LIST.md`: 14 entries, 8 already in A.
- **C** (7 lines), because the to-do changes, every test file under `tests/` that names `TODO_CONSOLIDATED` or `todo_landing_check`: 9, 2 already in A.
- **D** (3 lines), the end-to-end gate tests part b's list carried because `scripts/walk_forward_gate.py` reaches `agents/watcher_dispatch.py` through `agents/__init__.py` (part b's list, "D"); the fourth, `test_walk_forward_gate_apply.py`, is in A.
- Forms by reading (my own text script): a file with `def test_` is pytest, otherwise the script form; not checked with `--collect-only`. **git** = lines that call `git` as a program (`["git"` or `("git"`). **Fixed paths** = `/home/michael…`, `~/…`, `/tmp/…`, `/dev/shm…`, `/var/tmp…` with line numbers (first five paths, four lines each).
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only** (column "Machine"): host name, CuPy, Optuna, the main tree or the live dataset, as round A's and item 9's lists record. Lines 39 and 41 (ll6, ll8): alone, and last. Line 36 (`test_grading_link.py`) was killed at 4 GB on the Kamrui in an earlier setting (item 9's list).
- **On the landed commit**, a clean tree (round A's record): lines 34, 35, 54 and 55 (Gate 22, `tests/test_s172_phase4_coordinator.py`, reds on any untracked `.py`; this set adds no `.py` outside the package).
- **Need git history** (a clone, not an archive tree): lines 11, 90, 95; line 23 (part b's list).
- Every other line: VM101, the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at start) or SER8 (`~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs). No line needs a GPU; run with `CUDA_VISIBLE_DEVICES=`. l123a's highest measured peak was 0.77 GB (its fault, parity and script-form runs not measured).

| # | Group | File | Form | Machine | git | Fixed paths found | Last result | Notes and known red on main |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/attack2_item7/test_gate_core.py` | pytest | any | 0 | none | RA |  |
| 2 | A | `tests/attack_s299a/test_s299a_attacks.py` | pytest | any | 0 | none | RA | round A list: B119: red on main: 7 (lead, BASE `b11ce2f`) |
| 3 | A | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | pytest | any | 0 | none | RA |  |
| 4 | A | `tests/attack_s386a/test_attack_s386a_b160.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 5 | A | `tests/attack_s388a/test_attack_s388a_b160.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 6 | A | `tests/attack_s404a/test_attack_s404a.py` | pytest | any | 2 | none | RA |  |
| 7 | A | `tests/attack_s433a/test_s433a_f2_attack.py` | pytest | any | 0 | none | RA |  |
| 8 | A | `tests/attack_s438a/test_attack_s438a.py` | pytest | any | 0 | none | RA | round A list: on main since after `6f70b93`; names `watcher_agent` (`:45`) |
| 9 | A | `tests/test_1b_step6_nn_refusal.py` | script | any | 0 | none | RA | round A list: B119: red in the B150 proof in both trees (`S6NN.cli_exit_codes`), green in the B35 proof |
| 10 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | any | 0 | `/tmp/agent_halt` `:107` | RA |  |
| 11 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | any | 1 | `/tmp/agent_halt` `:122` | 26 passed (cx-la59, l123a; with item 59) | CHANGED by the package (undo step). Needs git (s756a); round A list: s749a, s756a: 26 passed; needs git (s756a); B119: green with `tests_only_s467a.diff`; 1 red without it |
| 12 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | any | 0 | none | RA | round A list: s749a, s756a: 27 passed, 1 expected failure |
| 13 | A | `tests/test_attack_s488a_b143_b144.py` | pytest | any | 0 | none | RA |  |
| 14 | A | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 2 | none | 210 passed (item 17, VM101) [part b's list; without item 59] |  |
| 15 | A | `tests/test_b137_dead_rig.py` | pytest | any | 1 | `/dev/shm` `:14`; `/dev/shm/prng/step3/` `:73`; `/home/michael/distributed_prng_analysis/` `:73`; `/home/michael/distributed_prng_analysis/}` `:185`, `:193`; `/dev/shm/prng` `:218`; and 1 more | RA | round A list: on main since after `6f70b93`; names `watcher_agent` (`:497`) |
| 16 | A | `tests/test_b137_fix_r2.py` | pytest | any | 0 | none | RA | round A list: on main since after `6f70b93`; names `watcher_agent` (`:329`) |
| 17 | A | `tests/test_b160_step1_run_identity.py` | pytest | any | 0 | none | 20 passed (l123a; with item 59) |  |
| 18 | A | `tests/test_b161_sealed_write_back.py` | pytest | any | 2 | none | 52 passed (l123a; with item 59) |  |
| 19 | A | `tests/test_b179_no_final_before_target.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 20 | A | `tests/test_b35_attack_s566a.py` | pytest | any | 1 | none | RA |  |
| 21 | A | `tests/test_b35_step2_pin_default.py` | pytest | any | 2 | none | only `::test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` run: shipped settings 1 passed, activation settings 1 failed (cx-la59, l123a; with item 59) | round A list: the package changes no manifest (see the report); B119: **NEW RED with this set: 1 of 87** (`test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`); READY, FOR THE OWNER 1 |
| 22 | A | `tests/test_b94_held_sidecar.py` | pytest | any | 0 | none | RA |  |
| 23 | A | `tests/test_benching_switch.py` | pytest | any | 5 | none | green (part a, SER8) [part b's list; without item 59] | Alone; needs a clone with history |
| 24 | A | `tests/test_c13_audit_result_g.py` | pytest | any | 0 | none | 10/10 with a tree of `2eb65de` (l109a, part b) [part b's list; without item 59] | `G_BASE_ROOT` = a tree of `2eb65de`, else GA2 is red (9/10); `G_SELFTEST_DIR` under NEW |
| 25 | A | `tests/test_c13_lineage_ll13.py` | pytest | any | 3 | none | no run found in the inputs or the model list |  |
| 26 | A | `tests/test_ch14_diag_land_defaults.py` | script | any | 7 | `/tmp/matplotlib-*` `:163`, `:184`, `:1789`; `~/venvs/torch` `:747` | no run found in the inputs or the model list |  |
| 27 | A | `tests/test_ch14_diag_wave1.py` | pytest | any | 3 | none | no run found in the inputs or the model list |  |
| 28 | A | `tests/test_ch14_diag_wave2.py` | pytest | any | 1 | none | RA |  |
| 29 | A | `tests/test_chapter13_previous_result.py` | pytest | any | 0 | none | 89 passed (l123a; with item 59) | Not on part a's list (landed after it, `496fa25`) |
| 30 | A | `tests/test_e2e_vote_ll5.py` | script | any | 0 | none | green (part a, SER8) [part b's list; without item 59] | Starts `tests/fixtures/e2e_vote_harness_rev5.py.txt` |
| 31 | A | `tests/test_f2_r1_beside_pointer.py` | pytest | any | 0 | none | RA |  |
| 32 | A | `tests/test_flag_model_binding.py` | pytest | any | 1 | none | RA |  |
| 33 | A | `tests/test_g2_grade_scope_fix.py` | pytest | any | 1 | none | no run found in the inputs or the model list |  |
| 34 | A | `tests/test_gate12_cleantree_admission.py` | script | VM101 only | 4 | `/home/michael/gate12_attempt3_20260810_200824/git_status_porcelain.txt` `:17`; `~/venvs/torch/bin/activate` `:60`; `/home/michael/gate12_attempt3_20260810_200824` `:92`; `~/distributed_prng_analysis` `:417`, `:1114` | RA | round A list: reads `~/gate12_attempt3_20260810_200824/` (B119); READY r3: needs VM101; item 45 changed it; names `gate12_launch.sh` |
| 35 | A | `tests/test_gate12_gpu_gate.py` | script | VM101 only | 0 | `~/venvs/torch/bin/activate` `:22` | RA | round A list: READY r3: needs VM101; on the Kamrui it stops at the host name (B119) |
| 36 | A | `tests/test_grading_link.py` | pytest | VM101 only | 2 | `/dev/shm` `:1137`; `/var/tmp` `:1137` | red on main: G61 (part a SER8; item 45 VM101); `--only G53` 1/1 (l109a, part b) [part b's list; without item 59] | Killed at 4 GB on the Kamrui in l013a's setting (item 9's list): VM101; `GRADING_SELFTEST_DIR` under NEW |
| 37 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | VM101 only | 2 | `/dev/shm` `:1163`; `/var/tmp` `:1163` | no run found in the inputs or the model lists |  |
| 38 | A | `tests/test_item41_watcher_step2_argv.py` | pytest | any | 0 | none | 14 passed (l123a; with item 59) |  |
| 39 | A | `tests/test_ll6_inference_bundle.py` | script | VM101 only | 4 | `/tmp/matplotlib-*` `:23`, `:104`, `:117`, `:951` … | green, 16 of 16, 17 of 17 planted faults (part a, VM101); green (item 45, VM101) [part b's list; without item 59] | Alone, and last, with ll8 (memory of earlier proofs: its `--out` reds brief-I mutants); **VM101**. `--out` under `<NEW>/data/`. Alone, and last (its out dir reds brief-I mutants) |
| 40 | A | `tests/test_ll7_signed_attribution.py` | script | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 41 | A | `tests/test_ll8_attribution_cycle.py` | script | VM101 only | 4 | `/tmp/ll8_never_written` `:642`, `:644`; `/tmp/matplotlib-*` `:1063` | no run found in the inputs or the model lists | Alone, and last, with ll6 |
| 42 | A | `tests/test_loop_entry_replay.py` | pytest | VM101 only | 2 | `/tmp/cluster_progress.json` `:42`, `:152`, `:166` | red on main: E09, E28; 10 passed, 2 failed (item 17, VM101) [part b's list; without item 59] | **VM101 only**, alone (timing); round A list: OWED (brief). B119: red on main E09, E28 on VM101; fresh clone, first |
| 43 | A | `tests/test_loop_wiring.py` | pytest | VM101 only | 6 | none | 10 passed (item 17, VM101) [part b's list; without item 59] | **VM101 only** (host-name check); round A list: OWED (brief). B119: 10 passed on VM101; fresh clone, second |
| 44 | A | `tests/test_miner_skip_switch.py` | script | any | 2 | none | RA |  |
| 45 | A | `tests/test_outcome_known_k125.py` | pytest | any | 1 | none | green (part a, SER8); `--only KB3` 1/1 (l109a, part b) [part b's list; without item 59] | `OK_SELFTEST_DIR` under NEW |
| 46 | A | `tests/test_owner_land_cwd_guard.py` | pytest | any | 2 | none | RA |  |
| 47 | A | `tests/test_owner_land.py` | script | any | 1 | `~/venvs/torch/bin/activate` `:9`; `/home/michael` `:114`; `/home/michael/venvs/torch/bin/python3` `:353` | RA |  |
| 48 | A | `tests/test_proof_select.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] | Also in C |
| 49 | A | `tests/test_pwc_backup_stage3.py` | script | VM101 only | 1 | none | RA | round A list: B119: red on main (B161 BASE) |
| 50 | A | `tests/test_registry_ll_register.py` | pytest | any | 2 | none | red on main: `test_ll_argv_behaviour` (part a; item 41) [part b's list; without item 59] | round A list: B119: red without B119 too: `test_ll_argv_behaviour`, same assertion text (run here) |
| 51 | A | `tests/test_retrain_histories.py` | pytest | any | 0 | none | **120 passed** (cx-la59, cx-lo59, l123a; with item 59) | NEW file of the package. Compare with 120 passed, not with BASE (BASE has no file). Files under `tmp_path` (l123a) |
| 52 | A | `tests/test_s172_admission_binding.py` | script | any | 1 | `~/distributed_prng_analysis` `:51`; `~/venvs/torch/bin/activate` `:52` | RA | round A list: B119: red on main: 9 (B143 record) |
| 53 | A | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | script | any | 0 | none | RA | round A list: B119: red on main (B161 BASE) |
| 54 | A | `tests/test_s172_d6_liveness_gate.py` | script | VM101 only | 1 | `/tmp/gate12_release_<nonce>` `:187`; `/tmp/gate12_release_{OLD_NONCE}` `:488`; `/tmp/gate12_release_{NONCE}` `:624`; `/tmp/minerlogs/gpu3.log` `:727`, `:741`, `:748`; `/tmp/x.log` `:958` | RA | round A list: READY r3: needs VM101 (`~/d6_dryrun2_riglogs_20260814`, B35 proof) |
| 55 | A | `tests/test_s172_phase4_coordinator.py` | script | any | 1 | `~/distributed_prng_analysis` `:34`; `~/venvs/torch/bin/activate` `:35`; `/home/michael/secret` `:492` | RA | round A list: Gate 22 is red while any `.py` is untracked; this landing adds `.py` files under the record folder: **run on the landed commit**; B119: red in the B35 proof (with B35); no BASE read by me |
| 56 | A | `tests/test_s172_phase6_p05_dataset_authority.py` | script | VM101 only | 1 | `~/distributed_prng_analysis` `:22`; `~/venvs/torch/bin/activate` `:23` | RA | round A list: B119: red on main (B161 BASE); reads the clone's dataset files: INCOMPLETE unless the lead copies them in |
| 57 | A | `tests/test_s172_resolved_execution_set.py` | script | VM101 only | 0 | `~/venvs/torch/bin/activate` `:28` | RA | round A list: B119: red in the B35 proof: host name (s548a: 21 in BASE and NEW) |
| 58 | A | `tests/test_s172_run4_routing_patch.py` | script | any | 1 | `/home/michael/distributed_prng_analysis/daily3.json` `:221`, `:225` | red on main: 25/26 (its fixture's `_StubDB` has no `select_step1_search`; part a SER8, same text on main) [part b's list; without item 59] | Names the home tree's dataset file; not read here; round A list: B119: red on main: 25/26 (B161 BASE) |
| 59 | A | `tests/test_s172_staging_backpressure.py` | script | any | 1 | `~/distributed_prng_analysis` `:28`; `~/venvs/torch/bin/activate` `:29`; `/tmp/s172_backpressure.log` `:31`; `/home/michael/miner_staging/miner_ledger.db` `:116` | RA |  |
| 60 | A | `tests/test_s172_staging_partb.py` | script | any | 0 | `~/distributed_prng_analysis` `:26`; `~/venvs/torch/bin/activate` `:27`; `/dev/shm` `:174`, `:176`, `:184`, `:191` …; `/dev/shm/.s172_partb_probe` `:257` | RA |  |
| 61 | A | `tests/test_s295a_lock_and_trap.py` | pytest | any | 0 | `/dev/shm` `:6` | RA |  |
| 62 | A | `tests/test_s453a_b119_attack.py` | pytest | any | 0 | none | RA |  |
| 63 | A | `tests/test_s477a_b119_attack.py` | pytest | any | 0 | none | RA |  |
| 64 | A | `tests/test_seed_domain_cursor_amendment.py` | script | VM101 only | 0 | `~/distributed_prng_analysis` `:34`; `~/venvs/torch/bin/activate` `:35`; `/tmp/seed_domain_cursor.log` `:37`; `/tmp/s145/gen` `:185`; `/tmp/s145/all.npz` `:186`; and 2 more | RA | round A list: B119: red on main (B161 BASE) |
| 65 | A | `tests/test_selfplay_nn.py` | pytest | any | 5 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 66 | A | `tests/test_step0_switches_item6c.py` | script | any | 2 | `~/venvs/torch` `:8` | 16/16 (l123a; with item 59) |  |
| 67 | A | `tests/test_step0_trse_repair.py` | script | VM101 only | 2 | `~/tfm_worktrees/_review/step0_design_v1.md` `:4`; `~/venvs/torch` `:8`; `/home/michael/distributed_prng_analysis` `:51`; `/dev/shm` `:2086`, `:2088`, `:2090`, `:2093` | RA |  |
| 68 | A | `tests/test_step1_b123_d4_s409a_lock.py` | pytest | any | 0 | none | RA |  |
| 69 | A | `tests/test_step1_b123_published_trial_config.py` | pytest | VM101 only | 0 | none | RA |  |
| 70 | A | `tests/test_step1_random_screen.py` | script | any | 9 | `~/venvs/torch` `:4`; `/home/michael/distributed_prng_analysis/` `:1361`; `/home/michael/distributed_prng_analysis/\` `:2605` | RA |  |
| 71 | A | `tests/test_step1_search_record_stage1.py` | script | VM101 only | 0 | `~/venvs/torch/bin/activate` `:25` | RA | round A list: B119: red in the B35 proof: reads the clone's `daily3.json`; INCOMPLETE unless the lead copies it in |
| 72 | A | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553` … | 21 passed (item 41, VM101, `8b4c015`) [part b's list; without item 59] | **VM101 only** (host name); red elsewhere; round A list: B119: 21 passed on VM101; 13 red on the Kamrui (host name) |
| 73 | A | `tests/test_step23_runtree_endpoints_build.py` | pytest | any | 1 | `/home/michael/distributed_prng_analysis` `:37`; `/home/michael/rocm_env/bin/python` `:86`, `:87`; `/dev/shm/prng/step3/train_history.json` `:135`; `/dev/shm` `:429` | RA |  |
| 74 | A | `tests/test_step2_recheck_inputs_s109f.py` | script | any | 1 | `~/venvs/torch/bin/activate` `:63`; `/home/michael/run06r1b_20261205` `:89` | RA | round A list: B119: red in the B35 proof (needs `~/run06r1b_20261205`) |
| 75 | A | `tests/test_step3_history_guard.py` | pytest | any | 1 | `/dev/shm/prng/step3/<file` `:5`; `/dev/shm` `:13`; `/dev/shm/prng` `:62`; `/dev/shm/prng/step3\nR3_ERRORS=\n_r3_names(` `:676`, `:820`; `/tmp/tmp\w+|/dev/fd/\d+` `:927` | RA |  |
| 76 | A | `tests/test_step5_old_vmap_guard.py` | pytest | any | 1 | none | RA |  |
| 77 | A | `tests/test_switch_check.py` | pytest | any | 1 | `~/tfm_test_fixtures/switch_check/sc_run_<stamp>/` `:11`; `/var/tmp` `:13`, `:37`, `:42`; `/dev/shm` `:13`, `:37`, `:42`; `~/tfm_test_fixtures/switch_check` `:34`; `~/distributed_prng_analysis` `:36`; and 3 more | green (part a, SER8) [part b's list; without item 59] | `E2E_SELFTEST_DIR` under the NEW copy |
| 78 | A | `tests/test_u5_grading_output.py` | pytest | any | 0 | none | 42 passed (l123a; with item 59) | Not on part a's list (landed after it, `2de7765`); I found no run of it with item 25 |
| 79 | A | `tests/test_walk_forward_gate_apply.py` | pytest | any | 0 | `/var/tmp` `:9`, `:41`; `/dev/shm` `:9`, `:176`; `~/venvs/torch/bin/python` `:13`; `/tmp/agent_halt` `:48`, `:402`, `:404`, `:406`; `/tmp/gate_state_x` `:177`; and 3 more | green (part a, SER8) [part b's list; without item 59] | Loads `agents/watcher_dispatch.py` through the program only |
| 80 | A | `tests/test_walk_forward_gate_blind.py` | pytest | any | 1 | `~/.cache/tfm_wf_gate_blind` `:22`; `/dev/shm` `:23`; `/tmp/tfm_wf_gate_blind_state` `:641`; `/dev/shm/tfm_wf_gate_blind_state` `:641`; `/tmp/tfm_wf_gate_blind_STOP` `:686` | green (part a, SER8) [part b's list; without item 59] |  |
| 81 | A | `tests/test_walk_forward_gate_core.py` | pytest | any | 0 | `/tmp/gate_STOP` `:64` | green (part a, SER8) [part b's list; without item 59] |  |
| 82 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | any | 0 | `/var/tmp` `:14`, `:30` | RA |  |
| 83 | A | `tests/test_watcher_applied_record.py` | pytest | any | 1 | none | RA |  |
| 84 | A | `tests/test_watcher_b109_loopback.py` | pytest | any | 0 | none | RA | round A list: s749a: 219 passed; s756a ran it in four parts, one after the other; item 45 changed it too; round A's hunks applied with offset only |
| 85 | A | `tests/test_watcher_b109_round_a.py` | pytest | any | 0 | none | RA | round A list: s749a, s756a: 139 passed |
| 86 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | any | 0 | none | 3 passed (cx-la59, l123a; with item 59) |  |
| 87 | A | `tests/test_watcher_b143_b144.py` | pytest | any | 0 | none | 61 passed (cx-la59, l123a; with item 59) |  |
| 88 | A | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | 0 | none | 35 passed (cx-la59, cx-lo59, l123a; with item 59) | Also in B |
| 89 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any | 0 | none | RA |  |
| 90 | A | `tests/test_watcher_followup_repairs.py` | script | any | 1 | `/tmp/agent_halt` `:20`, `:53`, `:535`, `:550` | 17/17 (l123a; with item 59) | Needs git history: a clone |
| 91 | A | `tests/test_watcher_halt_persistence.py` | pytest | any | 0 | `/tmp/agent_halt` `:598`; `/dev/shm` `:736` | 59 passed (l123a; with item 59) | Not on part a's list (landed after it, `8b4c015`); round A list: item 45's new file; names `gate12_launch.sh` (`:153`) and `watcher_agent` (`:157`); host needs not read |
| 92 | A | `tests/test_watcher_llm_integration.py` | pytest | any | 0 | none | RA |  |
| 93 | A | `tests/test_watcher_loop_lane_a.py` | script | any | 1 | `/tmp/cluster_progress.json\` `:171`; `/tmp/cluster_progress_loop.json\` `:171`; `/tmp/cluster_progress.json` `:1256`, `:1303`, `:1334`; `/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V2_20261130.md` `:1451`; `/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V3_20261130.md` `:1666` | green (part a, SER8) [part b's list; without item 59] | Its two home paths are cited attack files |
| 94 | A | `tests/test_watcher_retries_zero_r18.py` | pytest | any | 0 | none | 32 passed (l109a, part b) [part b's list; without item 59] |  |
| 95 | A | `tests/test_watcher_safety_repairs.py` | script | any | 1 | `/tmp/agent_halt` `:17`, `:50`, `:646`, `:667` | **21 passed** with the correction (cx-lo59; with item 59); 20/21 without it (l123a GAP 1) | CHANGED by the package (R3-SCAN 4 -> 7). Compare with 21/21. Needs git history: a clone. Not changed by part b |
| 96 | A | `tests/test_watcher_trigger_approval.py` | pytest | any | 0 | none | **232 passed** (cx-la59, cx-lo59, l123a; with item 59) | Part b's file, not changed by item 59. Compare with 232 passed; CHANGED by the package. Compare with 232 passed, not with BASE (BASE has part a's file, 88 passed in item 17's VM101 run). Files under `tmp_path`; round A list: item 25's new file; names `watcher_agent` (`:355`) |
| 97 | A | `tests/test_why_report_auto.py` | script | any | 5 | none | RA |  |
| 98 | A | `tests/test_why_report_flags.py` | pytest | any | 7 | `/tmp/agent_halt` `:1607`, `:1741` | only `::test_argv_builders_unchanged` run: 1 passed (cx-la59, l123a; with item 59); the whole file not run with item 59 | CHANGED by the package (undo steps). Compare with BASE plus the new blocks; round A list: s749a, s756a: 32 passed; item 45 changed it too (its `B97_HUNKS`). **Expected red in `test_argv_builders_unchanged` as delivered** (s798a `EMBEDDED_CHECK.txt`: recorded hunk 7 of round A no longer found) unless the lead takes the two-string change; not run |
| 99 | A | `tests/test_why_report_runner.py` | script | any | 1 | none | no run found in the inputs or the model list |  |
| 100 | A | `tests/ch14_wave2_mutants.py` | script | any | 0 | none | no run found in the inputs or the model list |  |
| 101 | A | `tests/mutate_e2e_grader.py` | script | any | 0 | `~/tfm_test_fixtures/switch_check` `:415` | no run found in the inputs or the model list |  |
| 102 | A | `tests/s109b_watcher_fixes_mutants.py` | script | any | 0 | none | no run found in the inputs or the model list |  |
| 103 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 104 | A | `tests/why_flags_mutants.py` | script | any | 2 | none | no run found in the inputs or the model list |  |
| 105 | A | `test_phase_8_soak.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] | Repository root |
| 106 | A | `test_task_8_4.py` | script (no test functions, no main guard) | any | 0 | `~/distributed_prng_analysis` `:8` | green (part a, SER8) [part b's list; without item 59] | Repository root; `:8` is its docstring's run line |
| 107 | A | `test_watcher_agent.py` | pytest | any | 0 | `~/distributed_prng_analysis` `:8`; `/tmp/test_watcher_halt` `:214` | RA | round A list: B119: red on main: 2 (lead, BASE `b11ce2f`) |
| 108 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any | — | — | passes on the staged tree (item 41) [part b's list; without item 59] | Always NEW |
| 109 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 110 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | 0 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 111 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 112 | B | `tests/test_r19_score_carryover.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 113 | B | `tests/test_registry_repair.py` | pytest | any | 1 | `~/distributed_prng_analysis` `:33` | green (part a, SER8) [part b's list; without item 59] |  |
| 114 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | 1 | `~/d7b_attack_inputs/ADMISSION_STALL_MAIN_RED.txt` `:24`; `/tmp/x` `:60`; `/tmp/x/#10382778` `:61` | green (part a, SER8) [part b's list; without item 59] |  |
| 115 | C | `tests/test_proof_select_measured.py` | pytest | any | 1 | `/tmp/input\n` `:124`, `:236` | green (part a, SER8) [part b's list; without item 59] |  |
| 116 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | 2 | `/dev/shm` `:36` | green (part a, SER8) [part b's list; without item 59] | `--out <NEW>/logs/...`. Alone |
| 117 | C | `tests/test_selfplay_trend_record.py` | script | any | 1 | none | green (part a, SER8) [part b's list; without item 59] |  |
| 118 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | 2 | `/dev/shm` `:17`; `/dev/shm/prng` `:44`, `:92`, `:589`, `:623`; `/dev/shm/prng/step3` `:47`; `/dev/shm/prng/step3/` `:48`, `:82`; `/home/michael/distributed_prng_analysis` `:81`; and 2 more | green (part a, SER8) [part b's list; without item 59] | `--out logs/...` (relative). Alone |
| 119 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] | Alone (LightGBM) |
| 120 | C | `tests/test_todo_landing_check.py` | pytest | any | 2 | none | 23 passed (item 41, VM101) [part b's list; without item 59] | Always NEW |
| 121 | D | `tests/test_walk_forward_gate_attack_apply.py` | pytest | any | 1 | `/var/tmp` `:6`, `:8`, `:41`; `~/venvs/torch/bin/python` `:7`; `/tmp/x` `:647` | green (part a, SER8) [part b's list; without item 59] | Same |
| 122 | D | `tests/test_walk_forward_gate_e2e.py` | pytest | any | 1 | none | green (part a, SER8) [part b's list; without item 59] | Same |
| 123 | D | `tests/test_walk_forward_gate_owner_s104a.py` | pytest | any | 0 | `/home/michael/tfm_gate_state` `:218`, `:222`, `:225`, `:227` | green (part a, SER8) [part b's list; without item 59] | Same. Its R1 test asserts the committed `state_root` names that folder and that loading creates nothing (`:216-227`) |

## Not run plainly (the brief's five), with the reason

- `tests/test_preflight_cleanup_r1_fixes.py` (a hit of A: names `watcher_agent`): its fake `ssh` runs `rm -rf ~/.cache/hip_* /tmp/rocm_*` on the machine that runs it; it reads the host name (item 9's list: "script: 21/29, host name mismatch", red on BASE too; round A's record: "Not run by anybody"). Only with a HOME and `/tmp` of its own, on VM101, if the lead wants it.
- `tests/test_gemini_relay.py`: the relay's own test. Not opened by s820a (a command that named it was refused by the automated check; REPORT, "Blocked or refused"). It names `GEMINI_LEDGER`, which changes by two lines, documents only (part b's list, line 57). The lead decides, as for items 41, 45 and part b.
- `tests/test_beta_relay.py`: Beta's relay; this landing does not change `docs/exchange/LEDGER.md`. Not opened, not run (relay tests are refused by the session's rules).
- `tests/test_ll_feature_settings.py`: names no changed path (`/bin/grep -c` of the changed names: 0); it is the fixture module that lines 39 and 41 import (`tests/test_ll6_inference_bundle.py:160`, `tests/test_ll8_attribution_cycle.py:328`); its own run is host-dependent and left 2,928 files in its clone (`docs/drafts/b150_landing_prep_20261222/PROOF_RECORD.md:65`). Not on this list.
- `scripts/diagnostics/e2e_walk_forward_selftest.py`: names no changed path (`/bin/grep -c`: 0); a self-test that loads every core with LightGBM and leaves `data/` behind (earlier proofs; item 17's list: "never run"). Not on this list.

## Files that are not run

- Helpers that are hits of A but are not tests: `tests/attack_s418a/s418a_writes.py`, `tests/b123_d4_lock_probe.py`, `tests/fixtures/l5_fresh_process_probe.py` (each says "Not a test"; started by other lines), `tests/fixtures/run4_pin_harness.py`, `tests/fixtures/run4_search_fixture.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py`, `tests/fixtures/e2e_vote_harness_rev5.py.txt`, `tests/fixtures/run4_clean_control_69ca910.txt`, `tests/fixtures/run4_launch.sh`.
- `tests/capture_run4_clean_control.py`, `tests/capture_run4_search_control.py` (capture a control from a named old commit, "run ONCE"), `tests/run4_prelaunch_provenance_check.py` (a dry-run provenance check of Run 4, not a test).
- `docs/drafts/step5_b94_20261210/probe_s272a/test_attack4_s272a.py`: under `docs/`, outside the scope, as in round A's list.
- The round A files on round A's list that name none of item 59's paths (`gate12_launch.sh`, round A's own tests, item 17's files): not on this list.
- The builders' and attackers' probes (`/tmp/la59-proof`, `/tmp/lo59-proof.*`, l114a's and l123a's attack files): not in the repository.

## Known reds, to compare with BASE

- **The package's own files:** line 51 `tests/test_retrain_histories.py` (new): compare with **120 passed**; line 96 `tests/test_watcher_trigger_approval.py`: **232 passed**; line 95 `tests/test_watcher_safety_repairs.py`: **21/21** (BASE, part b alone, is 21/21 with R3-SCAN at 4; the package without the correction was 20/21, l123a GAP 1); line 11 `tests/test_attack_s467a_b143_b144.py`: 26 passed; line 98 `tests/test_why_report_flags.py`: only `test_argv_builders_unchanged` ran with item 59 (1 passed); the whole file is compared with BASE.
- **Red on main by earlier records** (same text expected in BASE and NEW): `tests/test_grading_link.py` G61 (item 9's proof on VM101: 61 passed, 1 failed); `tests/test_loop_entry_replay.py` E09 and E28 (round A, VM101); `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (part b's list; item 9's SER8 proof); `tests/test_s172_run4_routing_patch.py` 25/26 (its fixture's `_StubDB` has no `select_step1_search`); `tests/attack_s299a/test_s299a_attacks.py` 7 (round A's list); `test_watcher_agent.py` 2 (round A's list); `tests/test_s172_admission_binding.py` 9 (round A's list); red in item 9's SER8 proof on BASE too: `tests/test_pwc_backup_stage3.py`, `tests/test_s172_resolved_execution_set.py` (host name), `tests/test_seed_domain_cursor_amendment.py`, `tests/test_step1_search_record_stage1.py` (CuPy; the clone's `daily3.json`); `tests/test_s172_d6_2_checkpoint_reconciliation.py` (round A's list, B161 BASE).
- **Red only where the setting or machine in the notes is missing:** `tests/test_c13_audit_result_g.py` GA2 without `G_BASE_ROOT`; `tests/test_step23_auto_proof.py` off VM101; `tests/test_s172_phase6_p05_dataset_authority.py` (live dataset; the owner's harness, not run by him for landings, item 9's record).
- **With activation settings only:** `tests/test_b35_step2_pin_default.py::test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` goes red with configuration step 2 (READY, "Order of settings"); with the shipped settings it passed (cx-la59, l123a). B196 changes this file before this landing.
- **Round A's expected red** in `tests/test_why_report_flags.py::test_argv_builders_unchanged` "as delivered" (round A's list, row note) was settled by the two strings (round A's HAND_LANDING step 0); with item 59 it passed (cx-la59, l123a).

Nothing here measures hit rate.
