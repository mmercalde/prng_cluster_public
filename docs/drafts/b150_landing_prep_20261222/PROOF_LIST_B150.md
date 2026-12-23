# B149 + B150 landing: targeted proof list (s535a)

Base: 381be5316c9bdb1930c4517639637445ac6bb8c1

For the owner, before anything runs. Runner: `run_b150_proof.sh` (same folder; `bash -n` ok; **not run**). Rule: CLAUDE.md
proof routine item 1 (owner 2026-12-15): every test file that imports or names a changed path, every test file the
package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE comes from the main-sha cache.
land_defaults is in: Step 5 changes (RF:2091).

What lands: `package_s535a.diff` (96 files: 8 code files, 2 changed and 11 new test files, `docs/TODO_CONSOLIDATED.md`,
earlier rounds' drafts) and this folder. Full path list: `landing_paths.txt`.

## How each run form was checked

Per file, in this worktree (BASE + package + the new test): `~/venvs/torch/bin/python3 -B -m pytest --collect-only -q
-p no:cacheprovider <file>` with threads 2, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1` (and
`PYTHONPATH=tests` for the two `test_s115_*` files). At least one test collected: **py**. None (rc 5): **sc**, run as
`python3 -B -u <file> <args>`. 65 py, 20 sc; the 20 rc-5 files are exactly the runner's `sc` test lines. Logs:
`~/s535a_scratch/collect/`. Arguments and environment: read in each file (`grep -n` for `os.environ`, `getenv`,
`add_argument`, `required=True`, `startswith(str(REPO`, `Popen`, `daemon`, `unshare`, `/dev/shm`, worker script names;
then the lines read). The worktree's `git status --porcelain --ignored` was unchanged by the collection.

## The greps per changed path

`grep -rlE "\b<p>\b" tests/ --include=*.py` in this worktree: `parameter_registry` 8 files, `watcher_applied_types` 5,
`meta_prediction_optimizer_anti_overfit` 50, `inference_bundle` 13, `prediction_generator` 29, `train_single_trial` 22,
`nn_nan_fill` 9, `step2_config` 28; union 82. `docs/TODO_CONSOLIDATED.md` (changed by the to-do edit):
`grep -rlE "TODO_CONSOLIDATED|todo_landing_check" tests/ scripts/` (group C, as in the B193 list).

**Left out by name (helpers, not suites; each is loaded by a listed file):** `tests/bench_switch_mutants.py`,
`tests/ch14_wave1_mutants.py`, `tests/ch14_wave2_mutants.py`, `tests/ll6_step6_runner.py`, `tests/mutate_e2e_grader.py`,
`tests/s115_step5_tree.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/wf_gate/u2/fake_wf.py`,
`tests/fixtures/wf_gate/u2/harness.py`; `tests/attack_s387a/test_s387a_attacks.py` and `scripts/proof_select.py` (name the
to-do file only, as in the B193 list).

Groups: **A** test files that name a changed code path or that the package adds or changes (67). **B**
`docs/PROOF_CORE_LIST.md` (14; six core files also name a changed path and run once, in B). **C** test files that name
`docs/TODO_CONSOLIDATED.md` and are not in A or B (5). 86 files, 87 runner lines (land_defaults runs `--part single` and
`--part compare`).

Marks: **W** starts a Step 2/3 worker or the Step 3 shell (CPU, stubs for remote nodes), or runs the worker function
in-process; **D** starts a daemon thread or long-lived child processes; **G** needs a GPU: none (every file sets or
inherits `CUDA_VISIBLE_DEVICES=''`; `test_e2e_vote_harness.py --gpu` is never passed); **R** opens a real file: none
in the runner's form (`test_ll_feature_settings.py --runh-root` would; not passed). "Writes under the repo" = the clone's
git-ignored `data/` or `logs/`. Column WD = yes for W or D: `PROOF_SPLIT=wd` runs only those on a second machine,
`PROOF_SPLIT=nowd` the rest. Phase 2 = alone, after phase 1.

**Red on main:** run here only where marked. Everything else is "not run": its BASE result comes from the main-sha
cache. Settings marked "runner" are set by `run_b150_proof.sh` for every file, each under its own OUT folder:
`TMPDIR`, `E2E_SELFTEST_DIR`, `GRADING_SELFTEST_DIR`, `WL_SELFTEST_DIR`, `WF_GATE_BLIND_ROOT`, `U3_TEST_TMP`,
`S88_FORCE_LGBM_CPU=1`, threads 2, ssh/scp/rsync shims.

## The list

| # | Grp | File | Form | Collected | Arguments / environment | Marks and notes | Phase | WD | Red on main? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/attack2_item7/test_gate_core.py` | py | 40 | none | — | 1 | — | not run |
| 2 | A | `tests/attack2_item7/test_io_apply.py` | py | 17 | none | D (two `python -c` children, `:332`, `:347`) | 1 | yes | not run |
| 3 | A | `tests/attack_s331a/test_attack_s331a_b136.py` | py | 35 | none | — | 1 | — | not run |
| 4 | A | `tests/test_1b_step6_nn_refusal.py` | **sc** | 0 | `--out <OUT>/st/<name>/s6nn` (optional; must be empty, `:525`; default a mkdtemp) | — | 1 | — | not run |
| 5 | A | `tests/test_b136_step5_all_families_failed.py` | py | 210 | none (`B136_MPO` optional) | — (fake `subprocess.run`) | 1 | — | green on BASE (run here: 210 passed) |
| 6 | A | `tests/test_b149_attack_s472a.py` | py | 22 | none (`B149_MPO`, `S472A_STRICT` optional; two strict xfails F1, F4) | real Step 5 child on synthetic files | 1 | — | absent on main (new in the package); NEW green here |
| 7 | A | `tests/test_b149_long_int_guard.py` | py | 35 | none (`B149_MPO` optional) | real Step 5 child on synthetic files | 1 | — | absent on main (new in the package); NEW green here |
| 8 | A | `tests/test_b150_attack_s518a.py` | py | 29 | none (`B150_ROOT` optional) | — | 1 | — | absent on main (new in the package); NEW green here |
| 9 | A | `tests/test_b150_fill_module_pin.py` | py | 2 | none (`B150_ROOT` optional) | — | 1 | — | absent on main (new in the package); NEW green here |
| 10 | A | `tests/test_b150_fix_s512a.py` | py | 26 | none (`B150_ROOT` optional) | real Step 5 child on synthetic files | 1 | — | absent on main (new in the package); NEW green here |
| 11 | A | `tests/test_b150_nn_nan_fill.py` | py | 24 | none (`B150_ROOT` optional) | real Step 5 child on synthetic files | 1 | — | absent on main (new in the package); NEW green here |
| 12 | A | `tests/test_b150_r2c_s481a.py` | py | 13 | none (`B150_ROOT` optional) | real Step 5 child on synthetic files | 1 | — | absent on main (new in the package); NEW green here |
| 13 | A | `tests/test_b150_r3_attack_s496a.py` | py | 36 | none | — | 1 | — | absent on main (new in the package); NEW green here |
| 14 | A | `tests/test_b150_r3b_s499a.py` | py | 9 | none | — | 1 | — | absent on main (new in the package); NEW green here |
| 15 | A | `tests/test_b150_selfplay_nan_token_s492a.py` | py | 1 | none | `git archive` of an old base into tmp_path | 1 | — | absent on main (new in the package); NEW green here |
| 16 | A | `tests/test_b150_trainer_fill_fixed_numbers.py` | py | 4 | none (`B150_ROOT` optional) | — | 1 | — | absent on main (new in the package); NEW green here |
| 17 | A | `tests/test_b94_compare_failure_paths.py` | py | 26 | none | — | 1 | — | not run |
| 18 | A | `tests/test_b94_held_sidecar.py` | py | 86 | none | D (`Popen` children, `:235`, `:259`; `unshare -Urm`, `:439`) | 1 | yes | not run |
| 19 | A | `tests/test_b94_pair_restore.py` | py | 88 | none | — | 1 | — | not run |
| 20 | A | `tests/test_ch14_diag_land_defaults.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/ld_<part>` (required, a NEW folder under the clone's `data/`, `:1524`), `--part single` and `--part compare` (two lines); `S88_FORCE_LGBM_CPU=1` (runner) | writes under the repo (`data/`, git-ignored); checks the clone's `git status --ignored` before/after; CatBoost uses every core: alone | 2 | — | green on BASE (run here: single 104/104 gates, compare 36/36) |
| 21 | A | `tests/test_ch14_diag_land_defaults.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/ld_<part>` (required, a NEW folder under the clone's `data/`, `:1524`), `--part single` and `--part compare` (two lines); `S88_FORCE_LGBM_CPU=1` (runner) | writes under the repo (`data/`, git-ignored); checks the clone's `git status --ignored` before/after; CatBoost uses every core: alone | 2 | — | green on BASE (run here: single 104/104 gates, compare 36/36) |
| 22 | A | `tests/test_ch14_diag_wave1.py` | py | 37 | none (`CH14_CODE_ROOT`, `CH14_BASE_REV` optional) | trees and NN fits: alone | 2 | — | not run |
| 23 | A | `tests/test_ch14_diag_wave2.py` | py | 37 | none (`CH14_CODE_ROOT` optional) | trees and NN fits: alone | 2 | — | not run |
| 24 | A | `tests/test_e2e_vote_harness.py` | **sc** | 0 | `--out-root <NEW>/data/proof_b150/e2e_vote` (default under the clone's `data/`, `:1531`); never `--gpu` | W (the real `full_scoring_worker.score_survivors` in-process, `:82`); D (daemon thread, `:721`); writes under the repo | 2 | yes | not run |
| 25 | A | `tests/test_e2e_vote_ordering.py` | **sc** | 0 | `--out-root <NEW>/data/proof_b150/e2e_order` | writes under the repo | 1 | — | not run |
| 26 | A | `tests/test_flag_model_binding.py` | py | 60 | none | — | 1 | — | not run |
| 27 | A | `tests/test_gate_fix_s306a.py` | py | 22 | none | — | 1 | — | not run |
| 28 | A | `tests/test_gate_fix_s312a.py` | py | 4 | none | — | 1 | — | not run |
| 29 | A | `tests/test_grading_code_gates.py` | **sc** | 0 | `--out <OUT>/st/<name>/gcg_out` (required, `:613`; refuses tmp roots) | W (`full_scoring_worker` in-process, `:353`) | 1 | yes | not run |
| 30 | A | `tests/test_grading_link.py` | py | 62 | `GRADING_SELFTEST_DIR` (runner) | reads git | 1 | — | known red on main: G61 (B193 runner text); not run here |
| 31 | A | `tests/test_hash_policy_b1_b6.py` | py | 12 | none | D (daemon writer thread `:1116`; `--enc-child` children `:1552`); writes `<NEW>/logs/test_hash_policy_b1_b6` (`:103`): alone | 2 | yes | not run |
| 32 | A | `tests/test_item4b_input_binding.py` | **sc** | 0 | `--out <NEW>/logs/proof_b150/item4b` (must be under the clone's `logs/`, `:1243`) | W (Step 3 shell and worker, stubs for remote nodes); checks `git status`; alone | 2 | yes | not run |
| 33 | A | `tests/test_item4c_history_binding.py` | **sc** | 0 | `--out <NEW>/logs/proof_b150/item4c` (under `logs/`) | W (real `run_step3_full_scoring.sh`, `:94`); alone | 2 | yes | not run |
| 34 | A | `tests/test_item4_step2_reach.py` | **sc** | 0 | `--out <NEW>/logs/proof_b150/item4_reach` (under `logs/`, `:15`) | W (`full_scoring_worker.main()` in a child, `:17`); alone | 2 | yes | not run |
| 35 | A | `tests/test_ll6_inference_bundle.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/ll6` (required, under `data/`, `:478`) | writes under the repo; `--jobs 3` default: alone | 2 | — | not run |
| 36 | A | `tests/test_ll7_signed_attribution.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/ll7` (required, under `data/`, `:192`) | writes under the repo: alone | 2 | — | not run |
| 37 | A | `tests/test_ll8_attribution_cycle.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/ll8` (required, under `data/`) | writes under the repo: alone | 2 | — | not run |
| 38 | A | `tests/test_ll_feature_settings.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/llfs` (required, under `data/`, `:580`); never `--runh-root` (it reads `~/skipsw_run_thr3030/daily3.json`, a real file, `:47`, `:657`) | writes under the repo; 6 workers: alone | 2 | — | not run |
| 39 | A | `tests/test_loop_entry_replay.py` | py | 12 | none | reads git status; known red on main E09, E28 (B193 runner) | 1 | — | known red on main: E09, E28 (B193 runner text); not run here |
| 40 | A | `tests/test_loop_wiring.py` | py | 10 | none (`LOOP_BASE_REV` default) | reads git | 1 | — | not run |
| 41 | A | `tests/test_r16_holdout_window.py` | py | 13 | none | — | 1 | — | not run |
| 42 | A | `tests/test_r22_catboost_final_fit_settings.py` | py | 5 | none (`R22_SKIP_MUTANTS` optional) | real Step 5 children, CatBoost: alone | 2 | — | not run |
| 43 | A | `tests/test_r22_lightgbm_final_fit_settings.py` | py | 6 | none (`R22_SKIP_MUTANTS` optional) | real Step 5 children, LightGBM: alone | 2 | — | not run |
| 44 | A | `tests/test_r22_nn_final_fit_settings.py` | py | 9 | none | real Step 5 children | 1 | — | not run |
| 45 | A | `tests/test_registry_diaglevel.py` | **sc** | 0 | none | — | 1 | — | not run |
| 46 | A | `tests/test_s115_step5_split_seed.py` | py | 10 | `PYTHONPATH=<NEW>/tests` (runner; `import s115_step5_tree`, `:51`) | — | 1 | — | not run |
| 47 | A | `tests/test_s115_study_reuse.py` | py | 31 | `PYTHONPATH=<NEW>/tests` (runner; `:69`) | — | 1 | — | not run |
| 48 | A | `tests/test_s81b_stale_chunk_off.py` | **sc** | 0 | `--out <NEW>/logs/proof_b150/s81b` (under `logs/`, `:756`) | W (Step 3 shell and worker); checks git status: alone | 2 | yes | not run |
| 49 | A | `tests/test_selfplay_nn.py` | py | 1 | none | W (`selfplay_fold_worker`); D (`Popen` wrappers); writes `<NEW>/data/selfplay_nn_v2_tests` (`:4088`): alone | 2 | yes | not run |
| 50 | A | `tests/test_step1_screen.py` | **sc** | 0 | none | writes `<NEW>/data/test_step1_screen` (`:51`, removed at end); mutant children: alone | 2 | — | not run |
| 51 | A | `tests/test_step2_b17_results_tree.py` | py | 16 | none | W (`scorer_trial_worker.py` as processes, `:640`); D (`Popen`, `unshare`): alone | 2 | yes | not run |
| 52 | A | `tests/test_step2_provenance.py` | py | 13 | none | W (a test double of `scorer_trial_worker.py`) | 1 | yes | not run |
| 53 | A | `tests/test_step2_worker_c2.py` | **sc** | 0 | none (`STEP2_TEST_BASE` optional) | W (`scorer_trial_worker.py`, `:69`) | 1 | yes | not run |
| 54 | A | `tests/test_step5_old_vmap_guard.py` | py | 33 | none (`STEP5_GUARD_*` optional) | W (`nn_gpu_worker.py` run as a script, CPU, `:26`); writes `<NEW>/data/step5_vmap_guard_tests` (`:116`) | 1 | yes | not run |
| 55 | A | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | none | writes `<NEW>/logs/test_step6_open_items_h2_s5_a6`; LightGBM ignores the thread limit: alone (B193 list) | 2 | — | not run |
| 56 | A | `tests/test_switch_check_units.py` | py | 5 | none | — | 1 | — | not run |
| 57 | A | `tests/test_walk_forward_gate_apply.py` | py | 78 | `U3_TEST_TMP` (runner; default `/var/tmp`, `:41`) | D (`start_new_session` child, `:329`) | 1 | yes | not run |
| 58 | A | `tests/test_walk_forward_gate_attack_apply.py` | py | 48 | `U3_TEST_TMP` (runner) | — | 1 | — | not run |
| 59 | A | `tests/test_walk_forward_gate_attack_bar.py` | py | 13 | none | — | 1 | — | not run |
| 60 | A | `tests/test_walk_forward_gate_blind.py` | py | 226 | `WF_GATE_BLIND_ROOT` (runner; default `~/.cache/tfm_wf_gate_blind`, `:52`) | D (lock-holder child, `:582`); writes `<NEW>/data/wf_gate/` (`:1364`) | 1 | yes | not run |
| 61 | A | `tests/test_walk_forward_gate_e2e.py` | py | 10 | none | writes `<NEW>/data/wf_fast_*` (`:110`) | 1 | — | not run |
| 62 | A | `tests/test_walk_forward_gate_loop_hook.py` | py | 17 | `U3_TEST_TMP` (runner) | D (lock-holder child, B193 list) | 1 | yes | not run |
| 63 | A | `tests/test_walk_forward_gate_owner_s104a.py` | py | 15 | none | — | 1 | — | not run |
| 64 | A | `tests/test_walk_forward_gate_s99f3.py` | py | 5 | `U3_TEST_TMP` (runner) | — | 1 | — | not run |
| 65 | A | `tests/test_watcher_applied_record.py` | py | 44 | none | D (two concurrent children, `:720`) | 1 | yes | not run |
| 66 | A | `tests/test_watcher_b109_loopback.py` | py | 219 | none | D (`sleep 300` children, `:1003`, `:1273`) | 1 | yes | not run |
| 67 | A | `tests/test_watcher_loop_lane_a.py` | **sc** | 0 | `WL_SELFTEST_DIR` (runner; default under `data/`) | D (loop and Chapter 13 stub children, B193 list) | 1 | yes | not run |
| 68 | A | `tests/test_why_report_runner.py` | **sc** | 0 | `--out <NEW>/data/proof_b150/why_runner` (required, under `data/`, `:351`) | D (`sleep 60` child, `:832`); writes under the repo: alone | 2 | yes | not run |
| 69 | B | `scripts/todo_landing_check.py` | **sc** | — | `--base <BASE_ROOT HEAD> --include-untracked`. Always NEW | reads git + docs. Red on main: B78, B192, C25 (run here) | 1 | — | red on main (run here): B78, B192, C25 say "this commit" |
| 70 | B | `tests/test_why_report_flags.py` | py | 32 | none | — | 1 | — | not run |
| 71 | B | `tests/test_switch_check.py` | py | 15 | `E2E_SELFTEST_DIR` (runner) | reads git | 1 | — | not run |
| 72 | B | `tests/test_registry_repair.py` | py | 5 | none | — | 1 | — | not run |
| 73 | B | `tests/test_registry_ll_register.py` | py | 9 | `E2E_SELFTEST_DIR` (runner; default under `data/`, `:61`) | reads git + docs; known red on main `test_ll_argv_behaviour` (B193 runner) | 1 | — | known red on main: `test_ll_argv_behaviour` (B193 runner text); not run here |
| 74 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | — | 1 | — | not run |
| 75 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | 1 | — | not run |
| 76 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | none | — | 1 | — | not run |
| 77 | B | `tests/test_step23_auto_proof.py` | py | 21 | none | W (Step 2/3 scripts under `unshare`, CPU stubs, fake ssh; B193 list) | 1 | yes | not run |
| 78 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | none | — | 1 | — | not run |
| 79 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | none | — | 1 | — | not run |
| 80 | B | `tests/test_benching_switch.py` | py | 30 | none | snapshots `git status`: alone (B193 list) | 2 | — | not run |
| 81 | B | `tests/test_r19_score_carryover.py` | py | 17 | none | — | 1 | — | not run |
| 82 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | none | — | 1 | — | not run |
| 83 | C | `tests/test_proof_select.py` | py | 287 | none | reads git + docs | 1 | — | not run |
| 84 | C | `tests/test_proof_select_measured.py` | py | 34 | none | reads git + docs | 1 | — | not run |
| 85 | C | `tests/test_selfplay_trend_record.py` | **sc** | 0 | none | reads git | 1 | — | not run |
| 86 | C | `tests/test_step3_stale_chunk_repro.py` | **sc** | 0 | `--out logs/proof_b150/step3_stale_chunk_repro` (relative, under `logs/`) | W (Step 3 shell and worker); alone | 2 | yes | not run |
| 87 | C | `tests/test_todo_landing_check.py` | py | 23 | none. Always NEW | reads git + docs | 1 | — | not run |

## Runner

`run_b150_proof.sh NEW_ROOT BASE_ROOT OUT`. Refuses: the main checkout or a folder inside it; a NEW or BASE that is
not the top of a work tree; BASE not at `381be53` or not clean or holding the package; NEW without the package, the new
test or row B199; NEW already holding `data/proof_b150` or `logs/proof_b150`; OUT under a tmp root, inside a work tree,
or already used. One process per file, at most two at once (phase 1), phase-2 files one at a time; one log and one
exit code per file (`OUT/logs`, `OUT/rc`); `OUT/SUMMARY.md` table; NEW and BASE `git status` before and after.
Options: `PROOF_GROUPS`, `PROOF_SPLIT=all|wd|nowd`, `GUARD` (seconds per file, default 7200).
