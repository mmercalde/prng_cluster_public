# Proof list for the B137 landing (s723a, 2026-12-23)

Made on `ea7e1b2`, on a throwaway index holding `ea7e1b2` plus `package_b137_land.diff` (no checkout). **Nothing here was run by s723a.**
NEW only, on a clone whose HEAD is one local commit equal to the staged tree. New reds are compared with the BASE cache of the main commit it
lands on (owner rule 2026-12-15 18:00). **61 rows: 62 test files and `scripts/todo_landing_check.py` (row 61 holds three core files).**

## How the list was made

- **Changed paths:** the 20 of the package, plus `docs/TODO_CONSOLIDATED.md` and the record files under `docs/drafts/`.
- **Search, on the index with the package applied** (`GIT_INDEX_FILE=<scratch>/idx git grep --cached -lE PATTERN -- tests/`):
  `run_step3_full_scoring` 32 files, `run_scorer_meta_optimizer` 13, `scripts_coordinator` 28, `step3_results` 6, `parameter_registry` 9,
  `watcher_applied_types` 6, `full_scoring\.json` 5, `_b137_r2_driver` 2, `attack_s438a` 2, `\b(TODO_CONSOLIDATED|todo_landing_check)\b` 9.
  The 14 entries of `docs/PROOF_CORE_LIST.md` were added, and so were the users of three helpers that name a changed path
  (`tests/fixtures/loop_replay/loop_harness.py`, `tests/attack_s404a/_s404a_common.py`, `tests/attack_s404a/ns_case.py`). Union: 71 files.
- **Left out (9):** seven helpers that are not test files (`tests/_b137_r2_driver.py`, `tests/attack_s438a/_driver.py`, `tests/attack_s404a/ns_case.py`,
  `tests/attack_s404a/_s404a_common.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/run4_launch.sh`, `tests/mutate_e2e_grader.py`;
  each runs inside a listed file); `tests/test_cache_policy_v7.py` (it names `run4_launch.sh` only, in a comment, and reads `/home/michael/run4_launch.sh`
  outside the repository); `tests/attack_s387a/test_s387a_attacks.py` (it names only the landing checker, which does not change; as in B156's and the
  transport's lists). The three `loop_harness.py` users are kept to be safe: the harness names Steps 2 and 3 by file name only (`:511-512`).
- **Forms.** `sc`: `python3 -B -u FILE ARGS`. `py`: `python3 -B -m pytest -q -p no:cacheprovider --basetemp=<proof folder>/pt_<suite> FILE`.
  The form was chosen by reading: `py` where the file has `def test_` functions (pytest collects them), `sc` where it has none and has a `__main__` block.
  No file had neither.
- **Where.** "VM101" where a READY or Beta says the file needs VM101 (`READY_b137_r4c.md` "Suites"; Beta R2 `:115-116`; the core list for
  `test_step23_auto_proof.py`). "any" = VM101, the Kamrui (4 GB, `MemoryMax=4G`, `MemorySwapMax=0`) or SER8 (6 GB cap). Not measured here.
- **Beta R2 asks for the six Step 2 suites on the final bytes** (`docs/exchange/from_beta/X-B137-DEAD-RIG_R2_BETA_REVIEW.md:116`: "Retain the six-suite
  comparison on the final bytes in the landing proof. Earlier results do not establish it."): rows 32, 42, 47, 48, 50 and 51 below, with BASE and NEW.
- **The grep column** counts words in the file, on the index with the package: fixed paths into the main tree (`distributed_prng_analysis`), and
  `daily3*.json`, `lottery_data`, `pointer*`, `ledger*`, `seal*`. A hit is a word, not a read; the lines of the main-path hits were read and are
  described. Files with no hit say "none".
- **Expected:** from `READY_b137_r4c.md` (s672a, the Kamrui, on `d1ec02e` plus the package), from Beta R2 `:115-117`, or "owed".

| # | Why | File | Form | Arguments / note | Where | Grep (main path; data words) | Expected |
|---|---|---|---|---|---|---|---|
| 1 | core | `scripts/todo_landing_check.py` | sc | `--base <BASE> --include-untracked` | any | none; reads git history, runs in NEW only | pass; also in `stage_b137.sh`, check E |
| 2 | package (new) | `tests/test_b137_dead_rig.py` | py | | any | `/home/michael/distributed_prng_analysis/` as the stub ssh's remote base string (`:73`, `:185`, `:193`, `:241`); no data word | 94 passed |
| 3 | package (new) | `tests/test_b137_fix_r2.py` | py | | any | none; none | 82 passed |
| 4 | package (new) | `tests/test_b137_fix_r3.py` | py | | any | none; none | 24 passed |
| 5 | package (new) | `tests/test_b137_fix_r4.py` | py | | any | none; none | 47 passed |
| 6 | package (new) | `tests/test_b137_fix_r4b.py` | py | | any | none; none | 57 passed |
| 7 | package (new) | `tests/test_b137_fix_r4c.py` | py | | any | none; none | 55 passed |
| 8 | package (new) | `tests/attack_s438a/test_attack_s438a.py` | py | | any | none; none | 19 passed, 2 expected failures |
| 9 | package (changed) | `tests/test_item4b_input_binding.py` | sc | | any | none; none | gates 35/35, mutants 33/33 |
| 10 | package (changed) | `tests/test_s50c_c5_c1.py` | py | | any | none; none | 8 passed |
| 11 | package (changed) | `tests/test_step3_history_guard.py` | py | | any | none; none | 139 passed |
| 12 | package (changed); names the to-do list | `tests/test_step3_stale_chunk_repro.py` | sc | `--out logs/proof_b137/step3_stale_chunk_repro`; never in two lanes at once (`/dev/shm/prng`) | any | `CONF_BASE = "/home/michael/distributed_prng_analysis"`, the generator's remote base string (`:81`, `:227`, `:234`); none | 15/15 |
| 13 | names Step 3 | `tests/attack_s293a/test_s293a_attacks.py` | py | | any | none; none | owed |
| 14 | names Step 3 | `tests/attack_s299a/test_s299a_attacks.py` | py | | any | none; none | owed |
| 15 | names Step 3 | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | py | | any | none; none | 11 passed |
| 16 | names the coordinator | `tests/attack_s404a/test_attack_s404a.py` | py | | any | none; none | owed |
| 17 | names Step 3 | `tests/test_attack_s451a_b143_b144.py` | py | | any | none; none | owed |
| 18 | names Step 3 | `tests/test_attack_s478a_b143_b144.py` | py | | any | none; none | owed |
| 19 | names Step 3 | `tests/test_attack_s488a_b143_b144.py` | py | | any | none; none | owed |
| 20 | core | `tests/test_b106_finalizer_alias_guard.py` | py | | any | none; `POINTER_NAME` 5 | owed |
| 21 | core | `tests/test_b107_trial_end_flush.py` | py | | any | none; `daily3.json` 1 | owed |
| 22 | names the to-do list | `tests/test_b136_step5_all_families_failed.py` | py | | any | none; `lottery_data` 3 | owed |
| 23 | names the registry and the applied types | `tests/test_b150_nn_nan_fill.py` | py | | any | none; none | owed |
| 24 | names the registry and the applied types | `tests/test_b150_r2c_s481a.py` | py | | any | none; `lottery_data` 1 | owed |
| 25 | core | `tests/test_b39_s149_no_alias_write.py` | py | | any | none; `POINTER_NAME` 2 | owed |
| 26 | core | `tests/test_benching_switch.py` | py | | any | none; `lottery_data` 1 | owed |
| 27 | names Step 3 | `tests/test_e2e_vote_harness.py` | sc | | any | none; `seal*` 49 | owed |
| 28 | names Step 3 and the coordinator | `tests/test_item4c_history_binding.py` | sc | | any | none; `lottery_data` 2 | owed |
| 29 | through `loop_harness.py` | `tests/test_loop_entry_replay.py` | py | | any | none; `ledger*` 35, `seal*` 34, `pointer` 12 | owed |
| 30 | through `loop_harness.py` | `tests/test_loop_wiring.py` | py | | any | none; `ledger*` 13, `pointer` 5, `sealed` 4, `daily3_current.json` 4 | owed |
| 31 | names the coordinator | `tests/test_owner_land_cwd_guard.py` | py | | any | none; none | owed |
| 32 | Beta's six; names Step 2 and Step 3 | `tests/test_item4_step2_reach.py` | sc | BASE and NEW | **VM101** | none; `lottery_data` 2 | 77/80 on the Kamrui with the package and without it: red `G1.step5_off_log_identical`, `G9.c1_suite`, `G9.c2_suite`; Beta saw 79/80 (G1 only) on VM101 for older bytes |
| 33 | names the to-do list | `tests/test_proof_select.py` | py | | any | none; none | owed |
| 34 | names the to-do list | `tests/test_proof_select_measured.py` | py | | any | none; none | owed |
| 35 | core | `tests/test_r19_score_carryover.py` | py | | any | none; `lottery_data` 1 | owed |
| 36 | names the registry and the applied types | `tests/test_registry_diaglevel.py` | sc | | any | none; none | owed |
| 37 | core | `tests/test_registry_ll_register.py` | py | `E2E_SELFTEST_DIR` in the proof folder | any | none; `daily3.json` 1 | owed; `test_ll_argv_behaviour` red on main (B156's list) |
| 38 | core | `tests/test_registry_repair.py` | py | | any | `MAIN = ~/distributed_prng_analysis` (`:33`), read only through `git -C MAIN show <commit>:<path>` (`:50`): needs the main checkout's history | owed |
| 39 | names Step 3 and the coordinator | `tests/test_s295a_lock_and_trap.py` | py | | any | none; none | owed |
| 40 | names Steps 2 and 3 | `tests/test_s297a_run_dir.py` | py | | any | none; none | 8 passed |
| 41 | names the to-do list | `tests/test_s81b_stale_chunk_off.py` | sc | `--out logs/proof_b137/s81b` | any | none; none | owed |
| 42 | Beta's six; names Steps 2 and 3 | `tests/test_s57f_step23_fixup.py` | py | BASE and NEW | **VM101** | none; none | the same 18 errors with and without the package (Kamrui); Beta: 3 failed in the three files 42, 47, 48 together, on main and the package alike, `Operation not permitted` in collection |
| 43 | names the to-do list | `tests/test_selfplay_trend_record.py` | sc | reads old commit `f66b534`, so a full clone | any | none; none | owed |
| 44 | names the coordinator | `tests/test_step1_b123_d4_s424a_ofd.py` | py | | any | none; none | owed |
| 45 | names Steps 2 and 3 | `tests/test_step23_runtree_endpoints_build.py` | py | | any | `LEGACY_MAIN = "/home/michael/distributed_prng_analysis"`, "string only; never touched" (`:37`); `pointError` 2 | 73 passed |
| 46 | names the to-do list | `tests/test_step6_open_items_h2_s5_a6.py` | py | | any | none; none | owed |
| 47 | core; Beta's six | `tests/test_step23_auto_proof.py` | py | BASE and NEW | **VM101** (the rig map names its host name) | none; none | the same 13 names red with and without the package (Kamrui) |
| 48 | Beta's six; names Steps 2 and 3 | `tests/test_step23_runtree_endpoints_proof.py` | py | BASE and NEW | **VM101** | none; none | the same 12 names red with and without the package (Kamrui) |
| 49 | names the coordinator | `tests/test_step2_b17_results_tree.py` | py | BASE and NEW | **VM101** | asserts that nothing is written under `$HOME/distributed_prng_analysis` (`:317-323`); `:172` is mutant text | owed (READY_b137_r4c "still to run on VM101") |
| 50 | Beta's six; names Step 2 and the coordinator | `tests/test_step2_launcher_c1.py` | sc | BASE and NEW | **VM101** | none; none | Beta: 22/22, 18/18 mutants detected, output to a temporary folder |
| 51 | Beta's six; names Step 2 | `tests/test_step2_provenance.py` | py | BASE and NEW | **VM101** | `Path.home()/"distributed_prng_analysis"/"scorer_trial_results"`, stat only, to check its time did not change (`:86-87`); none | 13 passed |
| 52 | names Steps 2 and 3, the coordinator and the manifest | `tests/test_step2_recheck_inputs_s109f.py` | sc | | **VM101** (`I-RUNTREE` needs a run folder) | none; none | Beta: 42/42 with `R-SAME` and `I-RUNTREE`; the Kamrui: 41/42, `I-RUNTREE` red with and without the package |
| 53 | core | `tests/test_switch_check.py` | py | `E2E_SELFTEST_DIR` in the proof folder | any | `MAIN_TREE = ~/distributed_prng_analysis` (`:36`), read through `git show 41ad509:...` (`:171`), and `MAIN_TREE/data/x` in a list at `:555` (not read here) | owed |
| 54 | names the registry | `tests/test_switch_check_units.py` | py | | any | none; none | owed |
| 55 | names the to-do list | `tests/test_todo_landing_check.py` | py | | any | none; none | owed |
| 56 | names Step 3 and the applied types | `tests/test_walk_forward_gate_apply.py` | py | | any | none; `pointer` 48, `seal*` 12 | owed |
| 57 | core | `tests/test_walk_forward_gate_core.py` | py | | any | none; `seal*` 11, `ledger` 3 | owed |
| 58 | names the applied types and the manifest | `tests/test_watcher_applied_record.py` | py | | any | none; `ledger` 1, `daily3.json` 1 | owed; round 3's proof saw N12 red under load and 44 passed alone (request limit 6) |
| 59 | names Step 3 and the manifest | `tests/test_watcher_b143_b144.py` | py | | any | none; none | owed |
| 60 | names the manifest | `tests/test_watcher_b143_b144_proposal.py` | py | | any | none; none | owed |
| 61 | core | `tests/test_why_report_flags.py`, `tests/test_watcher_dispatch_nollm_notify.py`, `tests/test_watcher_retries_zero_r18.py` | py | one row for three core files, each run alone | any | none; `pointer` 1 (why_report), `pointer_winner_report` 11 (retries) | owed |

Row 61 holds three files, so the count of files is 63: 62 test files and the landing check. (`tests/test_switch_check.py`, row 53, and
`tests/test_registry_repair.py`, row 38, are core entries that also name the registry.)

**Order on one machine:** rows 12 and 41 use `/dev/shm/prng`; never both at once. The four Kamrui rules hold (one test process per scope,
at most four jobs, 6 GB free before each). No file in the list was given a dataset, pointer, ledger or seal path by s723a; the words counted
above are in the tests' own fixtures, read by the suites, not by this job. The core suites read the dataset copies at the clone's root (B156's
list); a fresh clone needs them copied (memory note: three ignored `daily3*.json` files), which is the finisher's step, not this job's.
