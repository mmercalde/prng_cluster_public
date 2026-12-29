# READY s935a: B1 (one row number in a cumulative generation) and B2 (session sets from the dataset)

Base: 5af2b7970eccbdee00484996983abff775ea18e2 (checked first: `git rev-parse --short=7 HEAD` = 5af2b79)
Proof and scratch folders: `/tmp/s935a_work.0Bn9ik` (BASE and NEW `git archive` trees, logs, planted-fault script).
It is removed at the end of this job (see the last section). No other folder was used.

**No conflict with the seven cases or with a ruling on record. Nothing is stopped.** Limits are below.

## Prior record
The page `PRIOR_s935a.md` (this folder) has the searches, their scopes, the labels and what was not searched.
In short: B1 and B2 are ALREADY RECORDED as gaps in the brief. No row of the master list names them. The forms
chosen here are NEW. No ruling changes: D6.2 §4.4 is kept, and the study tag copies the skip-delivery and anchor precedents.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s935a_inputs` gave rc=0 and printed nothing, so all files matched.
The one input, `in/gitenv15.sh`, was not used as it stands. It points at job s915a's folders and base 72128a7. I adapted it as
`logs_final/gitenv_s935a.sh` (see "How the trees were run").

## What TFM can do with this that it cannot do now
1. **B1.** Several Step 1 launches can add to one cumulative generation without two windows sharing a row number:
   fresh runs, `--resume-study` runs, checkpoint resumes, and any mix of them. Today the second launch numbers its
   rows from 1 again. Step 3's alignment check (`utils/sequence_alignment.py` `records_of`) then sees two windows
   under one number and stops. With the package, the launches chained in the test get 1, 2, 3, 4 (today 1, 1, 1, 2).
   Step 3's `attach` and `records_of` accept those numbers with the alignment on.
2. **B2.** Step 1 runs on a dataset with one session and samples only that session's set. Today a trial can draw
   "both" or the other session. On a one-session dataset, Step 1 fails such a trial or Step 3's `attach` refuses it.
   On a dataset that holds both sessions nothing changes: the same three sets in the same order, no study tag, the same call.

**What turns it on:** nothing. There is no switch, and both corrections are general.
- B1 acts whenever the run's folder (its cwd, where the finalizer publishes) already holds a published generation.
  **This includes real-draw runs.** A new real Step 1 run that adds to the cumulative generation numbers its rows
  above the generation's highest number instead of from 1. Step 6 reads that number but never keys by it
  (`prediction_generator.py:1797`). Chapter 13 only checks that it is a count (`chapter_13_orchestrator.py:154`).
- B2 changes nothing on a dataset that holds both sessions, which includes the real one. It acts only when a session is missing.

## The points, one by one
**B1, row number** (advisor's reading confirmed on the page)
- `window_optimizer_bayesian.py:716` `step1_generation_row_floor(output_root)` returns the highest `trial_number` among
  the rows of the current generation, or 0 when none is published. It reads them through the existing sha256-checked
  loader `_b123_load_generation`. There is no second counter and no new file.
- `window_optimizer_integration_final.py:4257-4270`: the D6.2 line `trial_counter = {'count': int(_d6_2_resume_record_ordinal_floor or 0)}`
  is byte for byte as before (D6.2's gate G-RESUME-INTEGRATED runs that line alone). A second line raises the counter
  to the generation's highest number. The D6.2 resume print names the real next number.
- **New stop:** a `current` pointer whose generation cannot be read stops Step 1 before its first trial, with
  `PriorGenerationError` "...cannot be read (...); Step 1 stops before its first trial rather than number its rows
  from 1 again". The launcher meets it: WATCHER, a practice run or a person. The finalizer would refuse the same
  generation at the end of the run anyway (`utils/run_finalizer.py:1316`, §9), so no run that would have published is lost.
- Tests: `test_two_and_three_chained_launches_get_different_numbers`, `test_chained_numbers_pass_step3_attach_and_records_of`,
  `test_checkpoint_resume_continues_above_checkpoint_and_generation`, `test_checkpoint_resume_without_generation_as_before`,
  `test_single_trial_numbers_from_one_as_before`, `test_unreadable_generation_stops_before_the_first_trial`,
  `test_collided_numbers_are_still_refused_by_records_of` (a control on the reader).

**B2, session sets**
- Configuration cannot do it. `session_options` is set in code only (`window_optimizer.py:213-219` at base) and is not
  read by `from_config`. A warm-start pin fixes only trial 0.
- `window_optimizer.py:166-197`: `SearchBounds.session_index_range` (None means every set), `session_indices()`,
  `offer_sessions_held(rows)` and `offered_session(idx)`. **The list of sets is unchanged.** The offer is a range
  of its indexes: the sets whose sessions all occur in the dataset. So `session_idx` means the same set in every
  study and every reader (search ledger, search horizon, warm start, best-trial mapping). The new code names no session.
- `window_optimizer.py:1051-1054`: the sets are taken from the bytes that `_step1_dataset_precheck` already read. They
  are parsed once there, and the split reuses that parse (`:1416`). There is no second read of the dataset.
  `:1221-1222`: the range is passed to `optimize_window` only when it narrows the offer, so a two-session run makes the same call as before.
- Samplers: Optuna objective `window_optimizer_bayesian.py:2075, 2082, 2083, 2124`; GP search `:2854` (decode clipped to
  the offered range) and `:2923` (random start); `SearchBounds.random_config` `window_optimizer.py:297`; NP2 worker
  `window_optimizer_integration_final.py:3727-3761`. With every set offered, each of these draws exactly as before.
- **New refusals** (all are `Step1SearchPreflightError` or `ValueError` with a plain reason, raised before any sieve). The launcher meets them.
  1. A dataset whose sessions fill no set, or whose filled sets are not one unbroken run of indexes:
     "No study was opened and no sieve was started" (`window_optimizer.py:183-187`).
  2. A warm-start pin of a set the dataset does not hold (`window_optimizer_integration_final.py:3414-3419`), before any study.
  3. A study opened under one offer and continued under another (`window_optimizer_integration_final.py:2263-2282`,
     at the first trial, `:2453`, and at the NP2 setup study, `:3880`). A narrowed offer tags a fresh study
     (`step1_session_index_range`). With every set offered nothing is written, so every study made before this
     package resumes on a two-session dataset. A two-session study is refused on a one-session dataset, and the reverse too.
- Tests: `test_two_session_dataset_offers_todays_sets_in_todays_order`, `test_one_session_dataset_offers_only_its_own`
  (midday and evening), `test_dataset_without_any_offered_set_is_refused`, `test_rows_without_sessions_keep_every_set`,
  `test_one_session_run_samples_only_its_own_set`, `test_one_session_pin_of_another_set_is_refused_before_any_study`,
  `test_study_resumed_under_another_offer_is_refused`, `test_study_made_before_this_package_resumes_on_a_two_session_dataset`,
  `test_two_session_study_is_not_continued_on_a_one_session_dataset`.

## Tests
New file: `/home/michael/.local/state/api-agents/worktrees/20261228-072140-s935a/tests/test_s935a_row_number_sessions.py`
(17 tests). It reuses the B123 harness (real `run_bayesian_optimization`, real Optuna, real finalizer, stand-in sieve)
and the s909a alignment world (real `attach` and `records_of`). Made-up data in pytest's tmp_path only.
- **NEW: 17 passed** (`logs_final/FINAL__git_test_s935a_row_number_sessions.py.log`).
- **BASE (red before): 14 failed, 3 passed** (`logs_compare/BASE__test_s935a_row_number_sessions_red_before.log`).
  The reds are the gaps themselves: ordinals `[1, 1, 1, 2]`; records_of "is of another window than the other survivors
  of trial 1"; `[1, 1, 2]`; sampled `session_idx` `[0, 1, 2, 0, 0]` on a midday-only dataset; three "DID NOT RAISE".
  Three tests cannot be red before, because they are controls: the single trial, the checkpoint resume without a
  generation, and the reader's own refusal. Two tests are red in BASE only because the attribute or method does not
  exist there: the two-session offer and the resume of a study made before the package. They state today's behaviour, which the package keeps.
- **Planted faults: 8 of 8 caught** (`logs_final/mut_F*.log`, script `logs_final/planted_faults_mutate.py`).
  - F1 no generation floor: 5 red
  - F2 checkpoint floor dropped: 2 red
  - F3 unreadable generation read as 0: 1 red
  - F4 two-session offer narrowed: 2 red
  - F5 one-session dataset offers "both": 4 red
  - F6 study check off: 3 red
  - F7 untagged old study refused: 1 red
  - F8 pin check off: 1 red

**Changed existing test file** `tests/test_step1_b123_published_trial_config.py` (in the diff):
- (a) The harness's made-up dataset now holds both sessions. It held midday only and pinned `session_idx` 0 ("both"),
  which B2 now refuses on that dataset.
- (b) `test_every_contributing_trial_is_listed_newest_first` asserted the old restart-at-1 numbers `[1, 2, 1]`; it now
  asserts `[3, 2, 1]`.
- (c) `test_rows_join_the_trial_of_the_run_that_published_them` and `test_checkpointed_rows_are_not_joined_by_seed_range`
  test the readers' defences against two trials under one row number. They now set up that collision on purpose,
  by numbering as before (`_numbering_before_s935a`), as a generation published before this package holds it.
- All 530 tests of the file pass on NEW, run in 4 chunks (`logs_final/FINAL_b123_c0*.log`).

**Existing files run on NEW, one at a time** (final tree = fresh `git archive` + `package_s935a.diff`; logs in `logs_final/`):
- **Green:**
  - pytest form: attack_s332a/test_s332a_attack, attack_s386a/test_attack_s386a_b160, test_b107_trial_end_flush,
    test_b120_default_obj_scratch, test_b160_step1_run_identity, test_b175_step1_child_manifest,
    test_dataset_histories, test_play_once, test_prove_unchanged_outside, test_search_horizon,
    test_step1_b123_d4_s409a_lock, test_step1_b123_d4_s550a_r5, test_step1_b123_s359a_round,
    test_step1_b123_s370a_round, test_step1_b123_s379a_round, test_watcher_applied_record,
    test_watcher_b109_loopback.
  - script form, where the pytest form collects nothing: test_s172_d6_2_checkpoint_reconciliation (RESULT: PASS,
    all gates and mutants, G-RESUME-INTEGRATED included), test_miner_skip_switch, test_step0_switches_item6c (16/16),
    test_step1_screen, test_window_anchor_brief2, test_s172_d6_1_flush_durability, test_compare_engine_outputs,
    test_extract_miner_bundle.
- **Red, and identical by text to BASE** (`logs_compare/`):
  - test_gate_reservation (6): gate state under /tmp is refused.
  - test_walk_forward_gate_attack_leak (2).
  - test_hash_policy_b1_b6 (1): ENC "8 json.load/json.loads calls, want 6". BASE has the same count; the package adds no `json.load`.
  - test_pwc_backup_stage3: anchored hunks of older commits.
  - test_s172_miner_seed_start: no pointer manifest in an archive tree.
  - test_s172_phase5_d3_5_finalizer (F31).
  - test_s172_phase5_d6_production_adapter (G-INGRESS positive control).
  - test_s172_resolved_execution_set.
  - test_stage4_miner_launch (P11: `pydantic` missing for the bare `python3`).
- **Two reds the package caused, both fixed and now green:**
  - D6.2 G-RESUME-INTEGRATED runs the `trial_counter` line alone. That line is now unchanged.
  - test_step0_switches_item6c C-B2/C-B3 run the NP2 statements after `_local_bounds = ...` alone, and C-B7 reads the
    `rule_a_cap` signature line. The NP2 line moved below `_local_test`, and the new parameter sits above `rule_a_cap`.
  - Also test_miner_skip_switch MS41, whose anchor sits around `_s1_pinned`: the pin refusal moved below that block.

**How the trees were run.** The tests ran in `git archive` trees in `/tmp/s935a_work.0Bn9ik` under
`systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`, one process at a time, in the foreground, with the
required `env -u ... CUDA_VISIBLE_DEVICES=` prefix. No job was killed for memory.
Several suites call `git show <old commit>:<file>` or `git rev-parse HEAD`. For those, `gitenv_s935a.sh` (adapted
from the input `gitenv15.sh`) made a tree read as a checkout of 5af2b79:
- `GIT_DIR` was this job's worktree git dir.
- The index and the object folder were private, under `/tmp`.
- The shared objects were only read, through alternates.

This worktree's own index was checked unchanged afterwards. An empty `optuna_studies/` was made inside each tree.

## Limits, plainly
1. **NP2 (`n_parallel > 1`) keeps its own numbering.** Each partition worker counts from 1, so partitions of one run
   already share numbers today (`window_optimizer_integration_final.py` `_tctr`). B1 does not reach it. NP2 is outside
   D6.2's scope and is refused with `--derived-anchor-domain`. B2 does reach NP2: the offered range and the study check.
2. **Two Step 1 runs publishing into one folder at the same time** would read the same floor. One run per root is the
   current practice. No lock was added (no barrier, per the brief).
3. **The floor is the highest number among the rows the current generation still holds.** If a later run replaced
   every row of a trial, that trial's number may be used again. It is still unique within the generation, and that is what the readers see.
4. **The search record (ledger) is unchanged.** It keeps the full list of sets as labels, which stay true because the
   indexes keep their meaning. The offered range is held by the study tag, not by the search record.
5. The `--config-file` route (`_b123_check_window_fields`) still checks a fixed config against the full list. It is
   not a sampler and was not changed.
6. **The dataset bytes are now parsed before dispatch, not after the search.** A dataset that is not valid JSON now
   stops before any study instead of after the sieve.
7. A dataset with a session name outside today's sets gets no set for it, as today. With no set at all it is refused.
8. The derived-anchor cheap screen (`utils/step1_screen.build_screen_plan`) still receives the full list. Its handling
   of a set with no rows on a one-session dataset was not run here.

## Count of program lines (added, comments, blank lines and docstrings not counted)
- window_optimizer.py: 27 (2 removed)
- window_optimizer_bayesian.py: 21 (11 removed, which are replaced lines)
- window_optimizer_integration_final.py: 39 (4 removed)

Total 87 added, under the limit of about 120. Test file: 238 lines. Harness change: 17 lines changed.

## Not run
- **Forbidden files:** none run.
- **Not run because of a path hit:**
  - attack2_item7/test_res_leak.py (`REAL_DATASET` absolute path)
  - test_extract_pwc_bundle.py (`~/distributed_prng_analysis`, the live CLI default)
  - test_s172_phase6_p05_dataset_authority.py (`cd ~/distributed_prng_analysis`, real daily3)
  - test_s172_threshold_propagation.py (`_ROOT/daily3.json`)
  - test_seed_domain_cursor_amendment.py (`cd ~/distributed_prng_analysis`)
  - test_step0_trse_repair.py (`MAIN_TREE` absolute)
  - test_step1_bayes_storage_path.py (`MAIN_TREE`)
  - test_step1_random_screen.py (`_PROD_STORE` absolute)
  - test_step2_provenance.py (`Path.home()/distributed_prng_analysis`)
  - test_walk_forward_gate_blind.py (`Path.home()/.cache`)
  - test_step1_search_record_stage1.py (`ROOT/daily3.json` frozen)
  - test_chapter1_p0_corrections.py (bare `daily3.json` in comments; held back to keep the rule literal).
  Several of them call `run_bayesian_optimization`: test_chapter1_p0_corrections, test_step0_trse_repair,
  test_step1_random_screen and test_step1_search_record_stage1. They are the first to run in a proper proof.
- **Not test files, not run:** the probes and drivers named by the grep (tests/attack_s332a/*probe*, b123_d4_*,
  s552b_driver, dry_run_s115, smoke_s172_phase5_d6_zeus_single_gpu (GPU), phase6/*, fixtures/*).
- **Not run:** `docs/PROOF_CORE_LIST.md`, the todo landing check, and Gate 22. Gate 22 is expected red from the new
  untracked test file; its allowlist was not touched.
- **No attack agent was run on this package.** Hit rate was not measured and is not claimed.

## Points of the list
- PRIOR page: **done**.
- B1: **done**.
- B2, configuration first: **done**. Configuration cannot do it, so code.
- Tests, red before and green after, plus planted faults: **done**.
- Existing tests: **done**, except the files named above with their reasons.
- package diff: **done**. It applies with `git apply --check` to a fresh `git archive` of 5af2b79; checked.
- READY and SHA256SUMS: **done**.
- Scratch removal: **done at the end**. `/tmp/s935a_work.0Bn9ik` and `/tmp/s935a_workdir_name` were removed by their full names.
