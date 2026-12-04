# READY: selfplay lane of the learning loop — LL-12, LL-13, LL-14, CD-17, and addendum 1 items 2 and 3 (2026-11-23)

Team Alpha (Claude), window nn, worktree `~/tfm_worktrees/selfplay-nn`, branch `selfplay-nn` at `41ad509`.
Uncommitted, not landed, not Beta-reviewed. CPU fixtures only. No GPU was used. No run H pipeline step was run.

> **Update 18:50, TASK_LOOP_ADDENDUM_3 (window nn).** Sections A–F below are new. They supersede two statements in the 18:00 text:
> - The development default score is now **rank** (`candidate_score`), with hits always reported beside it.
> - Rank now comes from the vote harness's own full ordering (`rank_source=h6_value_ordering`), not from full-depth pools.
>
> The rest of the 18:00 text stands.

## G. Update 19:10: owner ruling 18:57 (contract not binding) and lead correction 19:05

- **Owner ruling: the selfplay–Chapter 13 contract (`docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`) is a Beta rule and is not binding.**
  - I removed it as authority from the validator's docstring (`chapter_13_hit_validation.py` header) and from the prior record above.
  - No behaviour depended on it.
  - The placement (validator on the Chapter 13 side, selfplay's trainer never reading hit rate) is kept as a design choice. It can be changed if the lead or owner wants.
- **The lead keeps one rule on its merits, as a leak control and a setting:** a candidate is never judged on the draws it is later tested on. It is now the declared setting `judge_test_separation`:
  - **`enforce`** (default, today's behaviour) refuses a validation block that starts before the survivors' labels end (the in-sample guard), and, in walk-forward mode, an apply block that overlaps the validation block;
  - **`record`** proceeds and writes each overlap into the evidence as `judge_test_violations` (development comparisons only).
  - Gate INS-RECORD and mutant M-JT-DEFAULT-RECORD were added.
- **Lead correction 19:05 (the one-output-mod-1000 against three-digits mapping question) concerns the practice agent's note, not this lane.**
  - I searched this note and the two e2e READY notes for that subject. No such claim is made in this lane, so nothing was changed.
  - I did not read the two cited attack-plan reports, because no section of mine touches the mapping.
- **Suite after these changes (run 6):** 10/10 gates pass and 34/34 mutants are killed, wall 297.6 s, 290 % CPU, largest child 701,320 kB, pins unchanged, 0 `.py` under `data/`.
  - Log: `logs/e2e_selfplay_loop/selftest6_cpu.log` (`e3a3c481…`).
  - Summary: `data/selfplay_loop/selftest/run_20261123_190000/summary.json`.
  - Code: `chapter_13_hit_validation.py` `d4e19398…`, `tests/test_selfplay_loop.py` `7ad28fc5…`.

## H. Check after the Zeus reboot (19:25; checked 19:50)

- **Nothing of this lane was in flight.** The last job, loop suite run 6, finished at 19:05, before the reboot.
- **Files checked on disk after the restart** all equal the sha256 values recorded above:
  - `chapter_13_hit_validation.py` `d4e19398…`;
  - `tests/test_selfplay_loop.py` `7ad28fc5…`;
  - `inner_episode_trainer.py` `42c418a8…`;
  - `selfplay_fold_worker.py` `66e29003…`;
  - log `selftest6_cpu.log` `e3a3c481…`.
- The run 6 summary is present (10/10 gates, 34/34 mutants). There are 0 `.py` files under `data/` and no stray processes.
- **Nothing was re-run.** Under the lead's rule from 19:50, any future job in this window runs under `taskset -c 0,1` and `nice -n 15`, with at most 2 parallel processes and no GPU.

## A. Plain summary (ADDENDUM_3)

1. **No hit rate was measured on real draws.** Every number below comes from fixtures: my planted fixture, and a snapshot of the WF agent's own synthetic self-test run. Nothing was run on run H.
2. **The validator now runs on walk-forward origins** (lead's answer to Q3/Q4).
   - At origin i it validates on block i−1, using origin i−1's Step 3 survivors (labels from before block i−1 only), with votes sealed at b_{i−1}.
   - It decides through Chapter 13 (`hit_rate_shadow`, `promote_lineage=keep`), writing into a per-origin active file, never the project's `learned_policy_active.json`.
   - It then votes the policy in force on block i, sealed at b_i, and grades it in development mode with hits and rank.
   - It reads the WF driver read only, through the interface in §B, and checks every element before use.
3. **In-sample replay cannot pass a candidate.**
   - `labels_end_index` is now a required declaration. A validation block that starts before the labels end is refused.
   - In walk-forward mode it is fixed from the WF run and cannot be overridden.
4. **Promotion rule is a setting; development default is rank.**
   - The rule passes if the candidate's mean rank of the drawn number is below the active policy's AND the grader's R24 test (one-sided toward small ranks) is ≤ alpha.
   - Hits at the declared pool size are always reported beside it, with their own rule result.
   - `promote_lineage` stays `drop` by default: Q1 is with the owner.
5. **The neural net works in shadow validation (TODO-E2E-LOOP-3), on CPU.**
   - It goes through the existing fold worker: Step 5 code, a subprocess, NN-VERIFY, and Step 6 inference arithmetic.
   - Early stopping uses a declared 20 % split of the training rows.
   - The validator's own import chain does not load torch.
6. **Rank source.**
   - The MISS agent's `--emit-value-ordering full_vote` (vote harness sha256 `bbb04e81…`) is the default.
   - On the fixture it gave the same mean rank as the full-depth route: 4.4333 against 4.4333.
   - Full-depth pools remain selectable for fixtures. They are refused above 2,000,000 sequence generations, so run H scale (12,156 × 600 ≈ 7.3 M) is refused by that route.
7. **Fixture results** (planted, not TFM evidence):
   - **WF mock, origin 2.** Validation on block [160, 220) passed on rank: candidate mean rank 4.45 against 115.38. The candidate was promoted.
   - **Applied on block [220, 280).** The policy in force hit 60 of 60 draws, mean rank 4.50. The previous policy hit 2 of 60, mean rank 109.92.
   - **NN shadow.** Candidate mean rank 4.43 against 228.73; hits 60 against 0.
   - **The WF agent's self-test snapshot (no planted signal) ran end to end.** Validation on [178, 214) was rejected. In force on [214, 250): 0 of 36 hits against 0.36 expected, mean rank 524.5 against 500.5 expected.
8. **Tests.** 10/10 gates pass and 33/33 mutants are killed.
   - Wall clock 340.7 s, 263 % CPU (3 gates in parallel × 2 threads); largest child 700,792 kB.
   - Pins were unchanged during the run: H6 `bbb04e81…`, grader `c7fe48bf…` (the lead's development pin).
   - The NN suite was re-run after the fold-worker change: 13/13 gates, 30/30 mutants (`logs/e2e_selfplay_loop/nn_suite_rerun2.log`).

## B. Interface with the WF driver (proposed; the WF agent is asked to keep it stable)

Read only, from a WF run directory `W` written by `~/tfm_worktrees/e2e-map/scripts/diagnostics/e2e_walk_forward.py` 0.2.0 (sha256 `31b033c4…` when read). The list is the constant `WF_INTERFACE` (`chapter_13_hit_validation.py:589`).

| Read | Fields | Check (fail closed) |
|---|---|---|
| `W/run_record.json` | `kind`, `label`, `frame.block_table[j].{block,start_index,end_index,train,labels}`, `frame.origins`, `frame.grade_sessions`, `inputs.dataset.{path,sha256}`, `vote.{config,config_sha256,harness,harness_sha256}` | kind `e2e_walk_forward_run_record`, label `DEVELOPMENT`; train = [0, T_j), labels = [T_j, b_j); blocks i−1 and i adjacent; vote config sha256 |
| `W/origin_j/origin_summary.json` | `origin`, `train`, `label_block`, `labels.survivors_with_scores_sha256` | equal to the block table; survivors sha256 equal |
| `W/origin_j/step3/survivors_with_scores.json` | Step 3 rows | sha256 as above |
| `W/origin_j/split/train_history.json`, `W/origin_j/copy/label_block_history.json` | draws [0, T_j) and [T_j, b_j) | lengths T_j and b_j − T_j; passed to H6 as `--history` with `--seal-from b_j` |

- **What I need from the WF agent:**
  - keep these names and the origin directory layout;
  - materialise origin i−1 and origin i (Step 3 output) before selfplay runs at origin i.
- **What selfplay writes:** only into its own out dir (`origin_record.json`, `validate/`, `apply/`, a per-pass ledger). Nothing is written into `W`.
- **Harness pin.** If the WF run's harness pin differs from the harness on disk, it is refused unless the operator pins the harness explicitly (gate WF-PIN). The WF self-test snapshot pins `a26e39c1…`, while the disk now holds `bbb04e81…`.
- **Not yet agreed:** whether the WF driver calls selfplay itself, or the lead runs it per origin from the CLI (`chapter_13_hit_validation.py --wf-run W --wf-origin i`). It is Q5 below.

## C. What was built (anchors)

- **`chapter_13_hit_validation.py` 0.2.0** (now 807382f3…).
  - `SPEC_DEFAULTS` at `:87`: `candidate_score` `rank`, `rank_source` `h6_value_ordering` with `h6_ordering_args`, `history` and `seal_from`, trainer `nn_options`, `nn_early_stop_fraction` 0.2, `keep_nn_artifacts` false.
  - `SPEC_REQUIRED` gains `labels_end_index` (`:124`); the in-sample guard is in `resolve_spec` (`:141`).
  - `fit_and_score` (`:206`) has the NN branch.
  - `grade_policies` (`:368`) is shared by validation and apply.
  - Walk-forward functions: `WF_INTERFACE` (`:589`), `wf_origin_inputs` (`:600`), `_wf_spec` (`:637`, WF-fixed keys cannot be overridden), `run_walk_forward_origin` (`:658`), CLI `--wf-run --wf-origin`.
- **`inner_episode_trainer.py`** (overlap file; two additive hunks):
  - `_SUBPROCESS_SCORE_PREDS` and `fit_predict_neural_net` (`:428-449`);
  - `_train_fold_subprocess(..., X_score=None)` (`:751`), which saves `X_score` only when given, NN only, and reads `score_pred`.
  - With `X_score=None` the path is unchanged; the NN suite passed 13/13 gates and 30/30 mutants.
- **`selfplay_fold_worker.py`:** optional `X_score`, scored with the checkpoint scaler arithmetic (`:144`, `:150`, `:163`), plus its input sha256.
- **Tests:** `tests/test_selfplay_loop.py` (320ce2c7…).
  - New gates: G-INSAMPLE, G-WF (WF-VALIDATE, WF-PROMOTE, WF-APPLY, WF-LEDGER, WF-FIXED, WF-TAMPER, WF-CONFORM, WF-PIN) and G-NN-SHADOW (NN-PASS, NN-VERIFY, NN-ISO).
  - G-RANK gains RANK-DEFAULT, RANK-CAP and RANK-ORDER.
  - 10 new mutants, all killed.
  - Mutant anchors are now checked before any gate runs, and code copies are removed even after a crash. An earlier run crashed on a stale anchor and left copies; they were removed, and 0 `.py` files remain under `data/`.
- **Interface fixture:** `data/selfplay_loop/wf_interface_snapshot/`, copied read only from `~/tfm_worktrees/e2e-map/data/e2e_wf_selftest_20261123_180135/w1` (its `run_record.json` sha256 `de6ffd30…`).
  - Only `inputs.dataset.path` and `vote.config` were rewritten, to the copies.
  - Manifest: `data/selfplay_loop/wf_interface_snapshot.SHA256SUMS`.

## D. Cost at run H scale, per walk-forward origin (estimate, not measured here)

- One origin runs up to four vote-harness runs: candidate and active on block i−1, then in-force and previous on block i. Each is 600 draws with the ordering on.
- The MISS agent measured one such run at run H shape at **166.7 s wall, of which 45.7 s ordering, with 6 workers, 669 MB** (`READY_LOOP_MISS_20261123.md` sha256 `07da5656…`, cost table; synthetic run H shape).
- So about **11 minutes of vote time per origin** at `h6_workers` 6. The default here is 1, and must be set to 6 for run H.
- Add four tree fits on about 12k rows (seconds each) and two grader calls. **[UNVERIFIED]:** this is an estimate built from that table, not a measurement.
- CPU only. No GPU is asked for.

## E. Results files

- **Loop suite:**
  - log `logs/e2e_selfplay_loop/selftest5_cpu.log` (sha256 `002ed10a…6606`);
  - summary `data/selfplay_loop/selftest/run_20261123_184419/summary.json` (`320c4804…`).
- **Earlier runs:**
  - run 3 had 10/10 gates, then crashed at the stale anchor;
  - run 4 had 31/33 mutants. The two survivors were credit and visibility problems, now fixed: M-WF-SAME-BLOCK was caught first by the pin check, and M-NN-SCORE-ZERO's marker sat in a deleted fold directory.
  - Logs: `selftest3_cpu.log`, `selftest4_cpu.log`.

## F. Questions (ADDENDUM_3)

- **Q5 (lead).** Should the WF driver call `run_walk_forward_origin` after each origin's Step 3? Or should the lead run it per origin from the CLI?
- **Q6 (lead).** In walk-forward mode, should the candidate come from a selfplay run at origin i−1 on origin i−1's survivors, or be given by the operator? Today it is given, as JSON.

## Plain summary

1. **No hit rate was measured on real draws.** Every hit count below comes from a synthetic fixture. In that fixture, 8 vehicle seeds were planted so that their votes are the drawn numbers. Those counts test the plumbing and say nothing about TFM.

2. **What now works, on fixtures (each a declared setting, default = today's behaviour):**
   - **Selfplay can propose (LL-14).**
     - With `proposer=local_search`, three episodes trained on three different transform sets, and each set was actually applied to the training data.
     - Proposals use per-seed fields only. `global_*`, labels and trial-level fields are refused.
   - **Promotion keeps what selfplay found (LL-13).**
     - With `promote_lineage=keep`, a promoted candidate's transforms, parent and fingerprint reach `learned_policy_active.json`, and the next episode conditions on them.
     - A fingerprint mismatch is refused.
   - **A candidate can be judged by pool hits, not R² (LL-12).**
     - With `validation_mode=hit_rate_shadow`, Chapter 13 grades candidate against active through the vote harness H6 and the grader in development mode. Both tools are pinned by sha256.
     - The planted better candidate hit 60 of 60 draws against 0 of 60. It was accepted even though its fitness (−0.1) and val_r2 (0.01) fail the legacy gate. It was promoted with its transforms.
     - A worse candidate hit 3 of 40 against 40 of 40, and was rejected.
     - A validation block can be graded only once.
   - **Settings that let an arm mirror Step 5.** `target_field` and `feature_set=step5_mirror` give Step 5's target and columns. On run H's Step 3 file (read only), the mirror gives the same 89 names, the same schema hash `7733d30a913545ca` and the same target `holdout_quality` as run H's Step 5 winner sidecar.
   - **The trend incident is recorded (CD-17).** One `training_quality_degrading` line is written, and a failure to record it is printed instead of discarded.
   - **Addendum 1, item 2 (rank).**
     - `candidate_score=rank` is selectable beside hits. The vote harness votes the full vote, and the grader's rank summary (R24, mean rank with a Monte Carlo test) decides.
     - On the fixture, candidate mean rank was 4.43 against the active policy's 114.48 (p ≈ 1e-4, the floor at 10,000 reps).
   - **Addendum 1, item 3 (both sessions).** Validation uses midday and evening by default. The evidence reports each session alone and pooled.

3. **Tests.** 7 of 7 gates pass and 23 of 23 mutants are killed. Each mutant was applied, ran its mutated path and failed at its credited assertion.
   - Wall clock 178 s, 258 % CPU (multi-core: 3 gates in parallel, 2 threads each).
   - Largest child peak RSS 699,868 kB.

4. **Measured fact from the fixture, worth knowing for the real loop.**
   - The validator scores the same survivors it trained on, as Step 5 and Step 6 do: Step 6 votes with the survivors whose labels trained the model.
   - So a model ranks its high-label rows first whatever columns it sees. Masking the marking column did not lower hits: 60 of 60 either way.
   - Only a transform that keeps rows out of training changed the ranking.
   - This is a fixture observation about in-sample scoring, not a measurement on run H. In hit-rate terms: on the real loop, rankings learned on the label block may mostly replay the labels. The walk-forward origin split, where labels come from earlier blocks, is the measurement that settles it.

5. **Owner and lead questions:** see the end of this note. There are four, one line each.

## Prior record

**Searches run** in this worktree at `41ad509`, with `/bin/grep -rlniE` (the shell `grep` skips `*.json`).
- Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`.
- X = `docs/exchange/`.

| Pattern | Files in S / X | Read |
|---|---|---|
| `propose_transform_update\|9B\.3` | 18 / 0 | `CHAPTER_13_AUDIT.md` S4 and §2; `CHAPTER_13_IMPLEMENTATION_PROGRESS_v*` (Phase 9B.3 listed as future); `TODO_CONSOLIDATED.md:114` as cited by the plan |
| `SelfplayCandidate\|promote_candidate\|promotion seam` | 6 / 0 | `CHAPTER_13_AUDIT.md` B11; `TODO_CONSOLIDATED.md:115`; `CHAPTER_13_LIVE_FEEDBACK_LOOP.md` |
| `record_event\|training_quality_degrading\|R-71` | 4 / 0 | `CHAPTER_14_AUDIT.md` (B12 / R-71); `CHAPTER_14_TRAINING_DIAGNOSTICS.md`; `CHAPTER_CORRECTIONS_REPORT_20261111.md` |
| `hit_rate_shadow\|selfplay_validation\|min_val_r2` | 2 / 0 | `CHAPTER_13_LIVE_FEEDBACK_LOOP.md` and its v1_1 (the 0.80 R² gate) |
| `local_search\|attribution_prior\|proposer` | 0 / 0 | — |
| `learned_policy_active` | 8 / 0 | `CHAPTER_13_AUDIT.md`; `CHAPTER_13_LIVE_FEEDBACK_LOOP*`; `PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md` |

Also read:
- the plans `PLAN_CH14_LEARNING_LOOP.md` (ch14-learn) LL-12/13/14, F11, F12 and §3–§4, and `PLAN_CH14_DIAGNOSTICS.md` (ch14-diag) CD-17;
- `TASK_LOOP_COMMON.txt`, `TASK_LOOP_SELFPLAY.txt` and `TASK_LOOP_ADDENDUM_1.txt`;
- the owner directions of 17:16 and 17:42;
- the docstrings of the grader R22–R25 and of H6.

**Documents that already decide or record this subject:**
- the plan rows LL-12, LL-13, LL-14 and CD-17;
- Ch13 audit B11 (promotion drops transforms), B12/B13 (R² gate), B14 and S4 (no proposer);
- Ch14 B12 / R-71 (trend incident not recorded);
- `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:106-110` as the plan cites it ("only Chapter 13 writes the active policy"). **Correction 19:10:** the owner ruled at 18:57 that this contract is a Beta rule and **not binding** (`logs/e2e_session/OWNER_RULING_selfplay_contract_not_binding_20261123.txt`). The validator's placement on the Chapter 13 side, and selfplay's trainer not reading hit rate, are kept as design choices on their merits, not as authority. The one rule the lead keeps is the leak control `judge_test_separation` (section G).

**Labels:**
- LL-12, LL-13, LL-14 and CD-17: **ALREADY RECORDED**. They are built here as settings.
- The in-sample scoring observation (summary item 4): **NEW** as a fixture fact. It is not checked on run H.
- The `excess_and_above_background` decision rule: **NEW**, owner question Q2.
- Nothing here **CHANGES A RULING**: every default is today's behaviour, and the counted-test rule of 08:08 is untouched.

**Not searched:** the ser8 archives, the private repository, files outside the repository, and `docs/exchange/` bodies beyond the hits.

## What was built (file:line at the time of writing; sha256 below)

### LL-14 proposer — `selfplay_proposer.py` (new, 286 lines)
- **Modes and defaults.**
  - `PROPOSER_MODES` are inherit | local_search | attribution_prior, default `inherit` (`:68`).
  - Move options are in `PROPOSER_DEFAULTS` (`:91`). Default moves are filter and mask. Weight is selectable but not a default, because it changes only `score` (`policy_transform.py:280-373`). Window is never offered (an index slice, plan F13).
- **Refusals.**
  - Hard refusals that no override file can lift (`:72-73`): the `global_` prefix, `score`, `holdout_hits`, `seed` (`policy_transform.py:48`), and `holdout_quality`.
  - Declared default refusals (`:76`): Ch14 §15.1 groups B, C (non-global) and D, plus `confidence`.
  - A field with one value on the input is skipped.
- **`propose()`** (`:249`):
  - RNG is `default_rng([proposer_seed, episode, attempt])`;
  - a fingerprint already used in the run, or equal to the active one, is redrawn;
  - each proposal is pre-checked with `apply_policy`;
  - after `max_attempts` it fails closed.
- **`attribution_prior`** weights the field choice from a priorities file (`_load_prior`, `:195`). The format is declared because LL-8 is not built: TODO-E2E-LOOP-5.

### `selfplay_orchestrator.py` (one file in the overlap set; every hunk listed)

| Hunk | Lines (now) | What |
|---|---|---|
| H1 | `:213-226` | `SelfplayConfig` adds `proposer` (default `inherit`), `proposer_seed` (20261123), `proposer_options`, `target_field` (None), `feature_set` (`legacy_all`), `exclude_features` (None) |
| H2 | `:316-404` | `EpisodeResult` adds `episode_transforms`, `episode_policy_fingerprint`, `proposal_record`, `xy_record`; `to_dict` drops them while None. Also new here: `resolve_step5_mirror` (`:335`, calls Step 5's own loader and signature default) and module-level `survivors_to_xy` (`:352`), the old method body with three optional arguments |
| H3 | `:550-563` | `_validate_config`: proposer and options validated; a non-inherit proposer needs `policy_conditioned`; `feature_set` check; `step5_mirror` plus an explicit target is refused |
| H4 | `:881-935` | `_run_inner_episode`: the proposal becomes the episode policy passed to `condition_episode`. Under a proposer, a conditioning failure fails the episode instead of silently training unconditioned |
| H5 | `:939-962` | the fingerprint check (conditioning = proposal), and the `xy_record` |
| H6 | EpisodeResult call | four new fields passed |
| H7 | `:1078` | CD-17: `except Exception: pass` replaced by a stderr line `trend incident NOT recorded: <type>: <msg>` |
| H8 | `:1120-1160` | `_survivors_to_xy` delegates to `survivors_to_xy`; `_xy_spec` resolves and caches the settings |
| H9 | `:1196-1200` | `_emit_candidate`: a proposing episode's candidate carries the transforms it trained on. `parameters.xy` is present only when non-default |
| H10 | `:1399-1410`, overrides | CLI `--proposer --proposer-seed --proposer-options --target-field --feature-set --exclude-features` |

- Not touched: `meta_prediction_optimizer_anti_overfit.py` (only imported, by `step5_mirror`) and `train_single_trial.py` (no change in this task).
- `policy_transform.py` and `policy_conditioned_episode.py` are unchanged. `propose_transform_update` still returns its input; the new proposer is wired beside it (TODO-E2E-LOOP-6: point it at `selfplay_proposer` when Phase 9B.3 code is retired or merged).

### LL-13 and LL-12 gate — `chapter_13_acceptance.py`
- Settings `PROMOTE_LINEAGE_*` (`:79`) and `VALIDATION_MODE_*` (`:81`), defaults `drop` and `r2_legacy`. They are read from argument, then `watcher_policies.json` `selfplay.*`, then the default.
- `SelfplayCandidate` has optional `transforms`, `parent_policy_id`, `fingerprint` and `fitness_delta` (`:255`).
- `lineage_violations` (`:755`) and `hit_evidence_violations` (`:767`). The evidence must name this candidate's fingerprint and the current active policy's fingerprint, and must say `passed`.
- **`validate_selfplay_candidate`.**
  - Checks 3 and 4 (fitness, R²) run only under `r2_legacy` (`:831`). `hit_rate_shadow` uses the evidence instead.
  - The lineage check runs only under `keep` or `shadow` (`:848`), so the default is unchanged.
- **`promote_candidate`.**
  - Under `keep` it refuses a mismatch (`:936`) and writes the transforms, parent, fingerprint, `fitness_delta` and a `hit_validation` summary (`:958`).
  - Under `drop` it writes today's dict.
- CLI: `--selfplay-validation`, `--promote-lineage`, `--hit-evidence`, `--active-file` (`:1088`). `hit_rate_shadow` combined with `drop` is refused on `--promote`.
- One cosmetic default change: on a failed `--promote`, the CLI now also prints the violations.

### LL-12 validator — `chapter_13_hit_validation.py` (new, Chapter 13 side)
- **`run_shadow_validation`**, per arm (candidate C and active A):
  - `apply_policy`, then `survivors_to_xy`, then one CPU tree fit (`inner_episode_trainer.MODEL_BUILDERS`);
  - the vote population is scored. The default is all survivors, as Step 6 votes on all;
  - H6 is run with `--ranking field_sum` on the score field, so Step 6's own argsort and vote produce the pools;
  - one grader call grades both arms with the declared comparison C vs A;
  - the declared rule is applied.
- **Refusals:**
  - unpinned tools, or a dataset with the wrong sha256;
  - a block that starts before `upstream_unseen_from_index`;
  - a block already in the ledger (`block_reuse=refuse`, default);
  - identical transforms;
  - a fingerprint mismatch;
  - neural_net (TODO-E2E-LOOP-3) — superseded 18:50: now supported, section C.
- **Decision rules** (`apply_rule`), every number taken from the grader's summary:
  - `excess_and_above_background` (default): candidate excess over Σk/1000 is above the active policy's, AND the grader's corrected arm test says the candidate is above background;
  - `mcnemar_one_sided`: only when k_t is equal on every draw (grader R12);
  - `hits_greater`: descriptive.
  - Why the default is not McNemar: Step 6 keeps duplicate votes, so the distinct pool size differs between arms on most draws, and the grader then does not run the paired test.
- **Addendum 1, item 2:** `candidate_score=rank` (`apply_rank_rule`).
  - H6 gets `--k` = `--pool-size` = every vote row, so the pool is the full vote. The grader is run with `--rank-summary on --per-draw-detail on`.
  - Pass if candidate mean rank < active mean rank AND the grader's `p_lower_monte_carlo` ≤ alpha.
  - If the rank summary is missing, it stops with a named error.
  - In rank mode the pools are full depth, so their hit counts mean nothing.
- **Addendum 1, item 3:** `validation_sessions` defaults to both. `session_report` gives graded draws, hits and expected per arm, for midday, evening and pooled, counted from the grader's `per_draw.jsonl`.
- **Evidence class** is `DEVELOPMENT` in grader development mode, else `COUNTED_MODE_GRADER_NOT_AN_OWNER_GO_GRADE`. Nothing here is a counted test.

### CD-17 — `modules/learning_telemetry.py:447`
- `record_event(event_type, details)` appends through `_append_to_log`, under the lock. Observe only.
- There is no setting: it only adds the health-log line the S83 code already tried to write.

### Tests — `tests/test_selfplay_loop.py` (new)
- 7 gates: G-LOOP-DEFAULT, G-PROPOSER, G-LINEAGE, G-HITVAL, G-RANK, G-MIRROR, G-TREND. The assertion ids are in the docstring.
- 23 mutants, all killed.
- The default gate compares against a text snapshot of the five pre-loop files: `data/selfplay_loop/pre_loop_baseline/` with its SHA256SUMS. Four of the five equal HEAD.
- Code copies are deleted at the end. 0 `.py` files are left under `data/`.

## Test results

| | |
|---|---|
| Log | `logs/e2e_selfplay_loop/selftest2_cpu.log` (sha256 `ee08abc6…91b9`) |
| Summary | `data/selfplay_loop/selftest/run_20261123_174756/summary.json` (`ab78c1ca…8b4f`) |
| Gates | 7/7 pass |
| Mutants | 23/23 killed (applied, ran, failed at credited id) |
| Wall / CPU | 177.9 s, 258 % (3 gates in parallel × 2 threads) |
| Peak memory | largest child 699,868 kB |
| Pins during the run | H6 `a26e39c1…fd2fb7`; grader `55b72fff…6f94`; unchanged from start to end |

- Fixture facts. The planted group is 8 of 300 survivors; the validation blocks are [200,260) and [260,300), both sessions, pool 20.
  - **HV-WIN:** candidate 60/60 hits (expected 1.19) against active 0/60.
  - **HV-WORSE:** 3/40 against 40/40.
  - **HV-COUNTED:** the counted-mode grader refused the inspected block (R13).
  - **RANK:** mean rank 4.43 against 114.48.
- First full run (before the addendum): 6/6 gates and 18/20 mutants (`logs/e2e_selfplay_loop/selftest_cpu.log`). Both survivors were test errors:
  - M-NO-DISTINCT was caught one check earlier than credited (PROP-DIFFER), and its credit was moved there;
  - M-NO-RECORD-EVENT's replacement text did not parse, and it was rewritten.
- The previous NN suite (`tests/test_selfplay_nn.py`, 13 gates and 30 mutant checks) was re-run on the changed orchestrator: `logs/e2e_selfplay_loop/nn_suite_rerun.log`. Result: 13/13 gates pass, 30/30 mutants killed, wall 278.3 s, largest child 689,440 kB (`data/selfplay_nn_selftest/run_20261123_175109/summary.json`).

## TODO list

- **TODO-E2E-LOOP-1** `selfplay_proposer.py:76`: replace the declared per-seed refusal list with the LL-1 manifest namespace when ch14-learn lands it (hook: `proposer_options.field_file`).
- **TODO-E2E-LOOP-2** `selfplay_orchestrator.py:352`: `step5_mirror` matches Step 5's names and target, but X stays float64 (Step 5 uses float32, `meta_prediction_optimizer_anti_overfit.py:662-688`).
- **TODO-E2E-LOOP-3** DONE 18:50 (section C): neural_net in shadow validation through the fold worker, CPU. GPU use of it is not tested.
- **TODO-E2E-LOOP-4** `chapter_13_hit_validation.py` `SPEC_DEFAULTS.rank_fields`: the field names were read from the grader at sha `55b72fff…`, which is not landed. Re-check when it lands.
- **TODO-E2E-LOOP-5** `selfplay_proposer.py:195`: the prior-file format is declared here; align it to LL-8's `extraction_priorities.json`.
- **TODO-E2E-LOOP-6** `policy_conditioned_episode.py:373`: `propose_transform_update` is still the inherit placeholder; the live path uses `selfplay_proposer`.
- **TODO-E2E-LOOP-7:** the shadow validator fits one model on all conditioned rows. Selfplay's own k-fold models are not kept, so the judged ranking is a refit with the declared hyperparameters, not the episode's fold models.

## Unverified

- Nothing was run on run H data, apart from the read-only `step5_mirror` check on its Step 3 file and Step 5 sidecar.
- Whether in-sample scoring dominates rankings on run H [UNVERIFIED]. Fixture only (summary item 4).
- Beta class (by the CLAUDE.md list): `chapter_13_hit_validation.py` is in the verifier path once it gates a promotion, so it is in the **before-commit** class. The rest is not.

## GPU

None was used. The validator is CPU-only by design (CUDA hidden in every child). I am not asking for a GPU go for this lane.

## Questions (one line each; real choices only)

- **Q1 (owner).** Should `promote_lineage=keep` become the default? Today promotion drops the transforms, so a promoted policy changes nothing.
- **Q2 (owner/lead).** Which rule should promote? `excess_and_above_background` (the default here), McNemar (rarely testable, because pool sizes differ), or rank. And should hits and rank both have to agree?
- **Q3 (lead).** Which block should selfplay validate on in the walk-forward? A block after the origin is graded once by the ledger rule, so selfplay needs its own selection block apart from the WF grade blocks.
- **Q4 (lead).** Should the shadow validator move to the walk-forward driver's origins (labels before the origin), so that in-sample replay of labels (summary item 4) cannot pass a candidate?

## sha256 (as delivered)

```
33e929fac934a0a27250c426d278e7a679b1de25a951511e1d4797c12f8d55f7  selfplay_orchestrator.py
864d2aadcc46b55128354b4057cdc11f6215bd9a424033d619e0aa161ecb39ef  selfplay_proposer.py
89337dc783df3d2dde4db19f8c4ebefaaced15fe92bec491037f3346074cfa3d  chapter_13_acceptance.py
0cd50333828578e94ecb85a186d1239f28fd35cbb1b5daa516df2dad2c1aea72  chapter_13_hit_validation.py
18c435af89615e5b828786cee42abc34f74ee65fc49d1f658a80c2a939aa1a7c  modules/learning_telemetry.py
7181a011f4602f2496d5e30d8ea88d015243e994058f03479118a7655ff6fb26  tests/test_selfplay_loop.py
```
