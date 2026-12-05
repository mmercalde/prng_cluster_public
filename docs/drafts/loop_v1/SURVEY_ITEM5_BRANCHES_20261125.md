# SURVEY · handoff item 5, the other three branches (ch14-diag, selfplay-nn, step2-repair) and the order across all four · against main `7f4505a` (2026-11-25)

- **Task:** `~/distributed_prng_analysis/logs/e2e_session/TASK_ITEM5_SURVEY_REST_20261125.txt` (lead, 18:08).
- **Read only.**
  - I ran no suite and changed no file in any worktree. Nothing was committed and no card was used.
  - The only files written are this note and scratch three-way merges in `~/tfm_worktrees/e2e-map/data/survey_item5_20261125/`. That directory is ignored and can be deleted; every figure here can be rebuilt with `git show` and `git merge-file`.
- **Companion:** `SURVEY_CH14_LEARN_20261125.md` (same folder), which covers ch14-learn and uses the same method.

## Prior record

**Searches run:**
1. Lead and owner records in `~/distributed_prng_analysis/logs/e2e_session/`. `grep -lE "selfplay-nn|scale.guard|value_constant|step2-repair|ch14-diag|CH14-DIAG|STEP2"` found 14 files. I read in full:
   - `TASK_CH14_DIAG.txt`, `TASK_LOOP_DIAG.txt`;
   - `TASK_SELFPLAY_NN.txt`, `TASK_NN_SCALE_FIX.txt`, `TASK_SELFPLAY_RUNH.txt`, `TASK_LOOP_SELFPLAY.txt`;
   - `TASK_STEP2_WIRING_20261124.txt`, `LEAD_ANSWERS_STEP2_WIRING_20261124.txt`, `LEAD_ANSWERS_STEP2_STAGE2_20261124.txt`, `LEAD_ANSWERS_STEP2_STAGE3_20261124.txt`;
   - `TASK_ITEM4_STAGING_20261125.txt`;
   - `OWNER_DIRECTION_selfplay_nn_20261123.txt`, `OWNER_RULING_defaults_20261123.txt`.
2. Each branch's own READY notes, the head of each one (each carries its own prior record):
   - ch14-diag: `READY_LOOP_DIAG_20261123.md`, `READY_LOOP_DIAG_2_20261123.md`;
   - selfplay-nn: `READY_SELFPLAY_NN_20261123.md`, `READY_LOOP_SELFPLAY_20261123.md`;
   - step2-repair: `READY_C1.md`, `READY_C2.md`, `READY_STEP2_WIRING*_20261124.md`, `READY_STEP2_B3_SWITCH_20261124.md`.
3. `docs/exchange/` on main: `ls from_beta | grep -iE "SELFPLAY|STEP2"` and `grep -nE "X-SELFPLAY|X-STEP2" docs/exchange/LEDGER.md` found nothing. `find ~/tfm_worktrees -path '*/docs/exchange/from_beta/*'` for those two names also found nothing. **Neither branch's Beta request has been sent or answered.**
4. Hand-landed and governed sets, read live: `scripts/owner_land.py:25-28` and `GOVERNED_FILES` in `scripts/gate12_parity_gate.py:174`. None of the code in these branches is on them.
5. The ch14-learn survey's own prior record, for the four-branch part.

**Labels:**
- `ALREADY RECORDED`:
  - each branch's build and test counts (their READY notes);
  - the owner's defaults ruling (`OWNER_RULING_defaults_20261123.txt`);
  - the lead's scale-guard decision (`TASK_NN_SCALE_FIX.txt`);
  - the step2-repair Beta round held for the owner (`LEAD_ANSWERS_STEP2_STAGE2_20261124.txt` Q4, `_STAGE3_` Q4).
- `NEW` (by reading, not run): the file classes, the cross-branch conflicts, the landing order, and four test faults:
  - step2-repair's tests use `git merge-base HEAD main` as their base, which becomes vacuous after landing;
  - ch14-diag's tests are pinned to `41ad509`;
  - selfplay-nn's loop test reads its baselines from untracked `data/`;
  - two branches' tests read files from other worktrees.
- `CHANGES A RULING`: none.

**Not searched:** the lead's handoff document (not on disk), ser8 archives, the private repository, the rigs, and project files outside the repository. Branch code was read where needed, not in full.

## Plain summary

1. **Nothing in these three branches is on main.** Every file is real unlanded work, class (c); none is (a) or (b). All three are WIP snapshots on `41ad509`, with nothing uncommitted outside `data/`.
2. **Only step2-repair conflicts with main:** 7 hunks against the landed LL-1/LL-2 code (`full_scoring_worker.py` ×5, `prediction_generator.py` ×1, `survivor_scorer.py` ×1). ch14-diag and selfplay-nn merge onto main cleanly.
3. **Two pairs of branches conflict,** each by additions at the same spot (keep both sides): ch14-diag and step2-repair in the optimizer (2 hunks), ch14-diag and selfplay-nn in `train_single_trial.py` (3 hunks).
4. **Only selfplay-nn changes a default that touches pools.**
   - Its `scale_guard` default, `value_constant`, changes how Step 5 scales NN inputs, so NN-arm models and pools change; trees are untouched.
   - The lead ordered it (`TASK_NN_SCALE_FIX.txt`); by the owner's 19:23 condition it needs his yes when it lands.
5. **All three test suites need re-pinning:**
   - step2-repair's base becomes HEAD itself once the branch lands, so its default gates would pass vacuously;
   - ch14-diag is pinned to `41ad509`;
   - selfplay-nn's loop test needs 5 baseline files from its untracked `data/`, and reads the harness, grader and run H files from other worktrees.
6. **Proposed order:** ch14-learn LL-6 to LL-8 (no conflicts) → ch14-diag (training bit-identical) → selfplay-nn (the one default change) → step2-repair last (most re-fit; Beta round and owner decisions pending).
7. **No hit-rate evidence** is in this survey.

## 1. ch14-diag (`1ba3d6f`, one WIP snapshot, 2026-11-23)

**What it is.** Chapter 14 diagnostics (waves 1 and 2):
- report content behind `--diagnostics-level {legacy,full}` (default `legacy`);
- fixed health-check rules behind `training_diagnostics.grading_rules {legacy,fixed}` (default `legacy`, `training_health_check.py:77-87`);
- run identity and staleness, history pruning, an advisor reader, LLM prompt fields, dead-unit and unused-feature metrics.

The notes say training is bit-identical with diagnostics off, `legacy` and `full` (`READY_LOOP_DIAG_20261123.md:46`; `READY_LOOP_DIAG_2_20261123.md:46`).

| Path | Change | Main since `41ad509` | Class | Marks |
|---|---|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | +114 −4: diagnostics flags, child flags (CD-07), winner pointer (CD-06) | changed in `7cac105` (LL-3) | **(c)**, merges cleanly onto main | **pipeline** (Step 5) |
| `train_single_trial.py` | +103 −14: diagnostics options, NN gradient probe, run id | unchanged | **(c)** | **pipeline** (Step 5 trial) |
| `training_diagnostics.py` | +815 −20 | unchanged | **(c)** | Step 5 report producer |
| `training_health_check.py` | +864 −55: fixed rules, per-family grades, skip expiry, health log | unchanged | **(c)** | WATCHER health path (not hand-landed) |
| `diagnostics_llm_analyzer.py` | +114 | unchanged | **(c)** | Chapter 14 LLM bundle |
| `parameter_advisor.py` | +57 | unchanged | **(c)** | advisor reader |
| `agents/contexts/advisor_bundle.py` | +2 | unchanged | **(c)** | agents/ (not on the hand-landed set) |
| `tests/test_ch14_diag_wave1.py`, `tests/test_ch14_diag_wave2.py`, `tests/ch14_wave1_mutants.py`, `tests/ch14_wave2_mutants.py`, `tests/ch14_cpu_patch.py` | new | — | **(c)** | tests |
| `docs/drafts/ch14_v1/PLAN_CH14_DIAGNOSTICS.md`, `docs/drafts/loop_v1/READY_LOOP_DIAG_20261123.md`, `READY_LOOP_DIAG_2_20261123.md` | new | — | **(c)** docs | — |
| `docs/drafts/loop_v1/DRAFT_WATCHER_CD07_20261123.diff` | new: a draft diff **for `agents/watcher_agent.py`** | — | **(c)** docs | its target is **hand-landed** |

- **Ignored or untracked real work:** none. `data/` is 688 KB of outputs with no code, and `logs/` is empty.
- **Tests:**
  - wave 1: 36 tests and 22 mutants (CD-00 to CD-06, CD-13, default-unchanged);
  - wave 2: 29 mutants, re-checked with wave 1 (CD-07 to CD-12, CD-23, TODO-CH14-4, NN bit-identity) (`READY_LOOP_DIAG_2_20261123.md:44-46`, `:193-194`).
- **Needs before landing:**
  - The default-unchanged gates read `git show 41ad509:<file>` (`tests/test_ch14_diag_wave1.py:35`, `:63-66`; `wave2.py:38`, `:85-87`). Re-pin them by full sha to the main revision the branch lands on, because the optimizer now has LL-3 at `41ad509`'s place. [UNVERIFIED: not run]
  - Wave 2 reads the ch14-learn worktree's `models/feature_manifest.json`; re-point it to the repo. That file is on main with the same blob, `a8f67496`.
  - The WATCHER and manifest parts are for the owner to land by hand. The owner's defaults ruling (`OWNER_RULING_defaults_20261123.txt`, items 1-3: fixed rules, round base 1, `full` once the manifest entry exists) flips nothing until this lands with his yes.
- **Yardstick consequence:** none on pools. Training stays bit-identical. With `fixed` rules, the health grade WATCHER acts on (retry or proceed) changes, and the owner has ruled that a poor grade never removes a family. Diagnostics and tooling only.

## 2. selfplay-nn (`1338194`, one WIP snapshot, 2026-11-23)

**What it is.**
- The neural net inside the selfplay inner episode. The defaults stay three trees on CPU (`READY_SELFPLAY_NN_20261123.md:3-13`).
- The NN input scale guard, `utils/nn_feature_scaler.py`, used by `train_single_trial.py` (§7 of that note).
- The selfplay loop:
  - LL-12: a candidate is judged on a validation block's pool hits through the grader; the setting's default is `r2_legacy`;
  - LL-13: promotion keeps transforms and lineage;
  - LL-14: the proposer setting, default `inherit`;
  - CD-17: the trend incident is recorded;
  - `judge_test_separation`, default `enforce` (`READY_LOOP_SELFPLAY_20261123.md`, §G).

| Path | Change | Main since `41ad509` | Class | Marks |
|---|---|---|---|---|
| `train_single_trial.py` | +48 −2: `scale_guard` (**default `value_constant`**, `utils/nn_feature_scaler.py:39`), `near_constant_rel_spread` (default off); `legacy_zero_std` keeps the old lines | unchanged | **(c)** | **pipeline** (Step 5 NN training), **default change** |
| `utils/nn_feature_scaler.py` | new, 109 lines | — | **(c)** | used by Step 5 and selfplay |
| `inner_episode_trainer.py` | +641 −28 | unchanged | **(c)** | selfplay |
| `selfplay_orchestrator.py` | +334 −48 | unchanged | **(c)** | selfplay |
| `selfplay_fold_worker.py`, `selfplay_proposer.py` | new | — | **(c)** | selfplay |
| `chapter_13_acceptance.py` | +188 −30: lineage on promotion, `hit_rate_shadow` gate | unchanged | **(c)** | Chapter 13 |
| `chapter_13_hit_validation.py` | new, 798 lines: the hit-based validator, calling the vote harness and the grader | — | **(c)** | Chapter 13; **measures hits** |
| `modules/learning_telemetry.py` | +17 (`record_event`) | unchanged | **(c)** | — |
| `tests/test_selfplay_nn.py`, `tests/test_selfplay_loop.py` | new | — | **(c)** | tests |
| `docs/drafts/e2e_v1/READY_SELFPLAY_NN_20261123.md`, `READY_SELFPLAY_RUNH_20261123.md`, `docs/drafts/loop_v1/READY_LOOP_SELFPLAY_20261123.md` | new | — | **(c)** docs | — |
| `docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md` | new, **not sent** | — | **(c)**, but must go through the relay, not a landing | exchange |

- **Ignored or untracked real work:**
  - `data/selfplay_loop/pre_loop_baseline/`: 5 baseline sources and `SHA256SUMS` (`00c12537…`). **`tests/test_selfplay_loop.py:96-100` needs them.** Four equal `41ad509`. The fifth, `selfplay_orchestrator.py.txt` (`91071a51…`), does not equal `41ad509`'s file (`850143ad…`): it is the NN-stage orchestrator, and it exists in no commit.
  - `data/selfplay_runH/run_arm.sh` (`1d791731…`): the run-H episode arm script.
  - `logs/` (26 test logs, ignored): outputs, not work.
- **Tests:**
  - `test_selfplay_nn.py`: 13 gates and 30 mutant checks (`READY_SELFPLAY_NN_20261123.md:20`, `:269`). Covers the NN fold path, the scale guard, NN-VERIFY, tree bit-identity, and that the old guard is still reachable.
  - `test_selfplay_loop.py`: 10 gates and 34 mutants, run 6 (`READY_LOOP_SELFPLAY_20261123.md:25`). Covers LL-12/13/14, CD-17 and the hit-validation fixture.
- **Needs before landing:**
  - Move the 5 baselines into a tracked fixture, or read them with `git show <pinned rev>`.
  - Re-point `H6_PATH` (`~/tfm_worktrees/e2e-vote`) and `GRADER_PATH` (`~/tfm_worktrees/e2e-grader`; `test_selfplay_loop.py:91-92`) to the repo. Main's harness is the same file (`ed39d3b0…`). **Main's grader is not:** main has `3ab8ce2a…`, the worktree has `c7fe48bf…`. So the hit-validation gates must be re-run on main's grader.
  - It also reads run H files from e2e-map (`:94-95`).
  - Re-fit `train_single_trial.py` onto ch14-diag (3 hunks, §5).
  - `utils/nn_feature_scaler.py` cites Step 6 by line (`prediction_generator.py:438-443`, `:809`, `:818`). Main's LL-1 has already shifted those lines, and LL-6 moves the clamp.
  - Owner's yes for the Step 5 NN default. Send the Beta request through the relay if the owner wants a round.
- **Yardstick consequence:** the NN arm's Step 5 models, and so its pools, change at default. Constant-by-value columns map to 0 instead of being divided by a float-rounding std. Trees are unchanged. Selfplay gains a way to judge candidates by pool hits on a validation block through the grader, but its default stays `r2_legacy`.

## 3. step2-repair (`8b18486` then `930fa8b`, two WIP snapshots, 2026-11-23/24)

**What it is.**
- **C1:** the Step 2 launcher refuses bad inputs and short collections.
- **C2:** worker correctness, with parity on run H 100/100 bit-equal (`READY_C2.md:5-11`).
- **Wiring stages 1 to 3, each behind a switch, default off:**
  - Stage 1: pin and record Step 2's settings;
  - Stage 2: the feature contract, `feature_contract_mode`;
  - Stage 3: apply the settings, `step2_apply_mode`.
- **The Chapter 6 B3 repair:** `nn_refit_mode`, default off.
- Each note says that off is byte-identical to `41ad509`.

| Path | Change | Main since `41ad509` | Class | Marks |
|---|---|---|---|---|
| `full_scoring_worker.py` | +104 −16 | changed in `7cac105` (LL-2) | **(d)**: 5 conflicts (merged lines `323-329` signature, `349-373` setting checks vs `_no_label`, `493-507` fallback merge, `551-567` row stamping, `761-767` call site) | **pipeline** (Step 3) |
| `prediction_generator.py` | +32 −1: Stage 2/3 feature-contract guard | changed in `7cac105` (LL-1) | **(d)**: 1 conflict (`781-813`, beside the LL-1 schema check) | **pipeline** (Step 6) |
| `survivor_scorer.py` | +13 −6 | changed in `7cac105` (LL-2) | **(d)**: 1 conflict (`876-885`, `METADATA_MERGE_FIELDS`) | **pipeline** (Step 3) |
| `meta_prediction_optimizer_anti_overfit.py` | +217 −2: stages 1-3 and B3 | changed in `7cac105` (LL-3) | **(c)**: merges cleanly onto main (2 conflicts with ch14-diag, §5) | **pipeline** (Step 5) |
| `generate_step3_scoring_jobs.py`, `run_step3_full_scoring.sh` | +64 −2, +97 −1 | unchanged | **(c)** | **pipeline** (Step 3 jobs and launch) |
| `run_scorer_meta_optimizer.sh`, `scorer_trial_worker.py` | +204 −171, +65 −4 (C1, C2, Stage 1) | unchanged | **(c)** | **pipeline** (Step 2) |
| `utils/step2_config.py`, `utils/step2_apply.py`, `utils/feature_contract.py`, `utils/nn_refit.py`, `utils/step2_input_check.py` | new | — | **(c)** | — |
| `scripts/diagnostics/step2_diagnostic_harness.py` | new | — | **(c)**; **the same blob is on pwc-offset** (`9b82e0f3`) | tooling |
| `scripts/diagnostics/step2_diagnostic_harness_selftest.py`, `step2_parity_compare.py` | new | — | **(c)**; the self-test **differs** from pwc-offset's (`9ea734ce` against `57b2d75b`) | tooling |
| 6 test files `tests/test_step2_*.py` | new | — | **(c)** | tests |
| 6 READY notes, 4 draft-patch sets (`docs/drafts/step2_repair_v1/step2_wiring_*_drafts/`) | new | — | **(c)** docs | the patches target **`agent_manifests/*.json` (hand-landed)** and `agents/registry/parameter_registry.py` (registry-repair's scope) |
| `docs/exchange/to_beta/X-STEP2-REPAIR_R1_ALPHA_REVIEW_REQUEST_c1_c2.md` | new, **not sent** (the lead asks the owner first) | — | **(c)**, relay, not a landing | exchange |

- **Ignored or untracked real work:**
  - `data/step2_wiring/build_review_bundle.py` (`b0b3de74…`) and `build_registry_drafts.py` (`0fca3b2a…`): tools that build the Beta bundle and the registry drafts.
  - `data/step2_wiring/review_bundle_*`, `draft_build*/` and `data/step2_c2/head_worker_tree/`: frozen copies, not work.
  - `logs/` (1,622 files, 36 MB, ignored): test outputs, including an Optuna `.db`. The tests write into the worktree's `logs/`.
- **Tests and counts** (READY notes):
  - C1: 15 cases, 10 mutants;
  - C2: parity 100/100;
  - Stage 2: 15 gates, 19 mutants;
  - Stage 3: 16 gates, 24 mutants;
  - B3: off byte-identical;
  - Stage 1, plus the harness self-test.
- **Needs before landing:**
  - **The tests' base is `STEP2_TEST_BASE`, else `git merge-base HEAD main`** (`test_step2_worker_c2.py:75-84`, `test_step2_wiring_stage1.py:92-97`; stages 2, 3 and B3 inherit it). Once the branch is on main, the merge-base is HEAD, and every "off = base, byte for byte" gate compares the code with itself. Pin it by full sha.
  - Re-fit the 7 conflicting hunks onto LL-1/LL-2, then onto ch14-diag in the optimizer.
  - **An owner decision on two switches for one repair.** Stage 2 `strict` gives the fallback "the batch path's field set (P0-B item 2)". LL-2's `--fallback-metadata-merge shared` already makes the same repair on main.
  - The Beta round the lead holds for the owner.
  - The manifest and registry patches after registry-repair, hand-landed by the owner.
  - The harness lands once, from one branch. pwc-offset's harness is excluded from item 4 (`TASK_ITEM4_STAGING_20261125.txt:1`). The step2-repair notes cite plan documents that live only on pwc-offset (`TASK_STEP2_WIRING_20261124.txt:4`).
- **Separable part.** C1 and C2 are the first snapshot (`8b18486`). It touches only Step 2 files, none of which another branch changes. But the second snapshot changed `run_scorer_meta_optimizer.sh` and both C1/C2 tests again, for Stage 1. A C1+C2-only landing means landing the `8b18486` versions, or the final launcher with Stage 1 off.
- **Yardstick consequence:** none on pools today. Step 3 reads only `prng_type` and `mod` from Step 2's output, so Step 2 changes nothing downstream (`TASK_STEP2_WIRING_20261124.txt:3`). C1 makes Step 2 refuse bad inputs. With stage 3 or B3 switched on, Step 3 features and the Step 5 NN refit change, and so do pools.

## 4. ch14-learn, for the order (from `SURVEY_CH14_LEARN_20261125.md`)

- **Already on main:** LL-1/2/3.
- **Unlanded:**
  - LL-6: one inference bundle, including the Step 6 scaler hunk; `models/inference_bundle.py` is in no commit;
  - LL-7 and LL-8;
  - the notes.
- **Conflicts:** none with main or with any other branch.
- **Yardstick consequence:** none at default. LL-6 must prove that Step 6 output is unchanged. LL-7 and LL-8 are observe-only: attribution tooling.

## 5. Across all four branches

**Files more than one branch changes** (blob against `41ad509`; "LL" = main changed it in `7cac105`/`7f4505a`):

| File | Branches | Main changed it (LL)? | Merge result |
|---|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | ch14-learn (landed), ch14-diag, step2-repair | **yes**, LL-3 | main+diag clean. main+step2 clean. main+diag+step2: **2 conflicts** (merged `245-268`, child command flags; `3387-3448`, `main()` before fitting), both additions at the same spot |
| `full_scoring_worker.py` | ch14-learn (landed), step2-repair | **yes**, LL-2 | **5 conflicts** (§3) |
| `prediction_generator.py` | ch14-learn (LL-1 landed, LL-6 unlanded), step2-repair | **yes**, LL-1 | ch14-learn clean. step2-repair **1 conflict** with LL-1, none with LL-6's hunk (`393-451`) |
| `survivor_scorer.py` | ch14-learn (landed), step2-repair | **yes**, LL-2 | **1 conflict** |
| `train_single_trial.py` | ch14-diag, selfplay-nn | no | diag against selfplay: **3 conflicts** (`496-501` the `train_neural_net` signature, `965-995` argparse, `1092-1097` the call), all additions at the same spot |
| `models/feature_manifest.json` | ch14-learn (landed); read by ch14-diag wave 2 | yes, `7f4505a` | no edit, re-point only |
| Step 6 scaler clamp (not a shared file) | ch14-learn LL-6 moves it; selfplay-nn's `utils/nn_feature_scaler.py` cites it by line | yes, LL-1 shifted the lines | semantic; fix the citations |
| `scripts/diagnostics/step2_diagnostic_harness.py` | step2-repair, pwc-offset (item 4) | no | same blob; land once |

**Proposed landing order:**

| Step | Branch / unit | Why here | Re-fit it needs | Re-fit it causes for later steps |
|---|---|---|---|---|
| 1 | **ch14-learn** LL-6, then LL-7 and LL-8 (and the notes) | No conflict with main or any branch. It secures `models/inference_bundle.py`, which is in no commit. It is the ruled Blocker 3 loader. | Pin the wave-2 test's `HEAD` baselines; stop its write outside `--out`; Step 6 default-output proof; force-add the bundle | selfplay-nn re-points its Step 6 line citations |
| 2 | **ch14-diag** | Clean onto main. Training is bit-identical (no pool change). The owner's defaults ruling is ready to apply once it lands. Landing it before selfplay-nn and step2-repair leaves only additions at the same spots for those two. | Re-pin `41ad509` → the landing base; re-point the manifest; hand-landed WATCHER diff and manifest entry | selfplay-nn: 3 hunks in `train_single_trial.py`; step2-repair: 2 hunks in the optimizer |
| 3 | **selfplay-nn** | No conflict with main. Its one default change (Step 5 NN scaling) is best measured on its own, before step2-repair's switches exist. | `train_single_trial.py` onto ch14-diag (3 hunks); move the 5 `data/` baselines into a tracked fixture or a pinned `git show`; repo paths for the harness, the grader and run H (**re-run its hit gates on main's grader `3ab8ce2a…`**); fix the Step 6 citations; owner's yes; Beta round via the relay if wanted | none for step2-repair: no shared file |
| 4 | **step2-repair** (C1+C2 could go earlier: §3) | Most re-fit. Beta round and owner decisions pending. Its hand-landed manifest and registry patches wait for registry-repair. | 7 hunks onto LL-1/LL-2; 2 onto ch14-diag; pin `STEP2_TEST_BASE`; owner: Stage 2 `strict` fallback against LL-2 `shared`; Beta round; manifest and registry after registry-repair; harness once (against pwc-offset) | — |

**Yardstick consequence, one line each:**
- **ch14-learn:** none at default (Step 6 output to be proven unchanged); attribution tooling, observe-only.
- **ch14-diag:** none, tooling (training bit-identical; WATCHER's health grade changes under `fixed` rules).
- **selfplay-nn:** NN-arm Step 5 models and pools change at default (`scale_guard value_constant`); trees unchanged; selfplay can judge candidates by validation-block pool hits through the grader, default off (`r2_legacy`).
- **step2-repair:** none on pools today (Step 3 reads only `prng_type` and `mod` from Step 2); with stage 3 or B3 on, Step 3 features and the Step 5 NN refit change, and pools with them.
