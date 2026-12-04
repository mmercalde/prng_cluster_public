# Audit: work on branches that is not on main (2026-12-04)

TFM | 2026-12-04 07:05-08:00 PST | Task s93a-branches, prepared by Claude (Team Alpha) for Michael.
Owner, 2026-12-04 07:03: "I want to make 100% certain NOTHING gets ommitted like self play previously.NOTHING!!!"
**Read-only audit.** No code was changed, nothing was checked out, committed or pushed. Main = origin/main = `7cd4158`.
Nothing here is a ruling. A recorded item is a status, not a finding.

## Prior record

**Searches run** (all on `7cd4158`, in this worktree)
- Refs: `git for-each-ref refs/remotes/origin`, `refs/remotes/public`, `refs/heads`, `git tag`; for each,
  `git rev-list --count main..REF`. Worktree HEADs: `git worktree list --porcelain` (335 worktrees), each HEAD
  tested with `git rev-list --count main..HEAD`. Unreachable commits: `git fsck --unreachable --no-reflogs`. Stash: `git stash list` (empty).
- Per branch: `git log main..BRANCH`, `git diff --stat=200 main...BRANCH`, then per file `git diff main BRANCH -- FILE`,
  blob comparison, and a line-containment check (every line the branch adds since the merge base looked for in main's
  file, then the misses read by hand). Seven read-only subscription agents ran these side by side, one per branch
  group (subscription route, not api-agent: last recorded API balance $4.00, RECONCILIATION_SELFPLAY_20261203.md §11);
  the lead re-checked the load-bearing claims (marked "lead-checked" below).
- Records: `/bin/grep -E` for the 13 branch names over `docs/PROJECT_FILE_CATALOG.md` (0 hits), `docs/BACKLOG.md` (0),
  `docs/TB_RULING_*` / `docs/TB_RULING_REQUEST_*` (1: `TB_RULING_REQUEST_WINDOW_ANCHOR_SEQUENCING.md`),
  `docs/PROPOSAL_*` (0), `docs/CHAPTER_*` (0), `docs/*_AUDIT.md` (0), `docs/TODO_CONSOLIDATED.md` (7 rows:
  `:50, :67, :88, :90, :91, :221, :222`), `docs/LEADS.md` (14), `docs/exchange/` (20 files), `docs/drafts/` (79 files).
  Key-term greps of `docs/TODO_CONSOLIDATED.md` for every NO ROW item below (results quoted per item).

**Documents found that already record the subject**
- `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md` §2-§3, §12 (branch inventory of 2026-12-03; this audit
  re-checks it file by file and confirms its "fully on main" list for ch14-diag, anchor-brief2, e2e-map, e2e-vote,
  e2e-grader, as to code).
- `docs/TODO_CONSOLIDATED.md:50, :53, :67, :88, :89, :90, :91, :196, :221, :222, :224` (rows quoted per item).
- `docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md:59-87` (what of `step2-repair` was ported to item 4).
- Commit `ef272cc` message ("pm-record held; owner 2026-11-25 21:39"; pwc-offset notes landed).
- `docs/LEADS.md:658` (L-8), `:754-842` (L-9), `:843-1069` (L-10..L-15, citing branch-only notes).
- `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:1436, :1859, :1927-1931, :2180` (cites `s173_pre_split_backup`).

**Labels.** Every NOT ON MAIN / PARTLY item is labelled per row below: `ALREADY RECORDED` (TODO row cited) or `NEW`
(NO ROW). CHANGES A RULING: none.

**Not searched:** see the last section.

## Refs holding commits not on main

| Ref | Commits not on main | Merge base | Worktree | Verdict |
|---|---|---|---|---|
| `origin/anchor-brief2` (= local) | 3 | `41ad509` | `~/tfm_worktrees/anchor-brief2` (at `abdf9f7`, on main) | Code ON MAIN; open items in docs |
| `origin/ch14-diag` (= local) | 1 | `41ad509` | `~/tfm_worktrees/ch14-diag` (clean) | Code ON MAIN; CD items not built |
| `origin/ch14-learn` (= local) | 2 | `41ad509` | `~/tfm_worktrees/ch14-learn` (data/ only) | Code ON MAIN; **5 notes NOT ON MAIN** |
| `origin/e2e-grader` (= local) | 2 | `41ad509` | `~/tfm_worktrees/e2e-grader` | ON MAIN |
| `origin/e2e-map` (= local) | 2 | `41ad509` | `~/tfm_worktrees/e2e-map` | ON MAIN; 2 uncommitted surveys NOT ON MAIN |
| `origin/e2e-vote` (= local) | 2 | `41ad509` | `~/tfm_worktrees/e2e-vote` | ON MAIN |
| `origin/pm-record` (= local) | 1 | `41ad509` | `~/tfm_worktrees/pm-record` (clean) | **NOT ON MAIN** (held) |
| `origin/practice-streams` (= local) | 1 | `41ad509` | `~/tfm_worktrees/practice-streams` | ON MAIN (rebuilt `406c889`); PRAC items open |
| `origin/pwc-offset` (= local) | 1 | `ab2d330` | `~/tfm_worktrees/pwc-offset` | 66/69 files ON MAIN; **harness NOT ON MAIN** |
| `origin/s172-bp-r3-review` (= local = `public/`) | 1 | `3863bc8` | none | ON MAIN (`27ae7a9`) |
| `origin/selfplay-nn` (= local) | 1 | `41ad509` | `~/tfm_worktrees/selfplay-nn` | PARTLY: **LL-12, LL-14 NOT ON MAIN** |
| `origin/step2-repair` (= local) | 2 | `41ad509` | `~/tfm_worktrees/step2-repair` | PARTLY: **contract, parity compare, harness NOT ON MAIN** |
| local `s173_pre_split_backup` (no remote) | 1 | `742a255` | none | PARTLY: **S173 v2 hooks NOT ON MAIN** |
| `public/claude/project-status-review-r222oc` (public only) | 2 | `2cf23cf` | none | **doc NOT ON MAIN** |
| Tags (6) | 0 each | — | — | none holds a commit off main |
| Worktree HEADs (335) | only the branch tips above | — | — | no detached HEAD holds an extra commit |

Every origin branch tip equals its local branch (checked `git rev-parse`). All origin WIP commits are titled "WIP
snapshot … (uncommitted agent work, not reviewed, not landed)".

---

## 1. origin/selfplay-nn

Commit: `1338194` 2026-11-23 20:44 "WIP snapshot 2026-11-23: selfplay-nn".
Files (15): `chapter_13_acceptance.py`, `chapter_13_hit_validation.py`, `inner_episode_trainer.py`,
`modules/learning_telemetry.py`, `selfplay_fold_worker.py`, `selfplay_orchestrator.py`, `selfplay_proposer.py`,
`train_single_trial.py`, `utils/nn_feature_scaler.py`, `tests/test_selfplay_loop.py`, `tests/test_selfplay_nn.py`,
3 READY notes, 1 review request.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| `utils/nn_feature_scaler.py` | ON MAIN, rebuilt (default `legacy_zero_std`, branch `value_constant`) | `5c0e8d2`; header of main file | :224 |
| `train_single_trial.py` scale guard, sha256s | ON MAIN, rebuilt | `5c0e8d2`; `train_single_trial.py:497-498, :539-562` | :50 |
| `selfplay_fold_worker.py` lane 1 | ON MAIN, rebuilt | `5c0e8d2`; `selfplay_fold_worker.py:36` | :50 |
| `selfplay_fold_worker.py` LL-12 `X_score` scoring | NOT ON MAIN | main `:36` "LL-12 X_score scoring not carried" | ALREADY RECORDED :67 ("LL-12 and LL-14 stay branch-built, unlanded, rework first, and their main integration plan is owed") |
| `inner_episode_trainer.py` lane 1 | ON MAIN, rebuilt | `5c0e8d2`; `inner_episode_trainer.py:34-38` | :50 |
| `inner_episode_trainer.py` LL-12 `fit_predict_neural_net` / `X_score` | NOT ON MAIN | main `:38` "NOT carried" | ALREADY RECORDED :67 |
| `selfplay_orchestrator.py` lane 1 | ON MAIN, rebuilt | `5c0e8d2`; `:230-241, :351` | :50 |
| `selfplay_orchestrator.py` CD-17 call | ON MAIN, rebuilt (printed and counted) | `406c889`; `:1409-1429` | :91 |
| `selfplay_orchestrator.py` LL-14 proposer wiring (`proposer*`, `episode_transforms`, `proposal_record`, `LOOP_RESULT_FIELDS`) | NOT ON MAIN | 0 grep hits on main; `READY_BUILD_SELFPLAY_NN_20261127.md:95-97` "Not carried" | ALREADY RECORDED :67, :90, :221 |
| `selfplay_orchestrator.py` LL-12 X/y settings (`survivors_to_xy` generic, `resolve_step5_mirror`, `--target-field`, `--feature-set`, `--exclude-features`) | PARTLY: main has a different rebuild, D5 `input_profile step5` (`:236-238, :445`); the generic settings are missing | `READY_BUILD_SELFPLAY_NN_20261127.md:97` "Removed" | ALREADY RECORDED :67 (LL-12 umbrella) |
| `modules/learning_telemetry.py` `record_event` | ON MAIN, rebuilt | `406c889`; `:502` (lead-checked: `:498-512`) | :91 |
| `chapter_13_acceptance.py` LL-13 lineage | ON MAIN, rebuilt | `406c889`; `:69-85, :747-780` | :67, :222 |
| `chapter_13_acceptance.py` LL-12 gate (`VALIDATION_MODES`, `HIT_EVIDENCE_SCHEMA`, `--selfplay-validation`, `--hit-evidence`, `--active-file`) | NOT ON MAIN | 0 grep hits; `tests/test_c13_lineage_ll13.py:8` | ALREADY RECORDED :67 (umbrella; flags not named) |
| `chapter_13_hit_validation.py` (LL-12 validator) | NOT ON MAIN. Imports **three** functions main lacks (`survivors_to_xy` :223, `fit_predict_neural_net` :236, `resolve_step5_mirror` :376), not two as RECONCILIATION §3 says; points at old e2e worktree paths (:6, :43) | file absent on main | ALREADY RECORDED :67, :90 |
| `selfplay_proposer.py` (LL-14) | NOT ON MAIN | file absent | ALREADY RECORDED :67, :90, :221 |
| `tests/test_selfplay_loop.py` (10 gates, 34 mutants) | PARTLY: LINEAGE and TREND replaced by `tests/test_c13_lineage_ll13.py`, `tests/test_selfplay_trend_record.py` (`406c889`); PROPOSER, HITVAL, RANK, INSAMPLE, WF, NN-SHADOW, MIRROR not on main | file absent | ALREADY RECORDED :67 |
| `tests/test_selfplay_nn.py` | ON MAIN, rebuilt, larger (gate equivalence by name only, UNVERIFIED) | `5c0e8d2` | :50 |

**Branch-only docs** (none on main at any path; main cites them as `branch:` paths, e.g. `DESIGN_SELFPLAY_NN_20261127.md:63-64`):
- `docs/drafts/e2e_v1/READY_SELFPLAY_NN_20261123.md` — Q1, Q2, Q4 superseded by lane 1 D3/D2 and item 7; Q3 (Step 5 CatBoost cap, E2E-NN-9) "stays a status" (`DESIGN_SELFPLAY_NN:158`): NO ROW. Its E2E-NN-1..17 table: no `E2E-NN` id in the TODO.
- `docs/drafts/e2e_v1/READY_SELFPLAY_RUNH_20261123.md` — Q3 (selfplay `input_profile` default) open at main `DESIGN_SELFPLAY_NN:375`: NO ROW. Its E2E-NN-10..14 reuse ids of the note above with other meanings.
- `docs/drafts/loop_v1/READY_LOOP_SELFPLAY_20261123.md` — Q1 is in :67. Q2 (promotion rule), Q5 (should the walk-forward driver call `run_walk_forward_origin`), Q6 (where the candidate comes from at origin i-1) named only in RECONCILIATION §5, §12: NO ROW. TODO-E2E-LOOP-1, -2, -4, -5, -7 (`:317-323`): NO ROW.
- `docs/exchange/to_beta/X-SELFPLAY-NN_R1_…` (branch draft, "NOT SENT"): SUPERSEDED by the sent request at the same path on main (`5c0e8d2`).

## 2. origin/practice-streams

Commit: `f2c3b1e` 2026-11-23 20:44 "WIP snapshot 2026-11-23: practice-streams". Files: `scripts/practice/practice_streams.py`, `tests/test_practice_streams.py`, `tests/mutate_practice_streams.py`, `docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md`.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| Generator (constructions, transforms, noise, controls, `validate_dataset`) | ON MAIN, verbatim apart from a 10-line comment | `406c889`; main `:62-688` vs branch `:50-666` | :88 |
| `write_practice(out_dir)` one-folder writer, `--out-dir` | SUPERSEDED by the two-folder writer (`--workspace`, `--truth-dir`, `--holdout`) | main `:689-912`; design banner `:3-9`; Beta X-SELFPLAY-DESIGN R2 Q4 | :88 |
| `tests/test_practice_streams.py` | ON MAIN, rebuilt | `READY_s90a-practice-lib_20261204.md:121-122` | :88 |
| `tests/mutate_practice_streams.py` | SUPERSEDED, merged into the test file (PM24 dropped with `out_dir`) | `READY_s90a…:89-100, :193` | :88 |
| Design note | ON MAIN plus banner | `406c889` | :88 |
| PRAC-1: masking settings M15, O7, M18, M12, output-dependent skip (designed, not built) | NOT ON MAIN | design `:198-204, :380` | **NO ROW** (`PRAC-1`: 0 hits) |
| PRAC-2: does the GPU `lcg32` kernel honour a small `m` | NOT DONE | design `:170, :381` | **NO ROW** |
| PRAC-3 runner, PRAC-4 switch register, PRAC-5 scout | NOT ON MAIN | design `:382-385` | ALREADY RECORDED :88 |
| PRAC-6: catalog fact that `synthetic_lottery.json` is the enhanced generator's seed-42 output | NOT DONE | design `:64-75, :386` | **NO ROW** |

Branch-only docs: none. Owner Q1-Q5 are in :88 ("Q1 yes; Q2-Q5 not asked").

## 3. origin/step2-repair

Commits: `8b18486` 2026-11-23 20:44, `930fa8b` 2026-11-24 17:23 (both WIP snapshots). 48 files. Only `utils/step2_input_check.py` is byte-identical on main. Main's record of the port: `docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md:59-72` (":72 Not touched: Step 6, manifests, registry, … piece C").

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| C1 launcher `run_scorer_meta_optimizer.sh`; `utils/step2_input_check.py`; `tests/test_step2_launcher_c1.py` | ON MAIN | `4135951` (byte-identical at port), later `2b71e40` | :53, :267 |
| C1 left-outs F9(a) (code push to three hard-coded IPs, failures ignored) and F11 (`--legacy-scoring` broken) | NOT ON MAIN, left on purpose; READY_C1 Q1 unanswered | main `run_scorer_meta_optimizer.sh:242-248` in-code TODO | **NO ROW** (`F9`, `F11`: 0 hits) |
| C2 worker `scorer_trial_worker.py`, `tests/test_step2_worker_c2.py` | ON MAIN | `4135951` | :53 |
| Stage 1 pin/delivery/record (`utils/step2_config.py`) | ON MAIN, rebuilt as `--step2-apply` | `utils/step2_config.py:9` "Ported and trimmed from … 930fa8b"; `4135951`, `e29271d`, `883f39d` | :53 |
| Stage 3 Step 3 part (7 scorer settings) | ON MAIN, rebuilt | `full_scoring_worker.py:372-378` | :53 |
| `utils/step2_apply.py` (4 NN settings in Step 5) | NOT ON MAIN | `step2_config.py:316` "piece C (next)" | ALREADY RECORDED :53 ("Piece C … not started") |
| `utils/nn_refit.py`, `--nn-refit-mode best_trial`, `tests/test_step2_b3_switch.py` (R-22 / Ch6 B3) | NOT ON MAIN; defect still present at `meta_prediction_optimizer_anti_overfit.py:1968` (lead-checked) | `git grep nn_refit main`: 0 (lead-checked) | ALREADY RECORDED :53, :96, :229 |
| Stage 3 guards: Step 5 refuses `applied:true` outside strict | ON MAIN, rebuilt as `check_row_stamps` | `meta_prediction_optimizer_anti_overfit.py:3302-3309` | :53 |
| Stage 3 guard: Step 6 refuses a model whose contract records other settings (`check_sidecar_settings`, integer-survivor path) | NOT ON MAIN | READY_ITEM4_SYNC:179 | **NO ROW** (`check_sidecar`: 0). Whether W2 `d1dfa3f` makes it moot: UNVERIFIED |
| Step 3 shell Phase 6b row check | SUPERSEDED (Step 5 checks) | READY_ITEM4_CODE:86 | — |
| Stage 2 feature contract: `utils/feature_contract.py`, `--feature-contract-mode strict`, contract hash, contract-keyed study, label exception refusal | PARTLY via LL-1, LL-2, 1b (`7cac105`, `prediction_generator.py:137`, `8128dcb`). **Missing:** contract module and hash (`git grep feature_contract main`: 0, lead-checked); label exception still becomes `holdout_quality = 0.0` (`full_scoring_worker.py:463-524`); Step 5 and Step 6 zero-fill missing features (`meta_prediction_optimizer_anti_overfit.py:748, :775`; `prediction_generator.py:1013`); no contract-keyed study | no record retires it | :270, :271 cover the LL-1/LL-2 parts only. Rest **NO ROW** |
| `survivor_scorer.py` `BATCH_METADATA_FIELDS` hoist | SUPERSEDED by LL-2 `shared` merge | `full_scoring_worker.py:334-366` | :271 |
| Three branch flags `--step2-config-mode`, `--feature-contract-mode`, `--step2-apply-mode` in Step 3/5/6 files | SUPERSEDED by single `--step2-apply` (contract and NN parts as above) | main grep: 0 hits for the last two | :53 |
| `tests/test_step2_wiring_stage1/2/3.py` | SUPERSEDED for Stage 1 and Step 3 apply (`tests/test_item4_*.py`); Stage 2 and Stage 3 Step 5 tests have no main equivalent | — | as feature rows |
| `scripts/diagnostics/step2_parity_compare.py` (C2 before/after comparator) | NOT ON MAIN; only on this branch | file absent | **NO ROW** (`parity_compare`: 0) |
| `scripts/diagnostics/step2_diagnostic_harness.py` | NOT ON MAIN; identical blob on `pwc-offset` | file absent (lead-checked) | **NO ROW** (see §4) |
| `step2_diagnostic_harness_selftest.py` | NOT ON MAIN; **newer than pwc-offset's** (adds check C2) | blob compare | **NO ROW** |
| Manifest/registry draft patches (4 sets) | SUPERSEDED (flags main does not have) | `REGISTRY_REPAIR_20261124.md:162` | — |
| Side finding: `step2_apply` has no ParameterSpec in `agents/registry/parameter_registry.py` | open, "owner hand-landed and not drafted" | grep: 0 (lead-checked); READY_ITEM4_SYNC:179 | **NO ROW** |
| `docs/exchange/to_beta/X-STEP2-REPAIR_R1_…c1_c2.md` | NOT ON MAIN; "DRAFT. NOT SENT"; not in LEDGER | landed code went through X-ITEM4-STEP2 R1/R2, X-ITEM4C | SUPERSEDED in effect; no record says so (UNVERIFIED) |

**Branch-only docs** (`docs/drafts/step2_repair_v1/`, none on main): READY_C1 (Q1 F9/F11 open; Q3 **a 0-row survivor generation passes Step 2** open, `step2_input_check.py` unchanged); READY_C2; READY_STEP2_WIRING_20261124 (Q4: Step 2 config digest in Step 5's WATCHER `fingerprint_hash`, open); READY_STEP2_WIRING_STAGE2 (Q1-Q4 open); READY_STEP2_WIRING_STAGE3 (per-setting effect table: `max_offset` inactive, `best_offset` constant 0; Q2 `--dropout` record vs refuse, Q3 candidate defaults: piece C; W1 label recipe under applied settings, recorded on main only at `docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md:36, :76`); READY_STEP2_B3_SWITCH. 14 in-code anchors `TODO(step2-wiring #1…#18)` exist only on the branch.

## 4. origin/pwc-offset

Commit: `9809d7e` 2026-11-23 21:07 "WIP snapshot 2026-11-23: pwc-offset". 69 files; merge base `ab2d330`.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| Skip-delivery switch code (coordinator, `extract_miner_bundle.py`, `survivor_volume_gate.py`, `survivor_volume_estimator.py`, 5 tests) | ON MAIN, identical | `00e2ee7`, `f916532` | — |
| `window_optimizer*.py`, `utils/step1_search_ledger.py`, manifest | ON MAIN; main later | every branch-added line present; `--deliver-skip-range` at `window_optimizer_integration_final.py:1774-1902` | — |
| `docs/drafts/miner_skip_switch_v1/*`, skip design record | ON MAIN, identical | `f916532` | — |
| Exchange X-MINER-SKIP-SWITCH R1-R3, -2 R1-R3, X-SKIP-F1, X-STEP2-WIRING R1, X-E2E-GRADE R1 (to and from Beta), LEDGER (+10), DEFERRED (+4) | ON MAIN | `f916532`, `ef272cc` ("restored verbatim from branch pwc-offset") | — |
| Rig run results and runbooks, Step 2 repair plan and notes, `BRIEF_STAGE1_STAGE2.md` | ON MAIN, identical | `41ad509`, `ef272cc` | :267 |
| `docs/LEADS.md` L-8 | SUPERSEDED by revised L-8 at `docs/LEADS.md:658` | — | L-8 open follow-ups (shuffled-draw rig control; recurrence on other sessions and window sizes): **NO ROW** |
| **Step 2 diagnostic harness** `.py` + selftest | **NOT ON MAIN** (draft doc `DRAFT_STEP2_DIAGNOSTIC_HARNESS_20261122.md` is on main, `ef272cc`; code is not — lead-checked) | history only in `9809d7e`, `8b18486` | **NO ROW**. Owner Q1-Q5 (`DRAFT_…:163-167`) open; RECONCILIATION :83 "never answered" |
| RANGE-MINER per-phase capture (`TFM_MINER_PHASE_CAPTURE_DIR`) | Docs ON MAIN (`PARKED_MINER_PHASE_CAPTURE.md`, `SCOPE_MINER_PHASE_SETS.md`); **code never committed**, parked by the owner 2026-11-21 16:02 | PARKED `:3-12`; the code lives in git-ignored `~/tfm_worktrees/pwc-offset/logs/parked_capture/` (lead-checked: `capture_tracked.patch`, `SHA256SUMS`, `README.txt` present) | **NO ROW** |
| Multi-trial switched Step 1 search (`PLAN_MULTITRIAL_SWITCHED_SEARCH.md`, D1-D7) | Doc ON MAIN, planning only, not run | plan `:6-15` | **NO ROW** |

Branch-only docs: none. No from_beta file exists only on this branch.

## 5. origin/ch14-learn

Commits: `5a70207` 2026-11-23 20:44, `7368f34` 2026-11-24 17:23 (WIP snapshots).

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| `chapter_13_orchestrator.py` LL-6 | ON MAIN; positional-list hunk SUPERSEDED (main refuses, `:93-98`) | `2384024`, `43caf0b` | :90 |
| `prediction_generator.py`, `full_scoring_worker.py`, `survivor_scorer.py`, `models/feature_manifest.json`, `tests/ll_step3_runner.py` | ON MAIN | `7cac105`, `7f4505a`, `2384024` | :90 |
| `per_survivor_attribution.py` LL-7 | ON MAIN | `43caf0b`; `:349, :409, :472` | :90 |
| `scripts/diagnostics/attribution_cycle.py` LL-8 | SUPERSEDED (stricter on main) | `a85adb1`, `8128dcb` | :90 |
| `meta_prediction_optimizer_anti_overfit.py`, `models/feature_manifest.py`, `tests/test_ll_feature_settings.py` | SUPERSEDED (stricter on main) | `7cac105`, `7f4505a` | :90 |
| `tests/test_ll_wave2.py` | SUPERSEDED by `tests/test_ll6_inference_bundle.py`, `test_ll7_…`, `test_ll8_…` | RECONCILIATION :84 confirmed | — |
| `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md` (LL-1..LL-18, owner Q1-Q7) | **NOT ON MAIN** (lead-checked) | cited by branch path from main | :90 cites it as living on the branch; landing it: **NO ROW** |
| `docs/drafts/loop_v1/READY_LOOP_LEARN_W1A_20261123.md` | **NOT ON MAIN** (lead-checked) | Beta X-LL-SWITCHES Finding 1 cites `:44-57, :274-284` | **NO ROW** |
| `docs/drafts/loop_v1/READY_LOOP_LEARN_W2_20261123.md` | **NOT ON MAIN** (lead-checked) | cited from main READY_LAND_LL6:120 | **NO ROW** |
| `docs/drafts/loop_v1/READY_WHY_BLOCK0_20261124.md` | **NOT ON MAIN** (lead-checked) | source of L-10; `docs/LEADS.md:846` "**not on main**" | **NO ROW** |
| `docs/drafts/loop_v1/READY_WHAT_MOVES_20261124.md` | **NOT ON MAIN** (lead-checked) | source of L-11, L-12, L-13, L-15; `docs/LEADS.md:907, :1069` | **NO ROW** |

**Open questions in the branch-only notes:** plan §6 Q1 (LL-2 default after one win), Q2 (LL-11 skip-shape carrier), Q6 (count evening draws), Q7 (approve windows in batches) — named only in RECONCILIATION :115: **NO ROW**. W1A Q2 (F-PARITY tolerance for computed features, worst case 9.4e-4): partly, :271 covers the gate, not the tolerance ruling. W2 Q1 (`--c13-model-loader canonical` as default; the switch is in neither registry nor manifests): **NO ROW** (`c13-model-loader`: 0). WHY_BLOCK0 Q1 (target variants as walk-forward arms), Q2 (Step 5 `scale_guard` route, E2E-NN-15); WHAT_MOVES seeded split with replicates (TODO-E2E-21): **NO ROW**.

**Evidence only in an untracked folder:** `~/tfm_worktrees/ch14-learn/data/ch14_learn/` (2.7 GB, lead-checked): the block-0 why and what-moves harnesses behind L-10..L-15. SURVEY_CH14_LEARN U5 says it is the only copy (UNVERIFIED).

## 6. origin/e2e-map

Commits: `98a130c` 2026-11-23 20:44, `953bcf4` 2026-11-24 17:23.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| 7 drafts (MAP_E2E_THIN_PATH, READY_H3, READY_LOOP_WF, READY_WF_*×3, WF_FIRST_TABLE_GUIDE) | ON MAIN, identical | `50cd683` | — |
| `e2e_build_run_copy.py`, `e2e_step5_check.py`, `e2e_step5_ranker.py` | ON MAIN, identical | `50cd683` | — |
| `runH_commands/00..03.sh` | SUPERSEDED (repo paths, preflight) | `50cd683` | — |
| `e2e_step3_harness.py`, `e2e_step3_selftest.py`, `e2e_step5_shim.py`, `e2e_walk_forward.py`, `_selftest.py` | SUPERSEDED (main later) | `50cd683`, `7cac105`, `4135951`, `b7f2a8c` | — |
| Shared LL-1/2/3 code files | ON MAIN or SUPERSEDED (stricter) | `7cac105`, `7f4505a` | :90 |

**Uncommitted in `~/tfm_worktrees/e2e-map`:** modified files are byte-identical to main or older states of it. `X-LL-SWITCHES_R2_ALPHA_CLOSING_NOTE.md` is the pre-send draft of the landed copy (`1bb75f0`). Two files are **NOT ON MAIN** (lead-checked): `docs/drafts/loop_v1/SURVEY_CH14_LEARN_20261125.md` (U4 land the five ch14-learn notes; U5 keep the 2.7 GB harnesses) and `docs/drafts/loop_v1/SURVEY_ITEM5_BRANCHES_20261125.md` (an earlier branch survey; holds the open choice step2-repair Stage 2 `strict` versus LL-2 `shared`, `:171`). Main cites both by worktree path (READY_LAND_LL6:93, :110; READY_LAND_CH14_DIAG:277). **NO ROW.**

## 7. origin/e2e-grader

Commits: `0f5faa6` 2026-11-23 20:44, `d52e84b` 2026-11-24 17:23.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| e2e_v1 READY/RESULT drafts; AUTONOMY_SWITCH_MAP, READY_LOOP_GRADE, READY_SWITCH_CHECK, SWITCH_CHECK | ON MAIN, identical | `76234eb` | — |
| REGISTRY_REPAIR_20261124.md and `registry_repair_20261124/*` | ON MAIN | `76234eb`, `fcd2aeb` | — |
| Registry repair applied to `agents/registry/parameter_registry.py` | ON MAIN | `.repaired` = `579dbb7`; later `7e9c5ff`, `2b03fe8`, `62b3ad7` | — |
| `switch_patches_20261123/*` (275 specs for 281 switches) | Draft ON MAIN; **never applied, by design** (only 7 LL switches registered, `7e9c5ff`) | REGISTRY_REPAIR :161 "regenerate that patch" | bulk registration: **NO ROW** |
| X-E2E-GRADER R1 request; `compare_settings.py`; tests | ON MAIN | `76234eb` | — |
| `e2e_grader.py`, `switch_check.py`, their tests | ON MAIN, later | `fe5ac3b`, `7e9c5ff` | — |
| `docs/LEADS.md` draft L-9 | ON MAIN, later (`docs/LEADS.md:754-842`, `58ba7b3`) | — | L-9 follow-ups: **NO ROW** |

**Uncommitted in `~/tfm_worktrees/e2e-grader`:** older states of main files; the untracked READY_GRADER_LANDING and fixture are identical to main. Nothing lost.
**Open items carried in these (on-main) docs with no TODO row:** READY_SWITCH_CHECK Q3 / switch-map G6 (WATCHER route for the loop drivers, LL-18); switch-map gaps G12 (halt file in /tmp), G13 (`strategy_recommendation.json` has no reader), G14 (`parameter_registry.json` drift), G15 (`pool_size` sent as `--k`), G17 (bounds for learner-movable switches, LL-15); G3, G16 coverage UNVERIFIED; grammar change G5 (non-numeric `proposed_value`, ruled "with handoff item 6", `OWNER_RULING_switch_registration_order_20261125.txt`, not in repo); grader Q4 real-time cutoff (optional).

## 8. origin/e2e-vote

Commits: `66483d6` 2026-11-23 20:44, `3c1f23f` 2026-11-24 17:23.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| READY_H6_VOTE_HARNESS, NOTE_VOTE_NPZ, READY_LOOP_MISS | ON MAIN, identical | `f7227e3` | — |
| `e2e_miss_report.py`, `e2e_vote_npz.py`, `tests/test_e2e_miss_report.py` | ON MAIN, identical | `f7227e3` | — |
| `e2e_vote_harness.py` and its tests | ON MAIN, later (1b scaler refusal, hash policy) | `8128dcb`, `aa29a31` | — |

**Uncommitted in `~/tfm_worktrees/e2e-vote`:** older states of main files; nothing lost.
**Open items with no TODO row:** LEADS L-14 graded follow-ups F-a, F-b (`docs/LEADS.md:1013-1066`) and READY_LOOP_MISS Q2 (A0 key to match-rate classes, `:341`).

## 9. origin/anchor-brief2

Commits: `b78a15c` 2026-11-23 20:44, `6091e1c` 2026-11-23 21:26, `280fdfd` 2026-11-24 17:23.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| `utils/step1_screen.py`, `utils/window_anchor_domain.py`, `utils/step1_search_ledger.py`, `window_optimizer*.py` | ON MAIN | `bd5eb56`, `4075a8b`, `62b3ad7` | :89, :196 |
| `agent_manifests/window_optimizer.json` Brief II keys | ON MAIN | `abdf9f7`; `:66-67, :277-278` | :196 |
| `screen_manifest_registry_DRAFT.diff` (`step1_objective`, `screen_config` to WATCHER) | Draft ON MAIN; content **not applied** | neither key in manifest or registry | ALREADY RECORDED :89 ("Q3 … open") |
| Tests | SUPERSEDED (main later) | `db741b8`, `fe5ac3b`, `4075a8b` | — |
| DESIGN_CHEAP_SCREEN, READY_ANCHOR_BRIEF2, STATUS_AND_PLAN_ANCHOR, RUNBOOK_RUN_I (executed), one-card timing notes, `code.diff`, `screen_code_on_brief2.diff`, X-WINDOW-ANCHOR-II R1 request | ON MAIN | `bd5eb56`, `ef272cc` | — |
| Cheap screen §10.4 Q2 (choosing windows by pre-holdout hits vs the system map §10 ban; RECONCILIATION §5 records "Answered", from an owner file not in the repo) | answered off-repo per RECONCILIATION §5 | `DESIGN_CHEAP_SCREEN:389` | :89 does not name Q2 — status only |
| TODO-SCREEN-2..7 (objective not bound to the ledger search space; driver lacks a `selection_end_max` check; variable-mode survivors vote with the base prng; real miner ingress never run; `selection_sessions` default; spawn pool never run in a live Step 1) | open | `DESIGN_CHEAP_SCREEN:373-378` | **NO ROW** (`TODO-SCREEN`: 0); :89 "No real-draw screen run" partly covers -5, -7 |
| Brief II Q2-Q7, shortcut A12 (independent TPE, not joint) | open | STATUS_AND_PLAN_ANCHOR :235-240; READY_ANCHOR_BRIEF2 :236-239 | :196 partial (bounds, AC4, NPZ metadata, D.1); Q2-Q7, A12 **NO ROW** |
| One-card "macro view": 2²⁶ vs 2²⁸ seeds per window | open | READY_ONE_CARD_TIMING_QUIET :77; NOTE_SINGLE_CARD_SIEVE :116-117 | **NO ROW** (`macro`: 0) |
| X-WINDOW-ANCHOR-II R1 "drafted and not sent" | Brief II landed with no Beta reply on file | READY_ANCHOR_BRIEF2 :232-233; no from_beta file | **NO ROW** (`X-WINDOW-ANCHOR-II`: 0) |

**Worktree `~/tfm_worktrees/anchor-brief2`** (HEAD `abdf9f7`): the modified tests equal `db741b8`; nothing lost. Its untracked `data/` (212 files) holds evidence that main docs cite (DESIGN_CHEAP_SCREEN :156, :318; READY_ANCHOR_BRIEF2 :57, :134, :181; READY_ONE_CARD_TIMING* :4-5; READY_SCREEN_TEST_BASE_PIN :14-87; RUNBOOK_RUN_I :165, :339, :614; item7_v1/AUDIT_INSPECTED_RANGES_20261201.md :83, :89). READY_ANCHOR_BRIEF2 :226 says "Do not land data/". **NO ROW** for a durable home.

## 10. origin/ch14-diag

Commit: `1ba3d6f` 2026-11-23 20:44.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| `advisor_bundle.py`, `diagnostics_llm_analyzer.py`, `parameter_advisor.py`, `training_diagnostics.py`, `tests/ch14_cpu_patch.py` | ON MAIN | `ba1d73e` | — |
| `training_health_check.py`, `meta_prediction_optimizer_anti_overfit.py`, `train_single_trial.py` | ON MAIN, later (refactors) | `ba1d73e`, `32e49f6`, `14815a7`, `2b03fe8` | — |
| Wave 1/2 tests and mutants | SUPERSEDED (re-fit at landing) | `ba1d73e` | — |
| PLAN_CH14_DIAGNOSTICS, READY_LOOP_DIAG(_2) | ON MAIN, identical | `ba1d73e` | — |
| `DRAFT_WATCHER_CD07_20261123.diff` | Draft ON MAIN; SUPERSEDED by W3 (`2b03fe8`, `watcher_agent.py:2218-2232, :3475-3479`) | stale comment `training_health_check.py:99` "not applied" | :49 (W3); stale comment **NO ROW** |
| CD-00..CD-13, CD-17, CD-23 | BUILT ON MAIN | git grep tags; CD-17 `406c889` | :91 |
| **CD-14** (actual_mean/std exclusion switch), **CD-15** (retry params reach Step 5), **CD-16** (selfplay episode diagnostics on), **CD-18** (trend can stop selfplay), **CD-19** (selfplay production-code tests), **CD-20** (per-fold diagnostics) | NOT BUILT on main or any branch | 0 `CD-1[4-9]|CD-20` tags in main .py except CD-17 (lead-checked); plan :183-220 | **NO ROW** (0 hits, lead-checked) |
| CD-21 /training page, CD-22 TensorBoard | NOT BUILT | plan :230-231 | ALREADY RECORDED :232, :233 (by phase, not by CD id) |
| CD-12 `llm_on` call-site setting (in hand-landed `watcher_agent.py`) | NOT BUILT | READY_LOOP_DIAG_2 :223 | **NO ROW** |
| `watcher_policies.json` flips `grading_rules: fixed`, `early_stop_round_base: 1` ("each with his yes at landing") | NOT ON MAIN | 0 hits in `watcher_policies.json` (lead-checked); READY_LAND_CH14_DIAG :348 | **NO ROW** |
| Plan Q2-Q7 (prune delete vs move; CD-18; CD-14 default; CD-15 pins; compare-models retry on a non-winner critical; TensorBoard); READY_LOOP_DIAG_2 dead-unit default, `training_health_log` on | open | plan :297-303; READY_LOOP_DIAG_2 :240-241 | **NO ROW** |
| One Step 5 `--diagnostics-level full` on run H then `--regrade`; TODO-CH14-3 (reports not per run_id), TODO-CH14-4 (`trial_class` on Step 5) | open | READY_LAND_CH14_DIAG :547; READY_LOOP_DIAG :153-155 | **NO ROW** (the Step 0-6 pass row may subsume the first; UNVERIFIED) |

## 11. origin/pm-record

Commit: `6a09251` 2026-11-23 20:44. One file.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| `docs/drafts/masking_v1/PM_RECORD_INDEX_20261123.md` (445 lines; read-only index of the PIECE-MATCHER record for the masking work) | **NOT ON MAIN**, held by the owner | `ef272cc` message "pm-record held; owner 2026-11-25 21:39". Main code cites it: `scripts/practice/practice_streams.py:101` (lead-checked), `:625`; `DESIGN_PRACTICE_STREAMS_20261123.md:114` | **NO ROW** |
| Open items inside it: §3.3 skip-sweep `combined` arm (real depth 57 vs controls 56/55, in no PM register, "owner's call"); L03/L08 prospectively anomalous, P5 R1-R3 not run, P4 machine-serial not done; §5 `~/piece_matcher_project` not in git, no second copy, 6.1 GB `data/` without backup | open; PM is exploratory and uncommitted by owner instruction | PM_RECORD_INDEX §3.3, §5 | **NO ROW** (`skip-sweep`, `PM_RECORD`: 0) |

## 12. origin/s172-bp-r3-review (also public/)

Commit: `3088d90` 2026-08-07 16:50 "REVIEW BRANCH ONLY — S172-BP cumulative amendment (rounds 1-3)".

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| All 4 files (coordinator +899, test +1869, R3 report, R3 TB delta) | ON MAIN, byte-identical in `27ae7a9` ("Beta APPROVED 2026-08-07", same parent `3863bc8`; `git diff 3088d90 27ae7a9` adds only 7 docs) | each new `def` present once in `main:miner/range_miner_coordinator.py` | — |

## 13. local s173_pre_split_backup (no remote copy)

Commit: `23919ad` 2026-05-03 17:35 "TEMP: pre-S173 split backup (S170+S173 mixed state)". 57 files. The split landed as `7313a43` (2026-05-03 19:45).

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| 25 files incl. `persistent/active_job_state.py`, `prng_registry.py` K512, patch scripts, s170 scripts | ON MAIN, byte-identical | `7313a43` | — |
| S170 live GPU probe, S170 config parity | ON MAIN | markers in main | — |
| **S173 v2 hooks**: `persistent/pwc_worker_service.py` (`ActiveJobState` import, `on_chunk_start/end`), `persistent_worker_coordinator.py` (`_s173_log_assignment`) | **NOT ON MAIN**; `active_job_state.py` on main has no importer; S174 launchers still copy a ledger nothing writes (`launch_s174.py:1559`). The branch coordinator reads `self._s173_ledger_path` without assigning it (UNVERIFIED whether it ever ran as committed). `REGISTER_GPU_FAULT_PRIOR_WORK.md:1931` says "committed in 7313a43" — partly true | no ruling drops them (UNVERIFIED) | **NO ROW** (`S173`: 0) |
| S171 dispatch throttle | NOT ON MAIN (patch script and `.bak` only) | `REGISTER_GPU_FAULT_PRIOR_WORK.md:1859` | recorded in the register; PWC rows §5 |
| 15 `launch_*.sh`, 15 `.bak` files, survivor NPZs | not on main by design (gitignored); the launch scripts are cited as evidence | `REGISTER_GPU_FAULT_PRIOR_WORK.md:1436, :2180, :1927-1929` | keep-branch: **NO ROW** |

## 14. public/claude/project-status-review-r222oc (public remote only)

Commits: `47be41b`, `2d3e5ce` 2026-07-13. One file: `docs/DOCUMENTATION_RECONCILIATION_20260713_v1_0.md`.

| File / feature | Status | Evidence | TODO row |
|---|---|---|---|
| The document | **NOT ON MAIN** | blob absent from main's tree | **NO ROW** |
| §3-H missing `agent_manifests/trse.json` | FIXED ON MAIN `93918f5` | — | :240 |
| §1 config of record (64/62 features, "RX 6600") | wrong against main (91 features, `models/feature_manifest.py:10`) | do not import | — |
| §3-A/B/D drift (12× RX 6600, 46 PRNG, 285.69 TFLOPS, window min 2 / max 500) in about 28 files; §3-E `PROJECT_MAP.md:14, :22, :246` Step 0 "Fingerprinting ARCHIVED"; §3-F/G banners; §3-I `CURRENT_STATUS.txt` vs `CURRENT_Status.txt`; §3-J/K (UNVERIFIED) | NOT DONE | agent grep on main | :253 covers chapters/README/guide only; :250 Step 0 chapter only; :531 lists both status files. Checklist as a whole: **NO ROW** |

---

## No row in the to-do list

Each line is a proposed one-line row for `docs/TODO_CONSOLIDATED.md`. Status column as proposed. Placement is the owner's.

**A. Work that exists on a branch or in a branch worktree and is not on main (14)**
1. Step 2 diagnostic harness (`scripts/diagnostics/step2_diagnostic_harness.py` + selftest): built on `pwc-offset 9809d7e` and `step2-repair 930fa8b` (newer selftest, check C2); draft doc on main (`ef272cc`); owner Q1-Q5 open (`DRAFT_STEP2_DIAGNOSTIC_HARNESS_20261122.md:163-167`): land, keep as draft, or drop.
2. Step 2 parity comparator `scripts/diagnostics/step2_parity_compare.py`: only on `step2-repair 930fa8b`; land with the harness or retire.
3. Feature contract (`utils/feature_contract.py`, `step2-repair 930fa8b`) not on main; still open on main: label exception becomes `holdout_quality = 0.0` (`full_scoring_worker.py:463-524`), Steps 5 and 6 zero-fill missing features (`meta_prediction_optimizer_anti_overfit.py:748, :775`; `prediction_generator.py:1013`), no contract hash or contract-keyed study. Port, rebuild or retire, with a record.
4. Step 6 guard under `--step2-apply on` (`check_sidecar_settings`, `step2-repair`): integer survivors get default-scorer features against a model trained on applied settings; not on main; whether W2 `d1dfa3f` covers it UNVERIFIED.
5. Land the five `ch14-learn 7368f34` notes unchanged (`PLAN_CH14_LEARNING_LOOP.md`, `READY_LOOP_LEARN_W1A`, `READY_LOOP_LEARN_W2`, `READY_WHY_BLOCK0`, `READY_WHAT_MOVES`): main cites them by branch path (TODO :90, LEADS L-10..L-15, Beta X-LL-SWITCHES Finding 1).
6. Land or retire the two uncommitted surveys in `~/tfm_worktrees/e2e-map` (`SURVEY_CH14_LEARN_20261125.md`, `SURVEY_ITEM5_BRANCHES_20261125.md`), cited from main by worktree path.
7. LL-12 port checklist, to attach to the :67 lane 3 row: three missing imports (`survivors_to_xy`, `fit_predict_neural_net`, `resolve_step5_mirror`, not two); old e2e worktree paths; acceptance flags `--selfplay-validation`, `--hit-evidence`, `--active-file`; X/y settings against D5 `input_profile` (`selfplay-nn 1338194`).
8. pm-record disposition: `PM_RECORD_INDEX_20261123.md` held off main (`ef272cc`, owner 2026-11-25 21:39) while main's `scripts/practice/practice_streams.py:101, :625` and `DESIGN_PRACTICE_STREAMS:114` cite it.
9. PIECE-MATCHER items in that index (owner's call whether they belong here): skip-sweep `combined` arm unregistered (depth 57 vs 56/55); P5 R1-R3 and P4 machine-serial not done; `~/piece_matcher_project` (6.1 GB data) has no backup.
10. S173 v2 first-fault hooks (`pwc_worker_service.py` `ActiveJobState` calls, coordinator `_s173_log_assignment`) only on local `s173_pre_split_backup 23919ad`; `persistent/active_job_state.py` on main has no importer; S174 launchers copy a ledger nothing writes; PWC is non-certifying: retire or re-apply; correct `REGISTER_GPU_FAULT_PRIOR_WORK.md:1931`.
11. RANGE-MINER per-phase capture (`TFM_MINER_PHASE_CAPTURE_DIR`): PARKED by the owner 2026-11-21; code only in git-ignored `~/tfm_worktrees/pwc-offset/logs/parked_capture/`; would close the 10 Stage 4 fields NOT COMPARED.
12. `docs/DOCUMENTATION_RECONCILIATION_20260713_v1_0.md` only on `public/claude/project-status-review-r222oc`: discard (its config table is wrong) and carry its drift checklist as row 46.
13. `step2_apply` has no ParameterSpec in `agents/registry/parameter_registry.py` (READY_ITEM4_SYNC:179, "owner hand-landed and not drafted").
14. Cheap-screen WATCHER manifest/registry draft is recorded (:89); no further row needed — listed here only as checked. *(Not counted.)*

**B. Open items and owner questions carried by branch-origin documents (31)**
15. Step 2 launcher C1 left-outs: F9(a) code push to three hard-coded IPs with failures ignored, F11 broken `--legacy-scoring` (`run_scorer_meta_optimizer.sh:242-248`; READY_C1 Q1, branch-only).
16. Step 2 accepts a 0-row survivor generation and an all-rejected study (READY_C1 Q3, branch-only): refuse or not.
17. W1: Step 3 label recipe under applied settings (owner; `BRIEF_STAGE1_STAGE2.md:36, :76`).
18. `max_offset` is inactive (`best_offset` constant 0): Step 2 tunes a setting no step uses (branch Stage 3 effect table; `utils/step2_config.py` `INACTIVE_SCORER_KEYS`).
19. Should the Step 2 config digest enter Step 5's WATCHER `fingerprint_hash`? (branch Stage 1 Q4).
20. Piece C sub-decisions, to attach to :53: `--dropout` override record vs refuse; candidate defaults and strict-win rule (branch Stage 3 Q2, Q3).
21. Learning-loop plan owner questions Q1 (LL-2 default after one win), Q2 (LL-11 skip-shape carrier), Q6 (count evening draws), Q7 (approve windows in batches): open, not asked.
22. Chapter 13 `--c13-model-loader canonical` as the default (W2 Q1); the switch is in neither registry nor manifests.
23. F-PARITY tolerance for computed features (worst 9.4e-4), owner (W1A Q2); attach to :271.
24. Walk-forward follow-ups: target variants as arms (WHY_BLOCK0 Q1); Step 5 `scale_guard` route (E2E-NN-15); seeded split with replicates (TODO-E2E-21).
25. Selfplay lane 3 questions, to attach to :67: Q2 (promotion rule, split per RECONCILIATION §12), Q5 (should the walk-forward driver call `run_walk_forward_origin`), Q6 (candidate at origin i-1); TODO-E2E-LOOP-1, -2, -4, -5, -7 (`READY_LOOP_SELFPLAY_20261123.md:317-323`).
26. Selfplay `input_profile` default (`selfplay` vs `step5`) for the first approved episode (`DESIGN_SELFPLAY_NN:375`).
27. Step 5 CatBoost GPU sets no `gpu_ram_part` and reserves about 95 % of the card (E2E-NN-9; `train_single_trial.py:434`).
28. NN feature importance is empty (`models/wrappers/neural_net_wrapper.py:450-456`), so NN attribution is absent (E2E-NN-2).
29. Selfplay residuals: contaminated per-worker `ru_maxrss` (`selfplay_fold_worker.py:315`); stale print "Running inner episode (CPU ML)" (`selfplay_orchestrator.py:844`); stale "NN FORBIDDEN" (`docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_6.md:150`).
30. PRAC-1: practice masking settings M15, O7, M18, M12 and output-dependent skip designed, not built (`DESIGN_PRACTICE_STREAMS:198-204`).
31. PRAC-2: check that the GPU `lcg32` kernel honours a small `m` (`:170`).
32. PRAC-6: record in the catalog that `synthetic_lottery.json` is the enhanced generator's seed-42 output (`:64-75`).
33. Chapter 14 items not built: CD-14, CD-15, CD-16, CD-18, CD-19, CD-20 (`PLAN_CH14_DIAGNOSTICS.md:183-220`).
34. CD-12 `llm_on` call-site setting in hand-landed `watcher_agent.py` (READY_LOOP_DIAG_2 :223).
35. Chapter 14 policy flips awaiting the owner's yes: `grading_rules: fixed`, `early_stop_round_base: 1` (READY_LAND_CH14_DIAG :348).
36. Chapter 14 open questions: plan Q2-Q7; dead-unit default; `training_health_log` on (plan :297-303; READY_LOOP_DIAG_2 :240-241).
37. Chapter 14: one Step 5 `--diagnostics-level full` on run H then `--regrade` (READY_LAND_CH14_DIAG :547); TODO-CH14-3 (reports per run_id), TODO-CH14-4 (`trial_class` on Step 5).
38. Stale comment `training_health_check.py:99` ("WATCHER draft line, not applied"); W3 `2b03fe8` replaced it.
39. Cheap screen TODO-SCREEN-2..7 (`DESIGN_CHEAP_SCREEN:373-378`).
40. Brief II open questions Q2-Q7 and shortcut A12 (STATUS_AND_PLAN_ANCHOR :235-240); attach to :196.
41. One-card macro view: 2²⁶ vs 2²⁸ seeds per window (READY_ONE_CARD_TIMING_QUIET :77).
42. X-WINDOW-ANCHOR-II R1 drafted and never sent; Brief II landed (`bd5eb56`) with no Beta reply on file: send, or record why not.
43. Registry: register the remaining switches of the 275-spec draft (`switch_patches_20261123/`, regenerate per REGISTRY_REPAIR :161), and grammar change G5 (non-numeric `proposed_value`).
44. Switch-map gaps: G6/LL-18 WATCHER route for the loop drivers; G12 halt file in /tmp; G13 `strategy_recommendation.json` has no reader; G14 `parameter_registry.json` drift; G15 `pool_size` sent as `--k`; G17 learner-switch bounds (LL-15); G3, G16 unchecked (`AUTONOMY_SWITCH_MAP_20261123.md`).
45. Lead follow-ups with no to-do row: L-8 (shuffled-draw rig control; recurrence on other sessions and window sizes; `docs/LEADS.md:658`), L-9 (run I generation, later untouched period, shuffled control, vote-position arms; `:819-830`), L-14 F-a, F-b and the A0 key question (`:1013-1066`; READY_LOOP_MISS :341).
46. Front-door doc drift (from item 12): RX 6600 ×12, 46 PRNG, 285.69 TFLOPS, window 2/500 in about 28 files (`PROJECT_MAP.md:179-182, :239`; `agent_contexts/step1_window_optimizer.md:8, :10`; `instructions*.txt`; `SOAK_TEST_HANDOFF_PROMPT.md`); `PROJECT_MAP.md:14, :22, :246` Step 0 still "Fingerprinting ARCHIVED"; two CURRENT_STATUS files; add a drift grep gate. Do not adopt that doc's 64/62 feature count.
47. Multi-trial switched Step 1 search with `deliver_skip_range` on: planning only, decisions D1-D7 open (`PLAN_MULTITRIAL_SWITCHED_SEARCH.md`).
48. Grader Q4: optional real-time cutoff, default off (READY_E2E_GRADER §4 Q4), if still wanted.

**C. Preservation, so cited evidence is not lost (2)**
49. Give a durable home with sha256 to evidence that lives only in untracked worktree folders and is cited by main: `~/tfm_worktrees/anchor-brief2/data/` (212 files), `~/tfm_worktrees/ch14-learn/data/ch14_learn/` (2.7 GB, L-10..L-15), run H grade and vote outputs in `~/tfm_worktrees/e2e-grader|e2e-vote/data/` (`docs/LEADS.md:779-781`), `~/tfm_worktrees/pwc-offset/logs/parked_capture/`.
50. Do not delete these branches until their content lands or is retired with a record: `selfplay-nn`, `practice-streams` (cited as `branch:` paths), `step2-repair`, `pwc-offset`, `ch14-learn`, `pm-record`, local `s173_pre_split_backup` (`REGISTER_GPU_FAULT_PRIOR_WORK.md:1436, :2180` cite its launch scripts). `s172-bp-r3-review` is fully in `27ae7a9` and can go at the owner's word.

**Count: 49 proposed rows** (A: 13, B: 34, C: 2; line 14 is a check, not a row).
Corrections to the prior record found on the way: RECONCILIATION §3 says the LL-12 validator imports two functions main lacks; it is three. RECONCILIATION §3 does not list the five ch14-learn notes or the pm-record index as unlanded.

## Not searched

- **Uncommitted work in other worktrees.** 335 worktrees are registered; 279 have uncommitted or untracked files (6,822 entries, `data/` excluded), across `~/.local/state/api-agents/worktrees/` (310 folders), `~/tfm_worktrees/` and `/mnt/scratch/tfm_worktrees/sub/`. Only the 13 branch worktrees were read. Most are agent lanes whose output landed, but this audit did not prove it. This is the largest unsearched surface.
- **Unreachable commits.** `git fsck --unreachable --no-reflogs` lists 52 commits not on any ref, dated 2026-04-03 to 2026-12-03 (S161/S162 TCP-PWC work, S166 warm-start, S170/S171, S172 Phase 5 D5 C2 `631c850`/`7137c95`, old stash entries, a 2026-12-03 stash pair on `e67ea98`). They were listed, not compared with main.
- The content of untracked `data/` folders, beyond confirming cited paths exist.
- `logs/e2e_session/` owner files (not tracked): whether any open question listed above was answered there.
- ser8 archives, the rigs, `.127`, VM101 live state outside the repo, `~/piece_matcher_project`, the private-repo branches not fetched here (only `origin` and `public` refs as last fetched; no `git fetch` was run).
- Behavioural equivalence of rebuilt code: comparisons are by blob, diff, line containment and identifier; no suite was run. Gate and mutant counts are as recorded.
- Branch docs were checked by line containment, which ignores order and duplicates.
