# PLAN · landing LL-7 (signed attribution) and LL-8 (observe-only attribution cycle) onto main `2384024` (for 2026-11-26)

- **Task:** `~/distributed_prng_analysis/logs/e2e_session/TASK_LL78_PLAN_20261125.txt` (lead, 21:01).
- **Read only:** no commit, no suite, no card, no relay; written only in `~/tfm_worktrees/ll6-land/docs/drafts/loop_v1/`.
- **Base:** main = `238402403b03ff0df1d091b941d2100faf930372` (LL-6 landed). Branch: ch14-learn `7368f34` (two WIP snapshots on `41ad509`).

## Prior record

**Searches run** (main `2384024`):
1. `git grep -lE "LL-7|LL-8|attribution_cycle|signed attribution|per_survivor_attribution_signed"` over the catalog, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, TODO, BACKLOG, LEADS, `docs/exchange/`, the system map and `docs/drafts/`. Hits:
   - `docs/LEADS.md`;
   - `docs/drafts/loop_v1/READY_LAND_LL6_20261125.md`, `BETA_R1_LL6_SUMMARY_20261125.md`, `READY_LOOP_MISS_20261123.md`, `SWITCH_CHECK_20261123.md`;
   - the draft registry patch;
   - the two X-LL6-BUNDLE R1 exchange files.
2. `grep -lE "LL-7|LL-8|attribution_cycle|why-report|TODO-WHY" logs/e2e_session/*.txt` found 10 files, including `TASK_LOOP_ADDENDUM_3.txt`, `TASK_LEARN_WHY_BLOCK0_20261124.txt`, `OWNER_RULINGS_pending_list_20261124.txt` and the LL-6 tasks.
3. Chapter 13 audit (`docs/CHAPTER_13_AUDIT.md:45`, `:116`, `:149`, `:209`) and system map §4.2, §4.5, §5 (`docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:89`, `:113`, `:121`).
4. My own survey `~/tfm_worktrees/e2e-map/docs/drafts/loop_v1/SURVEY_CH14_LEARN_20261125.md` §2 (U2, U3, U5) and §4.

**Documents that decide, order or record the subject:**
- **The order:** lead `TASK_LOOP_ADDENDUM_3.txt:14` (wave 2: LL-6, LL-7 "signed attribution by name", then LL-8 "as an observe-only runner", building on the miss report's cohorts, bands, selection split and abstention).
- **The rulings:**
  - system map §5 `:121`, "Attribution semantics — signed contributions required" (LL-7);
  - §4.5 `:113`, the positional-alignment prohibition (LL-7 name checks; Beta's Finding 2);
  - Chapter 13 audit B15 `:149`: attribution cannot execute (the ranked-record producer and the trigger inputs).
- **Why LL-8 is wanted now:** owner, via the lead, `OWNER_RULINGS_pending_list_20261124.txt:28`, TODO-WHY-1: the lead runs the attribution cycle by hand after each block; an automatic trigger only after real reports prove useful. Lead `TASK_LEARN_WHY_BLOCK0_20261124.txt` (the block-0 run by hand).
- **Beta, X-LL6-BUNDLE R1** (`docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md`, landed `ed2d22d`):
  - Q3 SUGGESTION (tier fix with LL-7 or LL-8);
  - Finding 2 THEORETICAL (bind the canonical input before real artifacts).
  - The lead recorded both as follow-ups (`TASK_LL6_BETA_Q5_FIXES_20261125.txt`; READY note "After Beta R1").
- **The build record,** branch only: `ch14-learn:docs/drafts/loop_v1/READY_LOOP_LEARN_W2_20261123.md` (28 gates, 10 mutants on `41ad509`).
- **Leads that cite the branch notes:** `docs/LEADS.md` L-10 to L-13 and L-15 (on main since `58ba7b3`) cite `READY_WHY_BLOCK0` and `READY_WHAT_MOVES`, which are still not on main.

**Labels:**
- `ALREADY RECORDED`: the LL-7/LL-8 design and order; Q3; Finding 2; TODO-WHY-1.
- `NEW`:
  - the file classes against `2384024`;
  - the test faults and the re-fit;
  - the assignment of Q3 and Finding 2 to LL-7 and LL-8;
  - three facts found while planning:
    - three different feature-name hash conventions;
    - Chapter 13's reader expects `ranked_predictions.json`, while LL-5 writes `ranked_predictions.jsonl`;
    - main's `e2e_vote_npz.py` already produces LL-8's vote input.
- `CHANGES A RULING`: none.

**Not searched:** ser8, the private repository, the rigs, and the branch's `data/` beyond the file lists below.

## Plain summary

1. **Two landing units, each additive and default-off.**
   - **LL-7:** about 253 new lines in `per_survivor_attribution.py`; the four existing functions are unchanged and main's copy has not moved since the merge base.
   - **LL-8:** one new script, `scripts/diagnostics/attribution_cycle.py`.
   - No conflicts. LL-6, which both need, is on main.
2. **The branch test `tests/test_ll_wave2.py` does not land.** It reads `HEAD`, defaults to a file in another worktree, does not redirect temp and cache dirs, and uses in-process monkeypatch mutants. Write two new tests to the LL-6 standard: a full-sha pin, the `--out` and `--boundary` gates, source mutants credited only when green unmutated.
3. **Beta's Q3 belongs in LL-7,** together with the input-validation half of Finding 2. One validated, scaled, name-keyed vector feeds both the attribution and the tier path in Chapter 13. This touches `chapter_13_orchestrator.py` and `per_survivor_attribution.py`; with no bundle, behaviour is unchanged.
4. **The record-binding half of Finding 2** (ranked record ↔ bundle checkpoint and schema) is **not in LL-7 or LL-8**. Chapter 13 has no producer for its reader today. It goes with the Chapter 13 activation work (B15 / LL-9), and `canonical` stays off on real artifacts until then. LL-8 binds its own inputs: make its checkpoint pin required.
5. **The block-0 harnesses under `data/` do not land.** LL-8 plus main's `e2e_vote_npz.py` replace the why-report scripts; the 2.6 GB what-moves harness stays as recorded evidence.
6. **Pools and hit measurement: nothing changes at defaults.** LL-7 adds functions, and its Chapter 13 change acts only under the opt-in `canonical`. LL-8 reads grader outputs and grades nothing.
7. **Order:** LL-7, then LL-8 (LL-8 calls LL-7). Each gets a fresh proof on a copy of main and a Beta review before commit if the lead wants one.

## 1. Files per unit and their class against `2384024`

| Unit | Path | Branch blob | `2384024` | Class |
|---|---|---|---|---|
| LL-7 | `per_survivor_attribution.py` | `5353a658` (+253 −0) | `71481787` = `41ad509`'s (not changed on main) | **(c)**, purely additive, merges cleanly |
| LL-7 (new, Q3) | `chapter_13_orchestrator.py` | — | `3b8c725b` (= the branch's, LL-6 landed) | **new work:** the tier path and input validation (§3); not on the branch |
| LL-8 | `scripts/diagnostics/attribution_cycle.py` | `f4a8adbd`, new | absent | **(c)** |
| LL-7/LL-8 | `tests/test_ll_wave2.py` | `128eae07`, new | absent | **do not land:** replace with new tests (§2) |
| context | `models/inference_bundle.py`, `prediction_generator.py`, `chapter_13_orchestrator.py` (LL-6 part) | — | on main (`c16f990`, `2384024`) | (a) |
| context | `scripts/diagnostics/e2e_miss_report.py` (LL-8 calls it) | — | on main, sha256 `ec7c7ad1…` = the pin in `attribution_cycle.py:57` | (a) |
| context | `models/feature_manifest.py`, `.json` (LL-8 reads them) | — | on main (`7f4505a`) | (a)/(b) |
| notes | `PLAN_CH14_LEARNING_LOOP.md`, `READY_LOOP_LEARN_W1A`, `_W2`, `READY_WHY_BLOCK0`, `READY_WHAT_MOVES` | new | absent | **(c)** docs; land unchanged, to keep the line anchors that `docs/LEADS.md` L-10 to L-15 and Beta cite (survey U4) |

- **No hand-landed or governed path** (`scripts/owner_land.py:25-28`; `GOVERNED_FILES` in `scripts/gate12_parity_gate.py:174`).
- **Pipeline marks:** neither unit touches a Step 1-6 file. LL-7 touches two Chapter 13 modules.
- **Switches:** LL-7 and LL-8 add no CLI switch to a pipeline step. `attribution_cycle.py` is a stand-alone script with a `--spec`.

## 2. What the branch's tests do wrong, and the re-fit

`tests/test_ll_wave2.py` (595 lines; its LL-6 part is superseded by the landed `tests/test_ll6_inference_bundle.py`):

| Fault | Where (branch) | Re-fit |
|---|---|---|
| **Reads `HEAD`** for the "unchanged" gate. After landing it would compare the new code with itself | `head_module` `:53-61`; `LL7.old_absolute_output_unchanged_vs_HEAD` `:376` | `git show 238402403b03ff0df1d091b941d2100faf930372:per_survivor_attribution.py` (full sha, `--baseline-rev`, `HEAD` refused) and a precondition gate: the baseline lacks `per_survivor_attribution_signed`, the tree has it |
| **Reads another worktree:** LL-8's default miss-report path | `attribution_cycle.py:56` (`~/tfm_worktrees/e2e-vote/...`) | Default to `REPO_ROOT / "scripts/diagnostics/e2e_miss_report.py"`. The pinned sha256 already equals main's copy |
| **Writes outside `--out`.** The LL-6 root-cause gate wrote `diagnostics_outputs/history/` into the worktree (the 3 `root_cause_*.json` files found there). No temp or cache redirect; the LightGBM matplotlib cache can land in `/tmp` (Beta Q5) | `:274`; whole file | The LL-6 harness pattern: `redirect_env_roots` before imports, `--boundary` with `boundary_snapshot`/`boundary_diff`, the sibling-write negative control, cwd under `--out` for any Chapter 13 call |
| **Mutants are in-process monkeypatches** (`drop_sign`, `positional_zip`, `nested_bands`, `global_counted_as_seed_evidence`, `abstention_ignored`), credited by a call counter | `:393`, `:416`, `:549-573` | Source mutants in a `sys.path`-first code dir, each with a marker where a statement position exists, credited only when the target gates are green unmutated (the LL-6 rule). Keep the five, and add one per new gate (§3) |
| **One file for three units** | — | Two new files: `tests/test_ll7_signed_attribution.py` and `tests/test_ll8_attribution_cycle.py`. Reuse the landed LL-6 helpers by import (`build_fixtures`, `redirect_env_roots`, `boundary_snapshot`, `make_mutant_dir`), not by copying, and without changing that landed file |
| Fixtures: `--trials 2` with Optuna storage inside `--out` | `train` `:90-105` | Keep storage inside `--out`. `--trials 1` (single-shot) as in LL-6, unless LL-7 needs a tuned model; check the Optuna listing before and after |
| **Tolerance re-declared after a failure** (`BATCH_ROW_ATOL` 1e-9 → 1e-6 after run 1 failed at 3.2e-9) | `:39`, `:364-366` | Keep 1e-6, stated as re-declared after measurement, with the reason (float32 summation order). Declare it in the READY note, not only in a comment |

What the re-fit tests must still show (from the W2 note, `READY_LOOP_LEARN_W2_20261123.md:118-140`):
- **LL-7:**
  - tree completeness ≤ 1e-4;
  - NN integrated-gradients residual shrinks with steps;
  - batch = row;
  - old absolute output unchanged against the pin;
  - name and count checks fail closed.
- **LL-8:**
  - runs, with A-NORM inside;
  - a planted per-seed signal ranks first;
  - per-run columns are context only;
  - sparse cohorts abstain;
  - bands are disjoint;
  - priorities carry the advisory and LL-3 variants;
  - refusals (votes sha, miss-report sha, out-dir outside `data/`).

## 3. Beta's Q3 and Finding 2: where they go

**Q3, into LL-7.**
- **The defect:**
  - `Chapter13Orchestrator._run_regime_shift_analysis` (`chapter_13_orchestrator.py:859-904`) passes the raw `predictions` to `compare_pool_tiers` (`per_survivor_attribution.py:323`). That function does `np.array(s["features"])` (`:387`).
  - With name-keyed rows that fails. With an equal-width positional NN row, the tier path gets an unscaled input. Both are under `canonical`; the post-draw call (`chapter_13_orchestrator.py:845-847`) does not pass the bundle.
- **The change:**
  - add a `bundle=None` parameter to `compare_pool_tiers`;
  - pass the bundle from `post_draw_root_cause_analysis` to `_run_regime_shift_analysis` to `compare_pool_tiers`;
  - when a bundle is present, build each tier input with the same function as the attribution path, `_c13_model_input` (`:89-99`): `bundle.vector` then `bundle.transform`. Without a bundle, the code is byte-for-byte today's path.
- **Tests:**
  - named rows in a regime-shift fixture whose tier output must be written and must equal the tier comparison computed on the bundle vectors;
  - the legacy path's tier output equal to the pinned baseline;
  - mutants: the tier path without scaling, and the tier path fed raw features.
- **Why LL-7:** the tier comparison is part of the attribution module LL-7 extends, and the fix is about which vector the attribution sees. LL-8 does not use the Chapter 13 tier path.

**Finding 2, split in two.**
- **(a) Input validation at the canonical boundary, into LL-7** (the same function as Q3).
  - Under `canonical`, `_c13_model_input` accepts a positional list when its width matches (`:94-97`). That is the §4.5 prohibition. Refuse positional input under `canonical`: name-keyed maps only.
  - Test: a same-width reordered positional vector must be refused, not attributed.
- **(b) Binding a ranked-prediction record to the bundle's checkpoint and schema: neither LL-7 nor LL-8.**
  - Today nothing writes what Chapter 13 reads. Its reader opens `predictions/ranked_predictions.json` (`chapter_13_orchestrator.py:922-985`), while LL-5 writes `ranked_predictions.jsonl` from the vote harness, one object per draw (`scripts/diagnostics/e2e_vote_harness.py:83`, `:828-880`).
  - The LL-5 record does carry `model_id.checkpoint_sha256` and `feature_schema_sha256`. But three different name-hash conventions exist:
    - vote harness: sha256 of the canonical JSON of the names (`e2e_vote_harness.py:714`);
    - LL-7: sha256 of `",".join(names)` (`_names_sha`);
    - the sidecar's own `feature_schema_hash`, which the bundle carries.
  - The binding needs one declared convention. It belongs with the Chapter 13 activation work: B15, the reader for the LL-5 format, the regression trigger, LL-9.
  - **Until then `canonical` must not be used on real artifacts.** It is opt-in and observe-only, and that is recorded in the LL-6 READY note.
- **LL-8's own inputs are already bound** by sha256 (survivors, votes, grader files with `SHA256SUMS`, miss report) and by name (`bundle.matrix` refuses a missing name). Its checkpoint pin `expect_checkpoint_sha256` is optional (`attribution_cycle.py:222-224`). **Make it required in LL-8,** and record the bundle's `feature_schema_hash` in `run_record.json`.

## 4. The block-0 harnesses under `data/` (ch14-learn, untracked)

| Harness | Files (sha256 prefix) | Plan |
|---|---|---|
| why-report, block 0 | `why_block0/rebuild_block0.py` `31782214`, `anorm_block0.py` `244d6298`, `why_analysis.py` `c2db81b2` | **Superseded once LL-8 lands.** The vote matrix comes from main's `scripts/diagnostics/e2e_vote_npz.py`, which writes exactly LL-8's input (`V`, `seeds`, `combined_index`, rows in Step 3 file order; `:10-12`, `:91`). A-NORM runs inside LL-8 (`attribution_cycle.py:269-272`). The analysis is LL-8's report. Kept as the evidence behind `READY_WHY_BLOCK0` (27 MB). [UNVERIFIED: that `e2e_vote_npz.py` accepts a walk-forward origin's spec as well as run H's; check before the first hand run] |
| what-moves, block 0 | `what_moves/wm_step5.py` `7f5f7e2e`, `wm_ranker.py` `ac74f258`, `wm_score.py` `a8559034`, `wm_labelvotes.py` `6a89af0e`, `wm_queue.py` `fcb13be2`, `wm_analyze.py` `8dd4e345`, `wm_final.py` `8390fa43`, `lgb_thread_bench.py` `7083e6ac` | **Does not land.** It is a scratch retraining harness with absolute paths into e2e-map and e2e-vote, and no tests. It stays as the evidence behind `READY_WHAT_MOVES` and leads L-11 to L-13 and L-15 (2.6 GB, one copy on disk). Making it a tool would be new work, not a landing |

**The notes unit** (survey U4) can land with LL-8, or any time, unchanged, so the line anchors cited by `docs/LEADS.md` and by Beta stay valid.

## 5. What each changes for pools, or for how hits against k/1000 are measured

**Nothing at defaults, for either unit.**
- **LL-7:**
  - It adds functions (`per_survivor_attribution_signed`, `attribute_row`, `per_survivor_attribution_signed_matrix`) and calls none from any pipeline step.
  - Its Chapter 13 change (§3) acts only when a bundle is present, that is under `--c13-model-loader canonical`. That is observe-only root-cause output, which ranks, trains and grades nothing.
  - Steps 1-6, the vote harness and the grader are untouched.
- **LL-8:**
  - A stand-alone, observe-only script. It reads Step 3 rows, a model, a vote matrix and the grader's `per_draw.jsonl` (sha-checked), and writes only under its `--out-dir`.
  - Its output says what the ranking leans on. It is labelled "ADVISORY / DEVELOPMENT. A pointer, not a measurement of hit rate" (`attribution_cycle.py:58-60`).
  - It does not change how hits against k/1000 are measured: the grader stays the only measurement. Any variant it points to must be measured on the walk-forward, as a graded setting comparison (LL-3 flags, LL-4).

## 6. Order and steps for tomorrow (each needs the lead's go; no commit by an agent)

1. **LL-7.**
   - In a fresh detached worktree of `2384024`: the branch's `per_survivor_attribution.py`, plus the Q3 and Finding 2(a) changes in it and in `chapter_13_orchestrator.py`, plus `tests/test_ll7_signed_attribution.py`.
   - Prove the default unchanged against `2384024`: the old absolute functions, the legacy root cause, and the tier output.
   - Non-vacuity: `canonical` now writes a tier file from named rows.
   - Mutants per the LL-6 standard.
   - Then the landed suites: `test_ll6_inference_bundle` (it must still pass, because LL-7 changes `chapter_13_orchestrator.py`), `test_ll_feature_settings`, the vote suites and the walk-forward selftest.
   - Beta review before commit if the lead wants one. LL-7 touches Chapter 13, not a Step file.
2. **LL-8,** after LL-7 lands.
   - `attribution_cycle.py` with the repo miss-report default and the required checkpoint pin, plus `tests/test_ll8_attribution_cycle.py`. Same proof standard.
   - The first hand run on a walk-forward block is a separate task, after the lead's go, read-only on the run outputs.
3. **The notes (U4),** unchanged, with LL-8 or separately.
4. **Not in these units:** the Chapter 13 record binding (Finding 2b), the LL-5 reader format, and the regression trigger (B15 / LL-9).
