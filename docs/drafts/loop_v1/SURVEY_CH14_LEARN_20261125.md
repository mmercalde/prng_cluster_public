# SURVEY · ch14-learn (`7368f34`) against main `7f4505a` · what is left to land, in what order (2026-11-25)

- **Task:** `~/distributed_prng_analysis/logs/e2e_session/TASK_CH14_LEARN_SURVEY_20261125.txt` (lead, 18:10; handoff section 0 item 5, first branch).
- **Read only.**
  - I changed no file in any worktree and ran no test, so nothing was trained, voted or graded.
  - Nothing was committed and no card was used.
  - The only files written are this note and scratch copies of git blobs, diffs and three-way merges in `~/tfm_worktrees/e2e-map/data/survey_ch14_20261125/`. That directory is ignored and can be deleted; every figure below can be rebuilt from the commands named.
- **Other agents.** I did not touch the files of the other two agents (leads-tidy: `docs/LEADS.md` and the small branches; registry-repair: `agents/registry/parameter_registry.py` and the switch registrations). I read leads-tidy's uncommitted `docs/LEADS.md` for the lead rows that cite this branch, and nothing else of theirs.

## Prior record

**Searches run** (main = `7f4505a` unless stated):

1. `git grep -lE "ch14-learn" 7f4505a -- docs/` found 16 files. The ones that record this branch's work:
   - `docs/drafts/loop_v1/READY_LAND_LL_SWITCHES_20261125.md`: LL-1/2/3 were taken from ch14-learn into e2e-map, fixed and landed.
   - `docs/drafts/loop_v1/REGISTRY_REPAIR_20261124.md:240-259`: the LL-2/LL-3 flags, with the label "(ch14-learn, e2e-map)".
   - `docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md:84`: plan items LL-15 and LL-16 point at the ch14-learn plan.
   - `docs/exchange/{to,from}_beta/X-LL-SWITCHES_R1_*`: Beta's Finding 1 cites `READY_LOOP_LEARN_W1A_20261123.md:44-57,274-284` on this branch.
2. `git grep -nE "LL-6|LL-7|LL-8|inference_bundle|inference bundle" 7f4505a -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/TB_RULING_REQUEST_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` found no hits.
3. `grep -nE "Blocker 3|inference bundle|A-NORM" docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md` found the Blocker 3 ruling and gate A-NORM at `:95-111` and the activation list at `:256`.
4. `ls logs/e2e_session/` and `grep -lE "LL-6|LL-7|LL-8|inference bundle|WHY_BLOCK0|WHAT_MOVES|why-report|what moves" logs/e2e_session/*.txt`. Each hit read in full:
   - `OWNER_DIRECTION_learning_loop_team_20261123.txt:1-6`;
   - `TASK_CH14_LEARN.txt`, `TASK_LOOP_LEARN.txt`;
   - `TASK_LOOP_ADDENDUM_3.txt:13-14` (wave 2: LL-6, LL-7, LL-8);
   - `TASK_LEARN_WHY_BLOCK0_20261124.txt`, `TASK_LEARN_WHAT_MOVES_20261124.txt`;
   - `OWNER_RULINGS_pending_list_20261124.txt:28` (TODO-WHY-1);
   - `OWNER_RULING_switch_registration_order_20261125.txt`.
5. `grep -nE "L-1[0-5]|READY_WHY_BLOCK0|READY_WHAT_MOVES"` on `~/tfm_worktrees/leads-tidy/docs/LEADS.md` (uncommitted, at `7cac105`): leads L-10 to L-13 and L-15 cite the two READY notes and say they are "not on main" (`:846`, `:900`, `:906`, `:952`, `:991`, `:1069`). Main's `docs/LEADS.md` has no L-10 to L-15.
6. Hand-landed and governed sets, read live: `scripts/owner_land.py:25-28` and `GOVERNED_FILES` in `scripts/gate12_parity_gate.py:174`.

**Labels:**
- The LL-1/2/3 landing, LL-4 (`scripts/diagnostics/compare_settings.py`, landed `76234eb`) and LL-5 (`--emit-ranked-predictions` in the vote harness, landed `f7227e3`) are `ALREADY RECORDED`.
- The file classes, landable units, overlaps and dependencies below are `NEW`. They were found by reading, not by running anything.
- Five facts are `NEW` and are not recorded anywhere I searched:
  - `models/inference_bundle.py` is in no commit, while the branch's committed `prediction_generator.py` imports it;
  - `tests/test_ll_wave2.py` writes outside its `--out`;
  - the test's baselines read `HEAD`;
  - the attribution cycle reads the miss report from the e2e-vote worktree;
  - selfplay-nn's scaler cites the Step 6 lines LL-6 moves.
- `CHANGES A RULING`: none.

**Not searched:** the lead's handoff document itself (its "section 0 item 5" is known only from the task line; no handoff for 2026-11-24/25 is in `docs/` or `logs/e2e_session/`), ser8 archives, the private repository, the rigs, and project files outside the repository. ch14-diag, selfplay-nn and step2-repair were read only for the files and hunks they share with ch14-learn.

## Plain summary

- **The branch is two WIP snapshot commits on `41ad509`** (`5a70207`, `7368f34`). It changes 17 files and has no uncommitted or untracked work outside `data/`.
- **Seven of the 17 files are LL-1/2/3, and all seven are on main now.**
  - Four are on main byte for byte: `full_scoring_worker.py`, `survivor_scorer.py`, `models/feature_manifest.json`, `tests/ll_step3_runner.py`.
  - Three are on main in a later form, after Beta's R1 and the lead's two addenda: the optimizer, `models/feature_manifest.py`, `tests/test_ll_feature_settings.py`.
  - The branch has nothing in those three that main lacks. **Taking the branch's copy of any of them would undo the AD2 fixes on main.**
- **What is really unlanded is wave 2 and the notes:**
  - LL-6: one inference bundle for Step 6 and Chapter 13, including one hunk in `prediction_generator.py`;
  - LL-7: signed attribution;
  - LL-8: the observe-only attribution cycle;
  - their one test file;
  - five notes (the plan, two READY notes and the two block-0 reports);
  - the scratch harnesses of the two block-0 reports, which live under `data/`.
- **No unlanded unit conflicts with main.** The branch's `prediction_generator.py` merges cleanly onto main: the LL-1 hunks are already there and the LL-6 hunk does not touch them. The other unlanded files are new, or are not changed on main since the merge base.
- **`models/inference_bundle.py` exists in no commit.**
  - It is ignored (`.gitignore:162` `models/`) and untracked, and there is one copy on disk: sha256 `586a33752363ef5821bbc31b991de1355c5baf3c0b78c8a263f232a9fb904be6`, 12,134 bytes, 264 lines, mtime 2026-11-23 18:18.
  - `git rev-list --all --objects` has no object by that name, and none of the stash entries holds it.
  - Yet the branch's committed `prediction_generator.py:401` imports it. A checkout of `7368f34` alone would raise `ImportError` the first time Step 6 loads a neural_net scaler.
- **Three of the other branches touch the same files:**
  - **step2-repair** touches 4 of the 17 files. It conflicts with main's landed LL-1/LL-2 hunks in three of them, not with any unlanded ch14-learn hunk.
  - **ch14-diag** touches only the optimizer, and merges onto main cleanly.
  - **selfplay-nn** shares no file, but its new `utils/nn_feature_scaler.py` cites the Step 6 clamp lines that LL-6 moves.
- **Recommendation: land LL-6 first** (§4). It secures the only copy of `inference_bundle.py`. LL-7, LL-8 and both block-0 harnesses import it, and it is the loader the system map's Blocker 3 ruling requires.
- **No hit-rate evidence** is in this survey. Nothing in it says any unit helps hit rate. The block-0 reports are DEVELOPMENT evidence on one looked-at block.

## 1. Every file the branch holds that is not on main

Method:
- Blob ids at the branch (`7368f34`), the merge base (`41ad509`) and main (`7f4505a`).
- For each main commit since the merge base that touches the file, whether that commit holds the branch's blob.
- `git merge-file` with base `41ad509`, ours main, theirs the branch.
- `diff` of branch against main, to see which side holds what.

Classes: (a) on main byte for byte; (b) on main in a later form; (c) real unlanded work; (d) conflicts with main at hunk level.

| # | Path | Branch change since `41ad509` | Main `7f4505a` | Class |
|---|---|---|---|---|
| 1 | `full_scoring_worker.py` | LL-2, +38 −8 | equal blob `29a69317`, landed `7cac105` | **(a)** |
| 2 | `survivor_scorer.py` | LL-2, +96 −11 | equal blob `153fc6a6`, `7cac105` | **(a)** |
| 3 | `models/feature_manifest.json` | LL-1, new, 522 lines | equal blob `a8f67496`, `7f4505a` (force-added) | **(a)** |
| 4 | `tests/ll_step3_runner.py` | LL-2 test runner, new | equal blob `b9a14f91`, `7cac105` | **(a)** |
| 5 | `meta_prediction_optimizer_anti_overfit.py` | LL-3, +40 −3 | later form, `7cac105`. Main adds the AD2 fixes: `allow_target_columns_as_features` (`:1409`, `:1444`), `is not None` tests (`:1491-1498`), CLI flag (`:3143`), the `[LL-3] REFUSED` exit (`:3206-3232`). The branch has 21 lines main lacks, all older forms of those same lines. | **(b)**. The three-way merge reports 5 conflicts, at exactly those five places, each between the older and the newer form of the same LL-3 hunk. Nothing to land. |
| 6 | `models/feature_manifest.py` | LL-1/LL-3, new | later form, `7f4505a`: main adds `LL3_ALLOW_TARGETS_FLAG`, `_ll3_requested`, `validate_step5_settings` (`:183-226`), the (d) check (`:251-253`) and the `requested` record (`:258`, `:289`). The branch's 7 lines main lacks are the older empty-list check. | **(b)**. Both sides add the file, so the merge marks 4 conflicts against an empty base; those markers carry no meaning. Nothing to land. |
| 7 | `tests/test_ll_feature_settings.py` | LL-1/2/3 test, new | later form, `7cac105`: fixtures instead of live run H paths, pinned `--baseline-rev 50cd683` instead of `HEAD`, AD2's CLI refusals and mutants, the window-config check. The branch's 27 lines main lacks are the old live-path constants and the `git show HEAD:` baseline. | **(b)**. Nothing to land. `make_fixture`, which `test_ll_wave2.py` imports, is identical on both sides. |
| 8 | `prediction_generator.py` | LL-1 (`:133`, `:195`, `:224`, `:776`, `:979`, `:1029`) plus **LL-6** (`:393-451`: the NN scaler body moved to `models.inference_bundle.load_nn_scaler`, called from `_load_nn_scaler`) | LL-1 hunks equal; LL-6 hunk absent | **(c)**, the LL-6 hunk only. It merges cleanly (0 conflicts). Read side by side, the moved body is mechanical: `self._x =` becomes a returned dict, `self.logger` becomes `logger`, numpy is imported at module level. The log lines, the checks and the `1e-12` clamp are unchanged. |
| 9 | `chapter_13_orchestrator.py` | **LL-6**, +57 −4: `--c13-model-loader {legacy,canonical}` (default `legacy`), `--c13-models-dir`, `_load_model_canonical`, `_c13_model_input`, `bundle=` passed to root cause | unchanged since `41ad509` | **(c)** |
| 10 | `per_survivor_attribution.py` | **LL-7**, +253 −0: `per_survivor_attribution_signed`, `attribute_row`, `per_survivor_attribution_signed_matrix`, `AttributionInputError`; the four existing functions untouched | unchanged since `41ad509` | **(c)** |
| 11 | `scripts/diagnostics/attribution_cycle.py` | **LL-8**, new, 370 lines | absent | **(c)** |
| 12 | `tests/test_ll_wave2.py` | LL-6/7/8 test, new, 595 lines: 28 gates, 10 mutants (W2 note `:26`) | absent | **(c)** |
| 13 | `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md` | the LL-1 to LL-16 plan | absent | **(c)** docs |
| 14 | `docs/drafts/loop_v1/READY_LOOP_LEARN_W1A_20261123.md` | LL-1/2/3 build record | absent | **(c)** docs, historical; cited by Beta |
| 15 | `docs/drafts/loop_v1/READY_LOOP_LEARN_W2_20261123.md` | LL-6/7/8 build record | absent | **(c)** docs |
| 16 | `docs/drafts/loop_v1/READY_WHY_BLOCK0_20261124.md` | block-0 why-report | absent | **(c)** docs; cited by L-10 |
| 17 | `docs/drafts/loop_v1/READY_WHAT_MOVES_20261124.md` | block-0 what-moves map | absent | **(c)** docs; cited by L-11, L-12, L-13, L-15 |

**Class (d) is empty for the unlanded work.** The only textual conflicts are in rows 5-7. There the branch holds an older form of what main already has.

**Outside the commits:**
- **`git status`:** only `?? data/`. There are no uncommitted or untracked files outside `data/`.
- **Ignored, outside `data/`:**
  - **`models/inference_bundle.py`: real work, class (c),** detailed below.
  - **`diagnostics_outputs/history/root_cause_20261124_0236*.json`, `_023743`, `_024746`** (3 files, about 4 KB each): `post_draw_root_cause` outputs for `draw_id: "draw_x"`. They are not work. The wave-2 test wrote them through `Chapter13Orchestrator.post_draw_root_cause_analysis` (`tests/test_ll_wave2.py:274`). That method archives to the cwd-relative path `diagnostics_outputs/history` (`chapter_13_orchestrator.py:907-909`). So **the test writes outside its `--out`**, although its docstring says it "Writes only under --out" (`tests/test_ll_wave2.py:10`).
  - `__pycache__/` (6 dirs): not work.
- **Under `data/` (2.7 GB; not landable as is):** the scratch harnesses of the two block-0 reports. They are listed under units U4 and U5.

### `models/inference_bundle.py` (LL-6)

- **Identity:**
  - sha256 `586a33752363ef5821bbc31b991de1355c5baf3c0b78c8a263f232a9fb904be6`, 12,134 bytes, 264 lines;
  - mtime 2026-11-23 18:18:45 PST, at `~/tfm_worktrees/ch14-learn/models/inference_bundle.py`;
  - ignored by `.gitignore:162` (`models/`).
- **It exists in no commit.**
  - `git log --all -- models/inference_bundle.py` is empty, as is `git rev-list --all --objects | grep inference_bundle`.
  - `git stash list` is empty.
  - `find ~/distributed_prng_analysis ~/tfm_worktrees -name inference_bundle.py` finds this one copy only.
- **What it does.** It is one way to load a Step 5 model for inference, shared by Step 6 and the Chapter 13 attribution path (system map v1.2 Blocker 3 ruling, `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:95-111`).
  - `load_inference_bundle(models_dir, device, scaler_source)` (`:228`) loads the model through `models.model_factory.load_model_from_sidecar` (`:232`), as Step 6 does.
  - It takes the feature names by Step 6's rule (`sidecar_feature_names`, `:122`) and reads the NN scaler with `load_nn_scaler` (`:55`). That function is Step 6's former `_load_nn_scaler` body, with `torch.load(checkpoint_path, map_location='cpu')` at `:81`.
  - It returns an `InferenceBundle` (`:149`) with model, type, names, schema hash, feature count, scaler and checkpoint hash.
  - Rows become X by name (`vector`, `matrix`, `:186-199`). A missing name refuses unless `missing='zero'` is asked for, which reproduces Step 6's 0.0 fill.
  - One declared difference from Step 6 is kept as a setting: `scaler_source='resolved'` (default) reads the scaler from the file the model was actually loaded from; `'as_written'` reproduces Step 6.
  - The W2 note records the measured case: with a relocated NN dir, Step 6 loads the model without its scaler (`LL6.relocated_dir_step6_drops_scaler`; W2 note table, `:118-140`).
- **What imports it:**
  - `prediction_generator.py:401` (committed on the branch);
  - `chapter_13_orchestrator.py:679` (canonical loader only);
  - `per_survivor_attribution.py:475` (`attribute_row`, by duck type);
  - `scripts/diagnostics/attribution_cycle.py:210`, `:354` (sha256 recorded);
  - `tests/test_ll_wave2.py:164`;
  - the why-report scratch harness under `data/ch14_learn/why_block0/` (`from models.inference_bundle import`).

## 2. Landable units, in dependency order

**U0: nothing to land.** Rows 1-7 are on main. Do not land the branch's copies of rows 5-7, which would undo AD2.

**Common to U1-U3: the one test file needs four changes before any of them lands.**
1. **Pin the baselines.** `head_module` reads `git show HEAD:` (`tests/test_ll_wave2.py:53-56`) for the gates `LL6.step6_scaler_refactor_identical_to_HEAD` (`:190`), `LL6.c13_legacy_loader_unchanged_vs_HEAD` (`:255`) and `LL7.old_absolute_output_unchanged_vs_HEAD` (`:376`). After landing they would compare the new code with itself and pass vacuously. This is the fault the LL-1/2/3 test had. Pin them to `7f4505a` by full sha (`7f4505aaccebdd284393eb3565e75d09d1c0f3b4`), with a precondition gate.
2. **Stop the write outside `--out`:** run the root-cause gate with a cwd under `--out`.
3. **Split the file per unit,** or land U1-U3 together.
4. **Rerun on main:** the file was last run against `41ad509`. Main now has LL-1 in `prediction_generator.py` and the AD2 LL-3 refusals in the optimizer. The fixture models are trained through the real Step 5 CLI (`:96`) without `--exclude-features`, so I expect no refusal. [UNVERIFIED: not run, read-only task]

### U1 · LL-6 · one inference bundle for Step 6 and Chapter 13

| | |
|---|---|
| What it does | Chapter 13 can load the Step 5 model the way Step 6 does, with the NN training scaler and the sidecar's names, as one bundle (`--c13-model-loader canonical`; default `legacy`, unchanged). Step 6's scaler reader moves into the shared module unchanged. |
| Files | `models/inference_bundle.py` (new, **force-add**, `.gitignore:162`); `prediction_generator.py` hunk `:393-451` (branch lines); `chapter_13_orchestrator.py` (+57 −4) |
| Ordered by | System map v1.2 Blocker 3 ruling and gate A-NORM (`docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:95-111`, activation list `:256`). Beta's ruling quoted at `:111`: a one-line Chapter 13 name patch is "Not sufficient; do not land in isolation", so the canonical loader is the route. Lead `TASK_LOOP_ADDENDUM_3.txt:14` (wave 2). Owner direction `OWNER_DIRECTION_learning_loop_team_20261123.txt:4-6`. |
| Pipeline / governed / hand-landed | **Pipeline file:** `prediction_generator.py` (Step 6). **On the default path:** the scaler refactor has no switch. Chapter 13 module: `chapter_13_orchestrator.py`. Governed: no. Hand-landed: no (`scripts/owner_land.py:25-28`, `GOVERNED_FILES`). **New switch:** `--c13-model-loader`, which joins the registration queue behind the registry repair (owner ruling 2026-11-25 17:45, `OWNER_RULING_switch_registration_order_20261125.txt`; registry-repair agent's scope). |
| Tests | `tests/test_ll_wave2.py`, 6 LL6 gates (`:190`, `:215`, `:230`, `:255`, `:257`, `:281`) and 4 mutants (`scaler_skipped`, `names_permuted`, `wrong_checkpoint`, `legacy_default_changed`, `:306-329`). W2 note: A-NORM NN 7.5e-9, trees 0, atol 1e-5. Run on `41ad509` only. |
| Needs before landing | The four common test changes above. **A default-output proof for Step 6 against `7f4505a`**, as for LL-1/2/3, because the refactor is on the default path. Force-add of the bundle. A courtesy Beta round if the owner wants one; Step 6 and Chapter 13 are not in the before-commit classes (`CLAUDE.md` "Beta reviews"). Coordination with selfplay-nn (§3). |

### U2 · LL-7 · signed attribution, by name

| | |
|---|---|
| What it does | Adds a signed, per-feature attribution in target units (baseline, prediction, completeness residual, method, hashes), looked up by name with count and name checks, beside the four existing absolute-share functions, which are unchanged. |
| Files | `per_survivor_attribution.py` (+253 −0, additive) |
| Depends on | U1 for `attribute_row` (`:475`), which takes an `InferenceBundle`. The three signed functions themselves need only a model and an input row. |
| Ordered by | System map v1.2 §5 (signed attribution), plan LL-7 (`PLAN_CH14_LEARNING_LOOP.md` table, LL-7 row); lead `TASK_LOOP_ADDENDUM_3.txt:14`. |
| Pipeline / governed / hand-landed | Chapter 13 module, not a pipeline step file; no default-path change (additive functions, no caller changed). Governed: no. Hand-landed: no. |
| Tests | 5 LL7 gates (`:340-388`), 2 mutants (`drop_sign`, `positional_zip`, `:393`, `:416`). W2 note: tree completeness ≤ 1.2e-7; NN IG residual 9.9e-6 at 64 steps (reported, not exact). |
| Needs before landing | The common test changes. `LL7.old_absolute_output_unchanged_vs_HEAD` must be pinned to `7f4505a`. |

### U3 · LL-8 · observe-only attribution cycle (the why-report runner)

| | |
|---|---|
| What it does | Attributes every ranked survivor with the Step 5 model. Per disjoint rank band, it reports what the ranking leans on, by feature and manifest group, with per-run columns as context only. It checks whether that separated the survivors that voted the drawn number from the others, using the miss report's cohorts and abstention rules. It writes advisory priorities and trains, changes and grades nothing. |
| Files | `scripts/diagnostics/attribution_cycle.py` (new) |
| Depends on | U1 (`:210`), U2 (`:212`), `models/feature_manifest.py` (on main, `:211`), and `e2e_miss_report.py` (on main since `f7227e3`: same sha256 `ec7c7ad1…` as the e2e-vote copy). |
| Ordered by | Lead `TASK_LOOP_ADDENDUM_3.txt:14` ("LL-8 as an observe-only runner"); lead `TASK_LEARN_WHY_BLOCK0_20261124.txt` (run by hand on block 0); owner ruling via the lead, `OWNER_RULINGS_pending_list_20261124.txt:28` (TODO-WHY-1: the lead runs the cycle by hand after each block; an automatic trigger only after real reports prove useful). |
| Pipeline / governed / hand-landed | Diagnostics script, additive. Not pipeline, governed or hand-landed. |
| Tests | 7 LL8 gates (`:512-535`), 3 mutants (`nested_bands`, `global_counted_as_seed_evidence`, `abstention_ignored`, `:549-573`). |
| Needs before landing | The common test changes. **Point the default miss-report path at the repo** (`scripts/diagnostics/e2e_miss_report.py`). Today it defaults to `~/tfm_worktrees/e2e-vote/...` (`attribution_cycle.py:56`). The pinned sha256 already equals main's copy. |

### U4 · the five notes

| | |
|---|---|
| What it does | Puts on main the record that the leads and the LL landing cite: the plan (`PLAN_CH14_LEARNING_LOOP.md`), the W1A and W2 build records, the block-0 why-report and the what-moves map. |
| Files | rows 13-17 (docs only) |
| Depends on | Nothing to run. Their evidence paths point into `~/tfm_worktrees/ch14-learn/data/ch14_learn/` (2.7 GB, untracked), which does not land; the notes carry sha256s. |
| Ordered by | `TASK_LOOP_LEARN.txt`, `TASK_LOOP_ADDENDUM_3.txt:14`, `TASK_LEARN_WHY_BLOCK0_20261124.txt`, `TASK_LEARN_WHAT_MOVES_20261124.txt` (owner 2026-11-24 12:44, quoted there). |
| Pipeline / governed / hand-landed | None. |
| Tests | None needed. |
| Needs before landing | **Land them unchanged, so the line anchors cited elsewhere stay valid:** the leads-tidy register (L-10 to L-13, L-15, e.g. `READY_WHAT_MOVES_20261124.md:205-208`, `:156-159`; `READY_WHY_BLOCK0_20261124.md:233-245`) and Beta's Finding 1 (`READY_LOOP_LEARN_W1A_20261123.md:44-57`, `:274-284`). Any correction goes in a dated addendum at the end. W1A describes LL-1/2/3 before Beta R1 and AD2; a one-line pointer at the top to the landed state would avoid misreading. Coordinate with leads-tidy, which is editing those citations now. |

### U5 · the block-0 why-report and what-moves harnesses (scratch, under `data/`)

| | |
|---|---|
| What it does | The scratch scripts behind the two block-0 reports. `why_block0/` rebuilds block-0 inputs, checks A-NORM on the real models and runs the analysis. `what_moves/` retrains Step 5 variants on CPU against a measured noise floor and scores them from the block-0 vote matrix. |
| Files (untracked, in `data/ch14_learn/`; sha256 prefix) | `why_block0/rebuild_block0.py` `31782214…`, `anorm_block0.py` `244d6298…`, `why_analysis.py` `c2db81b2…`; `what_moves/wm_step5.py` `7f5f7e2e…`, `wm_ranker.py` `ac74f258…`, `wm_score.py` `a8559034…`, `wm_labelvotes.py` `6a89af0e…`, `wm_queue.py` `fcb13be2…`, `wm_analyze.py` `8dd4e345…`, `wm_final.py` `8390fa43…`, `lgb_thread_bench.py` `7083e6ac…` |
| Depends on | U1 (the why-report imports `models.inference_bundle`); hard-coded paths into `~/tfm_worktrees/e2e-map/data/e2e_runH_wf_00_base_smoke/origin_0` and the e2e-vote miss report |
| Ordered by | `TASK_LEARN_WHY_BLOCK0_20261124.txt`; `TASK_LEARN_WHAT_MOVES_20261124.txt` ("variants are settings or your own scratch harness under data/"); TODO-WHY-1 (`OWNER_RULINGS_pending_list_20261124.txt:28`) for any later automatic form |
| Pipeline / governed / hand-landed | None |
| Tests | None |
| Needs before landing | Not landable as is: no tests, and absolute worktree paths. As evidence, they are recorded in the two notes by sha256. Making them a tool means `scripts/diagnostics/` placement, declared inputs instead of paths, and a self-test. That is new work, not a landing. The 2.7 GB under `data/` has one copy on disk. |

**Plan items not built on this branch.** LL-9 to LL-16 (plan table `PLAN_CH14_LEARNING_LOOP.md:128-147`) have no code here. LL-4 and LL-5 are on main from other branches.

## 3. The other three branches, file by file

Each branch is one or two WIP snapshots on the same base, `41ad509`. For the files they share with ch14-learn, I merged each one three-way onto main (base `41ad509`).

| Branch | Shared with ch14-learn | Against main `7f4505a` | Bearing on U1-U4 |
|---|---|---|---|
| **ch14-diag** `1ba3d6f` | `meta_prediction_optimizer_anti_overfit.py` (13 hunks, at `41ad509` lines `172`, `174`, `238`, `328`, `1836`, `2532`, `2588`, `2721`, `2763`, `3081`, `3107`, `3123`, `3184`) | **merges cleanly** (0 conflicts) | None: the optimizer is not in an unlanded ch14-learn unit. ch14-diag also changes `train_single_trial.py`, which selfplay-nn changes too (not a ch14-learn file). |
| **selfplay-nn** `1338194` | none of the 17 | — | **Semantic, U1.** Its new `utils/nn_feature_scaler.py` (not on main) is written to match Step 6's scaler clamp and transform and cites them by line, `prediction_generator.py:438-443`, `:809`, `:818`. LL-6 moves the clamp into `models/inference_bundle.py:55-121` unchanged (`1e-12`). The rule stays the same, but those line citations go stale, and whichever lands second must re-point them. |
| **step2-repair** `930fa8b` | `full_scoring_worker.py`, `meta_prediction_optimizer_anti_overfit.py`, `prediction_generator.py`, `survivor_scorer.py` | **9 conflicts with main's landed LL-1/LL-2 hunks** (merged-file lines): `full_scoring_worker.py` ×5 (`323-329` the scorer signature, LL-2 settings vs `feature_contract_mode`/`scorer_config`; `349-373` LL-2 setting checks vs `_no_label`; `493-507` the fallback merge; `551-567` stamping settings on rows; `761-767` the call site); `prediction_generator.py` ×1 (`781-813`, LL-1 schema check vs the Stage 2/3 feature-contract guard); `survivor_scorer.py` ×1 (`876-885`, LL-2 `METADATA_MERGE_FIELDS`). The optimizer merges cleanly. | **None textual with U1:** its `prediction_generator.py` hunks (base `776`, `797`, `819`, `986`, `1061`) do not touch the LL-6 hunk (`393-451`). **Semantic, with landed LL-2:** step2-repair's `strict` mode also gives the fallback "the batch path's field set (P0-B item 2)" (`full_scoring_worker.py`, merged line `498`). That is the repair LL-2's `--fallback-metadata-merge shared` already makes. Two switches for one repair need one owner decision. |

## 4. Recommendation: land U1 (LL-6) first

1. **`models/inference_bundle.py` exists in no commit,** and there is one copy on disk under an ignored path. A worktree removal or `git clean -X` loses it.
   - The branch's committed `prediction_generator.py` already imports it, so the branch is not self-consistent without it.
   - Landing U1 is the only way to get the file into a commit, because agents never commit. Until then, the lead or owner may want a copy kept outside the worktree, with this sha256: `586a3375…04be6`.
2. **Everything else unlanded depends on it:** LL-7's `attribute_row`, LL-8, and the why-report harness that the lead runs by hand after each block (TODO-WHY-1).
3. **It is the ruled fix.** Blocker 3 and gate A-NORM (system map v1.2 `:95-111`) say Chapter 13 must load the model through the canonical loader, not through a one-line patch.
4. **It merges onto main cleanly** and overlaps no other branch's hunk. The work left is known from the LL-1/2/3 landing:
   - pin the three `HEAD` baselines to `7f4505a`;
   - stop the test writing outside `--out`;
   - prove Step 6's default output is unchanged against `7f4505a` with a non-vacuity check;
   - force-add `models/inference_bundle.py`;
   - leave the `--c13-model-loader` registration to the registry order the owner ruled at 17:45.

Then U2 and U3 in order, with the test file split per unit, or all three together if the lead prefers one landing for one test file. U4 is docs only and can go with U1 or at any time, provided the notes land unchanged (see U4).
