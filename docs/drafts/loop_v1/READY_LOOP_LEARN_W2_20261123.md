# READY — learning loop, wave 2: LL-6, LL-7, LL-8 (window c14l, worktree ch14-learn, 2026-11-23)

**Plain summary**

1. **No hit rate was measured (0 pools graded, 0 run H pipeline steps).** Everything ran on CPU fixtures. Run H files were only read: one sidecar, one checkpoint sha256 and the MISS spec. Nothing was committed, pushed or landed. No GPU, no rig.
2. **LL-6: Chapter 13 now has the setting to load the model the way Step 6 does.** `--c13-model-loader {legacy,canonical}`, default `legacy`, which is unchanged and proven identical to HEAD.
   - `canonical` loads one **inference bundle** (`models/inference_bundle.py`): the Step 6 loader, the sidecar's feature names, and the NN training scaler. These are the fields the Blocker 3 ruling names.
   - Step 6's scaler reader moved into that module unchanged, and Step 6 now calls it. Its arrays and log lines are proven identical to HEAD.
   - **Gate A-NORM passes for all four families.** For every fixture survivor, Step 6's prediction equals the attribution path's own forward pass, within 1e-5 (declared): NN 7.5e-9; XGBoost, LightGBM and CatBoost 0.
3. **LL-7: attribution now says which way each feature pushed,** in target units, looked up by name.
   - Each result carries the signed value per feature, a baseline, the prediction, a completeness residual, the method and hashes.
   - Trees are complete: signed sum + baseline = prediction, to 1e-7 or better.
   - The NN uses integrated gradients. Its residual is reported, not hidden: in the final run, 9.9e-6 at 64 steps and 8.9e-7 at 512 (target sd 0.0088).
   - The old absolute-share functions are unchanged, proven against HEAD.
4. **LL-8: an observe-only runner (`scripts/diagnostics/attribution_cycle.py`) attributes every ranked survivor.** It reports:
   - what the ranking leans on, per **disjoint** rank band, by manifest group;
   - whether that separated the survivors that voted the drawn number from those that did not.

   It **calls** the MISS report's own namespace, band, cohort, selection-split, bootstrap and abstention functions, pinned by sha256, and invents no new ones. Its output, `extraction_priorities.json`, is advisory: ranked groups with intervals, each paired with the Step 5 variant that would test it (`--exclude-feature-groups <group>`). On a planted fixture the planted per-seed column ranks first; per-run columns appear only as context; a 3-draw block abstains.
5. **Found while building (measured on a fixture, NEW).** If an NN model directory is moved, **Step 6 silently predicts without its training scaler.**
   - The model loader falls back to `models_dir/<file>`, but Step 6 reads the scaler from the old path, finds nothing, and carries on (best-effort). On the fixture the predictions moved by up to 2.21 in the final run and 4.28 in an iteration run (target sd about 0.009). NN training is not seeded, so each run's model differs.
   - The bundle reads the scaler from the file actually loaded. A setting (`scaler_source=as_written`) reproduces Step 6 exactly.
   - **Step 6 itself is not changed.**
   - Run H today is not affected: its NN sidecar's absolute path exists, and the winner is CatBoost.
6. **Self-test, final fresh run** (`data/ch14_learn/w2_selftest_20261123_183901/`):
   - **28 of 28 gates pass, and 10 of 10 mutants are killed.** Each mutant was proven to run and to fail its gate.
   - CPU only. Wall 9 min 50 s, of which 8 min 24 s was training the 5 fixture models (5 processes, multi-core). Peak RSS 672 MB parent, 584 MB per child.
   - **The W1-a self-test still passes after this wave's edits:** 35 of 35 gates, 10 of 10 mutants (`data/ch14_learn/selftest_20261123_184917/`).
7. **Questions:** two, in §7.

---

## Prior record

**Searches run** (this worktree, `/bin/grep -rlE`; scope as in the W1-a note: catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, TODO_CONSOLIDATED, BACKLOG, LEADS, `exchange/`, system map v1.2):

| Pattern | Hits read |
|---|---|
| `A-NORM` | system map §4.2 (the gate, "release-blocking"); TODO_CONSOLIDATED P0-C; CHAPTER_14_AUDIT |
| `inference bundle\|canonical loader\|Blocker 3` | system map §4.2 Blocker 3 ruling; CHAPTER_13_AUDIT Blocker list |
| `signed\|completeness` (with attribution) | system map §5 / §11 (signed handling required before attribution may influence priors) |
| `scaler` + `relocat\|checkpoint_path` | none for the relocated-directory case |
| `attribution_cycle\|extraction_priorities` | only this lane's plan (`PLAN_CH14_LEARNING_LOOP.md` LL-8) |

**Read before building:** `READY_LOOP_MISS_20261123.md` (e2e-vote, in full, as Addendum 3 directs), `e2e_miss_report.py` (sha256 `ec7c7ad1…6d76`, the functions called), TASK_LOOP_ADDENDUM_3 (lead 18:20), and my plan rows LL-6 to LL-8.

**Labels:**
- **LL-6:** the bundle and A-NORM are **ALREADY RECORDED** (Blocker 3 ruling; A-NORM gate). They are built as a setting with default `legacy`. Making `canonical` the default would retire the legacy loader, which the ruling asks for. That **CHANGES today's default**, so it is the owner's decision (Q1).
- **LL-7:** **ALREADY RECORDED** (system map §5, §11; plan LL-7).
- **LL-8:** **ALREADY RECORDED** as plan LL-8. Its rules are the MISS report's, which are already recorded in Ch14 audit `:261` and plan `:138`.
- **The relocated-directory scaler loss in Step 6:** **NEW** (measured on a fixture). Not fixed in Step 6 (default unchanged); the bundle avoids it.
- **The frozen winner's sidecar points at the original writable file** (`catboost/models/reinforcement/best_model.cbm`), not at the frozen copy. The two are byte-identical today (`c2abe721…`). **NEW**, recorded as a fact. LL-8's spec takes `expect_checkpoint_sha256` for this reason.
- **CHANGES A RULING:** none.

**Not searched:** the host outside the worktrees named, ser8 archives, the private repository.

---

## 1. What was built (this worktree, uncommitted)

### LL-6
- **`models/inference_bundle.py`** (new, 264 lines; it sits under `models/`, which `.gitignore:162` ignores, so it needs `git add -f`, as the manifest files do).
  - `load_nn_scaler(checkpoint_path, logger)`: Step 6's `_load_nn_scaler` body, moved unchanged. It returns the arrays instead of setting attributes.
  - `sidecar_feature_names`: Step 6's rule, `per_seed_feature_names`, else `feature_names`.
  - `resolve_checkpoint_path`: the rule `load_model_from_sidecar` uses.
  - `InferenceBundle`, with: `model` (the model_factory wrapper Step 6 uses), `attribution_model` (nn.Module / Booster / CatBoostRegressor), `feature_names`, `feature_schema_hash`, `feature_count`, `normalize_features`, `scaler_mean`, `scaler_scale`, `checkpoint_path`, `checkpoint_hash` (sha256), `checkpoint_version` (sidecar `schema_version`), `y_mean`, `y_std` and `scaler_source`.
  - `vector()` reads a name-keyed map in sidecar order and **refuses** a missing name; `missing='zero'` reproduces Step 6.
  - `transform()` is Step 6's NN-only scaler rule; a width mismatch fails closed, where Step 6 logs and skips.
  - `predict()` is Step 6's model call.
  - `load_inference_bundle(models_dir, device='cpu', scaler_source='resolved'|'as_written')` also refuses a blocked signal gate, a null checkpoint and a count mismatch.
- **`prediction_generator.py`:** one new hunk. `_load_nn_scaler` (`:389-406`) now calls `models.inference_bundle.load_nn_scaler` and copies the three attributes. That is all. This file's earlier W1-a hunks are unchanged. **e2e-map carries the W1-a hunks only** (its diff equals my W1-a patch, checked). The new hunk is the only one to merge there.
- **`chapter_13_orchestrator.py`:**
  - `C13_MODEL_LOADERS` and `_c13_model_input()` (`:85-100`). A name-keyed map is read by name; a positional list must have the sidecar's count; then the scaler is applied.
  - `__init__(…, c13_model_loader='legacy', c13_models_dir='models/reinforcement')` (`:132-138`).
  - `_load_best_model_if_available` dispatches to `_load_model_canonical()` only when set (`:587-589`, `:674-690`). The legacy body is untouched.
  - `post_draw_root_cause_analysis(…, bundle=None)` (`:702`). Both attribution calls pass the bundle-built input when a bundle is given (`:749`, `:773`). The diagnosis rule is unchanged; it is LL-9's.
  - The call site passes `bundle=model_info.get('bundle')` (`:365`), which is `None` under legacy.
  - CLI flags `--c13-model-loader` and `--c13-models-dir` (`:1074-1078`, passed at `:1098-1099`).

### LL-7 — `per_survivor_attribution.py` (+253 lines at `:319-571`, before `# Pool Tier Comparison` at `:573`; nothing above `:318` changed)
- `per_survivor_attribution_signed(model, model_type, x_model_input, feature_names, method, expected_feature_count, y_mean, y_std, ig_steps)`.
  - Methods: NN `integrated_gradients` (default; midpoint rule, reference = model-input zero, which is the training mean when scaled) or `grad_x_input`; XGBoost `pred_contribs`; LightGBM `pred_contrib`; CatBoost `ShapValues`.
  - Returns `signed{name}`, `abs_share{name}`, `baseline`, `prediction` (its own forward pass), `completeness_residual`, `method`, `feature_names_sha256`, `model_feature_names` (equal / positional / none) and `version`.
  - Fails closed (`AttributionInputError`) on: a count mismatch, duplicate names, a model whose own feature names differ from the sidecar's, and a contribution width mismatch.
- `per_survivor_attribution_signed_matrix(...)`: the batched form, used by LL-8.
- `attribute_row(bundle, features)`: one survivor from a name-keyed map, through the LL-6 bundle.
- Declared tolerance `COMPLETENESS_ATOL_TREE = 1e-4`.

### LL-8 — `scripts/diagnostics/attribution_cycle.py` (new, 370 lines; untracked `.py` under `scripts/`, so Gate 22 trips until landed, as expected)
- **Inputs:** one declared spec JSON, every input sha256-checked.
  - Step 3 rows and the models dir (`expect_checkpoint_sha256` optional).
  - A vote matrix `.npz`: `V` (n_surv × n_draws), `seeds`, `combined_index`. This is exactly what the MISS report's `full_vote()` builds.
  - Grader `per_draw.jsonl` dirs, checked against their `SHA256SUMS`. Outcomes come only from these; the dataset is never opened.
  - Blocks, sessions, pool sizes, abstention rules, bootstrap B and seed.
- **Ranking:** Step 6's prediction through the bundle, ordered by Step 6's argsort rule. A-NORM is checked inside: the attribution forward must equal that prediction within `a_norm_atol`, or the run stops.
- **Called from the pinned MISS report** (no copies): `classify_columns`, `band_edges`, `standardise`, `contrasts` (C1 with its selection split, C1b), `contrast_c2`, `multiplicity`. Through those come `cohort_ok`, the bootstrap and the interval. Contrasts run on the standardised signed-attribution matrix of per-seed columns with non-zero attribution variance. Zero-variance columns are listed as "model ignores".
- **Added on top:**
  - `band_members` (disjoint bands), `band_shares` (|attribution| share per feature, per manifest group and per namespace, with a bootstrap over the band's survivors).
  - `recurring` (same sign, interval excluding 0, in at least 2 **separate block/session draw sets**; pool sizes on the same draws count once).
  - `priorities`.
- **Outputs:** `attribution_cycle.json`, `extraction_priorities.json`, `signed_attribution.npz` and `run_record.json`, all under `--out-dir` inside `data/`.

---

## 2. How to run the self-test

```
cd /home/michael/tfm_worktrees/ch14-learn && source ~/venvs/torch/bin/activate
python3 -u tests/test_ll_wave2.py --out data/ch14_learn/w2_selftest_$(date +%Y%m%d_%H%M%S) | tee data/ch14_learn/w2_selftest_run.log
```

It trains its own 5 fixture models with the real Step 5 CLI (CPU, 5 processes in parallel, 2 trials, 2 folds): NN (normalised, leaky ReLU), XGBoost, LightGBM, CatBoost on 200 survivors × 93 features, plus a planted LightGBM on 600 survivors. Then it runs the gates. `--reuse-models-from <earlier out>` skips training; that is for iteration only, and the final run did not use it.

---

## 3. Results

Final fresh run: `data/ch14_learn/w2_selftest_20261123_183901/`.
- `selftest_summary.json` sha256 `13f894ae…aea5`; log sha256 `21a16e01…8092`.
- Trained its own fixture models. Wall 590 s, of which 504 s was training. Peak RSS 672 MB parent.

**28 of 28 gates pass. 10 of 10 mutants are killed.**

| Gate | Result |
|---|---|
| LL6.step6_scaler_refactor_identical_to_HEAD | the HEAD and new `_load_nn_scaler` give equal mean/scale arrays, the same flag and the same 3 log lines |
| **LL6.A-NORM_all_four_families** | the real `PredictionGenerator` (CPU) against the attribution path's own forward pass: NN 7.45e-9; XGBoost, LightGBM, CatBoost 0.0 (atol 1e-5, declared). Also checked against `bundle.predict` and `attribute_row` |
| LL6.relocated_dir_step6_drops_scaler | sidecar `checkpoint_path` pointed at a missing directory: Step 6 loads the model but not the scaler (`normalize=False`). Step 6 against bundle(`resolved`): up to 2.21. Step 6 against bundle(`as_written`): 0 |
| LL6.c13_legacy_loader_unchanged_vs_HEAD | identical to HEAD for all 4. Legacy gives NN → `None` (Blocker 3); XGBoost and CatBoost feature names `None` (Blocker 2); LightGBM names taken from the model |
| LL6.c13_canonical_loader_all_four | the bundle, the attribution object and the sidecar names, for all 4 |
| LL6.c13_root_cause_canonical_uses_scaled_named_input | NN root cause on 20 name-keyed predictions in the LL-5 shape: all 20 attribution inputs equal `bundle.transform(vector)` exactly; 18 missed and 2 hit are attributed |
| LL7.tree_completeness | XGBoost 1.2e-7, LightGBM 2.8e-16, CatBoost 2.8e-17 (atol 1e-4). NN 2.1e-5, reported |
| LL7.nn_integrated_gradients_residual_shrinks_with_steps | 9.93e-6 at 64 steps, 8.94e-7 at 512 |
| LL7.batch_equals_row_and_shares_sum_to_1 | 3.69e-9 (atol 1e-6, see below); shares sum to 1 |
| LL7.old_absolute_output_unchanged_vs_HEAD | identical dicts, 4 families |
| LL7.name_and_count_checks_fail_closed | a count mismatch, duplicate names, a missing name, and a list instead of a map: all refused |
| LL8.runs_and_A-NORM_inside | exit 0; A-NORM inside the runner 0.0 |
| **LL8.planted_per_seed_signal_ranks_first** | 600 survivors whose target was planted on `forward_matches`. Top group in band 1–20 = `per_seed_sieve`. `forward_matches` C1b is positive and recurring in all 4 separate draw sets (blocks A and B, both sessions) |
| LL8.per_run_columns_are_context_only | 26 per-run columns (14 `global_*` + 12 constant in the fixture); none enters a contrast; `global` and `dead` are listed as context only |
| LL8.sparse_cohort_abstains | a 3-draw block: C1 and C1b abstain |
| LL8.bands_disjoint | 1–20, 21–100, 101–300, 301–600 = 20, 80, 200, 300 |
| LL8.priorities_carry_advisory_and_LL3_variants | the advisory text is present, and each group carries its `--exclude-feature-groups` variant |
| LL8.refusals | a tampered votes sha256, a miss report sha256 mismatch, and an out-dir outside `data/`: all refused, nothing written |

**Mutants killed (10):**

| Mutant | Killed by |
|---|---|
| LL6 scaler skipped | A-NORM (NN) |
| LL6 names permuted (NN, LightGBM) | A-NORM |
| LL6 wrong checkpoint | A-NORM |
| LL6 legacy default replaced | the legacy-unchanged gate |
| LL7 sign dropped | completeness |
| LL7 positional zip | A-NORM on a reordered map; the unmutated control by name passes |
| LL8 nested bands | the band gate |
| LL8 globals counted as seed evidence | the context gate |
| LL8 abstention ignored | the sparse gate |

**One gate failed once and was re-declared, recorded.** In run 1, `LL7.batch_equals_row` used a tolerance of 1e-9 and failed at 3.2e-9 (NN: float32 summation order changes with batch shape). It was re-declared as 1e-6 in target units (fixture y sd 0.0086) and passes. No other tolerance was changed after measurement.

**One rule was corrected after run 1, by reading, not by a failing gate.** `recurring()` had counted the same draws at pool sizes 20, 100 and 300 as separate draw sets. It now counts block/session draw sets only, and the planted gate requires both blocks.

---

## 4. Run H: what LL-8 needs, and the command (needs the lead's go; CPU)

- **Missing input: the vote matrix as a file.** The MISS agent's `full_vote()` built the 12,156 × 3,614 int16 matrix in memory (54.7 s on 6 workers) and did not save it. Its Addendum-3 task 1 rebuilds that matrix. **If it also writes `np.savez(V=…, seeds=…, combined_index=…)`, LL-8 reads it as is** (Q2).
- **Spec for run H** (written before the run; paths from the MISS spec, `spec_run1.json`):
  - `survivors`: `~/tfm_worktrees/e2e-map/data/e2e_runH/step3_full/survivors_with_scores.json`, `37c8b146…187b`
  - `models_dir`: `~/tfm_worktrees/e2e-map/data/e2e_runH/step45/winner`, `expect_checkpoint_sha256` `c2abe721…3c93`
  - `votes`: the MISS agent's npz (sha256 at hand-over)
  - `grade_dirs`: the 19 dirs of `spec_run1.json`
  - `blocks`: `{"grade": [16261, 18068]}`. **Not the label block,** because the learned arm's target was built from it (same as the MISS spec, A1 note).
  - `sessions` midday, evening; `pool_sizes` 20, 100, 300; `per_run_prefixes` `["global_"]`; `abstain` 20/10/5; `bootstrap` B 2000; `band_min_survivors` 10; `seed` 20261123.
- **Command:**
  ```
  cd /home/michael/tfm_worktrees/ch14-learn && source ~/venvs/torch/bin/activate
  nohup python3 -u scripts/diagnostics/attribution_cycle.py --spec data/ch14_learn/ll8_runH_spec.json \
    --out-dir data/ch14_learn/ll8_runH > logs/ll8_runH.log 2>&1 &
  ```
- **Cost estimate:**
  - CatBoost ShapValues on 12,156 × 89 in one call: seconds.
  - Contrasts: 2 sessions × 3 pool sizes, the same shape as the MISS report's cells, which took about 30 s of its 92 s.
  - Expected peak: under 2 GB (the vote matrix is 88 MB). **[UNVERIFIED]**, not run.
- **For the walk-forward:** LL-8 runs per origin on that origin's model and block, with the same spec shape. Its `extraction_priorities.json` names the Step 5 variants (`--exclude-feature-groups …`, W1-a LL-3) that the WF driver can grade as declared variants. That closes the loop with a measurement, not with this report.

---

## 5. Overlap hunks (for the lead's merge)

| File | New hunks this wave | Other worktrees editing it |
|---|---|---|
| `prediction_generator.py` | 1 (`_load_nn_scaler` delegates, `:389-406`) | e2e-map (W1-a hunks only, already merged there) |
| `chapter_13_orchestrator.py` | 9 small hunks listed in §1 | none (checked `git status` of all worktrees) |
| `per_survivor_attribution.py` | 1 block, appended at `:319` | none |
| `models/inference_bundle.py`, `scripts/diagnostics/attribution_cycle.py`, `tests/test_ll_wave2.py` | new files | — |

`meta_prediction_optimizer_anti_overfit.py` and `train_single_trial.py` are **not touched** in wave 2.

**Patch bundle:** `data/ch14_learn/ll_w2_patch/`.
- `tracked_files_all.diff` (W1-a + wave 2), sha256 `97d74893…cb673`.
- `tracked_files_wave2_only_files.diff` (the three files edited this wave), sha256 `eee46fc9…0d2`. **For `e2e-map`, apply only the `prediction_generator.py` `_load_nn_scaler` hunk**; the other hunks of that file are already there.
- New files: `models/inference_bundle.py` (`586a3375…be6`, needs `git add -f`), `scripts/diagnostics/attribution_cycle.py` (`a30cc50f…fd`), `tests/test_ll_wave2.py` (`4525c138…c1d`).

---

## 6. Not done, UNVERIFIED, facts recorded

- **Not run:** anything on run H; the NN on the 3080 Ti (no GPU go); LL-9 (the gate that opens root cause, and the regime-shift call). The canonical root cause still uses the old top-3 / divergence > 0.5 rule, which is observe-only and LL-9's.
- **Step 5 fixture runs needed two path workarounds,** as e2e's `run_one.sh` already does:
  - The final NN call runs `train_single_trial.py` relative to the cwd (TODO-E2E-24).
  - In a cwd that contains the output `models/` directory, that directory shadows the `models` package. The child then fails with `No module named 'models.wrappers'`, and the parent drops the child's stderr (TODO-E2E-22). Fixed by `PYTHONPATH=<worktree>`.
  - Failed runs are kept: `data/ch14_learn/w2_fixture/failed_nn_*`.
- **NN integrated gradients** is not exactly complete. The residual is reported per survivor, and `ig_steps` is a setting.
- **The relocated-directory Step 6 scaler loss** is measured on a fixture. Whether any past real run had a moved NN directory is **[UNVERIFIED]**.
- **Fixture training ran slower in parallel** than one at a time (5 processes on 8 cores, about 9 minutes, against about 1.5 minutes per family alone). Thread contention is **[UNVERIFIED]** as the cause.

---

## 7. Questions (one line each)

- **Q1 (owner):** the Blocker 3 ruling says to *replace* the legacy Chapter 13 loader. May `--c13-model-loader canonical` become the default once A-NORM has passed on run H's real winner, or should it stay a setting?
- **Q2 (lead):** should the MISS agent save its full vote matrix as an `.npz` (one `np.savez` line), so that LL-8 can run on run H without rebuilding it?
