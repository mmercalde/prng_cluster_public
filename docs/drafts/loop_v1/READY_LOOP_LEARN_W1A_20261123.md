# READY — learning loop, lane W1-a: LL-1, LL-2, LL-3 (window c14l, worktree ch14-learn, 2026-11-23)

**Plain summary**

1. **No hit rate was measured (0 pools graded, 0 run H pipeline steps run).** This is build-and-self-test only. It ran on CPU, on synthetic fixtures. Run H files were read for names, a leak check and a redundancy check; nothing was written to them. Nothing was committed, pushed or landed. No GPU, no rig.
2. **Built: three switches. Their defaults reproduce today's output.**
   - **LL-2, Step 3:** `--per-seed-sieve-features {off,on}`, default `off`. With `on`, each seed's own sieve match rates (`forward_matches`, `reverse_matches`, NPZ arrays 1–2) become two model features. That makes 93 extracted / 91 trained (schema v2). Today it is 91 / 89 (v1).
   - **LL-2, the fallback:** the batch path and the sequential fallback now read one shared merge list. A second setting, `--fallback-metadata-merge {legacy6,shared}` (default `legacy6`), lets the fallback use all 18 names instead of its old 6. That is the F-PARITY repair, as a setting.
   - **LL-3, Step 5:** `--exclude-features`, `--include-feature-groups` and `--exclude-feature-groups` make the training column list a setting, by manifest group (for example drop all `global_*`). Default: today's 4-name exclude list.
   - **LL-1:** one feature manifest (`models/feature_manifest.json`) labels every column by origin group.
   - **LL-1, Step 6:** `--schema-check {off,warn,fail}`, default `off`. With it on, Step 6 refuses (`fail`) or reports (`warn`) a model whose column names are missing from its input rows, instead of silently filling 0.0.
3. **Self-test: 35 of 35 gates pass, and 10 of 10 mutants are killed.** Each mutant was proven to run (its call counter > 0) and to make its target gate fail. Wall time 24.3 s, 6 worker processes (multi-core). Peak RSS: 684 MB parent, 424 MB per child.
   - With the switches at their defaults, the Step 3 output is **byte-identical** to the code at `41ad509`, on the batch path and on the forced fallback.
   - The Step 5 X matrix and feature schema are identical to `41ad509`. The schema hash is `7733d30a913545ca`, the same as run H's winning sidecar.
   - A real Step 5 CLI call on the fixture (LightGBM, CPU, 2 trials) with `--exclude-feature-groups global,dead` wrote a sidecar with 72 features, no `global_*` names, and a `feature_selection` block.
4. **Two facts about run H's per-seed match rates.** These come from the NPZ and the 89 trained feature columns only; no label was read.
   - **The feature is coarse.** At window 12, 84 % of seeds have `forward_matches` = 4/12, and 91 % have `reverse_matches` = 4/12. Only 230 seeds are at 6/12 or above, forward.
   - **It is not redundant.** Its largest |correlation| with any of the 89 trained columns is 0.027 (`data/ch14_learn/runH_sieve_redundancy.txt`).
   - What this means for hit rate, as a prediction only: if the few seeds with higher match rates hit more often on unseen draws, the `on` arm ranks them higher and its pool hits rise against the `off` arm at equal k. Only the walk-forward grade can show that.
5. **The WF agent cannot use the switches yet.** Its Step 3 harness imports production code from its own worktree (`e2e-map`, `REPO_ROOT = HERE.parents[1]`, `e2e_step3_harness.py:89-90`). Its signature check also refuses any change to `score_survivors`' parameters (`:183-192`). Two steps are needed:
   - **(a)** merge this lane's diff into `e2e-map`. `git apply --check` passes there.
   - **(b)** add the 4-line harness hunk in §6.

   The exact run H commands are in §6.
6. **Owner/lead questions:** two, in §8.

---

## Prior record

**Searches run** (in this worktree at `41ad509`, `/bin/grep -rlE`, so `.json` files are included). Scope: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, and the system map v1.2. Patterns:

| Pattern | Hits (read in context) |
|---|---|
| `per.seed.sieve\|per_seed_sieve` | CHAPTER_14_AUDIT:127, :270; CHAPTER_4_AUDIT:142-146; CHAPTER_6_AUDIT:280; ch. 2/3/4/6/11 texts |
| `feature_manifest\|feature manifest` | **none** |
| `exclude-feature\|include-feature\|feature.group` | CHAPTER_6_ANTI_OVERFIT_TRAINING:1088; CHAPTER_6_AUDIT:280 (S2) |
| `schema.check\|validate_feature_schema_hash` | CHAPTER_7_AUDIT:271, :282 (X1); CHAPTER_6_AUDIT B5; system map |
| `F-PARITY` | TODO_CONSOLIDATED:62, :161 (P0-B, "NONE" built); CHAPTER_4_AUDIT:109, :122, :124; system map §7.3 |
| `forward_matches` | TB_RULING_REQUEST_STEP2 v4.1/v4.2; PROPOSAL_S172 (contract); CHAPTER_14_* |

Also: this lane's own plan, `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md` (its Prior record P1–P12 and facts F1–F5). Sibling drafts: `ch14-diag` has no `docs/drafts/loop_v1/`; `e2e-grader` has `READY_LOOP_GRADE_20261123.md` (not read; not needed here).

**Documents that already decide or record the subject:**
- System map v1.2 §7.3 item 3, the TB §8 ruling: per-seed match rates are "do NOT silently add". It allows **Option A**: add under a new schema version, after leakage and redundancy analysis, then retrain. Section 8 sets the three namespaces. Section 8.3 says the dead placeholders must not become non-zero under the existing schema.
- System map §7.3 item 2 and TODO_CONSOLIDATED P0-B: the F-PARITY gate is required, with identical merges, and fallback output must fail closed.
- System map §9: one canonical feature-schema producer, and no duplicated feature-name lists.
- CHAPTER_7_AUDIT X1 and CHAPTER_6_AUDIT B5: the schema-hash check never runs, and `validate_feature_schema_hash` is imported but never called.
- Owner ruling 10:40 (`OWNER_RULING_step5_go_ch14_beta_holds_20261123.txt`): Beta holds are no longer valid. Owner 17:16 (`OWNER_DIRECTION_learning_loop_team_20261123.txt`): build the loop.

**Labels for what this note raises:**
- LL-2, the sieve switch: **ALREADY RECORDED** (Option A, system map §7.3 item 3). It is built as a setting with default `off`, so the TB §8 "not silently" condition holds. Leakage check: done (§4). Redundancy check: done on run H (§4). Making `on` the **default** would **CHANGE A RULING** and is not done.
- LL-2, the shared merge list and F-PARITY: **ALREADY RECORDED** (P0-B). Built as a setting (`shared`), default `legacy6`. The "fallback output marked invalid for training" part of P0-B is **not built here**; the e2e harness already refuses fallback rows unless `--allow-sequential-fallback` is given (`e2e_step3_harness.py:580`).
- LL-1, the manifest: **ALREADY RECORDED** (system map §9; P0-A items 1, 5, 6, through this plan). The file is **NEW**.
- LL-1, Step 6 `--schema-check`: **ALREADY RECORDED** (X1, B5). Built as a setting, default `off`.
- LL-3: **ALREADY RECORDED** as plan item LL-3 (Ch6 S2 context). The setting is **NEW**.
- **NEW measured facts:** the run H match-rate distribution and redundancy numbers (§4). The batch-vs-fallback difference in two computed features (§3, G-LL2.F-PARITY).

**Not searched:** the host outside this worktree (except the run H inputs named here), ser8 archives, the private repository, and project files outside the repository.

---

## 1. What was built (file:line in this worktree, uncommitted)

### LL-1 — feature manifest and Step 6 schema check
- **`models/feature_manifest.py`** (new; sha256 `a454e311…1c5`). It imports no torch or numpy.
  - `classify` and `build_manifest` (`:66`, `:85`): build the manifest from the live v1 names plus the code constants. Nothing is typed in.
  - `load_manifest` (`:134`): refuses overlapping groups and names that have no group.
  - `resolve_step5_exclusions` (`:183`): LL-3.
  - `check_rows_against_schema` (`:240`): the Step 6 check.
  - `variance_report` (`:299`): variance class is measured per run, never declared.
- **`models/feature_manifest.json`** (new; sha256 `b2fabc87…860f`). It was built once from row 0's names of run H Step 3 (`37c8b146…`).
  - Groups: npz_metadata 13, dead 5, seed_history 34, battery 23, global 14, excluded 2 (score, confidence), per_seed_sieve 2.
  - Aliases: `survivor_local`, `run_context`.
  - Versions: v1 = 91 extracted / 89 trained, hash `7733d30a913545ca`; v2 = 93 / 91.
  - **Both files sit under `models/`, which `.gitignore:162` ignores.** Landing needs `git add -f models/feature_manifest.py models/feature_manifest.json`, as the tracked `models/*.py` files were added.
- **`prediction_generator.py`:**
  - `PredictionConfig.schema_check` (default `'off'`) at `:134`, read from the config at `:197`.
  - `to_dict` lists it only when it is not `off` (`:228`), so default output is unchanged.
  - The check runs before X is built (`:781-795`).
  - CLI `--schema-check` at `:999` and `:1053`.
  - The sidecar's names must hash to its own `feature_schema_hash`. A legacy `per_seed_feature_names` list has no hash of its own, so for it that test is skipped and the skip is recorded.

### LL-2 — per-seed sieve features, shared merge list, F-PARITY
- **`survivor_scorer.py`:**
  - `METADATA_MERGE_FIELDS` (`:61`): the 18 names, in the same order as the old inline literal.
  - `LEGACY_FALLBACK_MERGE_FIELDS` (`:70`), `DEAD_PLACEHOLDER_FIELDS` (`:76`), `PER_SEED_SIEVE_FIELDS` (`:81`).
  - `metadata_merge_fields(path, …)` (`:86`), `merge_survivor_metadata` (`:111`, the same rule as before), `check_per_seed_sieve_metadata` (`:120`, fails closed: every seed must have finite values for both fields).
  - `extract_ml_features_batch(…, per_seed_sieve_features='off')` (`:636`). The setting is resolved before any work (`:646`); the inline list is replaced (`:866`).
- **`full_scoring_worker.py`:**
  - `score_survivors(…, per_seed_sieve_features='off', fallback_metadata_merge='legacy6')` (`:323-324`).
  - Settings are checked before scoring (`:344-355`) and passed to the batch path (`:395`).
  - The fallback merges through the shared helper (`:468`).
  - Each row is stamped `feature_settings` **only when a setting is not the default** (`:513-521`).
  - CLI flags at `:570`, `:573`, passed at `:681-682`.
- Nothing is removed. The dead placeholders stay 0.0. The new columns have new names and are not filled into the placeholders (system map §8.3).

### LL-3 — Step 5 feature list as a setting
- **`meta_prediction_optimizer_anti_overfit.py`**, all hunks (for the overlap merge):
  1. `:1405-1408`: `__init__` gets three keyword arguments at the end, `exclude_features`, `include_feature_groups`, `exclude_feature_groups` (all `None`).
  2. `:1441-1442`: they are stored as `self._ll3_settings`.
  3. `:1484-1500`: in `_load_data`, the hard-coded exclude list becomes `_ll3["exclude"]`. The manifest is consulted only when a setting is given. A `feature_selection` block is added to `feature_schema`, and so to the sidecar, only then. `target_field='holdout_quality'` is **not touched** (the WF lane owns the Step 5 target).
  4. `:3054-3059`: new helper `_ll3_csv`.
  5. `:3127-3136`: three CLI flags.
  6. `:3211-3214`: the flags are passed into the constructor.
- `train_single_trial.py`: **not touched**. The child gets X from the parent (`train_single_trial.py:892`, `np.load(args.data_path)`), so a dropped group never reaches it. That file is also modified in `selfplay-nn`.
- Refusals: an unknown group; any data column missing from the manifest when a group setting is used; an empty exclude list (`load_survivors_with_features` would quietly turn `[]` into its default, `:629`); a group both included and excluded.

### Tests (new, untracked; under `tests/`, so expected to trip Gate 22 until landed)
- `tests/test_ll_feature_settings.py` (sha256 `2916b1f8…e1b`): gates and mutants.
- `tests/ll_step3_runner.py` (sha256 `a3556cad…259`): one `score_survivors` call per process, from either the `41ad509` copy or the worktree. CPU only; it refuses to run if CUDA is visible.
- Patch bundle for the merge: `data/ch14_learn/ll_w1a_patch/` (`tracked_files.diff` sha256 `92741da0…794`, plus copies of the 4 new files).

---

## 2. How to run the self-test

```
cd /home/michael/tfm_worktrees/ch14-learn && source ~/venvs/torch/bin/activate
python3 -u tests/test_ll_feature_settings.py --out data/ch14_learn/selftest_$(date +%Y%m%d_%H%M%S) --workers 6 | tee data/ch14_learn/selftest_run.log
```

Last run: `data/ch14_learn/selftest_20261123_173429/`, log `data/ch14_learn/selftest_20261123_173429.log`. Summary `selftest_summary.json` (sha256 `889b7770…3eb0`). HEAD `41ad5091`. Exit 0.

---

## 3. Test results (last run, all CPU)

**35 of 35 gates pass. 10 of 10 mutants are killed.**

| Gate | Result |
|---|---|
| LL2.default_bit_identical_to_HEAD | Step 3 rows byte-identical to the `41ad509` code (`b00c34c1…` both) |
| LL2.explicit_defaults_identical | `off`/`legacy6` passed explicitly = no arguments |
| LL2.on_adds_two_npz_values | exactly 2 names added, each equal to the seed's NPZ value; all 91 others and both labels unchanged; rows stamped v2 |
| LL2.leak.sieve_features_ignore_holdout | a different holdout moves the labels; the sieve features do not change |
| LL2.leak.runH_window_inside_train | run H window W12, anchor 25, midday → combined draw indices 1089..1111. `train_history` = the first 14,454 draws of `daily3.json` (prefix check true). The index map reproduces `miner.range_miner_worker.load_residue_window` exactly |
| LL2.leak.check_catches_crossing | a planted window that crosses into a holdout is caught |
| LL2.fallback_default_bit_identical_to_HEAD | forced fallback, defaults: byte-identical to `41ad509` (`4970ec9d…`) |
| LL2.legacy6_fallback_zeroes_the_seven | today's defect, reproduced and kept as the default: the 7 named NPZ fields are 0.0 in the fallback |
| **LL2.F-PARITY shared+on** | batch vs fallback: names equal; all 20 metadata-backed fields exactly equal. **Measured:** 2 computed features differ, `temporal_stability_std` (10 of 40 rows, up to 9.4e-4) and `residue_1000_kl_divergence` (8 rows, up to 3e-6). The map's "deterministic features within declared tolerance" part needs a tolerance someone declares; at 1e-6 it is not met. Labels are equal |
| LL2.on_fails_closed_on_missing_value | a seed missing `forward_matches` → `ValueError` before any scoring |
| LL2.off_unaffected_by_missing_value | the same input with `off` runs as before |
| LL1.manifest_rebuilds_from_live_names | rebuilt from run H's 91 names + code constants = the JSON |
| LL1.manifest_v1_equals_runH_sidecar | v1 trained list = the winner sidecar's 89 names, hash `7733d30a913545ca` |
| LL1.manifest_agrees_with_code_constants | npz_metadata + dead = the 18 merge names; globals = `GlobalStateTracker` names |
| LL1.schema_check_modes | `off` never reads rows; `warn` reports; `fail` refuses a missing name, a renamed name, a bad hash |
| LL1.step6_wiring | `PredictionGenerator._build_prediction_pool` on a stub: `fail` raises before X is built; `off` skips; the default config dict is unchanged |
| LL1.step3_on_output_is_manifest_v2 | `on` output = v2, default = v1 |
| LL3.resolve_default_is_today / step5_default_identical_to_HEAD | X bytes, y bytes and the `feature_schema` dict identical to `41ad509` |
| LL3.exclude_group_global | 75 kept, exactly the 14 `global_*` dropped |
| LL3.include_alias_survivor_local | 70 kept; globals and dead dropped |
| LL3.refusals | all 4 refused |
| LL3.v2_data | on v2 data the default trains 91; `--exclude-feature-groups per_seed_sieve` gives exactly the v1 89 |

**Mutants:** each applied, its call counter > 0, and its target gate failed.

| Mutant | Killed by |
|---|---|
| fallback omits the sieve pair | F-PARITY |
| forward/reverse swapped | on_adds_two_npz_values |
| `off` leaks the sieve pair | default bit-identity |
| no fail-closed | fail-closed gate |
| batch list drops one name | default bit-identity |
| manifest drops a name | rebuild and load refuse |
| a global moved into seed_history | rebuild and code gates |
| schema check is a no-op | `warn`/`fail` gates |
| Step 5 default drifts | resolve-default gate |
| alias resolves wrong | group gate: 47 kept, against 70 |

**Step 5 CLI smoke** (real module, fixture, CPU): `data/ch14_learn/step5_smoke_173523/`.
- Flags: `--model-type lightgbm --trials 2 --k-folds 2 --device cpu --exclude-feature-groups global,dead` on the v2 fixture.
- Exit 0 in 8.3 s, 574 MB RSS.
- Sidecar `feature_count` 72, hash `6fd1b948…`, `feature_selection` present, both sieve columns in, no `global_*`.
- Its optuna db was written inside the smoke dir. The main tree's `git status` was clean afterwards.

**CLI help checked** for the three files' new flags. The Step 3 worker CLI was **not run**: it sets `CUDA_VISIBLE_DEVICES` from `--gpu-id` (`full_scoring_worker.py:101-105`), and no GPU use was allowed. Its path is the same `score_survivors` call the gates drive.

---

## 4. Leak and redundancy (Option A's two conditions), run H, read only

- **Leak, by construction:** the two values come from the NPZ only. Step 3 copies them from `survivor_metadata`; nothing is computed from any holdout. Gate LL2.leak.sieve_features_ignore_holdout proves this on the code.
- **Leak, by position:** the sieve window that made them lies inside train history (combined indices 1089..1111, all below 14,454). That covers every walk-forward origin, because all walk-forward blocks are holdout (14454..18067).
- **Redundancy** (`data/ch14_learn/runH_sieve_redundancy.txt`): largest |r| with the 89 trained columns is 0.016 for forward (`batt_bf_hamming_std`) and 0.027 for reverse (`residual_mean`). Forward vs reverse: −0.009. Against Step 3's own `score`: −0.012 and −0.009.
- **Distribution:**
  - forward: 4/12 10,234; 5/12 1,692; 6/12 209; 7/12 20; 8/12 1.
  - reverse: 4/12 11,084; 5/12 1,011; 6/12 59; 7/12 2.
  - The floor is 4/12, because the run used thresholds 0.30 (`skipsw_run_thr3030`) **[UNVERIFIED: the threshold-to-floor link was inferred from the run name and the values, not read from the run record]**.

---

## 5. Multi-core, run time, memory

- Self-test: 15 Step 3 fixture cases in a pool of 6 processes (multi-core). Wall 24.3 s. Peak RSS: parent 684 MB, largest child 424 MB. Fixture: 40 seeds, 300 train draws, 60 holdout draws.
- Step 5 smoke: 8.3 s, 574 MB, single process.
- Expected extra cost of `on` on run H: two dict copies per row in Step 3. Step 5 trains 91 columns instead of 89. Neither was measured on run H **[UNVERIFIED]**.

---

## 6. For the WF agent: exact commands for run H variants (need the lead's go; GPU per the lead)

### 6.1 One-time merge into `e2e-map` (lead)

```
cd /home/michael/tfm_worktrees/e2e-map
git apply /home/michael/tfm_worktrees/ch14-learn/data/ch14_learn/ll_w1a_patch/tracked_files.diff
cp /home/michael/tfm_worktrees/ch14-learn/models/feature_manifest.py  models/feature_manifest.py
cp /home/michael/tfm_worktrees/ch14-learn/models/feature_manifest.json models/feature_manifest.json
```

`git apply --check` of that diff passes against `e2e-map` now.

### 6.2 Harness hunk (WF agent's file `scripts/diagnostics/e2e_step3_harness.py`, not edited by me)

1. `EXPECTED_SIGNATURES[("full_scoring_worker","score_survivors")]` (`:103-105`): append `"per_seed_sieve_features", "fallback_metadata_merge"`.
2. argparse (near `:580`):
   ```
   ap.add_argument("--per-seed-sieve-features", choices=["off","on"], default="off")
   ap.add_argument("--fallback-metadata-merge", choices=["legacy6","shared"], default="legacy6")
   ```
3. Task dict (`:669-674`): add `"per_seed_sieve_features": args.per_seed_sieve_features, "fallback_metadata_merge": args.fallback_metadata_merge`. In the `fsw.score_survivors(...)` call (`:498-502`), pass `per_seed_sieve_features=task["per_seed_sieve_features"], fallback_metadata_merge=task["fallback_metadata_merge"]`.
4. Write both values into the run record's declared parameters.

Without step 1 the harness refuses the new worker ("signature … changed"). That is correct, fail-closed behaviour, not a bug.

### 6.3 Step 3, run H, the `on` variant

This is the same command as the owner-approved full run (`READY_H3…md:509`), plus one flag:

```
cd /home/michael/tfm_worktrees/e2e-map && source ~/venvs/torch/bin/activate
nohup /usr/bin/time -v -o data/e2e_runH/step3_sieve_on.time \
  python3 -u -B scripts/diagnostics/e2e_step3_harness.py --run-copy data/e2e_runH/copy \
  --config configs/optimal_scorer_config.json --chunks all --workers 4 --device cuda --gpu-ids 0 \
  --per-seed-sieve-features on --out-dir data/e2e_runH/step3_sieve_on \
  > logs/e2e_runH_step3_sieve_on.log 2>&1 &
```

- Expected: like the 10:30 run, about 2 min and up to about 5.6 GB of card memory (owner go text). For `on`, this is **[UNVERIFIED]**.
- Check after the run: `python3 -m models.feature_manifest` loads, and row 0 of `survivors_with_scores.json` has 93 feature names and `feature_settings.feature_schema_version == "v2"`.
- **Walk-forward:** the same flag goes on each origin's Step 3 call. The two sieve values do not depend on the label block (gate LL2.leak.sieve_features_ignore_holdout), so they are equal across origins. Only the labels change.

### 6.4 Step 5 variants

The same `run_one.sh` as 11:xx (`data/e2e_runH/step45/run_one.sh`): a fresh run dir per call, split seed 42, `--trials 20 --k-folds 20 --enable-diagnostics`. NN also takes `--normalize-features --use-leaky-relu`; LightGBM sets `S88_FORCE_LGBM_CPU=1` in the script. `<FAM>` = each family. `<V>` = the variant name.

```
cd /home/michael/tfm_worktrees/e2e-map
R=data/e2e_runH/step45_ll
nohup data/e2e_runH/step45/run_one.sh $PWD/$R/<V>/<FAM> 42 <FAM> <SURV> $PWD/data/e2e_runH/copy/train_history.json -- \
  --trials 20 --k-folds 20 --enable-diagnostics [NN: --normalize-features --use-leaky-relu] <LL-3 FLAGS> \
  > $R/<V>_<FAM>.log 2>&1 &
```

(`mkdir -p $R` first. `run_one.sh` refuses an existing run dir.)

| `<V>` | `<SURV>` (absolute) | `<LL-3 FLAGS>` | Columns | What it tests (in hit-rate terms) |
|---|---|---|---|---|
| `base` | `…/step3_full/survivors_with_scores.json` | (none) | 89 | today; equals the 11:xx runs given the same seed (repeatability check) |
| `sieve_on` | `…/step3_sieve_on/survivors_with_scores.json` | (none) | 91 | do per-seed match rates raise pool hits? |
| `sieve_on_minus_sieve` | `…/step3_sieve_on/survivors_with_scores.json` | `--exclude-feature-groups per_seed_sieve` | 89 | control: the same columns as `base` from the `on` file; should reproduce `base` |
| `no_global` | `…/step3_full/survivors_with_scores.json` | `--exclude-feature-groups global` | 75 | does run context (14 run-constant columns) help or hurt? |
| `local_only` | `…/step3_full/survivors_with_scores.json` | `--include-feature-groups survivor_local` | 70 | survivor-local columns only (no global, no dead) |
| `sieve_on_local_only` | `…/step3_sieve_on/survivors_with_scores.json` | `--include-feature-groups survivor_local` | 72 | both changes |

- Cost per family call is about that of the 11:xx calls; the recorded times are in `data/e2e_runH/step45/<family>/time.txt`. Fewer columns cost the same or less. **[UNVERIFIED]** for the new variants.
- The sidecar's `feature_selection` block records each variant's settings and the manifest sha256 (`b2fabc87…`).
- Step 6 / the vote: the WF agent may add `--schema-check fail` to any Step 6 call. That turns a silent zero-fill of a missing column into a refusal. **Use it on every variant**, because the variants are exactly where column sets differ.
- These are DEVELOPMENT comparisons on looked-at blocks (TASK_LOOP_COMMON). Per my plan §4, a small lift will not show on few draws: about 2× is needed for 78 % power on 904 draws at k = 20.

---

## 7. TODO, not done, UNVERIFIED

- **Not built:**
  - P0-B's "mark fallback output invalid for training". The e2e harness already refuses fallback rows by default.
  - A declared tolerance for computed features in F-PARITY. `temporal_stability_std` differs by up to 9.4e-4.
  - The production launcher route (`generate_step3_scoring_jobs.py` → `run_step3_full_scoring.sh` → worker CLI) does not pass the new Step 3 flag. WATCHER manifests (`agent_manifests/full_scoring.json`, `reinforcement.json`, `prediction.json`) are hand-landed and not touched. Today the switches are reachable by direct CLI and through the e2e harness only.
  - A schema-version stamp on Step 6 output. Only the check report is kept, as `self.schema_check_report`; it is not written to the predictions file.
- **Not run:**
  - the Step 3 worker CLI (it would take the GPU);
  - anything on run H data beyond reading names, NPZ arrays and the sidecar;
  - the NN, XGBoost and CatBoost families under LL-3. Only LightGBM was run, as a smoke. The column list is decided in the parent, before any family code, so the families share it.
- **UNVERIFIED:**
  - The run-time and card-memory cost of the variants on run H.
  - The threshold-to-4/12 floor link (§4).
  - Whether CLAUDE.md's "worker code" Beta class covers `full_scoring_worker.py` (my plan, §7). Beta holds are void (owner 10:40), so this only affects labelling.
- **Gate 22:** `tests/test_ll_feature_settings.py` and `tests/ll_step3_runner.py` are untracked `.py` files. Expected; the allowlist was not widened.

---

## 8. Questions (one line each, only real choices)

- **Q1 (lead):** should the `e2e-map` merge (§6.1) be done by the lead, or by the WF agent under its window? It touches four production files that the WF agent's harness then imports.
- **Q2 (owner):** for F-PARITY, what tolerance counts as "equal" for computed features between the GPU batch path and the CPU fallback? Measured worst case on the fixture: 9.4e-4 (`temporal_stability_std`).
