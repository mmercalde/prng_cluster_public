# READY — why-report for walk-forward block 0, all four model families (window c14l, 2026-11-24). DEVELOPMENT

**DEVELOPMENT evidence only.** One block (block 0, draws [3808, 4402), 2006-08-20 to 2007-06-12), already graded and looked at. No verdict on TFM or on any model. Nothing was trained, voted or graded here. I read the e2e-map smoke outputs and wrote only under this worktree's `data/ch14_learn/why_block0/`. CPU only: `taskset -c 6,7`, `nice -n 15`. No card, no rigs, no commit, no push.

## Plain summary

The owner's question was: **are we feeding the models the wrong data?** Here is what block 0 shows. These are facts with their limits; none is a verdict.

1. **Checks first. All four real models pass A-NORM.** For every one of the 12,156 survivors, Step 6's score equals the attribution path's own forward pass:

   | Model | Step 6 against the attribution forward pass |
   |---|---|
   | CatBoost | 0 |
   | LightGBM | 0 |
   | XGBoost | 0 |
   | Neural net (training scaler loaded) | 1.5e-8 |

   The rebuilt rankings were proven against the graded pools:
   - **CatBoost, LightGBM, XGBoost:** all 594 pool records match exactly.
   - **Neural net:** the CPU rebuild has exactly the same top 20, top 100 and top 300 survivors as the GPU vote. Only 2 of the 300 slots swap, and both swaps are between survivors with tied scores.

   So the attributions below describe the very rankings that were graded.
2. **(1) Where each model's weight sits.** This run has one sieve trial, so of the 89 columns the models train on, **37 (42 %) have the same value for every survivor.**
   - 14 are run-level `global_*` columns.
   - 23 are other constants: the 13 NPZ trial-level fields (counts and skip settings), the 5 dead placeholders, and 5 others (`actual_mean`, `actual_std`, `best_offset`, `temporal_stability_min`, `total_predictions`).
   - That leaves 52 per-seed columns.

   | Model | Per-seed | Run-level `global_*` | Other constant |
   |---|---|---|---|
   | CatBoost, LightGBM, XGBoost | 100 % | 0 % | 0 % |
   | Neural net | 85 % | 8 % | 7 % |

   - **Trees:** 0 % on the constants by construction, because a tree cannot split on a constant column.
   - **Neural net:** its 15 % on constants comes from an input-scaling defect. The defect is already recorded and has a fix as a setting in the selfplay-nn worktree, not yet landed and not reachable from Step 5. In 22 of the 37 constant columns, float32 rounding in the scaler's mean leaves a tiny non-zero spread. Those columns then reach the network as fixed ±1.000 inputs instead of 0; I reproduced the stored scaler values bit for bit.
   - **Effect on ranking:** they are the same for every survivor, so they cannot reorder survivors by themselves. They shift where the network operates. Their effect on hits has not been measured.
3. **(2) Do the four lean on the same things?**
   - **What all four share:** the two strongest columns in every model's top 20 are `residue_125_coherence` and `residue_125_kl_divergence`. All weight is on two groups, `seed_history` (Step 3's per-seed match statistics) and `battery` (the sequence statistics).
   - **LightGBM and XGBoost are almost the same model:** their feature weights have Spearman 0.97, and they share 187 of their top 300 survivors.
   - **CatBoost differs from the other three:**
     - it puts 29 % of its weight on `residue_125_coherence` alone (12–20 % in the others);
     - it puts less on the battery group (28 %, against 38–41 % in LightGBM and XGBoost);
     - its score spread is the smallest of the four (sd 1.5e-4, against 2.0–3.2e-4);
     - it gives zero weight to 4 per-seed columns the others use (`residue_125_match_rate`, `lane_agreement_8`, `batt_ac_lag_04`, `batt_ac_lag_05`);
     - its top 20 survivors share only 2 to 4 with any other model's.

     It is also the family with the fewest pool-300 hits on this block (150 against 153.9 expected). That is one block; it is stated, not read into.
4. **Did that separate the survivors that voted the drawn number?** At pool 20 every cell abstains, because there are only 4 to 9 hit draws per session.
   - **Pools 100 and 300:** the number of per-seed columns whose interval excludes 0 is mostly near the rough multiplicity reference (about 2.5 of 48–52). There are two higher cells: CatBoost evening and LightGBM evening at pool 100, 10 each. Cells are dependent.
   - **Three columns recur** with the same sign in both sessions: `batt_fft_diff_peak` (LightGBM, positive), `batt_ac_lag_01` and `batt_cs_zero_crossings` (XGBoost, negative).
   - **Follow-up run on block 0 (all families):** `batt_ac_lag_01` is negative in all three tree families on midday, but those families share survivors and draws.
   - **Follow-up run on run H's miss report:** a different period and quantity, with mixed signs.
   - **All three remain OPEN leads.** No follow-up has yet tested them on another block.
5. **Two facts about the data the models learn from** (label block [2001, 3808), which is training data, already used). These bear directly on the owner's question:
   - **The training target does not track hits on the block it is built from.** Step 5 trains on `holdout_quality`. Across all 12,156 survivors, its rank correlation with the same survivors' label-block hit counts is **−0.002**.
   - **The hit counts themselves are spread exactly as independent chance hits would be.** The mean is 1.809 hits per survivor in 1,807 draws (k/1000 gives 1.807). The variance/mean is 0.984, and the 0-to-10 histogram matches Poisson(1.807).
     - What this does not mean: it does not show that no survivor has an edge. An edge of 1.2× would add only about 0.36 hits per survivor over 1,807 draws, which this spread cannot show.
     - What it does mean: a model trained on this block's per-survivor hit counts would mostly be fitting noise.
   - **Turned into hit-rate predictions** (not measured here):
     - If `holdout_quality` carries no hit information, the "train on hits" and ranker arms already built as Step 5 settings should rank at least as well as today's target.
     - A longer label window should give each survivor's hit count more signal per survivor.

   Both are measurable as declared walk-forward variants (§5).
6. **(3) The Step 5 variants my priorities name.**
   - **From LL-8, the same for all four models:** `--exclude-feature-groups seed_history` (61–71 % of weight in ranks 1–20) and `--exclude-feature-groups battery` (27–39 %). These are the only two per-seed groups carrying weight.
   - **The other groups are context only.** `npz_metadata`, `global` and `dead` are constant in a one-trial run, so they cannot separate survivors.
   - **Suggested by the facts above, not by LL-8's ranking:** the target variants, the NN scaler setting, and the already-scheduled `01_sieve_on` (§5).

---

## Prior record

**Read first:**
- `READY_WF_SMOKE_20261124.md` (e2e-map), in full;
- the task (`TASK_LEARN_WHY_BLOCK0_20261124.txt`, sha256 in each spec);
- `OWNER_RULINGS_pending_list_20261124.txt`;
- `READY_LOOP_MISS_20261123.md`;
- my W2 note.

**Searches** (`/bin/grep -rlIiE`; catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, TODO_CONSOLIDATED, BACKLOG, LEADS, `exchange/`, system map; plus every worktree's `docs/drafts/{loop_v1,e2e_v1}`):

| Pattern | Hits read |
|---|---|
| `float32.*scal\|zero-scale\|constant column.*scal` | none in `docs/`. In drafts: **`selfplay-nn/docs/drafts/e2e_v1/READY_SELFPLAY_NN_20261123.md`**: `utils/nn_feature_scaler.py`, setting `scale_guard` (`value_constant` default in that branch, `legacy_zero_std` = today), "the legacy rule reproduces the run H case" (`:280`); E2E-NN-15: Step 5 passes no `--scale-guard` (`:320`); E2E-NN-16 (`:321`) |
| `holdout_quality…holdout_hits` | CHAPTER_14_AUDIT `:80-84` (Step 5 trains on `holdout_quality`; selfplay on `holdout_hits`); CHAPTER_4_AUDIT D2 `:155`; CHAPTER_5_AUDIT D8 `:148`; CHAPTER_13_AUDIT `:44`; PROJECT_FILE_CATALOG `:937` (S111, `1cb90aa`: `holdout_quality` replaced `holdout_hits`) |

**Labels:**
- **The NN constant-column scaling:** ALREADY RECORDED as a defect with a fix (selfplay-nn, `scale_guard`, not landed). **NEW:** it is measured on block 0's real NN (22 of 37 constant columns at ±1, carrying 15 % of its attribution), and it reproduces bit for bit at the 7,780-row training size.
- **The target is `holdout_quality`, not hits:** ALREADY RECORDED (S111). **NEW:** the measured rank correlation of −0.002 with label-block hits, and the Poisson-like spread of label-block hit counts.
- **A-NORM on real models, the per-band weights by namespace, the cross-family agreement, and the three recurring contrasts:** NEW (first real run of LL-6/7/8).
- **The NN's CPU and GPU rankings differ only within score ties:** NEW (fact; no effect on bands or cohorts here).
- **CHANGES A RULING:** none. No setting was changed; nothing is benched (owner ruling 10:50).

**Not searched:** ser8 archives, the private repository, the host outside the named worktrees.

---

## 1. What was run (all read-only on e2e-map; outputs under `data/ch14_learn/why_block0/`)

### Step 1. Rebuild (`rebuild_block0.py`, sha256 `31782214…`; 45 s; peak 1.2 GB)

- **Code root:** the smoke's sha-pinned vote snapshot (`e2e_runH_wf_00_base_smoke_pins/vote`: harness `bbb04e81…`, `prediction_generator.py` `53e9fe71…`, `survivor_scorer.py` `a53a873f…`).
- **Method:** the miss report's (pinned `ec7c7ad1…`). Its `full_vote()` was called, not copied. `rebuild_ranking`'s steps were followed with the harness's own `parse_args`, `build_config`, `build_generator` and `ranked_order`.
- **Vote matrix:** 12,156 × 594, built in 22.6 s with 2 forked workers (the parent waited, so 3 processes existed for those 22 s). Saved as `rebuild/votes_block0.npz` (`3fc2150b…`).
- **Scores:** `rebuild/step6_scores_block0.npz` (`c7e2228c…`). Proof: `rebuild/rebuild_proof.json` (`e0bfc9c9…`).
- **Proof against the graded pools,** for each family:
  - X sha256 equals the vote run record;
  - the effective config is equal;
  - every pool slot is matched to the one survivor whose votes equal that slot on all 594 draws.

  | Family | Pool records equal | Scores sha256 vs record | Top 300 |
  |---|---|---|---|
  | CatBoost, LightGBM, XGBoost | 594 / 594 | equal | the same |
  | Neural net | 0 / 594, from order alone | differs (CPU against the smoke's GPU) | the same 20 / 100 / 300 survivors; 2 of 300 slots swapped, both between equal CPU scores; no tie at the 20, 100 or 300 boundaries (`nn_order_check.txt`) |

- **Declared CPU differences:** `CUDA_VISIBLE_DEVICES` empty and `pg.GPU_AVAILABLE = False`. Step 6 chooses cuda whenever CuPy imports.
- **Two failed attempts are kept:**
  - `failed_rebuild_1`: the NN load tried cuda;
  - `failed_rebuild_2`: the NN pool order (before the slot-matching proof was added).

### Step 2. A-NORM on the real models (`anorm_block0.py`, `244d6298…`; 31 s; 805 MB) → `anorm_block0.json` (`8ab83ed9…`)

| Family | Step 6 vs bundle | Step 6 vs attribution forward | Completeness residual | Prediction sd (range) | Loaded file = frozen copy |
|---|---|---|---|---|---|
| CatBoost | 0 | 0 | 0 | 1.46e-4 (0.23754–0.23858) | yes |
| LightGBM | 0 | 0 | 7.2e-16 | 3.13e-4 (0.23639–0.23927) | yes |
| Neural net | 0 | 1.5e-8 | 1.2e-5 (integrated gradients, 64 steps) | 2.01e-4 (0.23729–0.23866) | yes; scaler loaded |
| XGBoost | 0 | 0 | 3.1e-7 | 3.23e-4 (0.23623–0.23975) | yes |

The tolerance is 1e-5, declared before measurement. Each frozen sidecar's `checkpoint_path` points at the Step 5 run directory, not at the frozen copy. The loaded file is byte-identical to the frozen copy for all four.

### Step 3. LL-8, by hand, one family at a time (`scripts/diagnostics/attribution_cycle.py` `a30cc50f…`, unchanged since W2)

- **Specs:** `spec_<family>.json`, written before each run.
  - Blocks: block 0, midday and evening.
  - Pools 20, 100 and 300.
  - Outcomes only from that family's pool-300 grader dirs (midday and evening), checked against their SHA256SUMS.
  - Abstain below 20 pairs, 10 draws or 5 survivors; B = 2000; seed 20261124.
  - `expect_checkpoint_sha256` set.
- **Run time:** 6 to 16 s each; peak 0.73–1.03 GB.
- **Run records:** CatBoost `62635ece…`, LightGBM `ac0a6340…`, NN `562fb623…`, XGBoost `a4e92ce7…`.

### Step 4. Numbers and follow-ups

- `why_analysis.py` (`c2db81b2…`) → `why_block0_numbers.json` (`ef8b4530…`).
- `nn_scaler_columns.txt`, `float32_scaler_check.txt`, `label_vs_chance.txt`, `followup_recurrence.txt`.

---

## 2. (1) Weight by kind of column (mean per-survivor share of |signed attribution|)

| Model | Survivors | Per-seed | Run-level `global_*` | Other constant |
|---|---|---|---|---|
| CatBoost, LightGBM, XGBoost | all, top 20, top 300 | 1.000 | 0 | 0 |
| Neural net | all 12,156 | 0.847 | 0.083 | 0.070 |
| Neural net | ranks 1–20 | 0.870 | 0.070 | 0.059 |
| Neural net | ranks 1–300 | 0.858 | 0.077 | 0.065 |

- **Columns:**
  - 52 per-seed;
  - 14 run-level: the `global_*` names, all constant in this run;
  - 23 other constants: `forward_count`, `reverse_count`, `bidirectional_count`, `intersection_*`, `forward_only_count`, `reverse_only_count`, `survivor_overlap_ratio`, `bidirectional_selectivity`, `skip_min`/`max`/`range`, the 5 dead placeholders, `actual_mean`, `actual_std`, `best_offset`, `temporal_stability_min`, `total_predictions`.
- **Per-seed columns given any weight:** CatBoost 48, LightGBM 49, XGBoost 52 and the NN 74 (of all 89).

**Why the NN puts weight on constants (measured):**
- The NN trainer fits its scaler as `X_train.mean(axis=0)` and `X_train.std(axis=0)` on float32 X (`train_single_trial.py:487-488`). It sets a scale of 1.0 only when the std is exactly 0 (`:490`).
- For a large constant column, float32 row-by-row summation leaves a mean slightly off the value, and the std becomes exactly that gap. The scaled input is then (value − mean)/|value − mean| = **±1**.
- On the real 12,156 × 89 float32 X, this reproduces the checkpoint's stored values **bit for bit at 7,780 rows**, the 0.8 × 0.8 training share. For example, `bidirectional_count` has mean 12157.162109375 and scale 1.1621388; `forward_only_count` has scale 84.25.
- **22 of the 37 constant columns** reach the NN at ±1.000. The other 15 (small exact values such as 0, 1, 16 or 2001) come out exactly 0.
- **What it does not do:** those 22 inputs are identical for every survivor, so they do not reorder survivors directly.
- **What it does:** they move the network's operating point. With scales as small as 7.4e-8 (`intersection_weight`), any later input whose value differs even slightly in such a column would reach the NN as a very large number. Within one walk-forward origin this is consistent, because training and voting use the same rows.
- **Status:** already recorded, with a fix as a declared setting (`scale_guard=value_constant`, selfplay-nn, not landed). Step 5 cannot yet select it (E2E-NN-15). Its effect on hits is **not measured**.

---

## 3. (2) Do the four models lean on the same things?

**Group share of |attribution|, all survivors:**

| Group | CatBoost | LightGBM | XGBoost | NN |
|---|---|---|---|---|
| seed_history | 0.717 | 0.590 | 0.600 | 0.566 |
| battery | 0.283 | 0.410 | 0.400 | 0.291 |
| global (constant in run) | 0 | 0 | 0 | 0.083 |
| npz_metadata (constant in run) | 0 | 0 | 0 | 0.060 |

**Top columns in ranks 1–20:**

| Model | Top columns (share) |
|---|---|
| CatBoost | `residue_125_coherence` 0.31, `batt_bf_hamming_std` 0.10, `residue_125_kl_divergence` 0.10, `pred_std` 0.05 |
| LightGBM | `residue_125_coherence` 0.21, `residue_125_kl_divergence` 0.20, `batt_bf_hamming_std` 0.11, `batt_ac_lag_07` 0.07 |
| XGBoost | `residue_125_coherence` 0.18, `residue_125_kl_divergence` 0.18, `batt_bf_hamming_std` 0.10, `batt_ac_lag_07` 0.07 |
| NN | `residue_125_coherence` 0.15, `residue_125_kl_divergence` 0.13, `pred_std` 0.04, `residue_1000_match_rate` 0.03 |

**Agreement between pairs:**

| Pair | Per-seed feature weights (Spearman) | Survivor scores (Spearman) | Top-300 survivors shared | Top-20 survivors shared |
|---|---|---|---|---|
| LightGBM ~ XGBoost | **0.971** | 0.935 | 187 | 8 |
| CatBoost ~ XGBoost | 0.409 | 0.825 | 121 | 4 |
| CatBoost ~ LightGBM | 0.368 | 0.816 | 96 | 2 |
| CatBoost ~ NN | 0.388 | 0.810 | 62 | 2 |
| LightGBM ~ NN | 0.343 | 0.760 | 68 | 0 |
| NN ~ XGBoost | 0.365 | 0.751 | 64 | 2 |

- **Broad agreement, different tops:** all four agree broadly on the whole order (score Spearman 0.75–0.94) but pick largely different top 20s.
- **CatBoost against the other three, in its own terms:**
  - its weight is most concentrated in one column;
  - it is lightest on the battery group;
  - its spread is narrowest;
  - it gives zero weight to 4 per-seed columns the others use.
- **Context:** CatBoost is the only family below its pool-300 background on this block (pooled 150 against 153.9; midday 68 against 77.0). One block cannot say whether these properties are connected.

**How flat the scores are:**
- Every model's scores sit in a band about 0.003 wide around 0.238. The prediction sd is 8–17 % of the training target's sd (target sd 0.0019).
- Their in-sample rank correlation with the target is 0.17–0.39. "In-sample" means on the rows they were trained on, so this is optimistic.

---

## 4. Did what they lean on separate the survivors that voted the drawn number?

Counts of per-seed columns whose interval excludes 0, on the standardised signed-attribution matrix. The MISS report's own contrasts were used. The rough reference is about 2.4–2.6 per cell if no column differed and intervals were independent; they are not independent.

| Family | C1b at pool 100 (midday / evening) | C1b at pool 300 (midday / evening) | C2, rank-free (midday / evening) | Pool 20 |
|---|---|---|---|---|
| CatBoost | 4 / **10** of 48 | 3 / 2 | 2 / 3 | abstains (7 / 4 hit draws) |
| LightGBM | 2 / **10** of 49 | 6 / 4 | 3 / 2 | abstains (7 / 6) |
| Neural net | 2 / 1 of 52 | 7 / 1 | 4 / 3 | abstains (4 / 9) |
| XGBoost | 7 / 3 of 52 | 2 / 0 | 3 / 5 | abstains (6 / 4) |

C1 (hit-draw top-N voters against all miss-draw voters) is large in every cell: 14–45 of 48–52. That is mostly selection, as in the MISS report: the top N are not a random sample.

**Leads: three columns recur with the same sign in both sessions.**

| Lead | Where found | Follow-up F1, RUN (all four families, block 0) | Follow-up F2, RUN (run H miss report, raw values, different period and model) | Status |
|---|---|---|---|---|
| `batt_fft_diff_peak` +, LightGBM | midday 100 and 300; evening 100 | CatBoost midday 100 + (interval excludes 0); XGBoost and NN mixed, intervals include 0 | 15 cells: 5 +, 10 −, none excluding 0 | **OPEN** |
| `batt_ac_lag_01` −, XGBoost | midday 100; evening 100 | CatBoost midday 100 and 300 − (excluding 0); LightGBM midday 300 − (excluding 0), other cells −; NN mixed | 15 cells: 9 +, 6 −, none excluding 0 | **OPEN** |
| `batt_cs_zero_crossings` −, XGBoost | midday 100; evening 100 | LightGBM midday 300 − (excluding 0); CatBoost and NN mixed | 15 cells: 5 +, 10 −, 1 excluding 0 | **OPEN** |

- **Limits on F1:** families share survivors (top-300 overlap 62–187) and the same 594 draws, so agreement across families on block 0 is not independent recurrence.
- **Limits on F2:** it measures a raw feature, not an attribution, under another model and period. It does not test the object directly.
- **Follow-up still to run:** the same contrast on the next walk-forward blocks, with each block's own models. This happens automatically when the lead runs LL-8 after each block (TODO-WHY-1). Nothing here closes or downgrades these leads.
- **Proposed register text** (for the lead to merge; not written to any `LEADS.md`):
  > L-why-0 (OPEN): on walk-forward block 0, among each tree family's top 100, the survivors that voted the drawn number differed in signed attribution on `batt_ac_lag_01` (−, XGBoost both sessions; CatBoost and LightGBM midday), `batt_cs_zero_crossings` (−, XGBoost both sessions) and `batt_fft_diff_peak` (+, LightGBM both sessions). F1 (other families, same block) RAN: partial, dependent. F2 (run H miss report, raw values) RAN: mixed. OPEN: the same contrast on later blocks.

---

## 5. (3) Step 5 variants

**Named by LL-8's priorities** (`extraction_priorities.json`, band 1–20, per-seed groups ranked; the same order in all four families):

| Variant | Share of weight in ranks 1–20 (95 % interval) | What a graded comparison would test |
|---|---|---|
| `--exclude-feature-groups seed_history` | CatBoost 0.71 [0.69, 0.73]; LightGBM 0.62 [0.58, 0.66]; XGBoost 0.61 [0.58, 0.65]; NN 0.61 [0.57, 0.64] | whether pools hit more or less often without Step 3's per-seed match statistics |
| `--exclude-feature-groups battery` | CatBoost 0.29; LightGBM 0.38; XGBoost 0.39; NN 0.27 | the same, without the sequence statistics |

- Context groups (`npz_metadata`, `global`, `dead`) are listed but not proposed, because they are constant in a one-trial run.
- **Each variant goes against `00_base`, same family, equal k, walk-forward blocks** (W1-a LL-3 flags).

**Suggested by the facts in this note** (not by LL-8's ranking; each is a declared setting that already exists or is in draft):
1. **Target variants:** Step 5 on `holdout_hits`, and the ranker arms (Addendum 2, WF agent), against today's `holdout_quality` (§ plain summary 5).
2. **The NN with `scale_guard=value_constant`** against `legacy_zero_std` (selfplay-nn). It needs a Step 5 route first (E2E-NN-15).
3. **`01_sieve_on`**, already ruled next by the owner (10:50), and already running in e2e-map, as I saw from its log files. On this block the trees give zero weight to the NPZ columns only because they are constant in a one-trial run. The per-seed sieve match rates are the first NPZ evidence that varies per survivor.

---

## 6. Not done, UNVERIFIED, limits

- **One block only.** Every number above is DEVELOPMENT. The pool-20 contrasts abstain everywhere.
- **The effect on hits is not measured** for: the NN scaling defect, the target choice, and the variants.
- **The NN integrated-gradients residual** (1.2e-5) is small against its score spread (2.0e-4) but not zero, so its attributions are approximate.
- **3 processes for 22 s:** `full_vote` with 2 workers forks 2 children while the parent waits. All ran on cores 6 and 7.
- **Writes in e2e-map during my work came from the WF agent's own `01_sieve_on` run,** not from these scripts. I checked them with `find -newer` around each step; this work wrote nothing there.

## 7. Questions

- **Q1 (lead):** should the target variants (Step 5 on `holdout_hits`, and the ranker arms) join `01_sieve_on` as the next declared walk-forward variants, given the −0.002 measured here?
- **Q2 (lead):** should `scale_guard` get a Step 5 route (E2E-NN-15), so that the NN family can be compared with and without the constant-column fix?
