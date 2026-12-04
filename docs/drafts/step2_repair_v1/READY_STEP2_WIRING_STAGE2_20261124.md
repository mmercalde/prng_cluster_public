# READY: Step 2 settings wiring, Stage 2, the feature contract, behind a switch that defaults to today (2026-11-24)

## Plain summary

1. **Null first.** With the new switch off, which is the default everywhere, nothing changes. These outputs are byte-identical to `41ad509`:
   - **Step 3 worker:** batch path, fallback path and no-holdout path.
   - **Step 3 generator.**
   - **Step 5:** child commands and run record.
   - **Step 6:** pool, including a survivor missing a feature and a scaler of the wrong width.

   Nothing new is written. No pool, no hit rate, nothing run on run H.
2. **What Stage 2 does when the switch is `strict`.** One versioned feature contract covers the Step 3 → 5 → 6 path. It holds the ordered feature names plus the scorer's effective settings, so a change of meaning with the same names (for example `temporal_num_windows`) changes its hash.
   - **Step 3:**
     - every row carries the scorer's settings;
     - a label failure fails the chunk instead of becoming 0.0;
     - a missing holdout is recorded as `null` with a reason;
     - the sequential fallback merges the same 18 metadata fields as the batch path (P0-B item 2; before, it merged 6 and zero-filled the rest);
     - after aggregation every row is checked and `survivors_with_scores.contract.json` is written.
   - **Step 5:**
     - refuses rows that do not match the contract exactly, or lack a finite target, before any fitting;
     - records the contract in the sidecar;
     - keys its study by the contract hash.
   - **Step 6:** refuses a sidecar without a matching contract, a survivor missing a model feature (no more silent 0.0), and an NN scaler of the wrong width.
3. **Stage 1 follow-ups from the lead's answers are done:**
   - **Q1:** the Step 2 pin file is now behind its own switch, and off writes nothing new. Tested: same file list as a pin run minus the pin.
   - **Q3:** the history binding is an anchored TODO.
   - **Q5:** the C1 + C2 + Stage 1 Beta draft is refreshed and points at a frozen review bundle. **Not sent.**
4. **Tests:**
   - **Stage 2:** 15 of 15 gates and 19 of 19 mutants, each killed by its credited assertion. 6 s wall, peak RSS 146 MB, cores 6–7, niced.
   - **Regressions, all green:** Stage 1 (16/17), C1 (17/13), C2 (10/10), `test_prng_encoding` (8/8).
5. **Draft diffs for the hand-landed files are not applied.** One combined set covers both switches and supersedes the Stage 1 set: the registry plus `full_scoring.json`, `reinforcement.json` and `prediction.json`. All validate with the repo's Pydantic models. Landing order is in §6.
6. **Left out because the owner hasn't answered:**
   - W1: label inputs and the weight recipe.
   - W2: Step 6 ranking Step 3's scored rows, the thin-path change.
   - P0-A items 3 and 5.

## Questions (one line each)

- **Q1.** Under `strict`, Step 6's integer-survivor path (today's dual-sieve intersection) is refused, because its re-extracted rows lack `global_*` and metadata fields. That makes W2 a precondition for a strict Step 6 pool. OK to leave it so (TODO #10)?
- **Q2.** Under `strict`, a run without holdout history writes `holdout_quality: null` with a reason, and Step 5 then refuses it. Is that the wanted behaviour?
- **Q3.** Step 5's study is keyed by `fc` plus the contract hash under `strict` only; I tested that by reading, not by running Optuna. Is a static check enough here?
- **Q4.** Should Stage 2 go to Beta in the same round as C1 + C2 + Stage 1? I froze that bundle before Stage 2, so Stage 2 would be a second request.

- **Author and scope:** agent 3, Team Alpha, worktree `/home/michael/tfm_worktrees/step2-repair`, branch `step2-repair` at WIP `8b18486`; comparison base `41ad509` (`git merge-base HEAD main`). Uncommitted.
- **Task:** `~/distributed_prng_analysis/logs/e2e_session/LEAD_ANSWERS_STEP2_WIRING_20261124.txt` (lead, 10:40).
- **Rules followed:** CPU only, `taskset -c 6,7 nice -n 15`, at most 2 processes, no card. The other GPU process seen during this work, PID 34603, is e2e-map's walk-forward smoke, not mine. No run on run H; no rig; main tree untouched (`git status` empty).
- **Yardstick:** Stage 2 cannot change a ranking when off, and when strict it only refuses. The settling measurement is unchanged: pools graded on unseen draws against `k/1000`.

## Prior record

**Searches and reads** (worktree at `8b18486`, base `41ad509`):

| # | Source | Read |
|---|---|---|
| P1 | `~/tfm_worktrees/pwc-offset/docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md` §2 (S2.1–S2.7, T2.1–T2.8), §7 | in full, earlier today |
| P2 | `pwc-offset/docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md` §2 (contract, label, Step 5/6) and §4 item 2 | in full, earlier today |
| P3 | `docs/CHAPTER_4_AUDIT.md` B5, B6 (fallback merges 6 of 18), B7 (`< 46` floor) `:111-140` | read |
| P4 | Live code: `survivor_scorer.py:770-790` (batch merge), `:455-461` (scalar defaults); `full_scoring_worker.py` `score_survivors`, `main`; `meta_prediction_optimizer_anti_overfit.py:546-700` (name inference, `.get(fn, 0.0)`), `:1475-1520`, `:1735-1770` (study name), `:2895-2930`; `prediction_generator.py:340-372`, `:752-860`, `:960-1095` | read |
| P5 | `agent_manifests/prediction.json` (named args, `default_params`); `agents/registry/parameter_registry.py` Step 6 block | read only |
| P6 | `~/distributed_prng_analysis/logs/e2e_session/LEAD_ANSWERS_STEP2_WIRING_20261124.txt` | in full |
| P7 | the Stage 1 prior record (`READY_STEP2_WIRING_20261124.md`) | carried over, not repeated |

**Documents that decide or record the subject:**
- **The brief's Stage 2:** P0-A items 1, 2, 4, 6 and P0-B item 2 for this path, "mostly already authorized" (system map `:247-253`; `TODO_CONSOLIDATED.md:61-62`, `:160-161`, as cited in the brief).
- **Beta R1 §2.**
- **Chapter 4 B5–B7, and Chapter 6 B5** (Step 6 never validates; cited by the brief).
- **S111 label formula,** "Team Beta approved" (`holdout_quality.py:82`): **not touched.**

**Labels:**

| Item | Label |
|---|---|
| The contract, exact checks in Steps 3/5/6, no 0.0 fill, label failure fails the chunk, fallback parity | **ALREADY RECORDED** (brief S2.1–S2.5; P0-A, P0-B), built here behind a switch |
| `feature_contract_mode` default off, byte-identical | **NEW** (the lead's rule) |
| The contract kept in a sidecar file and per-row `metadata.feature_settings`, not inside the list artifact | **NEW** design detail: the list formats stay unchanged |
| `BATCH_METADATA_FIELDS` hoisted in `survivor_scorer.py` | **NEW** refactor, no behaviour change (G2-HOIST) |
| W1, W2, P0-A items 3 and 5 | **ALREADY RECORDED** as owner questions in the brief; **not built** |
| Changes a ruling | **none**. The label formula and weights are untouched; no row is dropped (rows per `skip_mode` preserved, Stage 1 G-GEN-PIN); no feature removed; constant-skip rows untouched |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, the rig trees.

## 1. Stage 1 follow-ups (lead answers Q1–Q5)

| Q | Done | Where |
|---|---|---|
| Q1: the pin write behind the switch | `run_scorer_meta_optimizer.sh` gets its own `--step2-config-mode off\|pin` (default off, validated, exit 2 otherwise); off writes the flat config exactly as C1 does and exits before any Stage 1 code | `:31-35`, `:51-54`, `:74-77`; collector argv 10 and the off branch |
| Q1 test | **K-STEP2-OFF-FILES:** off run: 43 files, no pin, no "Pin:" line; pin run: the same 43 plus `optimal_scorer_config.pin.json`; the config format is identical. **K-STEP2-MODE-BAD:** `on` → exit 2, nothing preloaded. **MS11–MS13** killed. C1 suite 17/17 cases, 13/13 mutants | `tests/test_step2_launcher_c1.py`; log `data/step2_wiring/q1_c1.log` |
| Q1 side note | One stdout line differs from C1 in both modes: the success line now reports the accepted count. It was "All N trials collected" even after an accepted shortfall, a wording fix from Stage 1. It is not a written file | collector |
| Q3 | `TODO(step2-wiring #6)` at the NPZ check in `load_pinned`: histories recorded, not bound; why; when to revisit | `utils/step2_config.py` `load_pinned` |
| Q4 | TODO #4 kept | `meta_prediction_optimizer_anti_overfit.py:1518` |
| Q5 | **Frozen review bundle:** `data/step2_wiring/review_bundle_c1_c2_stage1/` (14 files, the Stage 1 registry drafts, `diff_vs_41ad509.patch`, `SHA256SUMS`). The Beta draft is refreshed to point at it: the stale banner is removed, hashes come from the bundle, a Stage 1 section and questions 12–15 are added, and it is marked "DRAFT. NOT SENT. The lead asks the owner first" | `docs/exchange/to_beta/X-STEP2-REPAIR_R1_ALPHA_REVIEW_REQUEST_c1_c2.md` |

## 2. Design: what the contract is and where it is checked

**The contract** (`utils/feature_contract.py`, new):

```
{schema_version: "feature_contract/1",
 extracted_names: [row feature keys, in the order rows carry them],
 settings: {residue_mods, max_offset, temporal_window_size, temporal_num_windows,
            min_confidence_threshold, inactive_in_step3: ["max_offset"]},
 contract_hash: sha256(canonical {extracted_names, settings})}
```

- **Model inputs are derived, never stored twice:** `sorted(extracted_names − exclude)`, which is Step 5's own rule. The exclude list comes from the consumer that applies it: Step 5's call site, and the sidecar's `feature_schema.excluded_features` in Step 6.
- **The settings are read from the scorer instance** (`SurvivorScorer` attributes `:107-111`), not restated.

| Step | Today (off) | `strict` | Anchor |
|---|---|---|---|
| 3 worker | label exception → `holdout_quality 0.0`; no holdout → `0.0`; fallback merges 6 metadata fields | label exception → `null` + `metadata.holdout_quality_reason`, and the chunk fails (exit 1, no output); no holdout → `null` + `no_holdout_history`; fallback merges `survivor_scorer.BATCH_METADATA_FIELDS` (18); every row gets `metadata.feature_settings`; the chunk must pass `check_rows` before it is written | `full_scoring_worker.py:343-353` (`_no_label`), `:463-469`, `:514-519`, `:576`, `:691`, `:706-719` |
| 3 generator | — | each job ends with `--feature-contract-mode strict` | `generate_step3_scoring_jobs.py:269`, `:346`, `:427` |
| 3 launcher | `< 46` floor only | `--feature-contract-mode` (default off, validated); passes it to the generator; Phase 6c `check-scored` writes `survivors_with_scores.contract.json` or exits 1. The `< 46` floor stays (TODO #9) | `run_step3_full_scoring.sh:86`, `:137`, `:163`, `:545-561` |
| 5 | names from the first row, `features.get(fn, 0.0)`, missing target → 0.0, study keyed by the names-only hash | before any fitting or child launch: `load_contract` + `check_rows(..., require_target='holdout_quality')` → exit 1; children get the switch; `_load_data` requires loader names == contract model inputs and records `data_context['feature_contract']`; study keyed `fc<hash8>`. The loader itself is unchanged: after the exact check, its zero-fill can never fire | `meta_prediction_optimizer_anti_overfit.py:3146-3150`, `:3168-3183`, `:3210-3212`, `:245-247`, `:3277`, `:1525-1533`, `:1768` |
| 6 | `features.get(name, 0.0)`; scaler width mismatch → warning, normalisation skipped | `check_sidecar` (contract present, verified, model names == contract model inputs); `require_vector` (missing name → `FeatureContractError` naming seed and feature); scaler mismatch → error. Set by a CLI flag on the generator instance, not a `PredictionConfig` field, so `to_dict()` output is unchanged when off | `prediction_generator.py:778-782`, `:802-808`, `:831-834`, `:1003`, `:1081` |
| scorer | the batch merge list was inline | `BATCH_METADATA_FIELDS`: the same 18 values in the same order, read by the batch loop | `survivor_scorer.py:83-93`, `:786` |

**Why sidecar files and per-row stamps rather than a block inside the artifacts:** `survivors_with_scores.json` and the chunk outputs are JSON lists that Steps 5 and 6 read as lists. Adding a top-level key would change their format for every reader, including in off mode.

## 3. Tests

### 3.1 `tests/test_step2_wiring_stage2.py` (new, sha256 `e06af9f4…6860`)

**Command:** `taskset -c 6,7 nice -n 15 python3 -B -u tests/test_step2_wiring_stage2.py`. Log: `data/step2_wiring/test_stage2.log`.

**Guards:**
- torch and cupy are blocked.
- The Step 3 worker and Step 6 run in-process with stub `survivor_scorer` modules. The worker stub carries the scorer's settings attributes and a batch path that merges the batch field set, as the real one does.
- No model is fitted.

```
[PASS] G2-WORKER-OFF: byte-identical to BASE: ['batch', 'fallback', 'noholdout']
[PASS] G2-GEN-OFF: byte-identical: default 4 files; explicit 4 files
[PASS] G2-STEP5-OFF: 4 child argv identical; data_context identical; default off
[PASS] G2-STEP6-OFF: identical to BASE: ['missing_feature', 'scaler_width']
[PASS] G2-HOIST: 18 fields, same order as BASE; batch loop reads the constant
[PASS] G2-SHELL3-OFF: only the Stage 1 line replaced; default off; Phase 6c guarded
[PASS] G2-CONTRACT: hash moves with settings at fixed names; model inputs = Step 5's (6)
[PASS] G2-CHECK-ROWS: good 12 rows pass; refused ['missing', 'extra', 'renamed', 'non_finite', 'settings', 'error_row', 'no_settings', 'null_target', 'against_other', 'no_rows']
[PASS] G2-WORKER-STRICT: 15 rows stamped with the scorer's settings; chunk passes; otherwise equal to off
[PASS] G2-FALLBACK: strict fallback = batch on 13 metadata fields; off fallback keeps six (e.g. intersection_count 0.0)
[PASS] G2-LABEL: off: 0.0 as BASE; strict: rc 1, nothing written; no holdout: null + no_holdout_history
[PASS] G2-AGG: good rows write a valid contract; mixed rows rc 3, no contract
[PASS] G2-GEN-STRICT: 3 jobs end with --feature-contract-mode strict; all else as off
[PASS] G2-STEP5-STRICT: good reaches optimizer; renamed rc 1; null_target rc 1; no_contract rc 1; 4 children carry it; data_context + feature_contract only; mismatch raises
[PASS] G2-STEP6-STRICT: complete rows = off; missing_feature; no_contract; names_differ; scaler_width
15/15 gates PASS; 19/19 mutants KILLED; GPU modules loaded: none; wall 6.1s; peak RSS self 145172 KiB
```

**Mutants X1–X19:**

| Group | Mutants |
|---|---|
| Contract module | the hash ignores settings (X1); the row check ignores names (X2), settings (X3) or non-finite values (X4) |
| Worker | strict fallback keeps six fields (X5); strict fabricates 0.0 (X6); strict ignores label errors (X7); no settings stamp (X8); default flipped (X9) |
| Generator | passes strict when off (X10) |
| Step 5 | skips the rows check (X11); children lose the switch (X12); records no contract (X13) |
| Step 6 | strict zero-fills (X14); skips the sidecar check (X15); accepts a bad scaler (X16); **the off path changed** (X17) |
| Scorer and Step 3 shell | hoisted list reordered (X18); shell default flipped (X19) |

**Two fixes to the test during the work:**
- **X17 first survived.** G2-STEP6-OFF used a pool of 5 of 8 rows, so the incomplete row never reached the output. The gate now pools every row, and X17 is killed.
- **X13 first died on a bare `KeyError`.** It now dies on the explicit assertion.

**Measured** (`/usr/bin/time -v`): 7.1 s wall, peak RSS 146,172 KB, cores 6–7, one process (the contract CLI case adds one short subprocess). It is not multi-core.

### 3.2 Regressions (sequential, same pinning)

| Suite | Result | Log |
|---|---|---|
| `test_step2_wiring_stage1.py` | 16/16 gates, 17/17 mutants | `data/step2_wiring/s2_regress_test_step2_wiring_stage1.log` |
| `test_step2_launcher_c1.py` | 17/17 cases, 13/13 mutants | `…_test_step2_launcher_c1.log` |
| `test_step2_worker_c2.py` | 10/10 gates, 10/10 mutants | `…_test_step2_worker_c2.log` |
| `test_prng_encoding.py` | 8/8 gates | `…_test_prng_encoding.log` |
| `tests/phase6/wall_ab_gate.py` | **NOT RUN** (needs the GPU) | — |

## 4. Draft diffs for hand-landed files (not applied)

`docs/drafts/step2_repair_v1/step2_wiring_stage1_2_drafts/`, built by `DRAFT_STAGE=2 python3 -B data/step2_wiring/build_registry_drafts.py` (log `data/step2_wiring/build_registry_drafts_stage1_2.log`). Patched copies are in `data/step2_wiring/draft_build_stage1_2/`, with `SHA256SUMS`.

**This set includes Stage 1's entries and supersedes `step2_wiring_stage1_drafts/`,** which stays frozen with the review bundle. Rebuilding it reproduced its checksums exactly.

| Draft | Change | Validated |
|---|---|---|
| `agents__registry__parameter_registry.py.patch` (63 lines) | `step2_config_mode` (Step 3, Step 5) and `feature_contract_mode` CHOICE `["off","strict"]`, default off (Step 3 `"full_scoring.py"`, Step 5, Step 6 `"prediction_generator.py"`) | the patched copy imports; each spec accepts its values and rejects `on` |
| `agent_manifests__full_scoring.json.patch` (42) | `default_params` and `parameter_bounds` for both switches | `AgentManifest` validates; only those two keys changed |
| `agent_manifests__reinforcement.json.patch` (42) | same, for Step 5 | same |
| `agent_manifests__prediction.json.patch` (30) | `feature_contract_mode` only; inserted textually, because this file is 4-space JSON and re-serialising it gave a 410-line diff | same |

## 5. TODO register

| # | Shortcut / deferral | Anchor | Revisit when |
|---|---|---|---|
| 1 | `max_offset` carried, inactive in Step 3 | `utils/feature_contract.py` `INACTIVE_IN_STEP3`; `utils/step2_config.py:50` | Ch4 B2 alignment rule |
| 2 | Step 2 settings recorded, not applied | `full_scoring_worker.py` (Stage 1 block) | Stage 3 |
| 3 | Phases 6b and 6c run after `survivors_with_scores.json` is written | `run_step3_full_scoring.sh` Phase 6b, 6c | move into the aggregation |
| 4 | Step 2 digest not in Step 5's WATCHER fingerprint (kept, lead Q4) | `meta_prediction_optimizer_anti_overfit.py:1518` | Stage 4 |
| 6 | Pin binds the NPZ only; histories recorded (lead Q3) | `utils/step2_config.py` `load_pinned` | Step 2 reads histories, or owner rule |
| 7 | Constant-skip fixture rows are synthetic | Stage 1 test `fixture_npz` | a full search yields one |
| 9 | `< 46` floor kept beside the exact check | `run_step3_full_scoring.sh` Phase 6c comment | P0-A lands (Ch4 B7) |
| 10 | Under strict, Step 6's integer intersection path is refused (re-extracted rows lack `global_*`/metadata) | `prediction_generator.py:803-806` | W2 (Q1) |
| 11 | Step 5's strict study key is checked by reading; Optuna was not run | `meta_prediction_optimizer_anti_overfit.py:1765-1768` | first strict Step 5 run (Q3) |
| 12 | Label recipe and inputs (W1) not built; the label is computed as today in both modes | `holdout_quality.py:61-125` | owner W1 |
| 13 | P0-A items 3 (duplicate static lists) and 5 (classify fields) not done | system map `:249-250` | P0-A proper (brief W4) |

## 6. Landing order

1. **New modules with their first importers:** `utils/step2_input_check.py`, `utils/step2_config.py`, `utils/feature_contract.py`.
2. **`survivor_scorer.py`,** the hoist (no behaviour change; G2-HOIST), before or with the worker.
3. **The code, all defaults off, in one landing:**
   - `run_scorer_meta_optimizer.sh`, `generate_step3_scoring_jobs.py`, `full_scoring_worker.py`, `run_step3_full_scoring.sh`;
   - `meta_prediction_optimizer_anti_overfit.py`, `prediction_generator.py`;
   - the tests.
   - **Beta before commit:** the worker and the launch paths (CLAUDE.md "Beta reviews").
4. **Only then the hand-landed drafts** (registry and three manifests) from `step2_wiring_stage1_2_drafts/`. Once a manifest names a switch, WATCHER passes `--<switch> off`, and Steps 5 and 6 reject unknown arguments.
5. **Flipping a default** is the owner's decision. The order is Step 3 → Step 5 → Step 6, because each strict consumer needs the strict producer's stamps and contract file. `step2_config_mode` and `feature_contract_mode` are independent.

**Landing conflicts to expect:**
- **Textual only:** other worktrees (ch14-diag, ch14-learn, e2e-grader's switch-check draft) edit the same argparse regions in Step 5 and the Step 3 worker, and the same registry blocks.
- **The thin-path harnesses** (e2e-map H3, H6) pass neither switch, so they run as off.

## 7. What this does not prove

- **No hit rate,** no pool on real data, no Step 6 ranking change.
- **Nothing ran on run H** or through WATCHER.
  - The Step 3 launcher was checked statically (its preload writes `/dev/shm`).
  - The worker and Step 6 ran against stub scorers, so real `SurvivorScorer` feature values were not exercised.
  - Step 5 fitted nothing, and its study key was checked by reading only.
- **The real fallback path** (a batch exception on real hardware) was emulated by a stub that raises.

## 8. Files (uncommitted, above WIP `8b18486`)

| File | State | sha256 |
|---|---|---|
| `utils/feature_contract.py` | new | `23d98c6db9dc5b3d9cb3add6ee0a07f0789a7da15961f253ac0be473689d557a` |
| `survivor_scorer.py` | modified (hoist) | `b1d945611373a275beb8023bb452619a0f8d835f0100033d89c76a6c5d05374d` |
| `full_scoring_worker.py` | modified (Stage 1 + 2) | `01a70091d6fdaf77403666f1d6a00f5ece5dae9ad5a0dd34baf31457b75da6b5` |
| `generate_step3_scoring_jobs.py` | modified (Stage 1 + 2) | `9ab48590881a8eb9dafc6c80584d359fe29bcbcf1482bc716abf1c49e3551eb3` |
| `meta_prediction_optimizer_anti_overfit.py` | modified (Stage 1 + 2) | `af6ab76dc358a012ef79cf1fbaa84a67453392c744b17dcc855e60de06cff847` |
| `prediction_generator.py` | modified (Stage 2) | `6936659619bfb4571c1dddad8a4ba31d4d7fbe68092394e29e606c591d8b5698` |
| `run_step3_full_scoring.sh` | modified (Stage 1 + 2) | `4ae6f7c2547df3996fbfdfd4420557bc8e63a14fa7de5dba25425301dfa1c7aa` |
| `run_scorer_meta_optimizer.sh` | modified (C1 + Stage 1, Q1) | `d08e74309aadd33c9fb69283c22dfaf182b3fa9b826c00290d407a2069a38bf6` |
| `utils/step2_config.py` | modified (Q3 TODO) | `429b72504e31117c0b3482004e6142a454576db526d34d07809957fa121a3fc9` |
| `tests/test_step2_wiring_stage2.py` | new | `e06af9f4176310ac407cf7ab247d66b15f7d6ffe54a37643bcf2fb072d276860` |
| `tests/test_step2_launcher_c1.py` | modified (Q1 cases) | `eac872454f8629985ddfb42fc1a90324d3cc4908457eab74171428d164bc71f3` |
| `tests/test_step2_wiring_stage1.py` | modified (producer runs pin) | `367da187bba7629deab269c6544bd60e2343711f4056e2e8d67f8f1030449fbe` |
| `docs/drafts/step2_repair_v1/step2_wiring_stage1_2_drafts/*` | new, drafts | its `SHA256SUMS` |
| `docs/exchange/to_beta/X-STEP2-REPAIR_R1_…c1_c2.md` | refreshed, not sent | — |

**Diff sizes against `41ad509` (added/removed):**

| File | Added / removed |
|---|---|
| `full_scoring_worker.py` | 72/12 |
| `generate_step3_scoring_jobs.py` | 44/2 |
| `meta_prediction_optimizer_anti_overfit.py` | 88/0 |
| `prediction_generator.py` | 21/1 |
| `run_step3_full_scoring.sh` | 70/1 |
| `survivor_scorer.py` | 13/6 |

**Gate 22** will trip on the new untracked `.py` files (`utils/feature_contract.py`, `tests/test_step2_wiring_stage2.py`, and the Stage 1 ones) until they are landed.
