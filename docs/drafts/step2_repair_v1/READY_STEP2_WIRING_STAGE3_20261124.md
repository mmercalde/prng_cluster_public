# READY: Step 2 settings wiring, Stage 3, the settings applied when the switch says so (2026-11-24)

## Plain summary

1. **Null first.** With the new switch `step2_apply_mode` off, which is the default everywhere, nothing changes. Tested byte-identical:
   - **Against `41ad509`, with every switch off:**
     - the Step 3 worker (batch, fallback, no holdout) and the generator;
     - Step 5's child commands, its Optuna refit call, `optuna_info`, `data_context` and its single-shot NN call;
     - Step 6's pool.
   - **Against the frozen Stage 2 copies, with pin + strict on and apply off:** the same worker, generator, Step 5 child commands and the Step 3 shell's argv.

   Nothing was run on run H, on a rig or on the card. No pool, no hit rate.
2. **Which of the 11 settings change what when applied.** Measured on the real `SurvivorScorer` (CPU torch, fixture seeds) by changing one setting at a time; the batch and sequential paths agree.

   | Setting | Step 3 feature values | Step 5 training |
   |---|---|---|
   | `residue_mod_1`, `_2`, `_3` | **yes:** each renames and recomputes its 3 features (`residue_{m}_match_rate`, `_coherence`, `_kl_divergence`) | only through those features |
   | `temporal_window_size`, `temporal_num_windows` | **yes:** the `temporal_stability_*` values move; no name changes | only through those features |
   | `min_confidence_threshold` | **yes:** `confidence` only | only through it |
   | `max_offset` | **no:** inactive, `best_offset` is a constant 0 (TODO #1) | no |
   | `hidden_layers`, `dropout`, `learning_rate` | no | **yes, `neural_net` only:** the Step 2 candidate's architecture and optimiser |
   | `batch_size` | no | **only on the trainer's mini-batch path.** Under `auto`, data below 200 MB trains full-batch and `batch_size` has no effect |

   No setting changes the label: it stays exactly today's (below). Tree models (catboost, the WATCHER default; xgboost; lightgbm) are untouched by the NN settings.
3. **What `apply` does.** It needs `step2_config_mode pin` and `feature_contract_mode strict`, and every step refuses before doing any work without them.
   - **Step 3:** the training scorer is built with the 7 delivered settings. A second, default-settings scorer computes the label (`holdout_quality`, `holdout_features`), so the label is byte-identical to apply off. Rows record `applied: true` and `label_scorer: "default"`, and Phase 6b requires `applied: true` on every row.
   - **Step 5, `neural_net`:**
     - The 4 NN settings become one declared starting candidate, which is Beta's preferred option. It is scored by the same objective on the same folds, outside the study, so a resumed study never holds it twice.
     - The final refit trains whichever won. If a native trial won, its config is rebuilt through `_sample_hyperparameters(FixedTrial(...))`. That repairs Chapter 6 B3 under apply only.
     - Single-shot NN trains on the candidate.
     - The result is recorded in `data_context.step2_apply`.
   - **Step 5, other models:** a single tree-model run records `applied: false` with the reason.
4. **Two new guards for artifacts only Stage 3 can make.** Both are silent on today's data, as tested.
   - **Step 5, outside strict:** refuses rows marked `applied: true`.
   - **Step 6:** for integer survivors, whose features it rebuilds with a default scorer, refuses a model whose contract records other settings.
5. **The lead's Stage 2 answers are done:**
   - **Q3:** TODO #11 is kept. Strict now also guards its own study key (it raises if `fc<hash8>` is missing), and a new gate checks it: off is identical to BASE, strict carries the key.
   - **Q4:** a new frozen bundle `review_bundle_c1_c2_stage1_2/` holds C1 + C2 + Stage 1 + Stage 2, and the Beta draft is refreshed with questions 16–20. **Not sent.**
6. **Tests.**
   - **Stage 3:** 16 of 16 gates, 24 of 24 mutants; 35 s wall. Peak RSS was 192 MB in the test process and 547 MB in the largest torch child, which ran CPU-only with `CUDA_VISIBLE_DEVICES=""`.
   - **Two mutants were not killed by their credited assertion:** Y12 (by the designed `AttributeError`) and Stage 2's X20 (by the new guard). Details in §5.
   - **Regressions, all green:** Stage 2 (16/20), Stage 1 (16/17), C1 (17/13), C2 (10/10), `test_prng_encoding` (8/8).
7. **A fact for W1, measured, not acted on.** If the label used the applied scorer, `holdout_quality` would move for the 3 residue settings and for `temporal_num_windows` on this fixture. The largest change was 0.094, for `residue_mod_1`. The cause is that the S111 recipe reads `residue_8/125/1000_*` by name (`holdout_quality.py:101-111`). This is why the label scorer is kept at default settings, per your 12:15 answer.

## Questions (one line each)

- **Q1.** Stage 3 repairs Chapter 6 B3 (the refit trains the best trial's real architecture) only under `apply`; with apply off the refit is still the trainer default `[256, 128, 64]`, as at `41ad509` (shown by G3-REFIT-CKPT on a real checkpoint). Should B3 get its own switch so it can be fixed without applying Step 2's settings?
- **Q2.** A WATCHER retry's `--dropout` overrides the candidate's dropout inside the trainer (CLI precedence, `train_single_trial.py:525-533`); I record it (`cli_dropout_override`) but do not refuse. Record only, or refuse under apply?
- **Q3.** The candidate keeps the trainer's own defaults for keys Step 2 does not carry (`epochs` 100, `early_stopping_patience` 15, `train_single_trial.py:600-601`), and wins only if strictly higher. Are both rules right?
- **Q4.** Should Stage 3 go to Beta? I would add it to the same draft as a second bundle. The first bundle was frozen before Stage 3.

- **Author and scope:** agent 3, Team Alpha, worktree `/home/michael/tfm_worktrees/step2-repair`, branch `step2-repair` at WIP `8b18486`; comparison base `41ad509` (`git merge-base HEAD main`). Uncommitted.
- **Task:** `~/distributed_prng_analysis/logs/e2e_session/LEAD_ANSWERS_STEP2_STAGE2_20261124.txt` (lead, 12:15).
- **Rules followed:**
  - CPU only, `taskset -c 6,7 nice -n 15`, at most 2 processes (the suite plus one child), no card.
  - The two torch children set `CUDA_VISIBLE_DEVICES=""` and `HIP_VISIBLE_DEVICES=""`. The probe reported `device cpu`, and the trainer leaves an empty CVD as it is (`train_single_trial.py:93-94`).
  - Nothing ran on run H or a rig. The main tree is untouched (`git status` empty), and no Optuna study was written there (its `optuna_studies/` newest file is dated 2026-11-19).
- **Yardstick:** Stage 3 is the first stage that can change what Steps 3 and 5 produce, and only under `apply`. Whether that helps is unknown. Stage 4 measures it: baseline and applied variants on the same unseen draws at the same `k`, with hit counts, the paired difference and its uncertainty against `k/1000`.

## Prior record

**Searches and reads** (worktree at `8b18486`, base `41ad509`):

| # | Source | Read |
|---|---|---|
| P1 | `~/tfm_worktrees/pwc-offset/docs/drafts/step2_wiring_v1/BRIEF_STAGE1_STAGE2.md` §4 "Stage 3" (`--apply-step2-scorer-config`, `config_dict=delivered`, refit fix first, one declared starting candidate, batch size on the mini-batch path only; tests: candidate wins once and native once, reloaded checkpoint, no duplicate on resume) | in full |
| P2 | `pwc-offset/docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md` §3 (one starting candidate preferred; a bare enqueue is insufficient; reconstruct the winning trial's config; record dropout override and batch mode; keep NN settings out of trees), §4 item 3 | in full |
| P3 | `docs/CHAPTER_6_AUDIT.md` B3 `:195-207` (refit passes the flat study keys; host checkpoint is `[256, 128, 64]`); B4 (CatBoost keys) noted, not touched | read |
| P4 | `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:793`, `:1258` (B3 recorded in the chapter); `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:623` (`hidden_layers` categorical `128_64 / 256_128_64 / 512_256_128`) | read |
| P5 | `/bin/grep -lnE "apply-step2\|step2_apply\|best_trial\.params\|FixedTrial\|starting candidate\|512_256_128"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` | hits: Chapter 3 audit, Chapter 6 chapter and audit only; nothing in TODO, BACKLOG, LEADS, rulings or proposals |
| P6 | Live code: `survivor_scorer.py:102-123` (`config_dict`), `:382-420`, `:637-716` (where each setting is read); `holdout_quality.py:61-125`; `meta_prediction_optimizer_anti_overfit.py` Optuna path, objective, sampler, single-shot, `_run_nn_via_subprocess`, `_export_split_npz`; `train_single_trial.py:81-95`, `:450-601`, `:700-725`; `generate_scorer_jobs.py:44-71`; `agent_manifests/reinforcement.json` `default_params` | read |
| P7 | The lead's answers (12:15), including the W1 fact from `READY_WHY_BLOCK0_20261124.md` (ch14-learn): on walk-forward block 0, `holdout_quality` has rank correlation −0.002 with label-block hit counts | in full; the cited READY not re-read |
| P8 | The Stage 1 and Stage 2 prior records (`READY_STEP2_WIRING_20261124.md`, `READY_STEP2_WIRING_STAGE2_20261124.md`) | carried over |

**Labels:**

| Item | Label |
|---|---|
| Step 3 builds the scorer with the delivered settings, behind a default-off switch | **ALREADY RECORDED** (brief §4 Stage 3; owner O1 "wire them"; four-stage plan 19:28) |
| Step 5 candidate scored on the same folds, outside the study; refit of the winner | **ALREADY RECORDED** (brief §4; Beta R1 §3 preferred option) |
| B3 refit repair, under apply only | **ALREADY RECORDED** defect (Ch6 B3); fixing it only under the switch is **NEW** (the lead's off-is-byte-identical rule); Q1 |
| Label scorer kept at default settings under apply | **NEW** design choice made to obey "do not change the label" (lead 12:15). It does **not** decide W1: the recipe is untouched and the choice is a declared constant (`LABEL_SCORER`, TODO #12) |
| Step 5 applied-rows guard; Step 6 settings guard | **NEW**: they refuse only artifacts that Stage 3 alone can produce |
| Apply requires pin and strict | **NEW** (follows from Stage 2's purpose: applied moduli rename features) |
| Changes a ruling | **none.** The v4.3 objective is untouched. The label formula and weights are untouched. No search dimension is removed: the native NN search runs in full beside the candidate. No row is dropped (chunks identical, G3-GEN-APPLY). Constant-skip rows are untouched. |

**Not searched:** the ser8 archives, the private repository, project files outside the repository, the rig trees.

## 1. Lead answers to Stage 2 (12:15)

| Q | Done | Where |
|---|---|---|
| Q1 | left as is (TODO #10); W2 is the owner's | — |
| Q2 | kept: strict never trains on a made-up 0.0 | — |
| Q3 | TODO #11 kept and reworded. Under strict, a guard raises if the study name lacks `_fc<hash8>_`. New gate **G2-STUDY-KEY**: `_run_optuna_optimization` runs up to `create_study` with a fake optuna, nothing fitted. Off gives `step5_xgboost_abcdef0123_fedcba9876`, the same as BASE; strict gives `step5_xgboost_fc<hash8>_fedcba9876`. Mutant **X20** removes the fc override and is killed. The first strict Step 5 run confirms the name in its log ("Study:") and, on the NN checkpoint path, in its sidecar (`optuna.study_name`) | `meta_prediction_optimizer_anti_overfit.py:1782-1790`; `tests/test_step2_wiring_stage2.py` |
| Q4 | **New frozen bundle `data/step2_wiring/review_bundle_c1_c2_stage1_2/`:** 18 files, the Stage 1+2 drafts, `diff_vs_41ad509.patch`, `SHA256SUMS` (sha256 `1bed2435…41b9`). It was built by `data/step2_wiring/build_review_bundle.py` (`0b663d4c…62ff7aa`), which refuses to rebuild a bundle in place. The old bundle is kept unchanged. The Beta draft was updated: banner, review class, file table and hashes, a Stage 2 paragraph, two prior-record labels, and questions 16–20. It is still **DRAFT, NOT SENT** | `docs/exchange/to_beta/X-STEP2-REPAIR_R1_ALPHA_REVIEW_REQUEST_c1_c2.md` |
| W1 fact | recorded; label not changed (§2 table, §4) | — |

**Found while rebuilding the bundle (fact, now Beta Q20).**
- With `LD_LIBRARY_PATH` unset, `source ~/venvs/torch/bin/activate` fails under `set -u` with "unbound variable" at `activate:70`.
- The Step 2 launcher runs `set -euo pipefail` and then sources the venv, and so does `41ad509` (`:9`, `:166`). C1 did not cause it. A login shell sets the variable (`~/.bashrc:121`).
- The C1 suite now pins `LD_LIBRARY_PATH` in its launcher environment (`tests/test_step2_launcher_c1.py`, `run()`); before, it depended on how the suite was started.
- I did not change the launcher, because that is C1 scope and needs your decision.

## 2. Design

**The switch** (`utils/step2_apply.py`, new, `d334b089…b5f6`): `step2_apply_mode` = `off` (default) | `apply`. `check_requirements` refuses `apply` unless `step2_config_mode` is `pin` and `feature_contract_mode` is `strict`. Every step calls it before doing any work.

| Step | Off (today) | `apply` | Anchor |
|---|---|---|---|
| 3 worker | `scorer_class(prng_type, mod)` for features and label | `--step2-apply-mode apply` → checks → `scorer_config(delivery.settings)`; training scorer `config_dict=<7 settings>`; **label scorer** `scorer_class(prng_type, mod)` (defaults) for `holdout_features` / `holdout_quality` on the batch and fallback paths; rows `metadata.step2_config` = `row_record(..., applied=True)` adds `applied: true`, `label_scorer: "default"` | `full_scoring_worker.py:324`, `:356-367`, `:436`, `:500`, `:591`, `:606-616`, `:718`, `:730` |
| 3 generator | — | `--step2-apply-mode apply` → checks (exit 1, nothing written) → every job ends with `--step2-apply-mode apply` | `generate_step3_scoring_jobs.py:161`, `:272-273`, `:355`, `:382-390`, `:447` |
| 3 launcher | — | `--step2-apply-mode` (default off `:93`, parsed `:149`, validated `:178-185`: a bad value or apply without pin + strict exits 2); passes it to the generator (`:226-228`); Phase 6b adds `--expect-applied true` (`:559-565`) | `run_step3_full_scoring.sh` |
| rows check | `check_scored_rows(rows, digest)` | `expect_applied=True` also requires `applied: true`; CLI `--expect-applied true\|false` | `utils/step2_config.py:320-350`, `:384` |
| 5 main | — | guard (every mode but strict): `refuse_applied_rows` → exit 1 (`:3255-3266`). `--step2-apply-mode` (`:3219`): checks + `nn_candidate(pin.nn_settings())` → exit 1 (`:3268-3277`); children get the switch (`:248-249`); `optimizer._step2_candidate` (`:3376`); a single non-NN run records `step2_apply: {applied: false, reason}` (`:3377-3380`) | `meta_prediction_optimizer_anti_overfit.py` |
| 5 Optuna (NN) | `best_config = dict(best_trial.params)` (flat keys, Ch6 B3) | before `study.optimize`, the candidate is scored by `_optuna_objective(Candidate(cfg))`: same KFold (`random_state=42`), same GPU lease and paths. The objective takes the candidate's config instead of sampling (`:2093-2099`). After: `choose(candidate, best)` (strictly higher wins); refit = candidate, or `refit_config(_sample_hyperparameters, best.params)` = `FixedTrial` rebuild; `data_context.step2_apply` = {candidate, both CV R², winner, refit config, batch-size note, `cli_dropout_override`} | `:1845-1856`, `:1873-1892` |
| 5 single shot (NN) | `_run_nn_via_subprocess(X…)`, trainer defaults | `hyperparameters=candidate`; recorded | `:2829-2842` |
| 5 in-process comparison | — | refuses apply (`Step2ApplyError`; TODO #14). WATCHER's `--compare-models` path uses per-model children, not this | `:1628-1635` |
| 6 | `features.get(name, 0.0)` / default scorer | guard (every mode): if the sidecar has a contract **and** any survivor is an integer, `check_sidecar_settings(meta, scorer_settings(self.scorer))` refuses a contract built with other settings. Sidecars without a contract skip the block entirely | `prediction_generator.py:783-792` |

**Candidate rules** (declared in `utils/step2_apply.py`):
- `NN_CANDIDATE_KEYS` = `hidden_layers, dropout, learning_rate, batch_size`, exactly; any other set is refused.
- `'512_256_128'` decodes to `[512, 256, 128]`.
- Keys Step 2 does not carry are left out, so the trainer's defaults apply (Q3).
- `CANDIDATE_TRIAL_NUMBER = -2`, because −1 is the final model's file tag.
- `CANDIDATE_WINS_ON_TIE = False`, and a NaN candidate loses.
- `Candidate` has no `suggest_*` methods, so nothing can sample from it.

## 3. Tests

`tests/test_step2_wiring_stage3.py` (new, `f7e3e76b…1c64`). Run it with the venv active; the two torch gates fail with a clear message otherwise. Log: `data/step2_wiring/logs/s3_final_test_step2_wiring_stage3.log`.

| Gate | What it shows |
|---|---|
| G3-WORKER-OFF | no flags: output = BASE (batch, fallback, no holdout); pin + strict with apply off = S2 (batch, fallback); no `config_dict` ever passed |
| G3-GEN-OFF | off = BASE (4 files); pin + strict with apply off = S2 (run in the same tree: the pin records absolute paths) |
| G3-STEP5-OFF | child argv = BASE, and = S2 under pin + strict. `main()`: no candidate. **Real Optuna** (sqlite in the case dir, fold trainer stubbed): refit call, `optuna_info` and `data_context` = BASE's, and the refit config is the flat study params (B3 unchanged when off). Single-shot call = BASE's |
| G3-STEP6-OFF | pool on 10 integer survivors, sidecar without a contract, = BASE |
| G3-SHELL3 | the launcher's real blocks run under bash with a fake python. Phase 6b argv and the generator command with apply off = S2's; apply adds exactly `--expect-applied true` / `--step2-apply-mode apply`; apply without pin or strict, or a bad value, exits 2 |
| G3-REQUIRE | the requirement matrix; worker exit 1 with no output, generator exit 1 with nothing written, for no strict and for no pin |
| G3-CANDIDATE | decode; 10 bad inputs refused; tie and NaN go to the native trial |
| G3-GEN-APPLY | every job ends with the switch; the rest of each job and every chunk is unchanged |
| G3-WORKER-APPLY | training `config_dict` = the 7 settings; a second scorer has none; for all 15 rows `holdout_quality` and `holdout_features` equal apply off; features renamed to `residue_13/97/911`; `applied: true`, `label_scorer: default`; `feature_settings` = the applied settings; the chunk passes the contract |
| G3-ROWS | `expect_applied` both ways and on a mixed file; CLI rc 0 / 3 |
| G3-STEP5-MAIN | no strict (with applied-false rows, so the applied-rows guard cannot be what refuses) and no pin: exit 1 before the optimizer; a valid pin with NN settings the candidate cannot take: exit 1; good: the optimizer gets `[512, 256, 128]…`; 4 children carry apply once each; a single xgboost run records `applied: false`; apply off records nothing |
| G3-STEP5-GUARD | applied rows exit 1 outside strict (off, pin); accepted under strict; today's rows pass |
| G3-STEP5-OPTUNA | real Optuna, stubbed folds. The candidate is scored on the same 3 folds as trial 0, by validation-index hash. It never enters the study: 3 trials, and 6 after a resume, which scores it again. Candidate wins: the refit is the candidate. It loses: the refit is the list-form config the best trial was scored with (`hidden_layers [247, 190, 127]`, with `early_stopping_patience`, no `n_layers`). Single shot uses the candidate. A tree model sees no candidate |
| G3-STEP6-GUARD | an applied-settings contract with integer survivors is refused in off and strict; a default-settings contract and dict survivors pass |
| G3-EFFECTS | **real `SurvivorScorer` on CPU torch, one subprocess.** 12 fixture seeds, 400-draw train history, 60-draw holdout; each setting changed alone to the Stage 1 fixture value. The result is the §2 / summary table, on both paths, plus: an all-default `config_dict` gives features identical to none. Short history (20 draws, window 100): the batch path fills `temporal_stability_*` with zeros, while the sequential path drops them, which the strict contract then refuses; this holds at default settings too. Output: `data/step2_wiring/stage3_effects.json` (`8033eef0…e7e6`), peak RSS 433 MB |
| G3-REFIT-CKPT | **The real `train_single_trial.py` on CPU,** through the production `_run_nn_via_subprocess`, on a 48-row split. The repaired refit config gives a checkpoint with `hidden_layers [64, 40]` and first weight `[64, 6]`. The flat params (off, B3) give a checkpoint at the trainer default `[256, 128, 64]`. The checkpoint was read back with `torch.load` in a second CPU child |

**Mutants Y1–Y24: 24 of 24 killed.**
- **Y12 (the objective samples instead of using the candidate):** killed by `AttributeError: 'Candidate' object has no attribute 'suggest_int'`, the designed fail-closed behaviour, not by a gate assertion.
- **Stage 2's X20:** killed by the new study-key guard raising.
- **Every other mutant:** killed by its credited assertion. Y4 and Y14 were first hidden by a crash or by another guard, so the cases were reordered or given their own rows until each was caught by its requirement check.

**Not run:**
- `tests/phase6/wall_ab_gate.py` (needs the GPU);
- a real Step 3 run;
- the persistent-worker or vmap batch path with the candidate;
- a full Step 5 run;
- any pool.

## 4. Limits (facts, no verdict)

- **The label is today's under apply by construction, not by decision.** If the owner chooses W1 option (b), `LABEL_SCORER` and the recipe change together, as a versioned target (TODO #12). On this fixture an applied-scorer label would have moved by up to 0.094; the label recipe would silently read 0.0 for the renamed residue terms.
- **Static residue-name lists off this path** would mis-handle applied names if used with applied rows: `feature_importance.py:97-99`, `feature_drift_tracker.py:199-201`, `validate_prediction_system.py:66-68`, `meta_prediction_optimizer.py:130-132`. None is on the Step 3→5→6 code path read here. This is P0-A item 3 (TODO #13).
- **`global_*` features** come from the history (`GlobalStateTracker`), not from scorer settings. They keep their names (`residue_8/125/1000_entropy`) and do not move under apply.
- **Step 6** has a guard for integer survivors only. Its other extraction function, `extract_features_batch`, has no caller found and no guard (TODO #15). A strict Step 6 pool still needs W2.
- **The candidate takes one extra objective evaluation, K folds, per Step 5 NN run,** repeated on resume. It is not counted against `--trials`.
- **CatBoost's key mismatch (Ch6 B4) is not touched.**

## 5. TODO register (changes since Stage 2)

| # | Shortcut / deferral | Anchor | Revisit when |
|---|---|---|---|
| 2 | **closed**: Stage 3 applies the settings | — | — |
| 11 | strict study key: guarded and gated, Optuna not run under strict | `meta_prediction_optimizer_anti_overfit.py:1782-1790` | first strict Step 5 run |
| 12 | label scorer fixed at default settings under apply | `utils/step2_apply.py:54-57`, `full_scoring_worker.py:361-363` | owner W1 |
| 13 | static residue lists off this path (P0-A item 3) | §4 | P0-A proper |
| 14 | in-process comparison path refuses apply | `meta_prediction_optimizer_anti_overfit.py:1631` | if that path is ever used |
| 15 | `extract_features_batch` has no settings guard (no caller found) | `prediction_generator.py:787` | if a caller appears |
| 1, 3, 4, 6, 7, 9, 10 | unchanged from Stage 2 | Stage 2 READY §5 | — |

## 6. Drafts for hand-landed files and landing order

- **Drafts (not applied):** `docs/drafts/step2_repair_v1/step2_wiring_stage1_2_3_drafts/` (`SHA256SUMS` `ef8756d3…c0ec`), built by `DRAFT_STAGE=3 python3 -B data/step2_wiring/build_registry_drafts.py`. It covers all three switches and supersedes the Stage 1+2 set:
  - registry: 79 lines; `full_scoring.json`: 54; `reinforcement.json`: 54; `prediction.json`: 30.
  - Step 6 gets no new switch, because its guard is always on.
  - Each patched copy validates with the repo's own models: the registry `ParameterSpec`, and `AgentManifest`.
  - Only `default_params` and `parameter_bounds` change.
  - Rebuilding the Stage 1+2 set left it byte-identical to its `SHA256SUMS`.
- **Stage 3 diff against the frozen bundle:** `data/step2_wiring/stage3_diff_vs_bundle_c1_c2_stage1_2.patch` (1,798 lines, `c2495644…f195b`).
- **Landing order:**
  1. The new `utils/` modules, `step2_apply.py` included.
  2. The `survivor_scorer.py` hoist.
  3. The code, defaults off. Beta reviews before the commit, because this touches the worker and the launch paths.
  4. Only after the code: the manifest and registry drafts. Once a manifest names `step2_apply_mode`, WATCHER passes `--step2-apply-mode off`, and Step 5's argparse rejects unknown arguments.
  5. The owner flips the switches in this order: `step2_config_mode pin`, then `feature_contract_mode strict` (Step 3 → 5 → 6), then `step2_apply_mode apply` (Step 3, then Step 5).
  6. Stage 4 measures the result.

## 7. Files (sha256)

| File | Status | sha256 |
|---|---|---|
| `utils/step2_apply.py` | new (Stage 3) | `d334b089562aa319af46f52dee9996d6fe8553ee3a3b7e47e25007a70856b5f6` |
| `utils/step2_config.py` | modified (`row_record(applied=)`, `check_scored_rows(expect_applied=)`, CLI) | `280839442f0e7f71133ccca25ae506f0a98d61dd1843bccf2f1b2384ce79598d` |
| `full_scoring_worker.py` | modified | `b24bf0c819753e09990b5dff89279c45cd9f35a415133562c62d90c869e629c2` |
| `generate_step3_scoring_jobs.py` | modified | `fe10358b42fc771c61148b8b31581a4b6ee4ce771f3f1f59f3768249cae60c06` |
| `run_step3_full_scoring.sh` | modified | `17b2e421cd1e15be62c6dce7d1664cfac5cc7f7aa94e746ba2c295052a9867a1` |
| `meta_prediction_optimizer_anti_overfit.py` | modified (Stage 3, Q3 guard) | `72738507018d3cc569231da310267a752bebecc724127dc64e9a6a8625e03460` |
| `prediction_generator.py` | modified (Stage 3 guard) | `cb01bfffb99b51dd5effb3902ffd57ff25bec80683bcb5e66b47ec64030d3276` |
| `utils/feature_contract.py` | unchanged since Stage 2 | `23d98c6db9dc5b3d9cb3add6ee0a07f0789a7da15961f253ac0be473689d557a` |
| `tests/test_step2_wiring_stage3.py` | new | `f7e3e76b3aac41a913a42b750ad3ba1d0aa72dd0f8695bb3f5689c2bc4351c64` |
| `tests/test_step2_wiring_stage2.py` | G2-STUDY-KEY, X20 | `670028c20bb9ab569c3f61e089df2c977debc8f9d7a42af2304dd79a146baf8c` |
| `tests/test_step2_wiring_stage1.py` | W6 re-anchored to the new `check_scored_rows` line (same mutation) | `e0f5fca8381ffe8d9b03df482fb964800b67d7b27ba09c0b9ece62abcfdcb24d` |
| `tests/test_step2_launcher_c1.py` | `LD_LIBRARY_PATH` pinned in the launcher env | `1c91f49b612f494295414af8004d53a6086261f5c637e2d01ca18a64e8cce4f5` |
| `data/step2_wiring/build_registry_drafts.py` | `DRAFT_STAGE=3` | `173952be7018f9b714bf75fc9c609b07ebcdeb0c7cc3f9cfe51bacc709455cc2` |
| `data/step2_wiring/build_review_bundle.py` | new | `0b663d4c1082137e5d32acca6e92aca90ed460e1325955d03e062b6b862ff7aa` |

**Note on the frozen bundle.** Its copy of `meta_prediction_optimizer_anti_overfit.py`, the Stage 2 state, words the TODO #11 comment as "sidecar (optuna_info.study_name)". The live file corrects this to "on the NN checkpoint path, its sidecar (optuna.study_name)": the tree-model sidecar has no `optuna` block. It is a comment-only difference.
