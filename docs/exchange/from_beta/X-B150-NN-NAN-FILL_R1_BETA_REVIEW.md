# X-B150-NN-NAN-FILL R1 — Team Beta review before commit

2026-12-21 · B149 and B150 · Base in both checkouts `8bb2939029db4b02303ada9cae48ebc06a14458a`. I reviewed the uncommitted package in `/home/michael/tfm_worktrees/b150-beta-r1-20261221`. All 17 SHA-256 values in Alpha's request matched at first read and on recheck. Code references below are to that package unless marked BASE. **M** below means `meta_prediction_optimizer_anti_overfit.py`. **RF** means `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`.

## Prior record

I checked Alpha's searches with `rg -i` for B149, B150, zero fill, non-finite, NaN fill, median, indicators and scaler terms across the catalog, Beta rulings, proposals, chapters and audits, TODO, backlog, leads, exchange including LEDGER and DEFERRED, handoffs, CLAUDE.md and RF. I also searched for first-row schema rules, warning bounds, `test.holdout`, compare forwarding, study reuse and identity, the study marker, `as_written` and non-vacuity in those records and targeted drafts and rulings. I read the learning loop in `CLAUDE.md:43–69`.

**Finding 1 — ALREADY RECORDED governing material missing from the request.** Carry forward the following records.

- The R-22 study reuse rule is in `logs/e2e_session/OWNER_RULING_r22_r1_no_halt_20261207.txt:1`, `docs/TFM_SESSION_HANDOFF_20261207_ADDENDUM_19.md:8`, `docs/TODO_CONSOLIDATED.md:163,194` and `docs/exchange/from_beta/X-R22-FINALFIT_R2_BETA_REVIEW.md:62–66`, R3 `:56–60`. Earlier reviews covered effective fold count and dropout. Q9 applies that same test to fill.
- Compare forwarding is already a problem in `docs/CHAPTER_6_AUDIT.md:179–189` and `docs/TODO_CONSOLIDATED.md:369` (B119, folds). `docs/drafts/b136_round_20261213/PRIOR_RECORD_s335a.md:141–143` records the parent check. I found no prior measurement of the requested holdout rows entering the scaler.
- Historical replay has a separate evidence rule in `docs/exchange/from_beta/X-1B-STEP6-NN_R1_BETA_REVIEW.md:57–59` and `X-LL7-LL8_R1_BETA_REVIEW.md:54–60`. B149 F4 already has its own row, B190, at `docs/TODO_CONSOLIDATED.md:440`.

**ALREADY RECORDED.** B136, B147, B149 and B150 are at `docs/TODO_CONSOLIDATED.md:386,397,399–400`. I checked RF:902–904,3335–3337,3406–3412,3477–3481,3520,3654–3659,3779. Alpha disclosed the 20-cell preview, the two unscaled training paths and the selfplay scope. The schema question was open in `docs/drafts/b150_beta_r1_20261221/ATTACK_s496a.md:207–208`.

**NEW.** The measured consequences in Q2, Q4, Q5, Q7 and Q9. **CHANGES A RULING** would apply to treating a sample of locations as complete under RF:3335. I found no subsequent authorization for that change. I recommend keeping the owner's fill default.

**Not searched.** Real inputs, live state, private repositories, remote hosts and archives. No pipeline, worker or fleet was launched.

### Working trees at first read

Main, `git status --porcelain`

```text
?? docs/exchange/to_beta/X-B150-NN-NAN-FILL_R1_ALPHA_REVIEW_REQUEST_nan_fill.md
```

Review clone, `git status --porcelain`

```text
 M agents/registry/parameter_registry.py
 M agents/watcher_applied_types.py
 M meta_prediction_optimizer_anti_overfit.py
 M models/inference_bundle.py
 M prediction_generator.py
 M tests/test_b136_step5_all_families_failed.py
 M tests/test_ch14_diag_land_defaults.py
 M train_single_trial.py
 M utils/step2_config.py
?? docs/drafts/b149_b150_r0_20261220/
?? docs/drafts/b149_b150_r1_20261220/
?? docs/drafts/b149_b150_r2_20261220/
?? docs/drafts/b149_b150_r3_20261220/
?? docs/drafts/b150_beta_r1_20261221/
?? docs/drafts/b150_r3b_20261220/
?? tests/test_b149_attack_s472a.py
?? tests/test_b149_long_int_guard.py
?? tests/test_b150_nn_nan_fill.py
?? tests/test_b150_r2c_s481a.py
?? tests/test_b150_r3_attack_s496a.py
?? tests/test_b150_r3b_s499a.py
?? tests/test_b150_selfplay_nan_token_s492a.py
?? utils/nn_nan_fill.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Default | NO OBJECTION | — |
| Q2 · Leakage | OBJECTION | LIVE — A supported compare run requesting 30% holdout uses 20%, so requested holdout values change the final and CV scalers. |
| Q3 · Prediction | SUGGESTION | — |
| Q4 · Visibility | OBJECTION | LIVE — Ordinary one-window inputs can lose cell locations and both named final-fit warnings at a registered fold count. |
| Q5 · Read parity | OBJECTION | THEORETICAL — The demonstrated split needs a first row without features, which current Step 3 validation rejects. |
| Q6 · Regular files | NO OBJECTION | — |
| Q7 · Gates | SUGGESTION | — |
| Q8 · Selfplay | NO OBJECTION | — |
| Q9 · Other hold | OBJECTION | LIVE — Switching fill off can leave an earlier fill-on trial as Optuna's winner even when every new trial failed. |

**My review position is to hold for Q2, Q4 and Q9.** The train-fold mean itself is sound on the rows supplied to it. Michael decides the disposition.

## Q1 · Keep train-fold mean on

Use the mean of finite training values and zero after scaling. This keeps the NN input width fixed and gives a defined result even when a whole training column is unavailable. A column with no finite training value is suppressed in every split. A median can be preferable for skewed observed values, but a median fill with the current mean/std scaling needs its own saved scaled value. It cannot help when the entire column is missing. Raw zero can mean a measured zero spread. Dropping rows or refusing the family loses coverage. Leave indicators for their own experiment. See `utils/nn_nan_fill.py:37–74,102–120`, `train_single_trial.py:573–579,840–846`, `agents/registry/parameter_registry.py:444–467`, `agents/watcher_applied_types.py:129–130` and M:4799–4808.

Settle mean versus median by paired chronological walk-forward on back draws unseen by each search and fit. Keep the same cutoffs, search budget, split seeds and pool size, with independent study histories. Compare paired hit differences and each arm's hit rate above `k/1000` with uncertainty by time block. Preserve failed forecasts in coverage and report results for all scheduled draws and the subset affected by missingness. Separate partial from wholly missing columns. No direction of hit-rate change is established by the fit scores.

## Q2 · Compare loses the requested test fraction

**Verified on the effective split.** M:2482–2510 separates test rows before CV. M:3261,3326–3337,2808–2819,4220–4230 and 3761–3770 partition and export train and validation separately. The child fits only on training inputs and transforms both arrays with those statistics (`train_single_trial.py:573–579,1112–1114`). I changed the actual holdout in a 200-row fixture. All ten fold scalers and the final scaler stayed equal. Changing each fold's validation values left its own train statistics unchanged. Alpha's positive control is at `tests/test_b150_r2c_s481a.py:114–153`.

**Verified exception, pre-existing.** The parent validates `--test-holdout` but omits it from the compare handoff. It passes the split seed and the new fill settings. The child therefore uses 0.2. The holdout-history file is a separate input. See M:4665–4671,4857,4883–4929,839–853,912–918,4962–4966 and BASE M:4353,4522,4545,4622.

I intercepted the first NN command from the real compare parent before process creation. With 200 rows, split seed 42 and `--test-holdout 0.30`, the command carried the seed and no test fraction. I replayed the split and fit functions with one NaN at permutation position 100. Changing only positions 40–59 to 9999 left the requested 60-row holdout run's final mean at 97.3153. With the child's 40-row holdout it moved from 98.0945 to 1656.6299. All five CV means moved too. This is a direct CLI case. I have no evidence that stock WATCHER asks for 0.30.

Forward the supplied fraction to every family and test the effective split and scaler, including that boundary perturbation. Keep the default command unchanged when possible. This concerns the Step 5 row split. It establishes no exposure of future draws.

## Q3 · Normal prediction agrees, historical replay can bypass fill

The factory and default bundle both try the written path and then the moved basename. Step 6 uses the resolved file, checks normalization and applies the stored policy and zero columns before prediction. Off and old checkpoints omit the policy. See `models/model_factory.py:318–328,373`, `models/inference_bundle.py:116–151,161–170,235–254,283–304`, `prediction_generator.py:617–630,677–687,722–739,1151–1179` and `train_single_trial.py:840–846`. I ran the saved-scaler, older-checkpoint and Step 6 input tests in `tests/test_b150_nn_nan_fill.py:198–239,262–294`.

**The word “anywhere” has an exception.** I trained a tiny CPU model, moved its folder and called the real bundle loader twice on the same NaN row. Default `resolved` retained `train_mean` and scored 0.44288632. Explicit `as_written` found no scaler at the old path, lost fill and scored NaN. The historical attribution caller requires saved evidence and checks the replay (`scripts/diagnostics/attribution_cycle.py:487–499,546–554`). Keep that historical capability. For a sidecar declaring fill on, I suggest refusing a missing or inconsistent policy or zero-column list before a raw bundle forward. I found no reverse switch on an intact off checkpoint.

Other readers checked include canonical Chapter 13 (`chapter_13_orchestrator.py:101,745–755`), diagnostic checks (`scripts/diagnostics/e2e_vote_harness.py:652–689`, `scripts/diagnostics/e2e_step5_check.py:42–47`) and selfplay's own fold checkpoint (`selfplay_fold_worker.py:162–187,201–219`, `inner_episode_trainer.py:912–930`). The old worker computes its own scaler and Step 5 refuses that route (`nn_gpu_worker.py:248–257`, M:4821–4823). The two unscaled training paths remain the stated RF:3658 limits (M:1773–1806,2583–2602,4230–4237).

## Q4 · Keep the threshold, preserve the evidence

Strictly above 0.5 in either split, warning only, is reasonable. There are two independent losses.

1. **Locations.** RF:3335 requires every location. M:348,356–381,2451–2456,4071–4072 counts the selected float32 matrix and retains only 20 locations. Two 200×2 matrices with 201 NaNs gave identical records when I moved the last NaN from row 100 to 101 in the same column. With 35 non-finite targets B136 refused all 35 but retained only rows 0–19 (M:458–462,4858–4865). A NaN in excluded `score` and a shadowed infinite top-level target with a finite nested target produced no feature record at all (M:209–216,1492–1496,1545–1560). Even the narrowest reading covering trained cells alone fails the first example. Keep a short display and a complete recoverable row/field/type record, for example per-column row ranges or a hashed companion file. Preserve refusal evidence even without a model sidecar.
2. **Warnings.** With 200 rows, two all-NaN temporal columns, 10 folds and a final fit, I measured 22 warnings counted, 20 named and logged, zero named for the final fit. Both final counts were present. Ten is registered (`agents/registry/parameter_registry.py:371–379`). M:396–411 truncates before M:4128–4149 logs. Record each offending column and fold, including the final fit. Keep any display limit separate. Test this exact case and the equality boundary.

I found no wholly silent ordinary successful training fill within the fold bound. The per-column record includes finite validation values suppressed by an all-missing training column, though `cells_filled_listed` omits those values (`utils/nn_nan_fill.py:69–90`, M:4123–4126). Count them or label the total as non-finite inputs only. The parent also skips missing child records and caps distinct CV entries at 100 (M:4088–4108). Bundle-only prediction discards the fill count, while Step 6 logs it (`models/inference_bundle.py:245–250`, `prediction_generator.py:1168–1174`).

## Q5 · A ten-row counterexample

With finite top-level targets on all ten rows, omit `features` on row 0, set `features.a` on rows 1–9 and place NaN on row 4. B136 accepted the input on both paths. The installed `yajl2_c` reader returned a 10×1 matrix, row 0 zero, schema `[a]` and one location at row 4. Blocking ijson raised `First item has no 'features' key`. Both infinities gave the same split. In a 2,000-row control, moving the token into row 1 caused both readers to refuse.

M:1413–1426 stops at the first feature-bearing row. M:1433–1445 checks only row 0. The later full-data fallback cannot undo the schema choice (M:1495–1496,1528–1540). The stamp reader resumes after rows already yielded (`utils/step2_config.py:934–958`). Use one rule for schema selection and test both early and late tokens. The first feature dictionary matches selfplay (`selfplay_orchestrator.py:465–484`). Current Step 3 writes a features key and validates row 0 (`full_scoring_worker.py:429,497,528`, `run_step3_full_scoring.sh:1471–1485`), hence THEORETICAL for that producer. B190 remains separate.

## Q6 · Regular-file check

The path check meets F3 for a stable input. I ran the FIFO, directory, regular, missing and symlink cases (`tests/test_b150_r2c_s481a.py:327–340`). M:272–291 checks before opening. Replacing the path during the interval remains possible. A descriptor check on the scan alone would leave later opens at M:418–419,473,488,1415,1510 and `utils/step2_config.py:948,955`. If concurrent replacement becomes a requirement, use nonblocking open and descriptor validation across the reads or one stable snapshot. I found no current producer that replaces the input with a FIFO.

## Q7 · The freeze holds, the full-mode control can pass for the wrong reason

j6 compares the named function source with the exact edits and separately freezes `_b150_json_rows`. I ran j6 and the helper mutations. The freeze covers those functions, excluding schema selection (`tests/test_b136_step5_all_families_failed.py:807–817,878–924,940–964`).

For default and legacy, the adjacent NN pair is stripped exactly once, then the existing comparison and call-count checks apply. Only the NN sidecar gains the top-level key. The structural comparison already masks winner fields and compares key paths for nondeterministic files. It cannot promise equality of every value. Setting the subtree aside here is acceptable with the dedicated content tests, extended for Q4. See `tests/test_ch14_diag_land_defaults.py:716–739,849–878,893–951,1583–1599`, `tests/test_b150_nn_nan_fill.py:475–485,493–514` and RF:3779.

**New control gap.** I executed the actual full-mode expression with five synthetic calls using the extraction in `tests/test_b150_r3_attack_s496a.py:326–347`. Adding only the fill pair failed as intended. Changing only the final winner's parameters also, with no diagnostic flags, passed. Removing the final call also passed. The inequality and truncated `zip` at `tests/test_ch14_diag_land_defaults.py:1603–1607` allow both. Require equal call counts and the actual adjacent `--diagnostics-level full` on the final fit (M:3824–3829, `training_diagnostics.py:319–323`). These probes concern that gate in isolation. I did not demonstrate a false pass of the entire suite.

## Q8 · Selfplay evidence

Enough for the specific example RF:3655 requests. The comparison covers the read digest, matrix and label bytes, names and normalized trainer results for both profiles. The first fixture excludes the offending column under the Step 5 profile. The second keeps affected columns and checks the NN refusal in both profiles. See `tests/test_b150_selfplay_nan_token_s492a.py:27–34,46–83,111–128` and `tests/test_b150_r3_attack_s496a.py:189–205`. I checked that neither historical base differs from main in the converter, trainer, fold worker, Step 5 optimizer, trial module or Step 2 config. This supports the tested outputs only. It says nothing about an entire orchestrated episode or hit rate.

## Q9 · Optuna can reuse the other fill setting

The study marker remains `_r22` despite its trainer-change instruction (M:1184–1188). The name and fit identity omit the effective fill policy (M:2730–2738,2933–2946). The opener compares stored identities, the objective stamps them and final selection uses the whole study (M:2971–2988,3028–3040,3238–3242,2782–2819). The command actually changes with fill (M:3104,3810,4078–4082).

**Measured.** I used the real opener, objective and in-memory Optuna storage, replacing only fold dispatch with calls to the CPU trainer. I used 120×6 synthetic inputs, every fifth row NaN in column 4, three folds and one trial per opening. On completed with CV R² 0.8603984. Off reported `reused=True`, its trial failed and `best_trial` still returned on's trial 0 at 0.8603984. Returning to on reused again. That proves selection of an incompatible score. I did not run final publication or show an off checkpoint succeeding.

Bind NN reuse to the effective preprocessing policy and version. Treat absent policy as legacy, preserve same-policy reuse and send incompatibilities down the existing warning and fresh-study path (M:3046–3076). Test on→off, off→on, legacy→on and same-policy controls. Changing the warning fraction alone should leave the fit identity unchanged. A marker bump alone cannot distinguish two current settings.

## Verification and limits

I activated `~/venvs/torch`, disabled GPU visibility and ran from scratch under `/tmp`. **111 passed, 2 expected failures** across two targeted pytest selections. The first 29 covered NN unit, reader, registry, F3, warning, j6 and round 3b checks. The next 82 covered the remaining selected round 3 attack and B149 checks. The strict expected failures were F1 and F4 (`tests/test_b149_attack_s472a.py:160–163,201–206`). I also ran the synthetic probes described above. The review clone's tracked diff check reported trailing whitespace at M:1515,1520,1533. Keep the j6 literal edits synchronized if cleaning it.

I read Alpha's CLI, selfplay and landing evidence. Independent full CLI fits, worker-based selfplay, the complete landing proof, GPU checks and walk-forward hit rates are **UNAVAILABLE** in this review. I changed only this review file in the repository.
