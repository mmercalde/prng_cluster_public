# X-R22-FINALFIT R2 — Team Beta code review

2026-12-07 PST · Base read `af036127a15e540eacd37badaeebc89d86e416fe` · Landing set s134a

## Prior record

I checked the searches incorporated from R1 and the three governing citations added in R2. I searched the master to-do, Beta rulings, proposals, chapter audits, corrections report, exchange and focused drafts for fit replay, study identity, folds, dropout, sidecar argument handling and boundary controls. I read the four cited owner rulings in the local canonical checkout and checked the R2 package and R1 review hashes. Searches excluded live ledgers, run06r2c training data, other branches, remote repositories and fleet hosts.

| Label | Prior record |
| --- | --- |
| ALREADY RECORDED | R-22 and R-23, the Step 5 worker refusal, and the file-hash policy. `docs/TODO_CONSOLIDATED.md:77,95,100`, `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:174–182`. |
| ALREADY RECORDED | Effective dropout on the chosen side, fixed split seed, LightGBM frequency 1 and warning plus fresh study on refusal. `OWNER_RULING_r22_package_finish_20261207.txt:1`, `OWNER_RULING_r22_r1_no_halt_20261207.txt:1`, `OWNER_RULING_lgbm_subsample_freq_20261206.txt:1`. The LL-15/LL-16 landing note remains recorded in the R1 request. |
| ALREADY RECORDED | R-21 compare flag forwarding, B79 WATCHER retry parameter reach, and the Chapter 14 boundary control. See Finding 1. |
| ALREADY RECORDED | Out-of-sample pool hits over `k/1000` and the owner amendment on the walk-forward promotion gate. `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9–16`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`. |
| NEW | A changed effective NN dropout or effective fold count can reuse scores. The new shim check misses the sidecar when Step 5 accepts an abbreviated output flag. The existing compare forwarder drops an explicit `0.0` dropout request. |

No item changes an owner ruling.

`git status --porcelain` at first read

```text
 M docs/exchange/LEDGER.md
 M meta_prediction_optimizer_anti_overfit.py
 M scripts/diagnostics/e2e_step5_shim.py
 M scripts/diagnostics/e2e_walk_forward_selftest.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_selfplay_nn.py
 M train_single_trial.py
?? docs/drafts/r22_v2/
?? docs/exchange/from_beta/X-R22-FINALFIT_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-R22-FINALFIT_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md
?? tests/s115_step5_tree.py
?? tests/test_r22_catboost_final_fit_settings.py
?? tests/test_r22_lightgbm_final_fit_settings.py
?? tests/test_r22_nn_final_fit_settings.py
?? tests/test_s115_step5_split_seed.py
?? tests/test_s115_study_reuse.py
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Final fit replay and clamp | NO OBJECTION | — |
| Q2 · Study reuse | OBJECTION | LIVE — Supported same-directory Step 5 reruns can select an earlier trial scored with different dropout or CV folds. |
| Q3 · Old studies and the marker | NO OBJECTION | — |
| Q4 · Diagnostic set-asides | NO OBJECTION | — |
| Q5 · Reruns and split reach | OBJECTION | LIVE — The shim returns failure for a successful single-family fit using Step 5's accepted `--output-d PATH` spelling. |
| Q6 · TFM yardstick | NO OBJECTION | — |
| Q7 · LightGBM mismatch binding | NO OBJECTION | — |
| Q8 · Sidecar readers | NO OBJECTION | — |

## Finding 1 · Governing prior record omitted

**ALREADY RECORDED.** R-21 governs compare-mode flag forwarding, including the existing `--k-folds` and `--output-dir` omissions. B79 records that the stock WATCHER retry drops dropout before it reaches Step 5. The Q2 objection below uses the supported Step 5 CLI. The prior Chapter 14 boundary review also requires evidence from the sibling overwrite control and captures `/tmp/matplotlib-*` changes. The earlier hash-policy proof records the fresh-clone fixture dependency by name. `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:171–174`, `docs/CHAPTER_6_AUDIT.md:179–189`, `docs/TODO_CONSOLIDATED.md:245`, `docs/exchange/to_beta/X-CH14-DIAG_R4_ALPHA_CLOSING_NOTE.md:73–87`, `docs/drafts/hash_policy_v1/READY_HASH_B1_B6_20261202.md:212–216`.

## Q1 · Final fit replay and clamp

The trial and refit share the sampler. The refit translates NN widths and patience into trainer keys, and the tree trainers use the sampled values, including native CatBoost names and LightGBM frequency 1. On the supported NN subprocess route the trial and refit both forward `--dropout`. The recorder applies the worker's clamp and retains the raw request and sampled dropout. The 0.95 test checks both sides and the checkpoint at 0.9, and deleting the clamp from the recorder fails that assertion. Q2 covers the separate case where the selected trial predates the current override. `meta_prediction_optimizer_anti_overfit.py:1084–1088,1120–1123,1183–1191,1226–1236,1300–1308,2094–2126,2373–2378,2955–2997,3076–3086,3248–3268`, `train_single_trial.py:603–616`, `tests/test_r22_nn_final_fit_settings.py:192–215,259–265`.

## Q2 · Study reuse

The requested split and input checks work on the inspected path. The objective stamps the identity before parameter suggestions. Reopening with a missing or different identity goes through warning and fresh creation. The explicit load also fixes the refused journal write. In my scratch journal a seed change from 42 to 1125 refused reuse and left the old file's SHA-256 identical. Alpha's R12 also checks that a study refused on distribution grounds stays byte-identical while the fresh study completes. The fallback lookup and queued request now pass through validation. R11's same-seed control uses 1125 twice. `meta_prediction_optimizer_anti_overfit.py:2174–2194,2220–2257,2272–2346,2504–2508`, `tests/test_s115_study_reuse.py:62–65,261–282,389–399,454–469`.

**LIVE.** The identity covers the outer train/test split and the train+val bytes, but the effective NN dropout override and effective CV fold count are absent. The CLI exposes both. Compare forwards a nonzero dropout override to the NN child, and a direct single-family run uses its `--k-folds` to form the CV partitions. The study name stays the same and selection takes the best score across the reopened study. In a scratch journal with the real opener, objective, Optuna and recorder, I changed dropout from 0.3 to 0.4 and used synthetic fold scores of 0.8 and 0.1. The study reused trial 0, and the sidecar reported `chosen.dropout: 0.4` and `match: true` for a winner scored under the 0.3 run. A second probe kept the same 36 train+val rows and changed folds from 2 to 3. It reused the study despite validation sizes changing from `[18, 18]` to `[12, 12, 12]`. These probes establish score selection and provenance. The effect on trained scores or pool hits is unmeasured. Bind reuse to the effective fold count and effective dropout override, then exercise changed-setting refusals and a same-setting reuse control. Preserve the warning and fresh-study path. `meta_prediction_optimizer_anti_overfit.py:308–327,2027–2035,2079–2100,2220–2238,2298–2309,2373–2378,2519–2528,2590–2614,3248–3288,3810–3813,3898–3899,4022,4071–4075,4115–4116`.

## Q3 · Old studies and the marker

The standard lookup includes `_r22` for each family and follows `_catb22` for the subprocess NN. Refusal names preserve that prefix and use separate storage. The marker gate preserves the old study records, and the SQLite dashboard discovers database names from their filenames. `meta_prediction_optimizer_anti_overfit.py:513–517,2027–2051,2149–2158,2310–2346`, `tests/test_s115_study_reuse.py:400–406`, `web_dashboard.py:1451–1466`.

## Q4 · Diagnostic set-asides

G01 adds the named `split_seed_checks` set-aside and separately compares `step5_split.permutation_sha256` by path and value before the existing digest normalization. My focused probe changed only a nested split digest plus the allowed shim field. G01 rejected both the JSON and JSONL fixtures. Removing the digest collector made both compare equal. G01's two arms share the current optimizer. `scripts/diagnostics/e2e_walk_forward_selftest.py:805–821,825–888,927–949,1082–1120`.

Chapter 14 explicitly checks marker presence and the one-to-one correspondence between marked and unmarked study filenames. Its SQLite comparisons still use trial numbers, states, values and parameters where trial content is compared. The `.log` name also maps and the ordinary file snapshot hashes its bytes. The supplied marker gates passed for the single XGBoost run and the compare modes. This establishes the marker accounting. The single result was 30/31, with the recorded missing sibling fixture. The compare result was 33/35, with that same red and a boundary red listing `/tmp/matplotlib-*` directories. Attribution of those directories is unverified, and the boundary result stays red. `tests/test_ch14_diag_land_defaults.py:233–263,401–413,497–569,910–938,1073–1093,1346–1361,1509–1515`, `logs/s134a/ch14s.log:10–15,31`, `~/tfm_inbox/r22v_ch14c.log:20–22,37–38`.

## Q5 · Reruns and split reach

The local split is repeatable for the same seed and row order. Same-study reruns add trials, so the winner can change as the study accumulates results. The compare shim now checks each successful child immediately, after the child writes the sidecar and before the parent archives it. The actual default, legacy and full captures each report exit 0 with all three successful children checked at seed 1125 and the same permutation digest. Their CatBoost child failed with CUDA error 100 in the CPU-only fixture, so those captures give no CatBoost compare success evidence. The single-fit path checks both the observed permutation and the recorded sidecar. `meta_prediction_optimizer_anti_overfit.py:357–386,1779–1807,2079–2095`, `scripts/diagnostics/e2e_step5_shim.py:168–189,360–363,386–412`, `~/tfm_inbox/r22v_ch14c.log:5–10,17–19`.

**LIVE.** Step 5's argparse parser accepts `--output-d PATH` as an abbreviation of `--output-dir PATH`. The shim's output lookup recognizes only the literal name and its equals form, so it checks the default directory after a successful fit using the abbreviation. I ran the real CPU LightGBM entry point through the shim in two fresh scratch trees. Both commands wrote the chosen custom output with seed 1125 and the same observed and recorded digest (`6a9986618cc1…`). The canonical spelling gave shim exit 0. The shortened spelling gave exit 1 with `FileNotFoundError` on `models/reinforcement/best_model.meta.json`. A pre-existing sidecar in that fallback path would also let the shim inspect the wrong file. Resolve the output location using the same argument interpretation as the module, and test a custom output path with the abbreviated spelling. `meta_prediction_optimizer_anti_overfit.py:3802–3805,3831–3833,4071–4081`, `scripts/diagnostics/e2e_step5_shim.py:142–150,168–189,401–412`.

## Q6 · TFM yardstick

The evidence checks training settings, split reproducibility, study compatibility and diagnostic parity. The pool-hit effect remains unmeasured. Walk-forward on draws held out from the sieve and selfplay, against the active settings and `k/1000`, remains the performance test. `tests/test_s115_study_reuse.py:380–396,429–435`, `scripts/diagnostics/e2e_walk_forward_selftest.py:1082–1120`, `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9–16`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.

## Q7 · LightGBM mismatch binding

The frequency-0 fault exercises the 0.6 subsample case with the mismatch branch intact. The mutant then deletes the branch on top of the same fault. The tests require fault execution and the credited mismatch assertion to change outcome. `meta_prediction_optimizer_anti_overfit.py:1226–1236,3274–3279`, `tests/test_r22_lightgbm_final_fit_settings.py:180–210,258–280`.

## Q8 · Sidecar readers

The new identity and dropout fields are additive. The checked WATCHER, Chapter 13, Step 6 and diagnostic readers project existing keys or hash the sidecar they actually received. The per-trial attribute leaves params and values in their existing locations. The checker projects named shim fields and tolerates `split_seed_checks`. Its fresh-directory study-count requirement still applies. The stale winner in Q2 originates at the producer. `meta_prediction_optimizer_anti_overfit.py:2298–2309,2340–2343,2504–2508,3264–3268,3297–3306`, `agents/watcher_loop.py:859–879`, `chapter_13_orchestrator.py:672–681`, `prediction_generator.py:370–389`, `scripts/diagnostics/e2e_step5_check.py:81–106,121–135`, `scripts/diagnostics/e2e_walk_forward.py:2216–2245`.

## Finding 2 · Existing zero-dropout forwarding

**NEW observation on existing code.** In compare mode the CLI stores the request in `args_dict['dropout']`, so the usual `--dropout 0.0` is forwarded. If a caller supplies only `dropout_override=0.0`, the `or` expression instead takes the missing `dropout` value and omits the child flag. The same expression is present at `af03612`. The reviewed CLI path reaches the worker with zero. `meta_prediction_optimizer_anti_overfit.py:312–325,4020–4024`, `agent_manifests/reinforcement.json:92–104`.

## Verification

- Ran `sha256sum -c` against the R2 manifest twice, verified the R1 review hash, and ran `git diff --check`. All 12 R2 hashes matched both times. Five files also retained their R1 hashes.
- Ran focused scratch checks for journal refusal, reuse across changed dropout and fold count with synthetic scores, G01's actual JSON and JSONL comparator, and two real CPU LightGBM single-family shim runs. The scratch probe and fit logs are under `/tmp/tfm-beta-r22-r2.q7D1op/`.
- Read Alpha's NN **9/9**, split **8/8**, reuse **26/26**, G **86/86**, and Chapter 14 logs. Read the per-child shim captures in the lead's saved compare output. The Chapter 14 runs retain the reds described in Q4. An all-family Chapter 14 single rerun, a quiet-host boundary rerun, an all-success CatBoost compare capture, fleet behavior and held-out hit rate are **UNAVAILABLE** in this review.
