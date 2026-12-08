# X-R22-FINALFIT R3 — Team Beta code review

2026-12-07 PST · Base read `f2da38097ceae06db3975467bb93363a796edbfa`

## Prior record

I checked Alpha’s searches against the R1 and R2 exchanges and relay ledger. I searched the master to-do, Beta rulings, proposals, chapter audits, corrections report and focused drafts for Step 5 study identity, backend selection and compare-mode forwarding. I read the relevant owner rulings and the LL-15/LL-16 row in the local canonical checkout. Searches excluded fleet hosts, remote repositories, live run data and live ledgers.

| Label | Record |
| --- | --- |
| ALREADY RECORDED | R-22 fit replay, the fixed split seed, LightGBM frequency 1 and the warning plus fresh-study path. `docs/TODO_CONSOLIDATED.md:95`, `OWNER_RULING_r22_package_finish_20261207.txt:1`, `OWNER_RULING_r22_r1_no_halt_20261207.txt:1`, `OWNER_RULING_lgbm_subsample_freq_20261206.txt:1`. |
| ALREADY RECORDED | RISK-2 belongs to the LL-15/LL-16 work on per-run study identity, trial code and configuration. The local canonical checkout has this row at `docs/TODO_CONSOLIDATED.md:129`. In the review checkout that line is a section heading. |
| ALREADY RECORDED | R-21 compare flag forwarding, B79 retry forwarding, the disabled worker path and the Chapter 14 boundary controls. See Finding 1. |
| ALREADY RECORDED | Held-out pool hits over `k/1000` and the owner’s walk-forward promotion gate. `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9–16`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`. |
| NEW | R3 verification of the two fixes. Alpha’s attack names the effective backend omission as a specific case of the existing configuration identity gap. |
| CHANGES A RULING | None. |

`git status --porcelain` at first read

```text
 M docs/exchange/LEDGER.md
 M meta_prediction_optimizer_anti_overfit.py
 M scripts/diagnostics/e2e_step5_shim.py
 M scripts/diagnostics/e2e_walk_forward_selftest.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_selfplay_nn.py
 M train_single_trial.py
?? docs/drafts/r22_v3/
?? docs/exchange/from_beta/X-R22-FINALFIT_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-R22-FINALFIT_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-R22-FINALFIT_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-R22-FINALFIT_R2_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md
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
| Q2 · Effective fold count and NN dropout in study reuse | NO OBJECTION | — |
| Q5 · Output directory resolution in the Step 5 shim | NO OBJECTION | — |
| RISK-1 · Reuse across training backends | SUGGESTION | — |

Both R2 LIVE objections are closed. The six other R2 positions carry forward.

## Finding 1 · Governing prior record

**ALREADY RECORDED.** R3 references the R2 review, whose Finding 1 identifies R-21, B79 and the Chapter 14 boundary evidence. Carry those citations forward explicitly. R-21 governs what reaches a compare child, including `--k-folds` and `--output-dir`. B79 governs whether the WATCHER retry sends dropout to Step 5. Chapter 14’s sibling overwrite control and `/tmp/matplotlib-*` tracking govern its boundary result. The persistent-worker refusal governs RISK-3. The Chapter 6 audit already records that compare forces LightGBM to CPU. `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:171–174`, `docs/TODO_CONSOLIDATED.md:77,245`, `docs/exchange/to_beta/X-CH14-DIAG_R4_ALPHA_CLOSING_NOTE.md:73–87`, `docs/CHAPTER_6_AUDIT.md:134–139,179–189`.

## Q2 · Study reuse

The opener computes the identity before reuse, and the objective stamps it before parameter suggestions. The identity and `KFold` use the same clamped fold-count helper. For NN subprocess trials, the identity mirrors the forwarded override and the trainer’s `[0.0, 0.9]` clamp. Tree models record no NN override. The opener checks stored identities before returning a reopened study and sends mismatches through the warning and fresh-study path. `meta_prediction_optimizer_anti_overfit.py:2240–2285,2307–2337,2347–2374,2401–2406,2532–2555`, `train_single_trial.py:607–616`.

I ran the real Optuna opener and objective on a scratch journal with synthetic NN fold scores. Repeating 0.3 reused the journal. Changing 0.3 to 0.4 warned, opened a fresh journal, stamped 0.4 on its trial, and preserved the original journal’s SHA-256. Alpha’s independent real-CLI evidence covers those settings, an override added to a run with none, equal clamped values, and RM15 dropping the dropout field. `docs/drafts/r22_v3/ATTACK_s138a.md:37–57,119–120`.

## Q5 · Shim output location

The shim captures Step 5’s parser after parsing its own arguments. It uses that parser to resolve the output directory for a single fit and for each successful compare child before the parent archives the child’s sidecar. The compare child’s actual argv currently takes Step 5’s default output folder. The single-fit regression cases use the actual CLI, append the abbreviated or equals-form flag after a prior output flag, and assert that the shim records the custom sidecar path even with a seed-valid stale sidecar in the default directory. SM8 restores the literal lookup and fails the abbreviated-path assertion. `meta_prediction_optimizer_anti_overfit.py:283–296,3830–3833,3860–3861,3979`, `scripts/diagnostics/e2e_step5_shim.py:171–221,394–410,432–447`, `tests/test_s115_step5_split_seed.py:98–104,266–303,400–408`.

## RISK-1 · Reuse across training backends

Record the effective backend under the existing study-identity item. LightGBM compare children are forced to CPU. A direct fit can request the GPU backend, and CatBoost also selects its task type from the requested device. The study name and fit identity omit the backend. If both runs share a study, selection can carry forward the earlier backend’s CV score for the parameters it refits. Alpha’s `cpu` to `cuda:0` probe kept `S88_FORCE_LGBM_CPU=1`, so it demonstrated reuse across two requests that actually ran on CPU. A changed winner under a real backend switch is unmeasured. The local NVIDIA driver is unavailable in this session. `meta_prediction_optimizer_anti_overfit.py:329–334,1235,1304–1306,2027–2035,2089–2119,2240–2243,2324–2337,2632–2642`, `docs/drafts/r22_v3/ATTACK_s138a.md:59–66`.

On a GPU-capable host, score the same fixed trial configurations on identical rows, folds and splits with each effective backend. Record per-fold R² and compare the reused study’s winner with the winner when all trials are scored on the current backend. If the choice changes, compare the resulting pools in walk-forward against the active settings and `k/1000` on draws the sieve never saw. `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`, `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9–16`.

RISK-3 remains dormant under the CLI and Optuna entry guards. RISK-4 requires another parser that declares `--output-dir` to parse process argv before Step 5’s own parser. Alpha’s test with a substitute module demonstrates that condition, and the real Step 5 CLI checks exercise the parser that actually runs. `meta_prediction_optimizer_anti_overfit.py:2004–2007,2419–2431,2588–2597,3979–3985`, `scripts/diagnostics/e2e_step5_shim.py:171–195`, `docs/drafts/r22_v3/ATTACK_s138a.md:87–104`.

## Verification

- All 12 R3 manifest hashes matched. Eight hashes match R2. The four differences are the optimizer, shim and their two focused suites. The R2 request and review hashes match the ledger. `git diff --check` passed.
- In the activated `torch` environment, I ran the nine split-shim tests and three study-reuse tests on CPU. All 12 passed. The reuse subset covered the same-setting control, the real CLI `--k-folds 2` to `3` refusal, and RM14. The scratch test tree is `/tmp/tfm-beta-r22-r3.24D5JO/test/`.
- I read Alpha’s reports of 31 passing reuse tests and the real NN CLI checks. My independent NN check used synthetic fold scores and the real journal reopening path. GPU-versus-CPU score parity and held-out hit rate were **UNAVAILABLE** in this review. The R2 Chapter 14 boundary reds remain recorded in the R2 review.
