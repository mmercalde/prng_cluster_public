# X-B150-NN-NAN-FILL R2 — Team Beta review before commit

2026-12-22 PST · B149/B150 · Review base `92813f9b289a66af9bc6af0e1b5e89a3ac9b8858` · Main `2ae040cc9d070ab981d22f1045c8b561102753df`

## Prior record

**Finding 1 · NEW omission in the request.** The table at R2 request lines 26–28 names the 07:37 no-halt ruling but misses `logs/e2e_session/OWNER_RULING_r22_package_finish_20261207.txt:1`, identified in `docs/exchange/from_beta/X-R22-FINALFIT_R3_BETA_REVIEW.md:11`. The 07:42 ruling also specifies a fresh name, warning and record in `best_model.meta.json` for incompatible reuse. The ordinary mismatch path meets it (M:3123–3145,3150–3169,4162–4164,4538–4548). The ruling itself is ALREADY RECORDED.

I searched with `rg` for B149, B150, B194, B196, non-finite cells, NaN fill and shadowed targets, then for study reuse, fit identity, R-22, concurrent writers, compare forwarding, test holdout, scaler sources, as_written, inference bundles, land_defaults, target overflow, warning completeness and size. I checked the catalog, TB rulings, proposals, chapters and audits, TODO, backlog, leads, exchange, relevant drafts, handoffs and owner rulings. I read `CLAUDE.md:43–71`. I did not search remote machines, private or external archives, live data, ledgers or model directories.

- **ALREADY RECORDED** — RF:3335,3406–3411,3477–3481,3654–3659,3779,4042–4044,4059,4209 and `docs/exchange/LEDGER.md:166` govern the original issues and this last round. Study reuse and historical replay are covered by `X-R22-FINALFIT_R2_BETA_REVIEW.md:62–66`, R3 lines 56–60, `X-1B-STEP6-NN_R1_BETA_REVIEW.md:57–59` and `X-LL7-LL8_R1_BETA_REVIEW.md:54–60` in `docs/exchange/from_beta/`.
- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:163,168,194,369,386,399–400,440,444` and `docs/exchange/DEFERRED.md:59`. R1 Q2 stays separate under Michael's ruling for Alpha, HIGH after B119. B196 is proposed in `docs/drafts/b150_r2_20261222/READY_s525a.md:146`, still absent from the tracked list. R1 Q5 remains deferred. B194 and F4–F6 retain their dispositions.
- **NEW** — The two-open journal result, float32 target overflow, incomplete evidence flag, caller-only change and serialized sizes below. **CHANGES A RULING** — none.

M denotes `meta_prediction_optimizer_anti_overfit.py` in the review clone. RF denotes `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` in main. Test references S and A denote `tests/test_b150_fix_s512a.py` and `tests/test_b150_attack_s518a.py`.

### Working trees at first read

Main `git status --porcelain`

```text
?? docs/exchange/to_beta/X-B150-NN-NAN-FILL_R2_ALPHA_REVIEW_REQUEST_fix_round.md
```

Review clone `/home/michael/tfm_worktrees/b150-beta-r2-20261222` · `git status --porcelain`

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
?? docs/drafts/b150_fix_20261221/
?? docs/drafts/b150_r2_20261222/
?? docs/drafts/b150_r3b_20261220/
?? tests/test_b149_attack_s472a.py
?? tests/test_b149_long_int_guard.py
?? tests/test_b150_attack_s518a.py
?? tests/test_b150_fill_module_pin.py
?? tests/test_b150_fix_s512a.py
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
| Q1 · Off, legacy and study reuse | OBJECTION | THEORETICAL — Mixing requires two independent optimizers sharing the same empty study before either has recorded parameters. |
| Q2 · Recover every location | OBJECTION | THEORETICAL — A finite target outside float32 range escapes the record, while the current producer clamps quality to [0, 1]. |
| Q3 · Every warning | SUGGESTION | — |
| Q4 · Refuse lost fill | NO OBJECTION | — |
| Q5 · Policy pin | SUGGESTION | — |
| Q6 · Full-mode gate | NO OBJECTION | — |
| Q7 · Additional commit hold | NO OBJECTION | — |

**No LIVE objection to the fix-round diff.** The R1 losses in sequential reuse, feature locations and final-fit warnings were corrected in my checks. The two theoretical objections hold nothing.

## Q1 · An empty study can admit both settings

Off and legacy agree on the scaler (BASE `train_single_trial.py:561–568`, package lines 586–593). The NN identity follows the actual flag helper. A missing stored field compares equal to explicit null, while on supplies `train_mean@v1`. Trees omit the field. See M:3021–3040,3065–3082,3188–3198,3893–3904,4172–4176. The sequential controls passed, including the warning-only change (S:140–205, A:89–110).

**The legacy fixture needs care.** S:110–120,176–187 runs **on** and removes the identity key. That tests missing-key handling but creates a completed filled trial that legacy would never have produced on those NaN inputs. I repeated it with a finite matrix, off dispatch and just the key omitted. Off reused the one-trial journal. On warned and went fresh. I found no legacy/off scoring difference attributable to this change.

**Counterexample.** In scratch I used separate journal handles from M:2930–2939, the real opener and objective, and S:64–106's CPU dispatch. I opened on, opened off under the same name before either optimized, then ran one trial through each handle. Off reported reuse with zero trials checked. On completed at R² 0.09445014, off failed, and off's best trial carried `train_mean@v1`. With finite inputs both trials completed in one journal with different policy fields.

The name is shared, an empty study passes validation, and the policy is stamped on the trial later. Selection reads the whole study (M:2808–2816,2842–2843,2861–2876,3071–3078,3117–3134,3332–3336). This needs overlapping independent opens. One optimizer's parallel jobs share one setting. I found no evidence of that overlap in normal operation, consistent with `docs/exchange/from_beta/X-B94-COMPARE_R3_BETA_REVIEW.md:65`. If shared concurrent runs become supported, separate the on-policy namespace by version while keeping the legacy name for off, or serialize opening through the first stamped trial. Test the interleaving above.

## Q2 · Complete feature ranges, one target conversion gap

The 201-NaN pair now differs. Mixed kinds, including a feature that overflows float32, round-trip with a matching compact sorted JSON digest. I recovered all 35 refused targets by row, place and kind from stderr, and the 20/21 display boundary passed. See M:361–413,474–496,535–540,2528–2534,4165–4166,4965–4977, S:209–251,324–361 and A:164–214,422–436. L3 depends on retaining stderr.

**Counterexample.** In a 50-row fixture I set nested row 4 to `1e39` and top-level row 11 to `-1e39`, removing its nested target. With ijson enabled and hidden, B136 returned no fault and an empty location list. The loaded target had positive and negative infinity at those rows. B136 checks Python float finiteness before the loader casts to float32. Only features get the later matrix scan (M:207–226,535–540,1599–1614,1630–1638,2521–2534). The pre-existing conversion gap survives the new record. Check the target at its training precision and retain its sign. The current producer uses bounded quality (`full_scoring_worker.py:459,517`, `holdout_quality.py:118–125`), hence THEORETICAL.

**L2.** I read RF:3335 as covering excluded and shadowed numeric cells too. “Effective” qualifies refusal. The location instruction says “every non-finite cell,” and RF:4209 applies that duty beyond training. The original row explicitly includes shadowed targets (`docs/TODO_CONSOLIDATED.md:400`). On both readers I confirmed that an excluded `features.score` NaN and shadowed top-level infinity produced no record with finite X and y (M:207–216,1502–1504,1517–1521,1570–1574,1623–1638,2528–2534). This is the known R1 Q4 limit (`X-B150-NN-NAN-FILL_R1_BETA_REVIEW.md:101`), outside the selected-matrix change. Keep it visible for Michael as a separate coverage gap. I would record those locations without refusing the fit.

## Q3 · Complete warning list for consistent records

I passed two all-NaN columns through the real fill and record functions for ten folds and a final fit over 160 train/validation rows. Both log and sidecar named the same 22 pairs, including both final entries. The listed total was 3,520. Equality, finite validation cells zeroed, and over-bound warnings passed. Totals count each listed fold once plus the final fit. F4 and L6–L7 are accurate. See `utils/nn_nan_fill.py:59–90`, M:447–463,4178–4258, S:387–419, A:238–274 and `tests/test_b150_r2c_s481a.py:189–205`.

**Suggestion.** Reserve `warnings_complete: true` for complete, consistent evidence, or call it `warnings_untruncated`. A missing final record was explicitly listed and logged, yet the flag was true with zero warnings. Injecting a clean fold then a 9/10 fill for the same index set `cv_counts_differ_across_trials` but left zero named warnings, zero counted cells and the flag true. Only the first record feeds the summaries (M:4182–4208,4223–4240,4245–4258). This is a synthetic disagreement. I found no way for the fixed split and deterministic masks to produce it from ordinary repeated trials (M:3346–3355,3420–3431, `utils/nn_nan_fill.py:37–74`).

## Q4 · Prediction refusal

Both bundle sources and the Step 6 normalization check rejected missing fill information and a different policy on my synthetic checkpoint. A relocated intact copy scored via resolved and refused via the absent written path. Intact on passed. Off and legacy retained their prior behavior. The guard distinguishes a missing list from an empty list. F6 remains real for damaged contents. See `models/inference_bundle.py:116–178,261–280,317–333`, `prediction_generator.py:620–630,643–645,677–688,717–728,1165–1186`, S:464–538 and A:328–387,439–450. L5 correctly limits the new guard to a sidecar declaring on.

## Q5 · The pin guards the module only

The test meets RF:4209's requested byte pin and gives a specific versioning instruction (`tests/test_b150_fill_module_pin.py:21–35,38–74`). It cannot decide whether semantics changed. In memory I changed just the trainer's call from `_nf.fit(X_train)` to `_nf.fit(np.nan_to_num(X_train))` (`train_single_trial.py:573–579`). The saved column-4 mean changed from 0.48424733 to 0.38739786. Both pin tests stayed green and the identity stayed `train_mean@v1` (M:355–356,3032–3040). This probes the pin alone. Keep the pin and add a trainer-level fixture with a fixed expected mean and transformed inputs tied to the version. Review caller changes under the same bump rule.

## Q6 · Full-mode gate

I ran the shipped expression against all six cases. The changed final parameters alone and the missing final call both failed, and the positive control passed. With the adjacent full pair present, changed final parameters still passed. F5 is acceptable for this gate's narrow purpose of showing that full adds its own flags. Default and legacy have separate comparisons (`tests/test_ch14_diag_land_defaults.py:1592–1610`, S:554–591, A:391–403). The real run is a **reported pass** in `docs/drafts/b150_fix_20261221/READY_s512a.md:179–188,252` with 117/117 gates and 18/18 mutants. Independent full rerun **UNAVAILABLE** under the worker restriction.

## Q7 · Scope and verification

No further hold. I reviewed `fix_round_s525a.diff` only, reading unchanged callers for context. SHA-256 `96d0f9b9259b6196ce3de120f9ec7cbe9d728ade73f8d9bde7234c69445df0ff` matched the manifest, the reverse applicability check passed, and all ten requested hashes matched at first read and recheck. The relayed request differs from the manifest copy only at lines 7 and 67, updating ruling length and main HEAD.

I activated `~/venvs/torch` and ran 50 selected pytest cases under `/tmp` with CPU-only synthetic inputs. All passed (pin 2, S 19, A 23, `test_b150_nn_nan_fill.py` 5, `test_b150_r2c_s481a.py` 1). Separately I ran the ten S/A prediction cases directly against a scratch checkpoint trained in-process with a synthetic sidecar, plus the journal, conversion, warning, sizing and trainer probes above. L4 applies. The two full training CLI warning cases, original subprocess-trained fixture, complete landing suites and independent mutant campaign were **UNAVAILABLE** in this review. No live data, worker, pipeline, fleet or hit-rate test was used.

## Additional findings

1. The omitted governing R-22 ruling is recorded first under Prior record.
2. **NEW · L1 understates on-disk size.** Ranges split by kind as well as by gaps. The test measures compact JSON while the sidecar uses two-space indentation (M:387–405,4538–4548, S:254–264, `docs/drafts/b150_fix_20261221/READY_s512a.md:289–292`). I serialized one column at the actual nesting depth and extrapolated across 91 names, `f0` through `f90`, for 66,577 rows. Alternating finite/NaN gives **41.4 MB compact, 186.8 MB indented** for the locations object. Alternating NaN/+Infinity gives a singleton range on every row, **82.8 MB compact, 373.6 MB indented**. The five whole-NaN columns measured **192 bytes compact, 607 bytes indented**. Correct the limit in the landing record. I have no evidence of the alternating case from the current producer.
