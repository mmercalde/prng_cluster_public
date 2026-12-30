# X-P1-PARALLEL-FAMILIES · R2 · Beta before-commit review · 2026-12-29

## Prior record

1. **ALREADY RECORDED — governing scope omitted from R2’s table.** `docs/TODO_CONSOLIDATED.md:371` and `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:239–250,273–278` point to `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md:22–27,32–46`. It explicitly requires today’s family order, distinguishes serial variation from equivalence and separates the independent attack, Beta review, landing and activation. The workflow protects the assigned review route (`docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:76,192`). Later owner authorizations govern the measurements.

I repeated the request’s searches for `parallel_families`, `parallel-families`, the thread ID, `side_by_side`, `compare_models` and `training_diagnostics.json` across the catalog, rulings, proposals, chapter audits, TODO, backlog, leads and exchange. I also searched docs, drafts, local owner records and the review copy for tied scores, first successful model, completion order, launch/stop records, partial and empty reports, threads, telemetry, recipes, devices and the shim. I read `CLAUDE.md:68–97`. I did not search other hosts, the private repository, unrelated worktrees or live state.

- **ALREADY RECORDED** — R1 review lines 47–83, TODO lines 445, 527, 574–575 and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (O) lines 8230–8238, 8452–8454, 8516–8517, 8592–8596, 8630–8640, 8658, 8687, 8713–8715 and 9011–9019. The 3:20 PM statement is quoted at R2:16. I did not independently locate that text in O. O:9019 already excludes further GPU runs.
- **NEW** — R2’s completion order changes selection and interrupted cleanup omits known exits. Measurement qualifications follow below. **CHANGES A RULING** — none.

## Material and positions

Main and the isolated review clone `/mnt/scratch/beta_copies/p1-r2e-20261229` were at `798c9fe5a16d1530b6d6dacfca1e292b05de73cc`. Main’s `git status --porcelain` at read time was

```
?? docs/exchange/to_beta/X-P1-PARALLEL-FAMILIES_R2_ALPHA_REVIEW_REQUEST_corrections_and_measurement.md
```

The clone’s status was

```
M  agents/retrain_swap.py
M  agents/watcher_applied_types.py
M  meta_prediction_optimizer_anti_overfit.py
A  tests/test_l239a_parallel_families.py
A  tests/test_l239a_ser8_real_families.py
M  train_single_trial.py
M  training_diagnostics.py
```

I recomputed the staged tree in memory as `e08ac1c906a29cac70d2a296a96603c9e3a9dc2f`. The staged binary diff, adjacent diff and lead’s `package_p1c.diff` all hash to SHA-256 `51a9ff6d38c1950b168e6685dd70fa3178ba0550d3a51a871e1d06fff26365e3`. Request SHA-256 `e11afe7257ffbd123a5c800bbd6c84e7045d863761b322ecb1b05652131d8d61`. Below, M is the optimizer, T the parallel test and S the SER8 test in that clone.

| Question | Position | Severity |
|---|---|---|
| Q1 · Corrections and preservation of results | OBJECTION | LIVE — A successful compare can publish a different tied winner, and a handled stop can omit completed siblings’ exits from the summary. |
| Q2 · Measurement claims | SUGGESTION | — |
| Q3 · What turning it on requires | SUGGESTION | — |
| Q4 · Temporary limits, duplication and restrictions | SUGGESTION | — |

## Q1 · Both original reproductions are closed. Two failures remain in R2.

**2. NEW — The first observed exit can decide the winner.** Using T’s driver and stand-ins (`T:33–100,140–158`), I held the scores fixed, delayed NN, LightGBM, XGBoost and CatBoost by 0.45, 0.75, 0 and 0.24 seconds respectively, and checked both the summary and canonical sidecar. All six parent exits were 0. Parallel children finished XGBoost, CatBoost, NN, LightGBM.

| Inputs in the usual family order | Serial winner | Parallel winner |
|---|---|---|
| 0.01, 0.05, 0.05, 0.02, all successful, Step 2 apply on | LightGBM | XGBoost |
| All successful, all four scores excluded as nonfinite, apply on | NN | XGBoost |
| −0.01, 0, 0, CatBoost exit 1, apply off | LightGBM | XGBoost |

The first case alone breaks the owner’s model-selection requirement (O:8454). An exact tie needs no exotic input. Both tree score paths return zero for zero validation variance (`M:2199–2201,2246–2248`). I did not find a tie in the supplied measurements.

R1’s conclusion at line 59 applied before the new progress callback. It now inserts each observed exit into `summary["models"]` during polling. Assigning the finished record to the same key preserves its insertion position. The strict-greater scan and both fallbacks iterate that dictionary, and the selected family is published (`M:845–853,1197–1204,1228,1293–1298,1362–1403`). Sorting JSON on disk cannot change that scan. The permutation tests use distinct scores (`T:203–205,247–257`).

**Smallest correction** — keep the progress writes. Iterate the existing filtered `model_list` for all three selection scans, or reorder the completed mapping once by that list before selection (`M:920,981–987,1326–1331`). Add a reverse-finish tie and a no-score fallback to the existing stand-ins. Check the canonical winner as well as the summary.

**3. NEW — A handled stop loses exit records.** In my passing second-signal test (`T:459–482`), three children wrote completion records and logged rc 0. LightGBM ignored TERM and was reaped. The final stopped summary had `models: {}` and four null return codes and end times. The logs survived. The test checks cleanup and baseline bytes, so it passed. Evidence in the temporary fixture `test_l243_second_signal_still_0/stop2` was `times.jsonl:1–4` and `diagnostics_outputs/compare_models_summary_S88_20261230_011447.json:9–13,25–57` (SHA-256 `7ba230c119b1727dd724fff8ffac585ad5043c1ad48ac1475246b89fcd6fa419`).

The stop arrived before normal polling recorded those exits. Cleanup polls and waits but never transfers the observed statuses to the jobs or calls the existing callback. A later launch failure also bypasses the first callback by inspection (`M:839–871,1197–1212`). Record the reaped direct children through that same callback before propagating the original error. Leave unstarted jobs distinct and the summary incomplete. Extend the existing stop assertion. This case needs neither an orphan nor an uncatchable parent kill.

**A — shared report.** Cut-off CatBoost JSON with rc 1 or 0 left valid XGBoost JSON. A complete report followed by failure after copying gave CatBoost in both modes. Death after a complete family write but before copying gave serial XGBoost and parallel CatBoost, as disclosed. With no usable source the old file or its absence survived. The parallel parent owns publication in family order (`M:799–816,876–885,4527–4537`, `training_diagnostics.py:256–260`, `train_single_trial.py:101–109,893–907`, `T:552–565,575–623`). This establishes parseability and family identity, not complete schema validation or exact serial equivalence across that interruption.

**B — moves.** Both injected I/O errors, first NN and later XGBoost, retained all four exits, the failing stage and recovery directory, with no canonical sidecar. The earlier archives remained in the later case (`T:626–651`, `M:1181–1185,1197–1223,783–791`). The directory identifies recovery copies. The context records and rethrows the error. It does not itself restore the files. “Every outcome is on disk” also assumes a successful summary write. B94 deliberately warns and continues on an intermediate write error (`M:735–753`).

## Q2 · What the measurements establish

I independently read the saved logs, CSV samples, summaries, sidecars and W3 files. G is `/mnt/scratch/p1_measure_20261228`, C is `/mnt/scratch/p1_cpucheck_20261229`, and L is `/home/michael/tfm_inbox/vm/lead_20261224`.

| Arm | Wall seconds | Sampled peak MiB | NN final score | Four study windows overlap |
|---|---:|---:|---:|---:|
| Serial 1 | 3,254 | 11,465 | 0.000040 | — |
| Serial 2 | 3,261 | 11,465 | 0.006095 | — |
| Parallel before thread option | 5,400 | 11,918 | 0.028785 | 366 s |
| Parallel 0.2 share and OMP 6 | 6,242 | 3,712 | 0.000357 | 319 s |

Both parallel arms were slower, about 66% and 92% above the serial mean. Both finished successfully. The smaller peak is real for the combined settings. Neither arm exercised the new LightGBM option. Call the first arm “before thread option” instead of “as shipped” (`G/logs/measure.log:8–21`, `L/p1_measure/measure2.sh:38–45,50–56`, `M:1120–1126`). The four study windows measure overlap from study creation to last trial, not simultaneous GPU computation. LightGBM was explicitly on CPU (`M:1139–1140,2227`).

- **Scope of equality.** I matched all 20 numbered trial values and parameter strings for each tree against serial 1 in all three comparisons. NN matched 0/20 values and 12, 12 and 11 parameter sets respectively. NN won all four. The first parallel NN score exceeds even S’s widened two-serial upper bound of 0.012151 (`S:117–125`). That illustrates why the unseeded two-control range is a weak equivalence test. It does not establish a scheduling effect or a failed SER8 run. See each arm’s `diagnostics_outputs/compare_models_summary_latest.json:2–8,16–68`, `G/logs/serial{1,2}.log:29–911,990–2672,2751–2841,2915–2997` and each parallel family’s `child.log` from line 27 through NN 909, LightGBM 1709, XGBoost 117 and CatBoost 109.
- **Evidence survived in the four completed compares.** All 16 family sidecar hashes matched their summaries. All 16 staged checkpoint/report pairs matched their identities and corresponding archived checkpoint/public report. Each shared report matched CatBoost. All 16 sidecars recorded 20 effective folds and the same split permutation digest `2edd356e19b73c41850181fa77d095386f3b217e2910037053353ab74dc562cf`. This checks recorded split identity, not every fold’s actual row membership. Example anchors are `G/parallel/diagnostics_outputs/p1_measure_parallel/cmp-catboost/identity.json:2–14` and `G/parallel/models/reinforcement/compare_models/S88_20261229_080308/catboost/best_model.meta.json:210,282–288`.
- **Utilization and telemetry.** Serial NN windows averaged 0.66% and 0.76% sampled device utilization. 168/842 and 203/836 samples were nonzero. Say “mean sampled GPU utilization” instead of “1 percent of the time.” The samples are device-wide (`L/p1_measure/measure.sh:26–29`). Both parallel summaries have separate logs and times but both card fields say `not given` for every family (lines 73–114). Those are launch inputs, not verified allocation. The console tests confirm completed ingestion and rejection of unfinished records (`T:698–742`).
- **Threads and attribution.** The second snapshot shows 22 runnable LightGBM threads and 1,903% CPU with OMP 6 (`L/p1_measure/threads_arm3_1423.txt:5,9`). The direct constructors matter here. The cited CatBoost wrapper sets all threads only in its CPU branch (`models/wrappers/catboost_wrapper.py:143–154`, `M:2214–2234,2294–2307`). The installed LightGBM code resolves unset jobs to physical cores (`lightgbm/sklearn.py:882–883,901–905`). The snapshot supports an ineffective limit in this run.
- **CPU check.** I recovered 87/64 seconds alone, 757/152 alongside CatBoost and 700/488 for CatBoost, with mean runnable LightGBM counts 20.48/10.74/17.34/9.03. All LightGBM trial pairs matched serial 1 and both CPU CatBoost series matched CPU CatBoost alone. The sampler counts `R` states. The 467-second control uses the outer arm timer, while the CPU check times the inner command (`L/p1_measure/measure.sh:48–54`, `L/p1_cpucheck/cpucheck.sh:17–30`, `C/logs/check.log:1–15`). Say “co-running slowed both in this check.” Shared cores alone were not isolated from other shared resources. Part d’s LightGBM samples end at 16:48:22, before the reported landing checks. CatBoost continued through 16:53:59. No corrected GPU performance or hit-rate conclusion follows.

## Q3 · The nine entries in `READY_s960a.md:100–112`

| Entry | Current disposition |
|---|---|
| Card measurement | Two earlier configurations measured, neither a speed gain. Corrected four-family performance remains UNAVAILABLE. Keep the serial default. Any further GPU run and activation need separate owner authority (O:8517,9011–9019). |
| SER8 | UNAVAILABLE. The revised test checks child overlap, actual path existence, scores and fold counts but edits the device default and runs 2 × 2 (`S:30–40,45–70,103–131`). Useful CPU coverage, no substitute for the target workload. I found no owner rule making that particular host a runtime dependency. Respect the refused operation. |
| Independent attack | Outstanding under the recorded route. Beta’s review does not silently replace it (finding 1). |
| WATCHER type | Done for on/off. Register thread or share types if exposed through WATCHER, or they will be redacted (`agents/watcher_applied_types.py:131–145`, `agents/watcher_applied_record.py:791–799`, `tests/test_watcher_applied_record.py:914–934`). |
| Manifest | Needed for the proposed default-driven WATCHER route. An `off` entry alone enables no concurrency. CLI already works. Keep the owner fragment and matching manifest expectation together (`agent_manifests/reinforcement.json:187–211`, `agents/watcher_agent.py:3612–3637`, `tests/test_registry_ll_register.py:269–281,408–420`). |
| RUN_ONLY | Both names are present. The test verifies exclusion and retention of the CatBoost share, not behavioral equivalence (`agents/retrain_swap.py:37–47,66–87`, `T:751–758`). Fix selection before relying on scheduling alone being neutral. |
| Diagnostic shim | Known gap only for that route. It hooks `run`, while parallel uses `Popen` (`scripts/diagnostics/e2e_step5_shim.py:378–385,405–414`, `M:843`). Do not count those child checks as passed. |
| Existing recipe | Real even off. Program hashes change. An old live recipe continues to fail until a compatible live model exists (`agents/retrain_swap.py:43–47,82–87`, `agents/retrain_check.py:487–509`, `M:5262–5266,5407–5411`). Preserve the safeguard. |
| Device forwarding | Existing limit for CPU or alternate-device compares, no extra prerequisite for the specified single-card setup (`M:1067–1094,1139–1140,5054,5262–5316`, O:8630). |

## Q4 · Scope and remaining limits

No duplicate scheduler or new hard family cap found. The existing coordinator runs trials in sequence with LightGBM first, the why-report helper hides CUDA and creates another session, and S95 manages trials within NN (`subprocess_trial_coordinator.py:417–443`, `scripts/diagnostics/why_report_runner.py:455–467`, `M:3045–3054`). Reusing the current family commands and B94 finish path is proportionate. The LightGBM default is overridable and computes half the logical CPU count, not necessarily half the physical cores. Explicit thread and memory settings also apply in serial. Only the unset serial defaults are unchanged (`M:1117–1126,2232–2234,2303–2306,5040–5049,5391–5393`). Remove the unproved causal claim in the comment at `M:1120–1121`. No case here for a new dashboard, hardware requirement or another scheduler.

**4. NEW — narrow diagnostic omission.** An empty changed report returns silently because the byte string short-circuits parsing. A wrong-family object is also silently skipped by inspection (`M:807–816`). I confirmed the empty read with the helper. Neither overwrites a good report. Include those reasons in the existing warning if promising that all cut-off reports are announced. A missing path and an I/O error already take different paths (`M:799–803,811–816`).

## Verification and disposition

I ran `git diff --cached --check` and, from the supplied isolated clone with the torch environment active, both halt variables unset, CUDA hidden and main off the import path, `python -B -m pytest --noconftest -q -p no:cacheprovider tests/test_l239a_parallel_families.py -k 's960 or lightgbm_threads_reach_only or side_by_side_and_threads or second_signal or same_bytes_report'`. **19 passed, 25 deselected**. The six extra stand-in compares above used temporary fixtures. I read the lead’s `s997_p1/logs_p1c/` results, including the retrain-swap failure and neutral-folder rerun. I did not rerun those suites or the real LightGBM fit at `T:435–448`. No real training, card, rig, pipeline or live state was used.

**Disposition — hold for Q1.** Keep the working A and B corrections. Restore family-order selection and retain child exits on handled cleanup. The existing tests can cover both changes. The measurements justify keeping parallel training off while its performance remains unresolved. P1 remains active and operational acceleration is unproven.
