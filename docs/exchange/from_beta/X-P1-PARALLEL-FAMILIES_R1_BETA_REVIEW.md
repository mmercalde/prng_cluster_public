# X-P1-PARALLEL-FAMILIES · R1 · Beta before-commit review · 2026-12-28

## Prior record

1. **ALREADY RECORDED — governing instructions missing from the request.** The 2:05 PM priority change is followed by the 2:16 PM authorization. Michael explicitly requires resolution of the shared diagnostics conflict within this assignment, preservation of rollback and all four families’ evidence, and reuse without a new scheduler. The December 28 follow-up separates GPU verification and activation from CPU development. See `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8191–8208,8230–8238,8420–8443,8452–8454,8516–8517,8592–8594`. This matters to Q2 even when the same family wins.

I checked Alpha’s searches with `rg` across `docs/` including TB rulings, proposals, chapter audits, TODO, drafts and exchange, plus the local owner rulings and `CLAUDE.md:68–101`. I searched for parallel families and trials, concurrent training, still running, second stops, no output captured, device forwarding, partial reports, checkpoint moves, B94, shim checks, recipe refusals and unlisted settings. I searched the review copy’s Python readers and writers by sidecar, compare directory, diagnostics filename, subprocess call and setting name.

- **ALREADY RECORDED** — `docs/TODO_CONSOLIDATED.md:339,413,495,537,542–543,634,956` covers tree trials, CatBoost, B94/B136, same-second reuse, orphan writes and item 26. See also `docs/exchange/from_beta/X-B94-COMPARE_R1_BETA_REVIEW.md:55`, `X-B94-COMPARE_R3_BETA_REVIEW.md:67,74`, `X-NN-CARD-PACK_R1_BETA_REVIEW.md:61–63` and the owner’s B94 instruction at `OWNER_RULING_four_track_lanes_20261209.txt:100–102`. I read the l241a attack at lines 27–45 and l243a READY at lines 8–31 and 72–95. The known stop windows and device default are statuses.
- **NEW** — interrupted report publication, the unrecorded checkpoint move failure, cleanup masking a launch error, and the P1 evidence gaps below. **CHANGES A RULING** — none.
- I did not search the private repository, other machines, live state or unrelated worktrees.

## Material checked

Main at read time was `c97a1c2154a141ae338125d7d41ffc7a2d3653f1`. The difference from the review base was confined to docs. Main `git status --porcelain` at 20:00 PST was

```text
?? docs/exchange/to_beta/X-P1-PARALLEL-FAMILIES_R1_ALPHA_REVIEW_REQUEST_four_families_side_by_side.md
```

Review copy `/mnt/scratch/beta_copies/p1-r1-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I recomputed index tree `ca999ae2064c334c7c734ac07b38462003826222`. Its `git status --porcelain` was

```text
M  meta_prediction_optimizer_anti_overfit.py
A  tests/test_l239a_parallel_families.py
A  tests/test_l239a_ser8_real_families.py
```

Both supplied diffs and the staged binary diff have SHA-256 `f8b580e7ee16011fa2221cb639cc3e3de130b4b6e9447a2b2a0c536a72bd34e0`. Line references below use this tree. **M** means `meta_prediction_optimizer_anti_overfit.py`, **T** means `tests/test_l239a_parallel_families.py` and **S** means `tests/test_l239a_ser8_real_families.py`.

| Question | Position | Severity |
|---|---|---|
| Q1 · Default/off | NO OBJECTION | — |
| Q2 · Same results and records | OBJECTION | LIVE — A failed family can replace a valid shared report with truncated JSON on a successful compare, and a first checkpoint move error can lose all four outcomes. |
| Q3 · Late writes and stops | SUGGESTION | — |
| Q4 · Readers of the held sidecar | NO OBJECTION | — |
| Q5 · Reuse, limits and performance | SUGGESTION | — |

## Q1 · Default/off

With both new options left at default, the same four serial cases passed against the base, including a failed family. They compare commands, order, exits, normalized file trees and screen output (`T:99–115,167–173,196–210`). Off uses the existing synchronous call. An explicit CatBoost share still changes its GPU settings even with parallelism off (`M:1027–1035,1087–1089,1149–1151,2243–2256,4988–4994,5333–5334`).

**The real records are not byte-identical.** The stand-ins omit item 26. The recipe hashes M, excludes unset CLI defaults, and currently includes a nondefault `parallel_families` as an extra setting. Compare passes the recipe to every child. Thus the program change alone changes a recorded recipe even off, and on changes it again. This also affects sidecar hashes (`agents/retrain_swap.py:37–49,65–86,91–104`, `M:5205–5209,5348–5352,1225–1226,1244–1251`). I verified all three fingerprints with a synthetic pin, substituting only the base M digest for the base control. Implicit and explicit off agreed.

Request limit 5 understates the effect. I called `_live_seen` twice against the same synthetic old record. Both calls refused. The refusal persists until the live recipe matches. The notification can be sent once (`agents/retrain_check.py:453–454,470–492,602–611`, `docs/drafts/item26_gemini_r1_20261225/READY_l169a.md:92`). Keep this existing safeguard.

## Q2 · Two reproduced failures

**A. The last modified family file can be an unfinished write.** I used T’s driver and stand-ins with full diagnostics. CatBoost wrote only `{"model_type":` to its own report and exited 1 before copying it to the shared path. Both compares returned 0, recorded CatBoost’s 1 and chose LightGBM. Serial left a complete XGBoost report. Parallel published those 14 invalid bytes as `training_diagnostics.json`.

This models interruption between the real family write and shared copy (`training_diagnostics.py:980–987,1003–1011`, `M:4476–4489`). The parent takes changed mtime or digest as evidence of a completed report and copies the bytes unconditionally (`M:799–803,813–816,859–866`). The final rename is atomic but the source can be partial. The fixed health check normally follows the winner pointer. A fallback and WATCHER’s optional retry analysis still use the shared path (`training_health_check.py:791–815`, `agents/watcher_agent.py:3991–4007`). I saw no wrong winner in this probe.

For parallel runs, let the parent alone publish the shared report from completed, run-specific family copies in family order. Reuse the existing staged bytes where available. Preserve the prior shared file if none completed. A nonzero child can have finished its report before failing, so filtering solely on exit code would lose evidence. Cover both sides of the copy boundary. The present stand-in always performs both writes together (`T:59–64`).

**B. The first model move precedes the first durable outcome.** I injected `EIO` only at the move of `neural_net/best_model.pth` to the canonical folder. All four stand-ins had finished. The parent exited 1 with **no per-run summary**, the baseline model still present and its canonical sidecar absent. This is a new gap in the B94 protection. The four exits exist in memory at `M:1165–1166`. The move and log read at `M:1168–1174` are outside the restore context and ahead of the first write at `M:1178–1186`.

Persist the completed child outcomes before the first move. Use the existing `_b94_restoring` around promotion with the family and recovery directory, and keep a log-read failure from aborting rollback (`M:735–753,783–791,1262–1275`). Exercise an error on the first move and a later one. Keep the sidecar unpublished whenever the checkpoint set is uncertain.

**What held.** Given identical scored inputs, finishing in family order preserves the strict-greater tie rule and fallback. Failed children cannot score (`M:1228–1233,1313–1336`). Besides Q1 and `failure_cause`, the summary and full-mode pointer gain `side_by_side`. T explicitly removes it for comparisons (`M:1165–1166,1367–1376`, `T:176–188`). The on/off difference is broader than the request states.

## Q3 · A late writer is possible

Tracked direct children were reaped in the stop tests, including a second signal during the wait. I also failed the second launch after starting a sleeping stand-in. The first child exited on SIGTERM. A parent-only kill, the gap before `Popen` returns and descendants remain exposed (`M:826–854,1152–1154`). WATCHER starts a session and signals the group on timeout. Its SIGKILL follow-up depends on the leader still running after one second (`agents/watcher_agent.py:4342–4351,4389–4403`).

Distinguish NN folds from the **final fit**. Folds omit diagnostics. The final subprocess gets the family output directory and can write both public reports and staged evidence after its direct parent dies (`M:3390–3396,3446–3452,4076–4085,4101–4125`, `train_single_trial.py:855–868,885–906,1155–1157`). Trees also write public reports directly (`M:4476–4489`). I found no ordinary late child path to canonical model publication with a fresh parallel run directory. B141/B142 remain relevant to retries. Isolating report writes as in Q2 removes the shared-file exposure even when the parent cannot clean up.

**Cleanup suggestion.** With the second launch failure plus an unwritable diagnostics temporary path simulated by a directory, the first child still died, but `IsADirectoryError` masked the launch failure and both handlers remained ignored. Move handler restoration to an outer `finally` and preserve the first exception (`M:842–868`). The existing handler test fails the first launch with a writable cleanup path (`T:445–465`).

## Q4 · Who opens the checkpoint

I found no automatic reader opening a failed or still-held family sidecar’s checkpoint in the reviewed path. The parent reads the sidecar bytes even on failure for the digest, scores only success, and publishes the winner’s sidecar last. W3 verifies the staged files independently (`M:719–733,793–797,1096–1098,1187–1197,1225–1230,1341–1354,2455–2459,4663,4683`, `training_diagnostics.py:256–279`). Step 6 takes the sidecar from its configured directory and prefers the written checkpoint path. Manually aiming it at a failed archive could therefore select old canonical bytes (`models/inference_bundle.py:187–196,301–318`). The tested success case removed the archive and resolved the correct winner (`T:339–377`).

## Q5 · Scope and operational limits

Four is already the upper bound on direct family children. Skips can reduce it. S95 leases govern trials inside the NN family, and LightGBM is forced to CPU. Serial finishing reuses one archive, rollback and winner path. I found no measured reason to parallelize publication, add a scheduler or impose a smaller cap (`M:890–896,951–957,1027–1035,1102–1103,1204–1226,2178,2994–3006`). The existing why-report runner forces CPU and a separate session, so it is not a drop-in replacement under WATCHER’s group management (`scripts/diagnostics/why_report_runner.py:455–479`). One avoidable cost is retaining every log line to print 20. A bounded tail plus the last marked line would suffice (`M:872–878`).

## Additional findings

2. **NEW — SER8 can establish a smoke result, not model equivalence.** S edits the copied device default, compares filenames and family exits, accepts a missing checkpoint path, and only compares the winner if both controls agree. Different fitted models can pass. Its overlap assertion uses parent timestamps taken before each launch and after all launches during polling, so the inequality can hold for children that never overlapped (`S:27–37,51–61,77–95`, `M:827–836`). T measures overlap inside the children (`T:38–43,69–71,220–226`). Use child-observed times and compare each family’s actual evidence against serial variation before treating the option as `RUN_ONLY`. No GPU speed or fit conclusion follows.

3. **NEW — activation needs recorded settings.** WATCHER can derive the hyphenated flag automatically (`agents/watcher_agent.py:3612–3637`). I checked `spec_for(5, "parallel_families")` and got `None`. A manifest default alone would be redacted as `<unlisted>` and fail the existing coverage test. Register the on/off type alongside the default, and the share if exposed (`agent_manifests/reinforcement.json:187–211`, `agents/watcher_applied_types.py:131–144`, `agents/watcher_applied_record.py:790–799`, `tests/test_watcher_applied_record.py:914–934`).

4. **NEW — diagnostic shim compatibility, by inspection.** The shim checks a successful child’s split fields without opening its checkpoint. It intercepts `subprocess.run` only. Parallel `Popen` bypasses that hook. A seeded parallel compare through this shim would lack the child checks and can fail the no-permutation branch (`scripts/diagnostics/e2e_step5_shim.py:205–233,378–414,433–459`, `M:831,1149–1159`). I did not establish use of that combination in normal WATCHER operation.

## Verification and disposition

I ran `git diff --cached --check` and the scratch copy’s `pytest -q -p no:cacheprovider --noconftest tests/test_l239a_parallel_families.py -k 'not same_result_in_every_order'` from a temporary directory with the torch environment, both halt variables unset, CUDA hidden, bytecode disabled and only the scratch copy on PYTHONPATH. **23 passed, 2 deselected**. I omitted the two exhaustive permutation cases and ran the focused synthetic probes above. I read S only. Real training, SER8 proof, the other independent read, GPU fit and timing are **UNAVAILABLE** to this review. No pipeline, worker, rig or live data was used.

**Beta’s recommendation is to hold this patch for Q2.** The package demonstrates concurrent stand-ins and ordered selection. It does not yet preserve the required failure evidence. The requested independent read, SER8 proof and separate owner decisions on GPU work and activation remain outstanding. Nothing here measures hit rate.
