## Prior record

I checked the R1–R4 requests, Beta's earlier positions, the cited seal-time review and s987a's attack. I searched the owner rulings, Four-Track strategy, TODO, Beta rulings, proposals, chapter audits, exchange and relevant landing records for B235, model-pair authorization, unreadable markers, rollback, `PROMOTION_UNFINISHED`, `notice_once` and changed reasons on retry. I found no omitted ruling governing these two corrections. I did not search other hosts, the private repository or live runs.

- **ALREADY RECORDED** — `AGENTS.md:177–181,223–234`, `CLAUDE.md:68–97,237`, `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9–14` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8465,8715,8719,8729` govern traceability, isolation, the two corrections and the real-draw hold. See also `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87` and `docs/TODO_CONSOLIDATED.md:653,655,893`.
- **ALREADY RECORDED** — R3 Q1, Q2 and Q4, R4 request lines 35–38, and `ATTACK_s987a.md:47–56,71–77`. The earlier notice issue in `docs/drafts/m1_item59_landing_set_s820a/READY_i59_land.md:98` concerns refusals before training. The foreign judged-file wording is in the R1 request at line 47.
- **NEW** — Q2 shows what reaches the operator when two consecutive attempts leave different files in place during the same open promotion. Nothing **CHANGES A RULING**.

# X-M1-MODEL-PAIR · R4 · Before commit · 2026-12-29

Review base `00aef4d513c8992a1b1a7d7a05706c7c9f6398a8`. Main at first read was `5c42f74b95810f49dd156a56b0b5e21cb4ad97af`. Code anchors refer to `/mnt/scratch/beta_copies/pair-r4-20261229`.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-M1-MODEL-PAIR_R4_ALPHA_REVIEW_REQUEST_said_as_it_was_seen.md
```

Review clone `git status --porcelain`

```text
M  agents/retrain_check.py
M  agents/retrain_swap.py
M  agents/watcher_dispatch.py
M  agents/watcher_loop.py
M  tests/test_b140_loop_staged_name.py
A  tests/test_model_pair_workspace_s958a.py
M  tests/test_practice_loop_item54.py
M  tests/test_retrain_histories.py
M  tests/test_retrain_swap.py
M  watcher_policies.json
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Marker lookup and reads | NO OBJECTION | — |
| Q2 · Accuracy on first and later scans | OBJECTION | LIVE — On a failed retry the loop printed and saved that all four files were unchanged when all four matched the new hashes. |
| Q3 · Healthy paths | NO OBJECTION | — |
| Q4 · Reuse and performance | NO OBJECTION | — |

## Q1 · A failed marker lookup no longer selects a model

Only `FileNotFoundError` from the initial `lstat` gives the absent answer. The two reads, validation and comparison follow outside that handler. An unknown result stops dispatch before training. The refit requires the pair answer and accepted provenance (`agents/watcher_dispatch.py:509–526,552–575`, `agents/watcher_loop.py:245–253,325–350`, `agents/retrain_check.py:644–646,739–743`).

I used the accepted-request fixture with a valid replay marker and the actual workspace validator (`tests/test_retrain_histories.py:477–499,1220–1273,1302–1356,2456–2471`, `agents/watcher_loop.py:562–576`). I injected EIO and EACCES at lookup, EIO and ENOENT separately at each byte read, and EIO at the validator's file check. All seven runs gave unknown, no steps, unchanged model files and the injected fault in both reason and notice. The healthy replay ran 3, 5, 6 and recorded the marker's correct SHA-256. The bound workspace cases include true absence, a dangling link and a verified real-mode fixture (`tests/test_model_pair_workspace_s958a.py:19–64`).

## Q2 · The second diagnosis is lost before publication

**The individual corrections work.** I independently checked each destination against both journal maps after lifting each fault. The first hash failure left 4/4 or 9/9 old. A read error after the restore left all old without blaming the flush. An unreadable recount after the last flush failed left all new and reported uncertainty. I also interrupted the process after one rename, then failed the first hash on recovery. With 1/4 or 1/9 new, the notice correctly reported uncertainty. All eight cases retained `PROMOTING`, finished on the next healthy scan and ran the pending Step 6 stand-in once (`agents/retrain_check.py:235–239,259–279,326–337,354–374`, `tests/test_retrain_histories.py:1359–1364,1895–1914,2474–2531`).

**Reproduction.** Use the two existing fault sequences at `tests/test_retrain_histories.py:3055–3110` on successive scans of one approval. Replace the healthy retry at line 3110 with the second fault, then allow a healthy third scan. I ran this with a single model and an existing pair.

| Scan | Independent SHA-256 matches after the fault | What the operator could see |
|---|---|---|
| 1. Fail rename two, restore file one, fail reading the next file | 4/4 or 9/9 old | Correct all-old reason and one unfinished notice |
| 2. Fail the last directory flush, then fail the first hash during rollback and recount | 4/4 or 9/9 new, zero old | Same all-old launch reason, still one notice, no second error |
| 3. Clear faults | All new | Completed |

I repeated scan two through `LoopRunner._watcher_retrain` for the same synthetic cycle using the `loop_trigger` fixture pattern at `tests/test_retrain_histories.py:2708–2729`. I used stand-ins for the practice check, execution set, checkpoint, freeze and parameters. The actual loop printed **“All 4 files of this promotion are as they were before it”** and wrote it into a fresh `retrain.json`. All four live hashes were new. The first timestamped notice was accurate when issued. The fresh output is wrong. The loop's separate sealing checkpoint was outside this measurement (`agents/watcher_loop.py:3489–3491,3583–3607,3612–3614,3632–3640,3668–3672`).

I observed the correct second `Unfinished` leaving `_finish`. Recovery re-raises it before refreshing the launch reason, returns the problem and continues. The notice comparison uses the same code, approval and action on both scans. It adds detail only after checking for a duplicate. The loop then reads the previous launch reason (`agents/retrain_check.py:266–270,326–337,354–357`, `agents/watcher_trigger_approval.py:478–491,998–1006,1101–1111`).

**Smallest correction.** Refresh the matching launch reason on an unfinished promotion retry. Include the changed diagnosis in the notice comparison on both initial and recovery paths, following the existing refusal pattern at `agents/watcher_trigger_approval.py:985–995`. Keep identical repeats quiet. Preserve the journal, retry behavior and historical notices. The two consecutive faults above distinguish this from the existing single-failure tests.

## Q3 · No healthy-path change found

The R3 package plus the supplied delta and the full R4 package produced the same tree. The production changes cover the lookup, two exception handlers and the failed-rollback text. The successful comparison, second fit and promotion still follow the same path (`agents/watcher_dispatch.py:514–526`, `agents/retrain_check.py:235–239,259–279,739–761,780–809`). The refit ships true, histories off and approval set to person. Real-draw activation remains held (`watcher_policies.json:17–20,70–71,231–242`, `docs/TODO_CONSOLIDATED.md:893`).

## Q4 · No added restriction

R4 replaces one lookup and reuses the existing unknown answer, `Unfinished` and journal recovery. I found no new gate, duplicate function, wait or compute cap. The healthy replay still read the marker twice for one decision despite the old “One read” docstring. R4 limit 1 records this accurately (`agents/watcher_dispatch.py:509–526`, `agents/watcher_loop.py:245–253,325–328`, `agents/retrain_check.py:32–38,313–337`).

## Verification boundary

The staged diff and both R4 patch copies matched SHA-256 `7940ac3776722277145f18a716409bab8c12c53d0b1bf6eafa84d720e54dde6d`. Both temporary-index comparisons produced tree `5b525d4de495aedcbe303f090b9089b7522b83e5`. Staged whitespace and application checks against `5c42f74` passed.

I activated `~/venvs/torch`, unset both halt variables, hid GPUs and used temporary storage with only isolated project copies on the import path. **88 passed, 249 deselected** across the workspace and retrain-history files, covering refit, marker, replacement, flush and new read-fault cases. All seven new cases failed with the R3 modules explicitly loaded and their paths verified. I discarded an initial comparison that imported R4. The separate probes above used made-up data and stand-in steps.

All 11 supplied log hashes matched. I read their summaries. The supplied `test_retrain_swap.log:331,353–355` reports a missing NVIDIA driver and one failure. Independent GPU verification and power-loss durability were **UNAVAILABLE**. I did not run the combined landing proof, real steps, training or real draws. No hit rate was measured.
