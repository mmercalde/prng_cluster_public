## Prior record

I repeated the request's searches in the review copy's agents and tests. I searched the owner rulings, Four-Track documents, Beta rulings, proposals, chapter audits, TODO and model-pair exchanges for the R5 scope, changed diagnoses, `PROMOTION_UNFINISHED` and `notice_once`. I found no omitted governing instruction. I did not search other hosts, the private repository or live runs.

- **ALREADY RECORDED** — R4 Q2 and its reproduction are in `docs/exchange/from_beta/X-M1-MODEL-PAIR_R4_BETA_REVIEW.md:47–63`. The earlier refusal case is in `docs/TODO_CONSOLIDATED.md:650`, B225 point 8.
- **ALREADY RECORDED** — `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8747,8767` limits R5 to the status correction and keeps GPU verification open. See `AGENTS.md:223–234` and `CLAUDE.md:68–97`. The cleanup case and returning diagnosis are in `ATTACK_s991a.md:38–46,69–77`. I found that report under `~/tfm_inbox/kr/s991a/docs/drafts/m1_pair_r5_read_s991a_s991a/`.
- **NEW** — Independent R5 results below close R4 Q2 on the reviewed package. Nothing **CHANGES A RULING**.

# X-M1-MODEL-PAIR · R5 · Before commit · 2026-12-29

Review base `fb421201300837ca6b7dea4270adbf9e23c8307a`. Code anchors refer to `/mnt/scratch/beta_copies/pair-r5b-20261229`. Main at first read was `c11b2ac8402983d8dac9a8b7a31974e0be4cc3a7`.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-M1-MODEL-PAIR_R5_ALPHA_REVIEW_REQUEST_each_look_tells_its_own_diagnosis.md
```

Review copy `git status --porcelain`

```text
M  agents/retrain_check.py
M  agents/retrain_swap.py
M  agents/watcher_dispatch.py
M  agents/watcher_loop.py
M  agents/watcher_trigger_approval.py
M  tests/test_b140_loop_staged_name.py
A  tests/test_model_pair_workspace_s958a.py
M  tests/test_practice_loop_item54.py
M  tests/test_retrain_histories.py
M  tests/test_retrain_swap.py
M  watcher_policies.json
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Latest diagnosis in the saved reason and notice | NO OBJECTION | — |
| Q2 · Duplicate suppression, history and recovery | NO OBJECTION | — |

## Q1 · Both destinations now report the second fault

I ran the two faults from `tests/test_retrain_histories.py:3055–3100` on consecutive scans of one approval, first for a single model and then for an existing pair. After each injection ended I independently hashed every destination against both maps from the open journal entry (`agents/retrain_check.py:220–225,259–278`). This repeats R4's all-old to all-new sequence. The added test starts with one new file (`tests/test_retrain_histories.py:3113–3155`).

| Scan | Single model | Existing pair | Saved reason and notice |
|---|---|---|---|
| Second rename fails, then a read fails after restoration | 4/4 old | 9/9 old | Both correctly say all files were restored. |
| Last flush fails, then rollback and recount cannot read the first file | 4/4 new | 9/9 new | Both name the flush and read faults and say the live state could not be verified. The first notice is unchanged. |
| Healthy retry and one further scan | 4/4 new | 9/9 new | Completed on the first healthy scan. No further notice. |

The second scan could not know the counts I measured afterward. Its uncertainty is accurate. Recovery refreshes the matching unfinished launch reason before continuing. The approval path saves the changed state and logs only newly appended notices (`agents/retrain_check.py:320–337,354–360`, `agents/watcher_trigger_approval.py:474–493,1103–1113`).

I also ran the single-model second fault through `LoopRunner._watcher_retrain` with the synthetic loop request and stand-ins for practice checks, execution set, checkpoint, freeze and parameters. The printed reason and fresh `retrain.json` both matched the second notice, with no stale all-old claim. I did not test sealing (`tests/test_retrain_histories.py:2715–2725`, `agents/watcher_loop.py:3564–3607,3612–3614`).

## Q2 · Repeats stay quiet and recovery proceeds

I injected read errors **A, A, B, B, A** inside the open promotion. The persisted reason followed all five scans. Notice counts were **1, 1, 2, 2, 2**, and each earlier notice remained intact. The healthy retry completed. This confirms request limit 1. Varying error text can still produce more notices as stated in limit 4. Only unfinished promotions add detail to the existing comparison on both paths (`agents/watcher_trigger_approval.py:484–493,1000–1014,1103–1113`). An initial probe injected too early and reached preflight refusal. I excluded it and scoped the fault to `_finish` as in `tests/test_retrain_histories.py:3034–3047`.

In both Q1 runs the journal remained byte-identical across the two faults and ended at `PROMOTING`. The healthy retry appended `PROMOTED`, `REMOVED`, `STEP6` in order. One Step 6 stand-in ran for this approval. The extra scan left the journal and file hashes unchanged (`agents/retrain_check.py:54–71,361–377,389–407`).

The cleanup regression passed. Repeated clone removal errors got one separate notice and preserved the failed Step 6 reason. The initial and retry exception wording also agreed, so repeating the same start failure stayed quiet (`agents/retrain_check.py:352–360,381–386,425–434,835–840`, `agents/watcher_dispatch.py:817–830`, `tests/test_retrain_histories.py:2136–2171,3158–3187`).

## Verification boundary

Both package copies and the staged diff matched SHA-256 `aca7c3a7e7838f184134c2fd8785c9896fc366d1102d443fd98564c266f77398`. Applying the package to the base in a temporary index yielded tree `da324bab1d4d609305eb5125a1e9386f19adeffc`. R4 reapplied to that base plus the supplied delta matched R5's production changes. The test difference was the two additions at `tests/test_retrain_histories.py:3113–3189`. The staged whitespace check passed.

I activated `~/venvs/torch`, unset both halt variables, hid GPUs and ran from the isolated review copy with temporary storage, synthetic draws and stand-ins. **29 passed, 302 deselected** in `tests/test_retrain_histories.py`, including all three new cases. The independent probes above were additional.

I verified all 11 supplied log hashes and read their summaries. GPU verification remains **UNAVAILABLE**. Alpha's `test_retrain_swap.log:331,353–355` reports no NVIDIA driver and one failure in `test_step6_loads_cpu_fixture[None]`. I did not run the combined landing proof, real steps, training or real draws. No hit rate was measured.

No additional findings.
