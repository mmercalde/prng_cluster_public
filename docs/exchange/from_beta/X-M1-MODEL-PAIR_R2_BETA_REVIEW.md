## Prior record

I repeated the lead's three searches at `3d4189e` in the stated scope and got 53, 1 and 7 files. I checked `READY_s943a.md:9–25`, `ATTACK_s946a.md:8–21,35–50,55–60`, both requests and Beta R1. I searched the owner logs, `TB_RULING_*`, `PROPOSAL_*`, chapter audits, TODO, drafts and exchange for B235, B238, judged reference, refit, workspace classification, marker failures and hashes, rollback and failed flushes. I did not search other hosts, private repositories, live runs or unrelated history.

**Finding 1 · ALREADY RECORDED governing records omitted from the request.** `docs/TODO_CONSOLIDATED.md:637` (B238) and `docs/drafts/m1_item16_landing_set_s871a/READY_i16_land.md:33` describe the existing real loop workspace and its binding. A mode string alone establishes less. `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:9–14` and `AGENTS.md:177–181` cover a file used to decide which model goes live. See Q1 and finding 2. This adds no activation condition to an ordinary workspace without a marker.

- **ALREADY RECORDED** — `CLAUDE.md:68–97`, `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87`, `docs/TODO_CONSOLIDATED.md:634` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8455,8465,8541,8592–8594`. The owner settled B235's choice, kept practice unchanged and held real-draw activation. R2 request lines 37–41 and R1 request lines 44–48 record the existing limits.
- **NEW** — Silent single-fit promotion before the first pair, ambiguous marker paths, the rollback flush counterexample, an additional off-setting check and the decision trace below. Nothing **CHANGES A RULING**.

# X-M1-MODEL-PAIR · R2 · Before commit · 2026-12-28

I read `/mnt/scratch/beta_copies/pair-r2-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I computed index tree `bc71eb4f6b9d0e920a5992aa82890c280c14d692` in memory. The staged diff and supplied package both hash to `5d4743c46dc022fb5fd2ea2b3f6e9f17de1c45d8206754f5ccbab57c65b41dae`. Code anchors refer to that tree unless marked base. Main was `a6cff811d536f501bffa87c54313b971bcfdd3d4`, with only documents changed since base. The package passed `git apply --check`.

Main `git status --porcelain` at read time

```text
?? docs/exchange/to_beta/X-M1-MODEL-PAIR_R2_ALPHA_REVIEW_REQUEST_known_workspace_one_identity.md
```

Review clone `git status --porcelain`

```text
M  agents/retrain_check.py
M  agents/retrain_swap.py
M  agents/watcher_dispatch.py
M  agents/watcher_loop.py
M  tests/test_b140_loop_staged_name.py
M  tests/test_practice_loop_item54.py
M  tests/test_retrain_histories.py
M  tests/test_retrain_swap.py
M  watcher_policies.json
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Workspace and missing pair | OBJECTION | LIVE — One marker read error on an accepted request silently promoted the judged model in a verified synthetic real-mode workspace with refitting enabled. |
| Q2 · One identity through interruption | NO OBJECTION | — |
| Q3 · Truth of failure notices | OBJECTION | LIVE — A failed directory flush after restoring the last changed file produced a false damage notice with all nine old hashes intact. |
| Q4 · Differences with refitting off | SUGGESTION | — |
| Q5 · Reuse, limitations and performance | SUGGESTION | — |

## Q1 · An accepted request can lose its refit silently

I combined the accepted request and 1,511 synthetic draws at `tests/test_retrain_histories.py:477–499,1221–1269,1324–1345,2455–2470` with the real-mode fixture at `tests/test_loop_real_mode.py:52–94`. I used its generated marker bound to the test directory, stream configuration, delay and reservation. Both runs passed `load_workspace` and `require_real_binding` (`agents/watcher_loop.py:325–350,407–420`). Grade authority and pipeline steps were stand-ins.

| Marker read inside `_replay_or_unknown` | Clone steps | Last draw in operational record | Result |
|---|---|---|---|
| Normal | 3, 5, 3, 5 | 1,511 | Pair, Step 6, completed |
| One `Path.read_bytes` EIO | 3, 5 | 1,210 | No pair, Step 6, completed |

The fault run had no launch reason, no notice and no marker error in the approval state or swap journal. The existing single model had seen only 1,150 draws. This differs from request limit 3, where an existing refit blocks the comparison. Here the comparison passed and the shorter-history model replaced the incumbent.

Dispatch reduces a valid real workspace to “not practice”, reads again and merges an unknown answer with practice (`agents/watcher_dispatch.py:502–516,542–543,558–561`). That selects the ordinary single-fit promotion (`agents/retrain_check.py:638–643,729–747,775–795`). The explicit `loop_trigger` guard works even on read failure. Readable replay also stayed single-fit (`agents/watcher_trigger_approval.py:707–710`, `tests/test_practice_loop_item54.py:2186–2224`).

**Other direction.** Separate accepted fixtures produced pairs with a directory or a dangling symlink at `loop_workspace.json`. Both look “missing” to `Path.is_file()` (`agents/watcher_loop.py:245–253`). A file containing only `{"mode":"real"}` also produced a pair, as the test explicitly expects (`tests/test_retrain_histories.py:2903–2914`). These are malformed layouts. I found no valid practice loop creating a pair.

**Smallest correction.** Keep the workspace result and reason from one classification. Reuse the existing workspace checks for a present marker. Distinguish actual absence from an unusable entry. Keep known practice and replay single-fit. When the answer is unknown, preserve the reason in the existing decision and never infer permission to refit. For a verified real workspace, reuse that answer so a redundant read cannot silently change the promotion.

## Q2 · What survives a kill

I found no accepted mixed checkpoint. A kill between renames can leave old and new bytes on disk. The journal remains open, the operational sidecar goes last, and the reference reader checks the live sidecar digest and the judged file map (`agents/retrain_check.py:54–80,151–160,315–334,533–545,774–797`). I reran the damaged-reference, failed-replacement and kill cases, including all nine rename positions (`tests/test_retrain_histories.py:2592–2688`).

The loop now filters the judged paths and checks the selected model digest before publishing its checkpoint. The request's “before it writes anything” is too broad. Earlier files can already be in the per-swap directory when the sidecar check fails. The checkpoint is published only after the scored-row check (`agents/watcher_loop.py:3632–3643,3673–3689,1476–1503`). The same-family, different-family and wrong-model cases passed (`tests/test_practice_loop_item54.py:2227–2283`). The R1 report leak also closed in the tested cases, including failed separation (`agents/retrain_check.py:755–759`, `tests/test_retrain_histories.py:2745–2793`).

## Q3 · A rollback rename can succeed before its flush fails

I failed the second `.promote` rename with EIO, allowed the first `.before` rename to restore the only changed file, then failed the immediately following `fsync_dir` with EIO. I compared every destination against the journal's `old` hashes and the pre-run files. I also checked the stored notice (`agents/watcher_trigger_approval.py:998–1003`).

| Start | Current bytes after the faults | Notice |
|---|---|---|
| Single, switch off | 4/4 old, model and row bindings intact | “Step 6 refuses the live folder” |
| Existing pair, switch on | 9/9 old, `_reference` returned the pair | “the judged reference beside it is not whole” |

Both next scans completed and ran the pending Step 6 stand-in once. No Step 6 ran for the failed attempt before recovery. I verified readable bytes. Crash durability after a failed flush is **UNAVAILABLE**.

The rename precedes the flush (`agents/retrain_check.py:163–176`). The handler infers judged damage solely from the operational files matching the old set, and excludes singles from that test (`:261–275`). Keep the unfinished status. When all old hashes match, report that the old files are present and the flush failed. Otherwise avoid claiming judged corruption or predicting Step 6 behavior from the operational subset alone. The new-model and empty-start tests passed (`tests/test_retrain_histories.py:2820–2900`).

## Q4 · Keep the fourth difference and record it

With refitting off I changed only the live sidecar immediately after `_copy_checked` returned its verified copy (`agents/retrain_check.py:105–111`). R2 read the live digest again and refused before training (`:671–679`). With the base dispatch, check and swap sources loaded in memory from the scratch clone, the same probe ran stand-in Steps 3 and 5 before refusing at the later check (base `agents/retrain_check.py:639–646,710–713`). Neither promoted. The earlier refusal saves work. The ordinary off case passed (`tests/test_retrain_histories.py:2696–2704`).

## Q5 · Operational scope

Keep the existing comparison and promotion. I found no second evaluation gate, artificial wait or new compute cap. The second fit follows a pass and reuses the saved approach (`docs/drafts/m1_item26_landing_set_s851a/records/way_for_real_draws_s847a.diff:593–608`, `agents/retrain_check.py:705–712,741–778`). The avoidable duplication is the workspace lookup in Q1, also performed with the switch off. The practice flag separately controls training curves (`agents/watcher_dispatch.py:483–484,558–561`). Preserve that distinction.

The switch ships false (`watcher_policies.json:70–71`). First-model eligibility and switching back after a pair remain the recorded limits. The owner still holds real-draw activation. This package does not establish operational completion or measure the refit's hit rate.

## Additional finding

**2 · NEW — The refit decision loses its marker hash.** In the successful bound control, the SHA-256 of the marker bytes appeared in neither approval state nor swap journal. Dispatch passes only a boolean. The approval records the policy digest and the check records copied inputs without this marker (`agents/watcher_dispatch.py:508–516,558–561`, `agents/watcher_trigger_approval.py:847–857`, `agents/retrain_check.py:657–661,723–737`). Carry the marker path and digest from the same successful read into the existing record, or the absence/error status when no bytes were available. The analogous Chapter 13 issue is recorded separately in `docs/exchange/from_beta/X-M1-ITEM52_R3_BETA_REVIEW.md:78`.

## Evidence boundary

I activated `~/venvs/torch`, unset both halt variables for each test process, hid GPUs and ran from temporary storage with only the review clone and its tests on the project import path. Across the four changed test files I selected `refit or loop_takes_the_operational_model or failed_replacing_is_put_back or test_b140_loop_staged_name`. **101 passed, 387 deselected, 151 subtests passed.** I also ran the synthetic probes above. All 12 listed log hashes matched. I read their summaries. The supplied `swap.log:331,353` shows the CUDA fixture failure. I did not rerun the full suites or that fixture. Real training, real Steps 3/5/6, GPU voting and real draws were outside this review.
