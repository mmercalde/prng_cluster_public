## Prior record

- **ALREADY RECORDED.** I checked the R2 request, the inherited R1 request and review, READY s936a §§41–58,75–118 and ATTACK s942a lines 10–35,85–103,147–165. I searched the local owner rulings, TB rulings, proposals, chapter audits, TODO, exchanges and drafts for rerun approval, repeated search, interrupted promotion, missing journals, abandoned contexts, decision loss and overwritten histories. I read `CLAUDE.md:68–95` and `docs/drafts/m1_regime_rerun_map_s892a/MAP_s892a.md:99–111,125–150`.
- **ALREADY RECORDED.** `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8456,8522–8529` permits controlled synthetic development and this correction round. No new substantive search or change to the current experiment. `docs/TODO_CONSOLIDATED.md:562,604–605,615–616,634–635` covers B161, B203/B204, B213/B214 and B235/B236. B203 remains open.
- **NEW.** I reproduced loss of the history cut with unchanged settings, a mixed workspace after recovery, a decision rebuild exception and a second search start after deleting two records.
- **CHANGES A RULING.** None. **Not searched** were other hosts, the private repository, live state and unrelated owner correspondence.

# X-M1-REGIME-RERUN · R2 · Beta before commit · 2026-12-28 PST

I read `/mnt/scratch/beta_copies/regime-r2-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I recomputed staged tree `5dd2fb3c2c068304d6bc4ced8693406f666a0c0d`. The supplied diff and staged binary diff both hashed to `7c68accb8b0964c21eae805658d702bdb5d3f5f950ea6843ce414813a42a2b9c`. Main was `392175e021f6482cb98d428b3dd298c43223159c`. Request SHA-256 was `7cb39f10b4770a7dee3d2186213df641aadfb387f63184e8ba6ede602b7b7ee4`.

`git status --porcelain` at first read on main

```text
?? docs/exchange/to_beta/X-M1-REGIME-RERUN_R2_ALPHA_REVIEW_REQUEST_recovery_and_one_yes.md
```

Review clone

```text
M  agents/watcher_loop.py
M  chapter_13_orchestrator.py
M  scripts/practice/run_practice_loop.py
M  tests/test_b140_loop_staged_name.py
M  tests/test_b161_sealed_write_back.py
M  tests/test_practice_loop_item54.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Recovery | OBJECTION | LIVE — One context read error after a kill bypassed rollback and left new survivors beside the old model through two restarts. |
| Q2 · One yes | OBJECTION | THEORETICAL — Repeating the command started the same search again only after I removed both the approval and the swap journal before Step 6. |
| Q3 · Held-back draws | OBJECTION | LIVE — Step 1 writes over the shortened histories, and all three subsequent comparison attempts in the synthetic probe were refused for overlap. |
| Q4 · Off and outside practice | SUGGESTION | — |

## Finding 1 · The existing recovery limits apply during a swap

The R2 summary leaves out B236 limit 39 and G3. See `docs/drafts/m1_item27_landing_set_s858a/records/READY_i27_s819a.md:178–182` and `ATTACK_l146a.md:29` there. Context and audit read failures stopping a cycle are known. The new consequence is that an abandoned cycle can own an unfinished swap. `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:467–478` reserves abandonment for no work or pinning only and distinguishes an interrupted approval from a waiting request. I counted the prescribed partial-seal stop as expected.

## Q1 · Recovery can skip the swap

I used the two-rename kill, ten-path snapshot and replay-off restart from `tests/test_practice_loop_item54.py:2294–2297,2739–2753,2773–2794`. Plain decision loss now passes. The required-file check also precedes promotion and reads the copy's manifest (`agents/watcher_loop.py:3715–3727`).

**One transient error, no file lost.** I raised one EIO reading the interrupted cycle's `context.json` inside `_context_of`. The practice run returned 2 twice. Cycle 2 became `ABANDONED_BEFORE_GRADE / no context`, cycle 3 stopped at `practice_release_unsettled`, and only the first draw had a seal. The journal ended at `COPIES`. The survivor NPZ alone differed from the snapshot. The model and checkpoint were old.

`agents/watcher_loop.py:248–256,2215–2217,2131–2139,4145–4157` discards the read error in practice and abandons the cycle before checking approval. Refuse that read error before writing a terminal record. If context is absent and there is approval or swap evidence, preserve the interrupted cycle for recovery. Test that the next clean start restores all ten paths and seals once.

**Separate damage probes** used the same kill, one change per workspace.

- A parseable `decision.json` containing `{}` produced `STOPPED interrupted` with the NPZ still changed. The approval's full steps are consulted only for `dec is None` (`agents/watcher_loop.py:2442–2443,2463–2470,2481–2484`). Use the approval to identify the swap even with an incomplete decision. Keep the binding check before sealing.
- Removing only the swap journal produced exit 0, `COMPLETE` and a new `PUT_BACK` entry while the NPZ still differed. READY s936a line 104 covers a journal never written. Losing it after promotion is different. `agents/watcher_loop.py:259–272,3745–3753` treats absence as zero copies, then records success. Where the existing adjacent backups show work began, preserve them and refuse an unprovable rollback (`agents/retrain_check.py:83–93,125–135,163–176`).
- Removing the decision and its audit restored the files but raised `UnboundLocalError` on both starts. No terminal record was written. When `regime_audit` raises before assignment, the handler reads `dec` before it exists (`agents/watcher_loop.py:1821–1826,3453,2420–2435`). Initialize it before the try or handle the refusal without inspecting it.

I saw no duplicate seal. The LIVE position rests on the single read error. I did not establish that a kill alone deletes durable records.

## Q2 · The original retry is fixed

The single-error retry test passed. The preamble checks the approval, terminal record, journal and seal boundary. A normal first yes precedes the journal and Step 6 boundary (`agents/watcher_loop.py:4270–4282,4364–4369,3673,3593`, `agents/retrain_check.py:83–93`). I found no honest first yes rejected as used.

With only the approval removed after the kill, the practice command twice returned 0 saying it was waiting. The manual command has the stronger guard. Align the waiting message with that refusal so the operator knows which record is missing (`scripts/practice/run_practice_loop.py:448–464,631–644`, `agents/watcher_loop.py:4273–4276`).

With **both** records removed, the first journal had already shown a `CLONE` after opening the search. Steps 1–5 still showed ended in `children.jsonl`. I counted a fresh successful `open_search` on retry with the same cycle, request and search ID. Approval returned 0. This was two starts, one ID and one seal for that target. I found no normal producer of that double loss. The existing step events can distinguish this case from a first yes, excluding the ordinary grade event (`agents/watcher_loop.py:1073–1089,1183–1197,3697–3705,4270–4286`). This row holds nothing.

## Q3 · Step 1 replaces the files before Steps 3 and 5 read them

Both policy-edit tests passed. The digest check protects the settings. The shortened histories are built **before Step 1**, in the copy's root, and only their paths are passed onward (`agents/watcher_loop.py:3573–3579,3596,3616–3621,3674–3689`, `utils/dataset_histories.py:31–32,169–183`).

The Step 1 manifest selects the Bayesian window optimizer. It splits the full frozen dataset and writes those same two names in its working directory (`agent_manifests/window_optimizer.json:21–29,253–258`, `window_optimizer.py:2760–2785,1018,1373–1406`, `agents/retrain_check.py:575–583`). The supplied Step 1 stand-in omits those writes. Checking the Step 5 path prefix cannot detect replacement at the same path (`tests/test_practice_loop_item54.py:2227–2236,2922–2925`).

I extended the stand-in in memory to write just that 80/20 split after its normal Step 1 work. WATCHER and histories stayed on. The policy hash matched the approved digest. Before the write the files held **1,206 + 2** draws. Afterward they matched the cycle files byte for byte. Both Step 3 and Step 5 command pairs pointed to **1,206 + 302** draws. Approval returned 0 and the stand-in model record ended at 1,508 (`tests/test_practice_loop_item54.py:1552–1568,1614–1629`).

Repeating with the seven-draw, pause-two setup of `tests/test_practice_loop_item54.py:2482–2503`, the run finished, but the next three retrains refused comparison because the model had seen 298, 296 and 296 reserved draws. The overlap check worked (`agents/retrain_check.py:493–502,606–611`). B235 already predicts that delay for an all-draw model. Here it occurs with the holdback requested.

Keep the shortened histories in a separate directory inside the copy and pass those paths to Steps 3 and 5. Reuse the existing history verification against the approved cut (`agents/retrain_check.py:618–621,652–653`). Include Step 1's normal writes in the stand-in and check the actual input hashes and subsequent comparison. No hit-rate effect was measured.

## Q4 · Narrow the equivalence claim

I found no ordinary change to off-mode grading or nonpractice dispatch. The saved context loses the extra key, the grade flag needs practice and a saved policy, and full dispatch still requires practice approval (`agents/watcher_loop.py:1530–1534,1550–1552,2796–2802,3556–3558,4357–4361`). The coordinator accepts full decisions according to the saved context (`scripts/practice/run_practice_loop.py:436–443`).

Include both practice exceptions from ATTACK s942a line 164. The preamble also refuses an unreadable **cycle** and a **missing** approval with usage evidence, even with replay off (base `agents/watcher_loop.py:4079–4086`, package `:4270–4282`). Separately, direct Chapter 13 callers explicitly enabling sealed write-back get B213/B214 regardless of the loop switch (`chapter_13_orchestrator.py:150–163,408–415,518–525,540–542`). The new public-cycle missing-credit test passed (`tests/test_b161_sealed_write_back.py:1096–1112`).

## Evidence boundary

I activated the torch environment and unset both halt overrides at each test launch. I interrupted an initial selection to redirect B161 fixtures to temporary storage. The completed selection passed **9 tests, 168 deselected** covering g32, lost decision, changed pending, retry after two renames, both policy edits, fallback seal after failure, off context and outside practice. The additional probes used temporary synthetic workspaces and stand-ins. The sandbox refused incidental dispatch logging in the read-only review clone. I read the refusal reasons from the synthetic cycle records and output.

I verified all 12 listed log hashes and read the summaries. I did not repeat the full suites. The clone had no unstaged diff and the staged whitespace check passed. Real clone creation, real steps, training, end-to-end attribution and hit-rate evidence were **UNAVAILABLE** within this review. No live state, cards or rigs were used.
