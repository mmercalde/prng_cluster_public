## Prior record

- **ALREADY RECORDED.** I checked Alpha's references and searched the TB rulings, proposals, chapter audits, TODO, drafts, exchanges and local owner rulings for regime replay, rerun approval, missing or unreadable cycle records, double seals, partial promotion, policy changes, holdback and sealed write-back. See finding 1 for the omitted governing text. I read the learning loop in `CLAUDE.md:68–93`.
- **ALREADY RECORDED.** `docs/TODO_CONSOLIDATED.md:524,562,604–605,615–616,634–635` covers B123, B161, B203/B204, B213/B214, B235/B236. I checked `docs/drafts/m1_regime_rerun_map_s892a/MAP_s892a.md:100–111,125–150`, `docs/exchange/from_beta/X-M1-ITEM27_R1_BETA_REVIEW.md:42–58,76–84`, `X-B161-SEALED-WRITE-BACK_R1_BETA_REVIEW.md:65` in the same folder, and the supplied ATTACK s927a §§BREAK-1, GAP-1–4 and READY s929a lines 37–56,65–78,101–107. The earlier cooldown, WAL, temporary-copy, exposure and incomplete-credit cases are status.
- **NEW.** I reproduced incomplete rollback, incomplete promotion, repeat dispatch of one request and loss of the approved history cut. I also found an off-mode context difference.
- **CHANGES A RULING.** None proposed. **Not searched** were other hosts, the private repository, live state and unrelated owner correspondence.

# X-M1-REGIME-RERUN · R1 · Beta before commit · 2026-12-28 PST

I read `/mnt/scratch/beta_copies/regime-r1-20261227` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I recomputed its staged tree as `214e871ba27970fccaecc5a921e38ff60628ab77`. Both the supplied package and `git diff --cached --binary` hashed to `7e857d9178213ef8ac9d92c2f7cb27997045efb135a4fc55b14118073ad1ba08`. Main was `5af2b7970eccbdee00484996983abff775ea18e2`. The request SHA-256 was `80859412dd2bc8dfa33463cbe6a3cf4c2735e27f3470db84ed13870611fb5bac`.

`git status --porcelain` at first read, main

```text
?? docs/exchange/to_beta/X-M1-REGIME-RERUN_R1_ALPHA_REVIEW_REQUEST_full_rerun_practice.md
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
| Q1 · Recovery and consistency | OBJECTION | LIVE — After two renames, a kill and a lost decision left new survivors beside the old model even after restart. |
| Q2 · One approval per request | OBJECTION | LIVE — A transient read failure on retry let the same cycle and request start a second search. |
| Q3 · Held-back histories | OBJECTION | LIVE — A readable policy edit during setup let both steps use every draw despite the approved holdback. |
| Q4 · Sealed credits | NO OBJECTION | — |
| Q5 · Off and outside practice | SUGGESTION | — |
| Q6 · Limit 1 | SUGGESTION | — |

## Finding 1 · The owner's full scope and the existing recovery rules

The request's quotation at line 12 ends early. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8452–8457` also says “No new substantive search or alteration of the current practice experiment is authorized.” Lines 4573–4575 and 4686 retain the activation dependencies. B204 is landed, B203 remains open and the B213 regression case remains absent from the package. This review covers controlled synthetic development only. The practice switch alone does not settle those dependencies. See also `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:64,121–123`.

For Q1–2, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:443–458,469–478` distinguishes a waiting request from an interrupted approval and requires a stop on a partial seal. I kept that stop separate from failures to restore an **unsealed** workspace.

## Q1 · Two ways to mix old and new files

**Kill during promotion.** I used the first two changed renames from `tests/test_practice_loop_item54.py:2425–2432`, killed the approval process, removed only the synthetic cycle's `decision.json`, switched replay off as in the supplied restart case and ran the practice fixture again. Exit was 2, terminal reason `interrupted`. Only the first draw was sealed. Of the ten paths in `tests/test_practice_loop_item54.py:2294–2297`, the survivor NPZ differed from the pre-approval snapshot. The model and checkpoint were old. This required both the kill and loss of the decision.

`agents/watcher_loop.py:2135–2138,2189–2201,2414–2439` passes a missing decision as `None`. Both the cooldown exception and rollback depend on that decision still naming the rerun. The existing approval carries the request digest and steps, and the journal already lists the old bytes before promotion (`agents/watcher_loop.py:4305–4310,3667–3674,3686–3699`). Use that bound evidence to restore an unsealed interrupted swap even when the decision is gone. Reconstruct and check the decision before allowing another seal. Keep unresolved evidence recoverable.

**Missing window.** In a separate run I left an old window in the workspace and removed only the clone's `optimal_window_config.json` at entry to `_regime_back`. Approval returned 0, the old window remained byte-identical, and the stand-in sealed with the new model. `agents/watcher_loop.py:3664–3674` silently filters absent files out of the promotion list. The real reader uses that window for upstream identity (`prediction_generator.py:245–264,1824–1842`). I did not establish that a real Step 1 normally omits it or that a real seal would get credit. Check the required outputs before the first rename and take the existing failure path if any is missing. Keep genuinely optional files separate.

## Q2 · Retrying an interrupted approval

With intact records a wrong ID returned 2 with zero searches, the correct ID returned 0 with one search, and repeating it returned 2 with the count still one. I found no ordinary route around the person or practice checks in `agents/watcher_loop.py:1993–2022,2248–2281,3509–3511,4231–4249,4292–4310,4454–4460`.

I repeated the two-rename kill with the decision intact. On reissuing the **same approval command** I raised one `OSError` reading `approval.json`. The retry returned 0. The same cycle journal held two `CLONE` events, each written after opening a search. This took a command retry, with no second request. I saw no automatic retry or double seal.

`agents/watcher_loop.py:248–256,4215–4228` treats an unreadable approval as absent and discards the error. The new start removes the previous attempt's backups before opening its search (`agents/watcher_loop.py:3624–3629,3640–3655`, `agents/retrain_check.py:83–93`). In a second probe I killed at entry to `record_cooldown` after Step 6, then injected the same read error. The closed search refused reopening and the cycle stopped with `step_failed` despite an existing seal (`utils/step1_search_ledger.py:799–807`, `agents/watcher_loop.py:4310–4318,2461–2465`). A kill earlier inside the stand-in seal callback stopped at `CHILD_UNKNOWN` before the injected read.

Distinguish absent, unreadable and malformed approval or terminal records in the preamble and reconciliation. Refuse a temporary read error before writing another approval. Reconcile existing journal or seal evidence before treating a request as unused. The regression should count starts as well as final ledger lines.

## Q3 · The history cut can change after approval

With WATCHER and histories on, the control's model record ended at row 1,208 of 1,508. Both paths use `held_back`, which excludes 300 or 301 file rows to protect 300 release-ordered targets. The next check moves with the dataset, so its target set need not be identical (`agents/retrain_check.py:433–441,496–502,606–611,633,671–679`).

I repeated the damaged-policy test at `tests/test_practice_loop_item54.py:2377–2399`, replacing its invalid JSON with the same valid object minus `retrain_histories` just after clone creation. WATCHER remained selected. Approval returned 0. Step 3's train and holdout arguments and Step 5's data and holdout arguments pointed to the cycle's **1,206 + 302** rows. The new model record ended at 1,508. This measures the supplied inputs, with stand-in training.

The approval checks the whole policy hash earlier (`agents/watcher_loop.py:1786–1793,3362–3368,3398–3402`). Setup copies the file and reads the original again without checking those bytes against that hash. A missing histories block means off, leaving the full cycle paths in place (`agents/watcher_loop.py:3522,3558–3574,3629–3638`, `chapter_13_triggers.py:92–109`). Parse and copy the same bytes checked against the approved digest. A read or digest failure can use the existing `regime_not_started` path. Separately, a stable person/off configuration deliberately uses full histories. Those are the shipped defaults (`watcher_policies.json:17–20,229–232`). State the WATCHER/on qualification explicitly.

## Q4 · Credit and compatibility

I found no wrong or duplicate credit on the tested route. The grader runs in the workspace, rejects a linked database before launch and skips an absent one (`agents/watcher_loop.py:3148–3159,3179–3181`, `chapter_13_orchestrator.py:91,414–420`). The writer checks verified run, trial and study, deduplicates contributors, preserves the first result and enforces uniqueness per contributor (`database_system.py:588–619,622–664`). This assumes the workspace stays under its operator's control between check and open.

B213 logs a save failure after counting. It does not repair the missing credit. B214 accepts the ordinary Step 6 fields, including explicit null trial or study. Step 6's type check alone permits integers outside SQLite's range, which the new check rejects. I found no normal producer of such trials (`prediction_generator.py:1780–1807`, `chapter_13_orchestrator.py:122–163,518–525`).

I exercised the outstanding B213 case through the public cycle fixture at `tests/test_b161_sealed_write_back.py:412–469`. Two verified histories gave two credits. After adding the third history, the same grade file added zero. A fresh grade file added only the missing credit for the same record hash, preserving both original rows. Repeating added zero. This confirms the earlier result. The package still lacks that regression test. The practice integration test injects the generation field (`tests/test_practice_loop_item54.py:2511–2527`), so actual end-to-end attribution remains **UNAVAILABLE**.

## Q5 · Off-mode evidence

The grade command stays gated and nonpractice dispatch still refuses (`agents/watcher_loop.py:1550–1552,3510–3511,4298–4302`). In two off-mode contexts I observed `c13_interface.write_back=true`. Base `agents/watcher_loop.py:1515–1516` had only two keys. The extra key enters the saved context and its digest (`agents/watcher_loop.py:1530–1534,2751–2759,2782,4356–4357`). READY s929a line 56 describes a narrower comparison. Limit the equivalence claim to behavior and commands, or omit the extra key from off-mode contexts. The previous-rejection helper also changes for completed, failed and interrupted reruns (base line 3265, package line 3297). I found no ordinary nonpractice producer of those full-rerun states.

## Q6 · Limit 1

Keep the exposure warning, conditional on Q3. Only Steps 3 and 5 get the shortened paths (`agents/watcher_loop.py:3558–3574`). The later check's overlapping draws may favor settings selected with those draws. The direction and size are unmeasured. The 75-hit floor at k=300 applies to the **later challenger**. There is also a relative comparison at k=100 (`watcher_policies.json:61–69`, `agents/retrain_swap.py:403–414`). Report the actual overlap and compare paired reruns with and without that exposure on identical targets. Separately measure subsequent untouched sealed hit rates against k/1000. This is a proposed measurement only.

## Evidence boundary

I activated `~/venvs/torch`, ran the temporary synthetic probes above and ran B161 groups g13, g18, g26, g27, g30 and g31. **23 passed, 36 deselected**. I checked all 13 supplied log hashes and read their summaries. I did not rerun the full suites. The review clone had no unstaged diff and `git diff --cached --check` passed. Real clone creation, real pipeline steps, training, fleet operation and hit-rate evidence were **UNAVAILABLE** within this review. No live state was used.
