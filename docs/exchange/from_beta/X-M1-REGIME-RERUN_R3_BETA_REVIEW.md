## Prior record

- **ALREADY RECORDED.** I searched the owner rulings, TB rulings, proposals, chapter audits, TODO, exchanges and drafts for `X-M1-REGIME-RERUN`, B235/B236, interrupted approvals, earlier swaps, lost journals, `COPIES`, `.before`, incomplete decisions, the Step 2 pin name and history verification. I checked R1, R2, `docs/exchange/DEFERRED.md:86`, READY s949a §§1–5 and ATTACK s965a lines 15–45,50–72. The R2 double loss remains deferred.
- **ALREADY RECORDED.** `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8456,8589,8592,8616–8622` governs synthetic development, recovery, the owner's implementation question and isolation. I checked `CLAUDE.md:68–95`, `docs/TODO_CONSOLIDATED.md:577,619–620,630–631,648–650`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:467–478` and `docs/drafts/m1_regime_rerun_map_s892a/MAP_s892a.md:95–111`. B203 remains open. No change to the current experiment or substantive search was authorized.
- **NEW.** A completed rerun can hide every backup of a later interrupted rerun. I also checked an incomplete decision, an unreadable earlier journal and the pin missing from the test snapshot.
- **CHANGES A RULING.** None. I did not search other hosts, the private repository, live run state or unrelated owner correspondence.

# X-M1-REGIME-RERUN · R3 · Beta before commit · 2026-12-29 PST

I read `/mnt/scratch/beta_copies/regime-r3b-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Applying the supplied diff to that base in a temporary index gave tree `a92963fae4065d51974c269170546da3495c78f0`, with no differences from the review files. Both package copies had SHA-256 `6e4d6b05fbda0e80e5915fe9dbd9cf3cbca9b598d499a168b2a06567ff291b8b`. Request SHA-256 was `98e512b66af2614b36fef150fbcb7483f9523edf083328bb48786f46f8173a5c`.

`git status --porcelain` at first read on main `dd0ad96dfda994cdb274dd0d80f47fac2e2822c8`

```text
?? docs/exchange/to_beta/X-M1-REGIME-RERUN_R3_ALPHA_REVIEW_REQUEST_histories_apart_and_records.md
```

In the review clone

```text
M  agents/watcher_loop.py
M  chapter_13_orchestrator.py
M  scripts/practice/run_practice_loop.py
M  tests/test_b140_loop_staged_name.py
M  tests/test_b161_sealed_write_back.py
M  tests/test_practice_loop_item54.py
A  tests/test_s965a_regime_leftovers.py
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Recovery | OBJECTION | LIVE — After one successful rerun, losing only the second interrupted swap's journal produced a false `PUT_BACK`, a mixed workspace and a refused retrain. |
| Q2 · Histories and comparisons | NO OBJECTION | — |
| Q3 · Lasting refusals | SUGGESTION | — |
| Q4 · Limits, duplication and cost | SUGGESTION | — |

## Finding 1 · The earlier swap can itself be a regime rerun

R3's prior-record table leaves out B235, the source of the whole-swap recovery rule and the comparison conditions (`docs/TODO_CONSOLIDATED.md:649`). R2 cited it. Request limit 5 and ATTACK s965a line 30 consider the narrower file list of an item 26 retrain. A previous **regime rerun** also lists the survivors, window and database. Its completed cleanup leaves the journal in place (`agents/watcher_loop.py:3742–3751,3770–3785`, `agents/retrain_check.py:83–93,505–517,709–715`).

## Q1 · The second rollback reports success without restoring either changed file

**R2 status.** The single context read error now refused that start and recovered on retry. The first-rerun missing-journal test refused before sealing and recovered when the journal returned. An empty decision was rebuilt. Losing both decision and audit produced `STOPPED decision_lost` without the previous exception (`agents/watcher_loop.py:2212–2221,2412–2424,2432–2455`, `tests/test_practice_loop_item54.py:3069–3094,3201–3263`). The remaining objection requires a previous rerun.

I combined the five-draw, pause-one sequence in `tests/test_practice_loop_item54.py:2457–2469` with the two-rename kill at `:2745–2759` and the journal loss at `:3221–3241`. I approved cycle 2, interrupted cycle 4, kept the approval and decision intact, switched replay off and restarted twice. I compared SHA-256 values at the old model's seal, before a later retrain could legitimately change the files.

| Cycle 4 evidence | Restarts | Changed at seal | Next retrain |
|---|---|---|---|
| Journal intact | 0, 0 | None | Compared |
| Only cycle 4's journal removed | 0, 0 | Survivor NPZ and Step 2 pin | Refused because the recipe changed |

All eight adjacent backups had names listed by cycle 2. Its journal ended in `REMOVED`. Cycle 4 wrote a new journal containing only `PUT_BACK` and `REMOVED`, ended `COMPLETE` and left all eight backups behind. The seal named the preceding model. Both runs sealed, graded and released all five draws exactly once (`tests/test_practice_loop_item54.py:1494–1497,1513–1519`). I also reproduced the mixed result with an unreadable final `COPIES` line. I injected the damage separately. The writer flushes and syncs before promotion, and I have no evidence that killing it alone loses that line (`agents/watcher_loop.py:236–245,259–273,3748–3751`).

The rollback subtracts every name ever listed by another swap. With no current `COPIES` and no names left, it skips the restore loop and writes success. The next comparison checks the live recipe against the current pin (`agents/watcher_loop.py:3769–3785`, `agents/retrain_check.py:485–498,602–611`). This is one missing record on the supported repeated-rerun path. The approval was present throughout.

Use the current journal directly when it has `COPIES`. Otherwise consult earlier journals only for backups that actually exist. A completed cleanup cannot establish ownership of a later file at the same path. Use the existing event order and recorded hashes to identify genuine leftovers. If ownership remains uncertain, preserve the evidence and refuse before `PUT_BACK` or a seal. Keep the item 26 leftover case and add the second-rerun case above.

**Separate damage probe.** Removing only `regime_search` from a nonempty decision after the first two renames gave exits 2, 2 and `STOPPED interrupted`. The NPZ remained changed despite intact approval and `COPIES`. This was a hand edit. A nonempty decision prevents recovery from checking the approval's full step list (`agents/watcher_loop.py:2457–2468,2482–2489,2500–2503,4396–4401`). Use the approval to recognize the swap independently of that field. Keep decision binding before any fallback seal (`agents/watcher_loop.py:2272–2301,4246–4249`).

## Q2 · The shortened histories survived Step 1

I intercepted the stand-ins' actual command arguments in the eleven-draw, pause-two case. At both launches the root split held **1,206 + 302** draws. The named files held **1,206 + 2**. I checked their contents against the frozen dataset with its last 300 draws excluded and both hashes matched across Steps 3 and 5. All eleven draws passed the once-only check. The three comparisons reported live/new training endpoints **1,208/1,210**, **1,210/1,214** and **1,214/1,216**. Each reserved 300 draws and returned `not refused` (`tests/test_practice_loop_item54.py:1614–1629,2236–2241,3141–3167`).

Step 1 writes at the root (`window_optimizer.py:1395–1404`). With WATCHER and retrain histories on, the rerun builds under `regime_histories/` and verifies both hashes, dataset and cut before each dispatch (`agents/watcher_loop.py:3635–3643,3695–3713`, `utils/dataset_histories.py:187–224`). Practice supplies `step2_apply=on` (`scripts/practice/run_practice_loop.py:281`, `agents/watcher_loop.py:3204–3211`). I traced the real consumers by reading `run_step3_full_scoring.sh:227–232,432–441,502–518`, `generate_step3_scoring_jobs.py:462–474` and `meta_prediction_optimizer_anti_overfit.py:5028,5147,5186,5221–5224`. The upstream exposure in request limit 3 remains. These comparisons establish no hit-rate effect.

## Q3 · A past journal can block recovery while it stays unreadable

With cycle 4's own `COPIES` intact, I raised EIO only on cycle 2's already cleaned journal. Two starts returned 2, with no terminal record, three seals and both changed files still live. Removing the fault gave 0, 0, complete restoration at the seal and five draws handled once. I found no permanent stop from this transient fault. A persistent fault in that unrelated file blocks every attempt before rollback (`agents/watcher_loop.py:259–264,3770–3780,4190–4193`, `scripts/practice/run_practice_loop.py:771–774`). The Q1 change removes this dependency.

The pending-read retry, both post-seal read retries and the identified item 26 leftover passed. The deliberately unowned backup still refused all three starts as designed (`tests/test_practice_loop_item54.py:3124–3138`, `tests/test_s965a_regime_leftovers.py:13–52,58–85`). The existing partial-seal stop and G3 limits remain separate (`docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:477`, `docs/drafts/m1_item27_landing_set_s858a/records/ATTACK_l146a.md:29`).

## Q4 · Reuse and cost

The unconditional scan reads every previous swap journal on each undo, even with a complete current record or no backups (`agents/watcher_loop.py:3769–3776`). Restrict it as in Q1. The read failure demonstrates the extra dependency. I did not time the scan. The two history checks protect different launches (`agents/watcher_loop.py:3635–3643`). I found no new throughput cap or temporary operating limit. Full dispatch still requires practice approval and ships off (`agents/watcher_loop.py:3572–3579`, `watcher_policies.json:215–218`).

`_cycle_read` repeats the byte read and JSON parsing of `_read_or_refuse`, but preserves the error detail needed for pending records and delegates outside practice. The older helper also updates real-mode standing records (`agents/watcher_loop.py:2140–2151,2190–2202,2373–2378,2412–2424`). I would leave those caller semantics intact.

## Finding 2 · The ten-path snapshot skips the actual pin

`files_of` uses `optimal_scorer_config.json.pin.json`. Its value was always absent. `_sums` inherits the omission (`tests/test_practice_loop_item54.py:2300–2303,3041–3042`). The promoted path is `optimal_scorer_config.pin.json` (`utils/step2_config.py:118–121`, `agents/watcher_loop.py:3746–3749`). I substituted that path in memory for the paired runs above and saw its hash change at the second rename. Use `pin_path_for` in the snapshot. This also corrects my R2 description of what the ten paths covered.

## Evidence boundary

I activated the torch environment, unset both halt overrides at each launch and used the isolated review clone with temporary synthetic workspaces and stand-ins. In `tests/test_practice_loop_item54.py` and `tests/test_s965a_regime_leftovers.py` I selected `test_r2_ or test_s965a or test_second_rerun or test_kill_in_a_rerun or test_q1_two_renames or test_a_kill_after_the_old_model_sealed`. **29 passed, 108 deselected**, with four deprecation warnings. The paired fault and history probes above were additional. The read-only clone rejected incidental dispatch logging. I checked the temporary workspaces' journals, file hashes, seals and retrain records directly.

All 12 supplied log hashes matched and I read their summaries. I did not rerun the full suites. The staged whitespace check passed. Real clone creation, real steps, training, end-to-end attribution and hit-rate evidence were **UNAVAILABLE** in this review. I used no live state, rigs or cards.
