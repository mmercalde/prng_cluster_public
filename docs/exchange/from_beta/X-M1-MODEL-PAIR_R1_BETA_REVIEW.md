## Prior record

I checked the searches in `READY_s924a.md:8–25` and `ATTACK_s925a.md:11–33`, then searched the owner logs, consolidated list, `TB_RULING_*`, `PROPOSAL_*`, chapter audits, drafts and exchange for B235, judged/reference, refit, first deployment, stale reports, practice markers, `loop_trigger` and `is_practice_workspace`. I traced the callers, readers and tests in the supplied clone. I did not search other hosts, private repositories, live runs or unrelated history.

- **ALREADY RECORDED** — `CLAUDE.md:68–96`, the M1 strategy in finding 1, `docs/TODO_CONSOLIDATED.md:634` and the saved `docs/drafts/m1_item26_landing_set_s851a/records/way_for_real_draws_s847a.diff:591–608`. The saved second fit follows a pass. The 27 December order resolves B235's open choice.
- **ALREADY RECORDED** — `ATTACK_s925a.md:167–189`, `READY_ADD_s924_final.md:5–13` and request lines 42–48 cover positional adoption, switching back, the misleading refusal nouns and the limits of the proof.
- **NEW** — A single marker read error makes the recorded adoption problem reachable in practice. Failed diagnostics cleanup and a false first-deployment notice are also reproducible. None **CHANGES A RULING**.

# X-M1-MODEL-PAIR · R1 · Before commit · 2026-12-28

Reviewed `/mnt/scratch/beta_copies/pair-r1-20261227` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Its index tree, computed in memory, is `cab5bae04b853ab483bed64e121879a6e10d088a`. Both the staged diff and supplied package hash to `79c70a1d92c230146cf427acd7c61d1f049a96476c347abd2427010050e120a1`. Code anchors below refer to that tree. Main was `8313723eeef6b74f5da5f13322662d4a513a609b`. The intervening changes are documents. The package passed `git apply --check` on main.

Main `git status --porcelain` at read time

```text
?? docs/exchange/to_beta/X-M1-MODEL-PAIR_R1_ALPHA_REVIEW_REQUEST_judged_model_beside_refit.md
```

Review clone `git status --porcelain`

```text
M  agents/retrain_check.py
M  agents/retrain_swap.py
M  tests/test_retrain_histories.py
M  tests/test_retrain_swap.py
M  watcher_policies.json
```

| Question | Position | Severity |
|---|---|---|
| Q1 · Exposure of either voter | NO OBJECTION | — |
| Q2 · Pair integrity through failure | OBJECTION | LIVE — After a practice marker read error, the loop accepted a checkpoint combining the judged model with the refit's record and scored rows. |
| Q3 · First pass affecting the refit | OBJECTION | LIVE — One failed unlink let a judged-only family report reach the live diagnostics folder without a warning. |
| Q4 · Accuracy of records and notices | OBJECTION | LIVE — A failed first promotion and rollback announced that Step 6 predicts with an old model when no such model existed. |
| Q5 · Off and enabled in practice | OBJECTION | LIVE — One failed marker read made a valid practice request run both fits and promote the refit with the switch on. |

## Finding 1 · Governing record omitted from the searches

`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87` separates retrain eligibility from acceptance of a replacement and calls for reuse. I verified the quoted decisions in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8455,8463–8465`. The full order also retains Chapter 13 sealed outcomes and Chapter 14 diagnostics for the operational model, leaves the current practice experiment unchanged and holds real-draw activation. The request conveys the substance. No extra evaluation gate follows.

## Q5 and Q2 · One read error reaches the adoption code

**Verified in four-draw synthetic practice runs.** I used `tests/test_practice_loop_item54.py:1461–1518,1522–1667` with `played(..., 4)` and the switch true. On the fault runs I raised `OSError(EIO)` once from `Path.read_bytes` for the unchanged workspace marker, only inside the call at `agents/retrain_check.py:635`. I left the classifier, approval, promotion and adoption logic intact.

| Run | Clone steps | Cycle 2 judged / operational draw counts | Result |
|---|---|---|---|
| Readable marker | 3, 5 | 1,206 / 1,206 | No pair |
| One read error | 3, 5, 3, 5 | 1,206 / 1,507 | Pair created, loop adopted the refit |
| Same error, different family winners | 3, 5, 3, 5 | 1,206 / 1,507 | Loop checkpoint combined two identities |

All three fixture runs returned 0 and passed the four-draw seal, grade and release count check. For the last run I made only the second Step 5 stand-in emit `best_model.txt` and name LightGBM in its sidecar, leaving the judged CatBoost `.cbm` in place. The two model digests differed. `load_checkpoint` accepted the copy. Its model digest equalled the judged digest, while its sidecar required the refit digest. The synthetic seal named the adopted sidecar. **Real Step 6 was not run.** Its digest check would refuse a mismatched loaded checkpoint (`prediction_generator.py:1573–1596,2285–2291`). I am reporting a mixed loop checkpoint, with no evidence of a real prediction from it.

The loop binds `loop_trigger` and the approver accepts it only for practice (`agents/watcher_loop.py:3623–3630`, `agents/watcher_trigger_approval.py:707–710`). Dispatch already identifies practice at `agents/watcher_dispatch.py:531–549`. The extra lookup at `agents/retrain_check.py:635` treats failure as permission to refit. A read error becomes a missing or malformed marker, then a refusal, then `False` (`agents/watcher_loop.py:245–253,325–334,670–678`). The new unit test fixes that answer at true (`tests/test_retrain_histories.py:2707–2714`).

The recorded G4 now matters. The judged files come first (`agents/retrain_check.py:764–768`). Adoption flattens the paths and rewrites the last sidecar to name the first model. With equal basenames the refit overwrites the judged copy. With different basenames both remain. The loop checks the rows and individual file hashes without comparing the chosen model digest to the sidecar's checkpoint digest (`agents/watcher_loop.py:3668–3686,1476–1503,1444–1472`).

**Smallest correction.** Keep an approved `loop_trigger` on the single-fit path even if a later read fails. Reuse dispatch's practice determination and never infer a non-practice request from a read failure. For pair adoption, use only the operational entries and check the chosen digest against the operational sidecar. Repeat the marker fault with different winners. Practice should still produce one fit and no pair.

**Other Q2 and Q5 results.** I found no wrong partner through the tested renames, restart, stop or rejection. The journal puts the operational record last, blocks a second promotion and retries or rolls back (`agents/retrain_check.py:125–176,235–271,315–329,769–800`, `agents/watcher_trigger_approval.py:1145–1150`). The failure and kill cases passed (`tests/test_retrain_histories.py:2614–2688`). With the switch absent or false I found no change to ordinary single-fit behavior (`watcher_policies.json:61–71`, `agents/retrain_swap.py:308–323`, `agents/retrain_check.py:635–637,723–741`, `tests/test_retrain_histories.py:2696–2704`, `tests/test_retrain_swap.py:419–430`). The objections concern the explicitly requested enabled paths.

## Q1 · Which models voted

The cut excludes the chronological targets even when 301 rows must be omitted for 300 draws. The reference must match the operational sidecar and the judged file hashes, or the live model itself faces the prefix check. That check covers the recipe, end index and both history hashes. The copied sidecar, model and scored rows are checked before voting (`agents/retrain_check.py:439–447,476–508,529–541,633–675`, `agents/retrain_swap.py:127–168`).

The challenger uses shortened histories. Its bundle must name their hashes. Both votes precede the full-history build, and the frame checks both sets of training keys (`agents/retrain_check.py:544–553,659,696–706,735–752`, `agents/retrain_swap.py:262–300`). The next-comparison and four damaged-pair cases passed (`tests/test_retrain_histories.py:2573–2611`). I found no overlap through these paths. Earlier window-search exposure remains unknown (`agents/retrain_check.py:450–456`). No hit-rate or superiority claim follows.

## Q3 · A judged report can survive cleanup

The two builds keep the same training split and extend the holdout labels on the second pass (`utils/dataset_histories.py:58–63,137–149`). The model files are moved or removed, Step 3 clears its binding, and Step 5 includes the holdout endpoint in its study fingerprint (`agents/retrain_check.py:742–752`, `run_step3_full_scoring.sh:134–149,207–221`, `meta_prediction_optimizer_anti_overfit.py:1446–1460,2854–2862`). I found no evidence of reused weights.

I repeated the judged-only `xgboost_diagnostics.json` case at `tests/test_retrain_histories.py:2731–2745`, injecting one `EIO` on that basename's `os.unlink` during cleanup. The launch completed. The live file contained my judged-only marker and `live_reports_error` was absent. Cleanup ignores errors at `agents/retrain_check.py:749`. The surviving file becomes a source for the live copy and passes the comparison against that same source (`:205–217,273–295`). A missing fresh family report is plausible because inline report failure is nonfatal (`meta_prediction_optimizer_anti_overfit.py:4348–4366`).

Move the first reports directory aside within the clone before the refit, or propagate cleanup failures except an absent directory. A failed separation must leave the previous pair in place. Extend the existing test with that one unlink failure.

## Q4 · What the notices establish

The successful check, pair record and promotion line distinguish the comparison from the unjudged refit (`agents/retrain_check.py:709–735,759–767,295–302`). I found no claim that the refit beat the operational model. The terminology issues in request limit 5 remain recorded (`agents/retrain_check.py:245–254,486–507,669–671`).

**New failure case.** Using the empty start from `tests/test_retrain_histories.py:1623–1635` with refitting enabled, I failed the rename of `pair.json` and the rollback unlink of the first judged checkpoint. WATCHER reported four of nine files new and said “The live model is the old one, whole, and Step 6 predicts with it”. Neither operational checkpoint nor operational sidecar existed. No Step 6 ran. At `agents/retrain_check.py:262–270`, unchanged absence satisfies every equality. The notice forwards those words (`agents/watcher_trigger_approval.py:998–1003`). Require an existing old record before claiming an old model remains. For first deployment say the promotion is unfinished and no operational model is available. The simpler successful rollback also says “the live model stays” on an empty start (`agents/retrain_check.py:271`).

## Evidence boundary

I activated `~/venvs/torch` and ran `pytest -k test_refit` on both changed test files in temporary storage with GPUs hidden. **35 passed, 321 deselected** on the isolated rerun. Initially 30 fixture cases stopped before launch because the inherited `TFM_WATCHER_HALT_PATH` rejects `relative_halt` (`tests/test_retrain_histories.py:1240`, `agents/safety/kill_switch.py:40–44`). That error invokes the installed alert helper (`agents/safety/kill_switch.py:59–65,126–131`). Delivery is **UNAVAILABLE**. I removed the variable only from the test processes, following `docs/drafts/m1_item45_landing_set_s799a/PROOF_LIST_i45.md:39`. No live flag or configuration changed.

I ran the additional synthetic probes above. I checked the eight supplied log hashes and read their summaries. Both `base_swap.log` and `swap.log` show the same CUDA failure at lines 331 and 353. I did not rerun the full suites. Real training, real Steps 3/5/6, GPU voting and real-draw activation were outside this review. The package remains off. No commit or push.
