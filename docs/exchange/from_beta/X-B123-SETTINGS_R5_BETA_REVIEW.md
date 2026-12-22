# X-B123-SETTINGS · Round 5 · Beta code review · 2026-12-22 PST

**B166, d4 · Hold for Q3, Q4, Q5 and Q7.** The ordinary same-folder collision is blocked. After a second process took the replacement lock, I observed three separate writes by the first process in three synthetic tests. None shows two normal resumers overwriting a checkpoint.

Base read in both trees was `64f424205e899633abe820dcb9058bc385a5f14a`. Code and test anchors below refer to `/home/michael/tfm_worktrees/d4-beta-r5-20261222`. Main held the request and owner record. Initial `git status --porcelain` on main at 13:15 PST was

```text
?? docs/exchange/to_beta/X-B123-SETTINGS_R5_ALPHA_REVIEW_REQUEST_d4_checkpoint_folder_lock.md
```

The review clone's `git status --porcelain` was

```text
 M tests/attack_s393a/test_attack_s393a_merge.py
 M tests/attack_s397a/test_resume_overlap.py
 M tests/attack_s397a/test_s397a_attack.py
 M tests/test_step1_b123_published_trial_config.py
 M tests/test_step1_b123_s370a_round.py
 M tests/test_step1_search_record_stage1.py
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/drafts/d4_beta_request_20261222/
?? tests/attack_s411a/
?? tests/attack_s418a/
?? tests/attack_s428a/
?? tests/b123_d4_lock_probe.py
?? tests/b123_d4_s424a_fork_helper.py
?? tests/b123_d4_s434a_launch_helper.py
?? tests/test_step1_b123_d4_s409a_lock.py
?? tests/test_step1_b123_d4_s424a_ofd.py
?? tests/test_step1_b123_d4_s434a_launch.py
?? tests/test_step1_b123_d4_s434a_m10.py
?? utils/checkpoint_folder_lock.py
```

## Prior record

I searched `docs/`, including the TB rulings, proposals, chapter audits, consolidated list and exchange, for B166, X-B123-SETTINGS, checkpoint locks, OFD, two resumers, D6.1/D6.2, `search_raised`, post-publication loss, Optuna schema writes and the threshold gate. I checked the cited sections of `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF), including the approved block at RF:4482–4492.

1. **ALREADY RECORDED · Governing material missing from the request's search results.** `docs/SESSION_CHANGELOG_20260729_PHASE5_D6_1.md:225-238` gives the original nonfatal D2 contract. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:128-146` limits certified recovery and clearing to single-trial parallelism. It does not exempt every partition study write from d4. RF:2360 adds the early take and self-check. RF:4489–4492 already settles the two test repairs and reserves the refusal wording for the owner after Q7.
2. **CHANGES A RULING · Already authorized.** RF:2405 makes lost ownership fatal and judges the outcome on disk. RF:4488 grants this round alone despite `docs/exchange/RELAY_PROTOCOL.md:53`. The tentative entry at request line 67 is resolved.
3. **ALREADY RECORDED.** `docs/exchange/LEDGER.md:139,144,146,152-154`, `docs/exchange/DEFERRED.md:43-44,54`, R4 request lines 127–130, Gemini X-B123-D3 R1 lines 149–151, `docs/TODO_CONSOLIDATED.md:398,416,422` and RF:1299–1312,2623,2756,2782 cover the thread, collision, shared temp name, B148, launch proof and U-34. Serial recovery and the earlier deferred questions stay separate.
4. **NEW.** The three measurements in Q3–Q5 and the unnamed directory failure in Q7. I found no prior disposition of those exact cases. I did not search remote machines, private archives, unrelated owner logs or live data.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · One live run per folder | NO OBJECTION | — |
| Q2 · Child inheritance | NO OBJECTION | — |
| Q3 · D2 exception and loss outcome | OBJECTION | LIVE — A trial-end I/O failure after takeover let the displaced process commit a search-ledger row. |
| Q4 · Writes after publication | OBJECTION | LIVE — The displaced process installed two settings files after the finalizer had returned. |
| Q5 · Optuna 4.4 coverage | OBJECTION | LIVE — Automatic resume initialized an interrupted study file after takeover, before the storage wrapper existed. |
| Q6 · Concurrent F2 | NO OBJECTION | — |
| Q7 · Refusals and wording | OBJECTION | LIVE — A full disk at checkpoint directory creation produces an unnamed error instead of the storage refusal. |
| Q8 · Other holds | NO OBJECTION | — |

## Evidence and scope

I checked all 26 file hashes against request lines 78–103 and verified all 19 entries in `docs/drafts/d4_beta_request_20261222/SHA256SUMS`. Package SHA-256 was `2239b23adbbcd285654744414a3f630c51d3c411d1a46a96c94fa9b809c6b2a2`. The request in that manifest matches main. `git diff --check` was clean. **UNAVAILABLE** in the specified clone was `docs/drafts/d4_refit_20261219/`, including READY_s434a, its full inventory, evidence and ruling extract. I used RF directly, READY_s540a and the submitted tests. I cannot certify the missing READY's verbatim D2 text, timings or 700 launches.

I activated `~/venvs/torch` and ran CPU-only tests with temporary data, bytecode and pytest cache disabled. Both overlap cases, both other flipped tests, the named F2 test, three M10 cases and eight selected s409a cases passed. The launch suite at one repetition gave 34 passes and the OFD suite 32. **UNAVAILABLE** in each was forkserver. Both tests failed at Python's `multiprocessing/forkserver.py:138` with EPERM on listener bind, before testing inheritance. Alpha reports 105 launch and 33 OFD passes on the earlier base (`evidence_s540a/suites_table.md:14-15`). I did not rerun the 90-file matrix, a pipeline, any production worker, or the deferred timed U-34 run.

For Q3–Q5 I used three throwaway wrappers around `tests/attack_s418a/s418a_writes.py:78-104,170-190,257-284,336-349`. Its synthetic coordinator and trial stub are in `tests/test_step1_b123_published_trial_config.py:147-169,184-203`. Each wrapper used a separate temporary root. Each replaced the lock by rename, waited for the helper process to report `TAKEN`, then compared against the snapshot taken at that point. The tests exercise the same loss model as Alpha. They do not estimate how often loss happens.

## Reasons

### Q1 and Q6 · Exclusion and concurrent F2

WOIF = `window_optimizer_integration_final.py`, WOB = `window_optimizer_bayesian.py`, WO = `window_optimizer.py`, LOCK = `utils/checkpoint_folder_lock.py`.

WOIF:1196-1206,1231-1238 takes before fresh use or recovery. WOIF:3325-3340 refuses parallel resume. WOIF:3500-3516,4146-4157 takes the fresh parallel folder before partitions and uses the same ID on return. LOCK:383-406,409-431,510-555 checks the taking process and the descriptor and path against the saved device and inode. Under the existing lock file, I found no second checkpoint writer. This conclusion excludes deliberate replacement and the stated interval between verification and the write.

The two pause points, refusal, unchanged bytes and recovery after SIGKILL are the right evidence (`tests/attack_s397a/test_resume_overlap.py:81-116`). The other probes check the original writer and a resumer during finalization (`tests/attack_s393a/test_attack_s393a_merge.py:133-147`, `tests/attack_s397a/test_s397a_attack.py:182-199`). The F2 test tries both competitors and checks nonzero exit, unchanged state and no publication (`tests/test_step1_b123_s370a_round.py:215-233`). That proves no retry inside the invocation. It cannot establish a future restarter's policy. WOB:490-518 also isolates the temp file with exclusive creation and replacement. Both binding tests passed (`tests/test_step1_b123_d4_s409a_lock.py:849-887,914-926`).

### Q2 · Children

LOCK:200-226,383-397,432-433 serializes Python fork against acquisition, closes inherited descriptors in the child and requests close-on-exec. WOIF:3914-3917,3964-3966,3988 uses fork. The test checks that a third process is denied before the kill and succeeds while a child is still alive (`tests/test_step1_b123_d4_s434a_launch.py:149-185`). I found no supported child retaining the lock. Describe the 35 cases as launch patterns. Some call production functions and others reproduce the call with a sleeper, including the partition stand-in (`tests/b123_d4_s434a_launch_helper.py:6-16,43-54,66-109`). Forkserver has Alpha's evidence and the exec mechanism, with the local limitation above.

### Q3 · The flush rule is sound, the outcome is not met

WOIF:801-818,829-839,860-873 and LOCK:579-614 implement the exception for a flush that reaches its write check. A no-op can return earlier. I would say “before writing” in place of “first” in the rule. A detected loss exits without unwinding. The gap is an exception **before another check runs**.

With `--search`, I intercepted only the rename of `optimal_window_config.tmp` at WOB:1697-1701. After takeover I raised `OSError(EIO)` for that rename. The callback runs after Optuna's trial update (WOB:2602-2605 and installed `optuna/study/_optimize.py:172`). WOIF:4464-4471 went straight to WOIF:2476-2487. Trace event 83 was an INSERT at `utils/step1_search_ledger.py:923-935`. An immutable read of the temporary database found one `search_raised` row with the injected error. Exit was 1 with **zero** B148 refusals. This was a separate SQLite write after a failed config operation. No credit was awarded.

Check ownership at entry to `record_uncredited`, before even constructing the database. Test the callback exception with and without a search, plus an intact-lock control that still records the error. The existing loss tests at `tests/attack_s418a/test_s418a_p1_runs.py:157-170` inject inside the trial or at binding, where another guarded Optuna call can intervene.

### Q4 · The first write after publication is missing from the sweep

I wrapped the real finalizer, waited for it to return successfully, injected loss, then returned its artifact unchanged. WOIF:4670-4671,4685-4697 calls the settings writer after publication with no intervening check. WOIF:3223-3234 and WOB:1283-1291 installed both `step1_published_trials/<generation>.json` and its SHA-256 sidecar. Only then did WOIF:4742-4744 refuse at coverage, exit 1. Those were the only two changed output files relative to the takeover snapshot.

This is a new operation after the generation was committed. The sweep allows **anything** under `.s172_accumulator/` for the publication case (`tests/attack_s418a/test_s418a_p1_runs.py:70-73,103-109`). Check again before the settings pair and test loss at finalizer return with both paths required absent. The committed generation should remain intact.

I found checks for the subsequent groups at WOIF:4742-4744,4775-4778,4787-4789,4825-4826,4852-4861 and WO:1186-1200,1397-1402,1434-1437,1452-1455,1503-1506,1514-1518. Pending and link are two inserts sharing a check (`utils/step1_search_ledger.py:1026-1039,1045-1059`), as are the two history files. Describe the guarantee per group. L4 covers the marker directory creation.

### Q5 · Storage methods versus opening storage

The wrapped study covers the public mutators I found in installed Optuna 4.4.0 (`optuna/storages/_base.py:52,78,92,112,231,253,346,378,402,424`, LOCK:625-663). The M10 tests confirm the new-trial case (`tests/test_step1_b123_d4_s434a_m10.py:87-100`). Adding another method name cannot cover this counterexample.

I selected automatic study resume with no name, provided an empty `optuna_studies/window_opt_123.db` to model interrupted creation, and injected loss immediately after WOIF:4175-4176 set the run folder. WOB:2239-2265 opened the candidate before WOB:2431-2440. The first SQL event after loss was `CREATE TABLE studies`. The empty file became **114,688 bytes**. The candidate was rejected and the process refused at `Optuna create_study`. This affected an examined candidate, not a completed trial in an accepted study.

Installed `optuna/study/study.py:86,1404`, `optuna/storages/__init__.py:39-50` and `optuna/storages/_rdb/storage.py:234-242,1044-1054` explain the schema initialization. Check before each candidate open. Named-study preflight also uses a writable loader before the take (WOIF:2224-2228,3378-3380). Use a read-only inspection there if preflight must be side-effect free.

**Recorded partition limit.** The early take does not guard the shared study or history backfill. WOIF:3685-3692,3722-3740,3822-3853,4091-4096,57-81 precede WOIF:4175-4176. `tests/attack_s418a/test_s418a_lock_unit.py:294-315` already records the missing child context. By inspection the blanket three-file claim cannot include this phase. This is separate from checkpoint exclusion and descriptor inheritance. No parallel run was attempted.

### Q7 · Refusals

- **Busy and nonlocal.** LOCK:268-286,366-371,409-417 refuses an untrusted mount before normal directory creation and a busy lock before overwriting the holder. The nonlocal test passed with synthetic mount data (`tests/test_step1_b123_d4_s409a_lock.py:212-226`). A rejected run can already have repaired a prior search link or marked a switched output root (WOIF:3348-3352,2104-2107,3380,2312-2324 and `utils/step1_search_ledger.py:1064-1098`). Limit the promise to the protected work.
- **Unsupported and storage.** Injected EINVAL on the lock call left an empty lock file, as expected from LOCK:397-406,418-431. A failed holder write can also leave metadata (LOCK:440-455). Injected ENOSPC at LOCK:370 escaped as plain `OSError` with no B148 cause. Translate directory creation failures to the storage cause. LOCK:388-389 also rereads the holder outside error translation. An empty record returns an empty mapping (LOCK:303-308), while WOIF:1022-1025 indexes `pid`. Cover that re-take as well.
- **Lost and holder text.** Detection stops the process at LOCK:599-614. The Q3–Q5 observations preceded detection. LOCK:311-341 treats an unreadable process record as proof of death and an empty record as proof of timing. L5 itself contradicts the latter. Say “holder unknown” or “liveness unverified” when that is all the evidence supports.
- **WATCHER.** Remove the unconditional promise from the five messages and corresponding comments (LOCK:37-39,109,128-129,286,381,395,415-416,426-427,522-523,550 and WOIF:1019). Suggested wording is “Step 1 stopped. B148 policy calls for owner escalation without automatic retry.” The tested explicit failure **does** escalate today (`agents/watcher_agent.py:3147-3160,1694-1714` and the passing `tests/test_step1_b123_d4_s409a_lock.py:378-408`). I found no cause-specific handler in `agents/`. The generic limit of three at `agents/watcher_agent.py:447,2075-2083,2235-2238` is not evidence of three retries on this refusal. Keep the cause token and test behavior independently of the English sentence.

### Q8 · Other findings and limits

1. **ALREADY RECORDED.** The discovery registration and extracted-closure failure are landing work under RF:4489-4492. Preserve the exact comparison (`tests/test_discovery_boundary.py:1857-1861,2031-2035`). Supply the missing no-folder fixture (`tests/test_s172_threshold_propagation.py:149-157,230-255`, WOIF:4172,4235-4236) and show M1 killed again. I read Alpha's outcomes in READY_s540a:64-67. No independent pass is claimed.
2. **Limits.** L1–L3 fit the identity checks, hook and same-process reuse (LOCK:208-226,385-389,525-555). L4, L5 and the partition qualification are addressed above. U is correctly deferred (WOIF:3510-3516, RF:2756,2782). The relative-root warning needs narrowing. WOIF:542-545 and `utils/checkpoint_d6_2.py:469-474,488` produce an absolute path. Changing directory alone cannot redirect a check on that saved path. Resolving the relative environment variable again after a directory change is a different case.

No additional commit hold beyond the positions above. No production files changed.
