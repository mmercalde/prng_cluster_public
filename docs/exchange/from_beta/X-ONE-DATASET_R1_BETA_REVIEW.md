# X-ONE-DATASET R1 · Team Beta before-commit review

2026-12-11 PST. Reviewed base `336063b536350fc85ad6420a7847d29f1d0e44b8` with the uncommitted s277a package in `/home/michael/.local/state/api-agents/worktrees/20261211-095412-s277a`. Main was at `f1fb8ca8e75a1d011d0b694e50923af8a5872e8b`. The package, seven review files and six named in-tree evidence files matched the submitted SHA-256 values. Code anchors refer to the package tree.

`git status --porcelain` at the initial package read, 12:24 PST.

```text
 M agents/watcher_loop.py
 M run_step3_full_scoring.sh
 M tests/test_item4b_input_binding.py
 M tests/test_s50c_c5_c1.py
?? docs/drafts/one_dataset_b2_20261210/
?? docs/exchange/to_beta/X-ONE-DATASET_R1_ALPHA_REVIEW_REQUEST_history_builder_and_step3_guard.md
?? tests/test_dataset_histories.py
?? tests/test_step3_history_guard.py
?? utils/dataset_histories.py
```

Main's porcelain showed only the untracked request at the initial read.

## Prior record

Alpha supplied searches, labels and search limits. I checked `CLAUDE.md:43` and `:158`, Chapter 13 audit B2, the December 2 hash ruling, the December 11 one-dataset entries, the master-list rows B-2, B57, B83, B109, B129, B135 and B137, and the B109 Beta review. I searched `docs/` rulings, proposals, chapter audits, the master list and exchanges for the findings below using the history manifest fields, late merge, result-directory selection, stale output, job specs, freshness and CLI exit terms. I used `READY_s277a.md`, `ATTACK_s268a.md` and the relevant earlier attack excerpts for the package's recorded limits.

**Finding 1 · ALREADY RECORDED · B137 sequencing.** The request's governing summary omits the owner's 09:21 follow-up. B137 follows this package as a separate change, without the interim restart. The 08:57 ruling also makes B137 a prerequisite for switching on B109. This distinguishes landing R1/R3 from enabling that route. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:509`, `:514`, `:585` and `docs/TODO_CONSOLIDATED.md:351`.

- **ALREADY RECORDED.** Chapter 13 B2, the fail-on-mismatch and fail-when-unproven rulings, the five disclosed gaps, and Chapter 13's false-success path for refused starts.
- **NEW.** The late-merge evidence defect, the WATCHER acceptance details, and the fixture results below. No `CHANGES A RULING` item.
- **Not searched.** SER8, the private repository, Drive, the rigs, live run state, or other agents' oldest work folders. Git checks covered the named base, main and the exact package.

## Positions

| Question | Position | Severity |
|---|---|---|
| 1 | OBJECTION | THEORETICAL — A verifier can return success across a rebuild of the same directory, and R1 has no production caller sharing that directory today. |
| 2 | SUGGESTION | — |
| 3 | OBJECTION | THEORETICAL — A replacement job specification can name a different history location while the probes still match, and the examined default launch generates the expected specification. |
| 4 | NO OBJECTION | — |
| 5 | SUGGESTION | — |
| 6 | SUGGESTION | — |
| 7 | OBJECTION | LIVE — The WATCHER CLI can return process success after Step 3 refuses and halts, and Chapter 13 can additionally record a retrain and start its cooldown. |
| 8 | SUGGESTION | — |
| 9 | OBJECTION | LIVE — Step 3 can merge rows from a previous invocation and publish this invocation's hashes as proof for those rows. |
| 10 | OBJECTION | LIVE — A late history change can make Step 3 exit 3 while its own manifest still says the merge history matched. |

## Reasoning

**Q1.** For the same supported frozen version at `leave_out_last=0`, the builder parses the hashed bytes, extracts `draw`, uses Step 1's split and writes the same indented JSON bytes. Truncation keeps the split and shortens the holdout. The pinned loop refactor uses the same split and encoding. A stable incomplete build fails because the old record is removed before either write and the new record appears after both. `window_optimizer.py:726`, `:737`, `:1303`, `:1315`, `:1324`, `utils/dataset_histories.py:58`, `:137`, `:169`, `:187`, `agents/watcher_loop.py:1099`.

I paused verification of A between its train and holdout reads, then completed a build of B with different train bytes and identical holdout bytes. Verification still returned `ok` for A while the directory held B. The verifier reads the record and output paths separately. R2 should keep the verified pair stable through consumption or hand off the checked bytes. `utils/dataset_histories.py:169`, `:200`, `:209`, `:224`.

**Q2.** The early and ordinary parsers agree on the supported separate-token history and mode options, including repeated options. A same-basename alias must match the defaults by hash. The check after preload and the comparison to the probe's `_RC_WANT` prevent a new pair seen at either checkpoint from silently becoming the baseline. The final probe still runs before the coordinator starts and the default worker opens the files later by path. An overlapping preload can change those bytes in between. This is recorded B-2. A persistent change can fail after dispatch. The guard cannot promise the jobs only open the checked bytes. `run_step3_full_scoring.sh:91`, `:142`, `:224`, `:294`, `:735`, `:773`, `:799`, `ramdisk_preload.sh:192`, `generate_step3_scoring_jobs.py:240`, `full_scoring_worker.py:730`, `:744`, `docs/TODO_CONSOLIDATED.md:141`.

**Q3.** The merge hashes the bytes it then parses. A persistent change to a checked worker copy or to the train bytes read by the merge makes the step refuse. Q10 covers the record left by a late merge failure. Separately, the wrapper writes a shared `scoring_jobs.json`, the coordinator opens it later, and the probes use fixed history names independent of the job arguments. In an isolated fixture I replaced the job specification at that handoff. The CPU worker opened two different histories, the aggregate was written and the step exited 0 with `matched: true` for the original pair. This is separate from the stated ramdisk and result-file cases. An overlapping explicit `on` invocation can generate different history paths in the same jobs file. That concurrent production path is an inference. Use a run-specific job file or bind the coordinator read to the generated spec. `run_step3_full_scoring.sh:385`, `:799`, `:923`, `:1106`, `:1131`, `scripts_coordinator.py:643`, `:789`, `:1208`, `generate_step3_scoring_jobs.py:438`, `:463`.

**Q4.** All seven cases should stop. Under the 08:53 ruling, the inability to show the bytes used is sufficient. The retry loop handles failed jobs. It gives no guarantee that all results from an unproven rig were discarded, and the pull can replace a localhost result. B137 is the separately ordered remedy. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:494`, `:509`, `:585`, `scripts_coordinator.py:966`, `run_step3_full_scoring.sh:845`, `:914`, `:975`.

**Q5.** I reproduced one additional refusal with right bytes. I removed only a used rig's `.ready` after scoring in a fixture. Both of its history hashes and every recorded worker open matched, yet the script exited 3 with `copies_gone`. The same probe uses the readiness sentinel after jobs as before them. A missing sentinel can indicate an interrupted reload, so preserve the refusal unless continuity is proved. Describe the missing sentinel accurately. A normal isolated run removing only that sentinel is unverified. Already-recorded cases include same-byte localhost rewrites, no-job rig exclusion, and the conservative reread when assignment counts are unavailable. `run_step3_full_scoring.sh:648`, `:694`, `:776`, `:900`, `:928`, `:949`, `ramdisk_preload.sh:203`, `:228`, `tests/test_step3_history_guard.py:399`, `:413`.

**Q6.** Fix the admitted ambiguity by naming `history_inputs.train.sha256` and `history_inputs.holdout.sha256`. The no-manifest advice also assumes the coordinator wrote none. The existing test deletes one it already wrote, and Phase 4 can pick a different directory. Ask the operator to compare the coordinator's reported manifest path with the selected run directory and check the run log. The silent-rig sentence describes the normal hard preflight and standalone exclusion. Qualify it for WATCHER's preflight, which can be skipped when unavailable and can proceed after an exception, and for standalone starts that need a responsive machine to score. Keep the recovery direction before the details in the 600-character alert. `run_step3_full_scoring.sh:943`, `:948`, `:956`, `:975`, `:1012`, `tests/test_step3_history_guard.py:433`, `scripts_coordinator.py:1047`, `:1054`, `agents/watcher_agent.py:163`, `:2429`, `:2452`, `:2463`.

**Q7.** The child exit reaches WATCHER as a failed step and stops its pipeline. The Chapter 13 standalone path and the WATCHER dispatch helper return false. The ordinary Item 6 route returns `(False, 3, 3)`. The optional walk-forward rebuild branch can abort its candidate and go to Step 6 on the live generation by design, with the shipped apply switch off. In the direct WATCHER CLI fixture, Step 3 exited 3 and WATCHER wrote the fixture halt and generated the alert, but CLI `main()` returned normally, giving process exit 0. The Chapter 13 wrapper separately reports success and updates cooldown after calling `run_pipeline`. That cooldown bug can have its own fix before the automatic retrain route is relied on. Give the outer callers an explicit failure outcome and make the CLI pass it through. `agents/watcher_agent.py:3119`, `:4540`, `:5521`, `chapter_13_triggers.py:717`, `:779`, `agents/watcher_dispatch.py:375`, `agents/watcher_loop.py:1705`, `:1764`, `:1807`, `configs/walk_forward_gate.json:6`.

**Q8.** The three reversed gates check real fixture return codes, reread counts or dispatch markers. The item 4b stand-in supplies the coordinator manifest, and the cut-out C5 fixture still distinguishes the directory selections by seed and checks both expected failures. Add a record assertion to the late-merge gate, which currently accepts the bad manifest demonstrated in Q10. Add a same-job-count, wrong-directory provenance case beside the assignment-count gates. `tests/test_step3_history_guard.py:413`, `:423`, `:433`, `:464`, `:493`, `tests/test_item4b_input_binding.py:880`, `tests/test_s50c_c5_c1.py:62`, `:72`, `:103`, `:123`.

**Q9.** Close the new proof claim attached to open point 2 before landing R3. I reran the recorded older-directory case. All current jobs opened the expected inputs, yet the script exited 0 after merging the older rows and overwrote the older manifest's proof with `matched: true` for the current histories. Those two invocations had the same seeds, so the seed-set check accepted the old rows. The assignment count check alone gives no run identity. Bind pull, verification and merge to the current coordinator's manifest before writing `history_inputs`. The shared ramdisk gap (1), stale retry result (3), SSH timeout (4) and standalone linger check (5) can stay separately tracked for this commit. Keep points 1 and 3 under B-2 and B135/B137 respectively, with B137 in its owner-ordered slot. `scripts_coordinator.py:1016`, `:1047`, `run_step3_full_scoring.sh:674`, `:824`, `:902`, `:984`, `:1226`, `docs/drafts/one_dataset_b2_20261210/test_s247a_pinned.py:119`, `docs/TODO_CONSOLIDATED.md:141`, `:269`, `:295`, `:347`, `:351`.

**Q10 · Finding 2 · NEW.** The shell writes `matched: true` and `train_at_merge_sha256` before Python's actual merge read. I tested both a replacement and a removal at that boundary. Each exited 3 without an aggregate and left the old digest and `matched: true` in the manifest. Write the actual merge-read outcome into the record, with mismatch or unproven status on refusal, and require publication of the successful record before the step can pass. `run_step3_full_scoring.sh:964`, `:980`, `:986`, `:1056`, `:1106`, `tests/test_step3_history_guard.py:464`.

**Finding 3 · NEW route evidence · Older output can escape the guard.** A fixture with a prior aggregate and a mismatched explicit history exited 3 before dispatch and left the old aggregate present. In a separate WATCHER fixture the same kind of conflicting override returned `success` and `skipped` because a previous aggregate was newer than the manifest's default inputs. The history override is applied only after that freshness decision. Step 5 accepts the fixed scored-survivor path as input. For counted reuse, require the recorded hashes of the effective histories and the aggregate, or dispatch Step 3. Test refused-start recovery with a prior aggregate present. `run_step3_full_scoring.sh:142`, `:180`, `:1015`, `agents/watcher_agent.py:1338`, `:1377`, `:2587`, `:2615`, `:2642`, `agent_manifests/full_scoring.json:6`, `agent_manifests/reinforcement.json:6`.

## Verification and disposition

**Beta position.** Hold R3 pending current-run manifest selection and an accurate merge outcome in that manifest. For counted use, require failure propagation through WATCHER’s CLI, validate evidence on a freshness skip and prevent overlapping preloads from invalidating input proof. B-2 records the shared-cache work. R1’s isolated byte and interrupted-write checks passed, with the R2 concurrency limitation above. The owner’s fail-when-unproven ruling and B137 order stand.

**Ran.** `test_step3_history_guard.py` (113 passed), `test_dataset_histories.py` (60 passed), `test_s50c_c5_c1.py` (8 passed), `test_s255a_routes.py` (7 passed), and `test_item4b_input_binding.py` (34/34 gates and 32/32 mutations detected, in an isolated copy with the submitted diff applied). I also ran the boundary checks described in Q1, Q3, Q5, Q7, Q9, Q10 and Finding 3. The package hashes and worktree status matched the initial read on recheck. I read the remaining named evidence and code paths without rerunning Alpha's full difference and attack matrices.

**Evidence boundary.** Used the torch environment with CPU-only fixtures, stubbed transports and temporary state. No real GPU, rig, SSH, SCP, fleet run or live pipeline was used. Real fleet behavior and hit rate are **UNAVAILABLE**. A wrong history or stale result can change feature and holdout labels. The direction and size of any effect on hit rate require walk-forward grading on draws the sieve never saw, against the current baseline and `k/1000`.
