# X-SELFPLAY-ENGINE · Round 1 · Team Beta design review

## Prior record

2026-12-04 · Base read `56c5ee7a68656bad34c91d50a250dc6d29abbbf7` · Design consultation.

`git status --porcelain` at intake

```text
?? docs/exchange/to_beta/X-SELFPLAY-ENGINE_R1_ALPHA_REVIEW_REQUEST_rangeminer_as_selfplay.md
```

I searched with `rg` for `U-34`, `A6`, shutdown/reconnect, backend-owned startup, and selfplay scheduling, leases and walk-forward across the project catalog, Beta rulings, proposals, chapter records and audits, TODO, backlog, leads and exchange. I checked the named sections of `CLAUDE.md`, the authority contract, the architecture overview, the December 4 owner log and earlier Beta reviews. I traced Step 1 selection and screen admission, worker registration and shutdown, the A6 assertions, WATCHER's workspace claim and wait, the shared RAM-disk path and the trainer device profiles.

| Label | Record |
|---|---|
| ALREADY RECORDED | Backend ownership and the prerequisite PWC investigation, `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:175–191`. Persistent workers and the launch-count constraint, `docs/TFM_PROJECT_FACTS_SKILL.md:2607–2619`. U-34 and the first screen, `docs/TODO_CONSOLIDATED.md:180–181`. |
| ALREADY RECORDED | Gate-12's passing artifact, `docs/TB_RULING_GATE12_ATTEMPT9_ACCEPTANCE.md:189–200`. Terminal stop under A6, `tests/test_s172_defect_a_transport_recovery.py:1206–1235,2125–2132`. |
| ALREADY RECORDED | The authority contract and its November 24 amendment, plus the Run-4 operator-origin constraint. Both were absent from the request's governing records. See Finding 1. |
| ALREADY RECORDED | The discovery reservation and prior recommendation for a bounded report-only replay, `configs/discovery_boundary.json:2–32` and `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:43–46`. Shared RAM disk B-2 and CatBoost B13, `docs/TODO_CONSOLIDATED.md:77,156`. |
| NEW | One shared backend with a separate discovery caller, reuse across trial boundaries, and a priority lease are Alpha's proposed implementation choices. The December 4 owner words are at `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:50–57`. |
| CHANGES A RULING | Idle-only fleet use changes the November 24 operating expectation. Reinterpreting an explicit shutdown would change A6. Trial completion can be given its own lifecycle event while keeping A6's terminal-stop guarantee. Michael decides the operating contract and any change to the certified conditions. |

Outside the search were the private repository, SER8 archives, rig hosts, live ledgers, Optuna internals, and Item 7's off-tree build and proof artifacts. The PWC reads were a source spot-check. The full §7 lifecycle comparison is still due.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Shared engine | NO OBJECTION | — |
| Q2 · U-34 | SUGGESTION | — |
| Q3 · Idle-time lease | OBJECTION | LIVE — a draw arriving just after a selfplay trial starts would leave TFM's cycle waiting for the trial and its cleanup. |
| Q4 · Hardware | NO OBJECTION | — |
| Q5 · Order and first signal | SUGGESTION | — |

## Q1 · Shared engine

Use a separate, report-only selfplay runner that calls ordinary Step 1 with `--use-range-miner`. Step 1 passes the effective trial configuration, data and thresholds into `run_trial_miner`. The screen objective is handled at the Step 1 layer, where it requires the derived-anchor and holdout guards and a screen config. That is the interface for the settings supported today. Check each additional knob at its consumer before adding it to the study. A clone would add a second worker and coordinator implementation outside the evidence anchored by Gate 12. `window_optimizer.py:1891–1892,2118–2143`, `window_optimizer_integration_final.py:2072–2079,2120–2148`, `docs/TB_RULING_GATE12_ATTEMPT9_ACCEPTANCE.md:193–198`.

Give the runner its own run tree, study, ledger and artifact paths. Pass the admitted discovery input and derived artifacts through every stage. The landed admission checks apply to screened Step 1, so the runner still needs to enforce the reservation for downstream readers and imported context, caches and checkpoints. Keep the runner on the ordinary settings interface under the Run-4 origin rule. `window_optimizer.py:2239–2252`, `window_optimizer_integration_final.py:3786–3793`, `configs/discovery_boundary.json:2–32`, `docs/BACKLOG.md:567–592`.

## Q2 · U-34 and A6

Prefer (b) for the lasting design, with a backend-owned pool scoped to one authorized study or fleet allocation. U-34 is already recorded. The trial teardown sends `shutdown`, and the worker treats it as terminal. The recorded miner runs cited by B37 give no second completed trial in one process. Measure worker-process starts, GPU kernel launches per trial, trial-to-trial idle time and work completed per hour independently before crediting a speed improvement. §2.50's launch target is for GPU kernels, so process-start counts alone cannot establish it. `miner/range_miner_coordinator.py:10706–10710`, `miner/range_miner_worker.py:2634–2657,2882–2891`, `docs/drafts/item6_v1/PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md:119–142,253–255`, `docs/TFM_PROJECT_FACTS_SKILL.md:2607–2619`.

Keep A6's existing checks for explicit shutdown and signals with zero reconnects. Define a distinct, orderly trial completion that drains prior work and lets the same workers become available for the next trial under the same study. Keep ordinary bounded transport recovery distinct from both. Require a second committed trial with the expected effective settings and independent artifacts, reject late work from the prior trial, and prove that final study stop, lost ownership or a crashed study reaps workers within a declared bound. Test a stale worker that presents the **same** worker ID as a listed member. Current admission checks worker membership and the reconnect path freezes device identity. Those checks alone do not bind a surviving worker to the new study allocation. Require both frozen membership and current allocation identity before assignment. `tests/test_s172_defect_a_transport_recovery.py:1206–1235,2125–2132`, `miner/range_miner_coordinator.py:9722–9727,11693–11730`, `miner/range_miner_worker.py:2286–2301,2309–2328`.

Yes, §7 puts the PWC investigation first, before a concrete RANGE-MINER startup design. Cover startup ownership, stagger/readiness, scoped respawn, planned shutdown and orphan cleanup. The source spot-check confirms the startup entry point, per-node respawn serialization, and worker-side distinction between readiness and planned exit. Carry over the responsibility and keep RANGE-MINER independent. Bring the resulting lifecycle and evidence plan to Michael and bring the worker, coordinator and launch path to Beta before commit. `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:175–191`, `persistent_worker_coordinator.py:1157–1162,1748–1765,1794–1817`, `persistent/pwc_worker_service.py:187–219`.

## Q3 · Idle admission, handoff and resume

Use a real exclusive claim for the shared resources. A file containing the holder is useful for inspection. The claim and the foreground pending state must participate in one arbitration rule across every path using the same port, devices or RAM disk, including manual launch paths. WATCHER's existing claim is per workspace and its file descriptor is closed in children. A free claim after a parent crash does not itself establish that the port, workers, GPU or RAM disk are safe to reuse. Fence the previous owner and confirm its resource use has stopped before handoff. `agents/watcher_loop.py:412–436,1645–1660`, `miner/range_miner_coordinator.py:631–635`, `ramdisk_preload.sh:20–23`, `docs/TODO_CONSOLIDATED.md:77`.

Define idle as a reconciled foreground cycle whose required grading, pool publication and cleanup are done, with no unconsumed draw, queued or active WATCHER/operator run, regime action, actionable approval or recovery pending. A halt or indeterminate foreground state blocks admission. WATCHER should supply the pending/idle state to selfplay without exposing draw contents. Record foreground demand before it waits for resources, and check it atomically with selfplay admission and each renewal. An unchanged draw pointer is one input to that decision. `agents/watcher_loop.py:1167–1172,1393–1403,1645–1696,1718–1731`.

P4 gives foreground work first place at the **next** trial boundary. A draw can arrive during a sieve, a training job or cleanup. For shared resources, define a measured maximum time from pending foreground work to resource release, including cancellation and cleanup, and have Michael accept that bound before unattended use. Exercise arrival just after admission, during Step 1 and during a downstream GPU or RAM-disk operation, plus a parent crash. If the requirement is zero added wait, shared-resource boundary draining cannot meet it. Use resources the foreground cycle will never need or keep the shared-resource runner manual until the handoff requirement is resolved.

For restart, persist a stable study/play ID and trial number, separate retry-attempt IDs, proposed and effective settings, random seed or durable sampler state, input and boundary digests, origin and target IDs, and the last committed stage with its artifact hashes. Keep the terminal status and score keyed to the logical play. Reconcile an interruption between writing artifacts and updating the study before proposing another play. Resume the same play only from a validated checkpoint, or record the interruption and retry under the same play ID. Give a completed play one score and one sampler update. Keep failed, pruned and abandoned attempts visible for budget and coverage accounting.

## Q4 · Hardware split

The record supports RX 6600 rigs for Step 1 and CUDA for NN and selected tree fits. The selfplay GPU profile assigns XGBoost, CatBoost and NN to CUDA and LightGBM to CPU. Budget one allocated 3080 Ti today, running a single GPU job at a time, including any local Step 1 screen. Treat the second card as future capacity. Step 5's CatBoost invocation leaves `gpu_ram_part` unset, which is B13. The selfplay trainer has its own 0.2 setting. The two paths have different memory budgets. `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:51–53`, `train_single_trial.py:426–438`, `inner_episode_trainer.py:116–125,195–198,421–426`, `docs/TODO_CONSOLIDATED.md:156,181`.

Rig history limits the soak claim. The record includes the earlier PWC launch-storm fault and two later RANGE-MINER second-on-boot faults on two hosts in the November 15 sequence. Another rig stayed warm without fault in that sequence. A warm multi-trial path and repeated handoffs need their own evidence on the intended frozen execution set. Compare startup and kernel launch counts, completed trials and crash/cleanup behavior. A rig fault check without host evidence is `UNAVAILABLE`. `docs/TFM_PROJECT_FACTS_SKILL.md:2607–2619`, `docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT_DECODE_20261115.md:144–166`.

## Q5 · Order and smallest informative replay

Keep runs 1–3 and the rig sync on the recorded track. Keep the one-trial screen as the bounded development exception already recorded in B38. Take up the existing Item 7 Lane 1 recovery and review as the quick work Michael singled out at 17:32. Its first acceptance case can proceed without a selfplay runner or U-34. Put the U-34 implementation in the selfplay work after the §7 investigation, before relying on in-process multi-trial execution or the Phase-7 soak. Build the bounded runner first against one-trial Step 1 and add unattended shared-resource operation only after Q2 and Q3 are proven. The exact landing order remains Michael's decision. `docs/TODO_CONSOLIDATED.md:49,116,180–181,309`, `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:24–27,57`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:43–46`.

The smallest wiring proof is one report-only paired replay with a pinned incumbent and one predeclared challenger on a disposable fixture. Use Step 1's public route once per changed sieve configuration, then Steps 2–6 and a common grader. Include a no-op pair to check repeatability. For the first development signal, freeze both arms before opening untouched chronological targets inside `[0, 4402)`. At each origin keep every influencing input earlier than the target and seal each prediction pool before scoring. Use the same target keys and prespecified distinct `k`. Report hits and exposure in both arms, excess over `k/1000`, paired difference, failures and coverage. This measures a specific settings change on unseen draws. Repeated chronological replay tests the learning loop, and the independent Item 7 walk-forward gate judges promotion against active settings. `scripts/diagnostics/e2e_grader.py:292–307`, `configs/discovery_boundary.json:2–32`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.

## Findings outside the question rows

1. **Governing prior record omitted.** The November 24 amendment is the authority record for the continuous-discovery wording, the reserved-data prohibition and the promotion gate. Record Michael's December 4 idle-time direction against item 2 of that amendment when he settles the operating contract. Items 1 and 3 supply the grading and data rules for this design. `CLAUDE.md:58–63` and the architecture overview summarize those rules. The request also missed the standing Run-4 constraint for new callers. A selfplay caller must leave the privileged operator-origin channels alone unless explicitly reviewed. `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–29`, `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:96–110`, `docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md:36–52`, `docs/BACKLOG.md:567–592`.
2. **P5 leaves out the prediction pool step.** The cheap screen records development pool hits as a Step 1 selection score. A claim about the trained candidate's pool hit rate needs Step 6 and a sealed pool before grading. Carry that step explicitly in the full play and its resume record. `utils/step1_screen.py:353–359`, `CLAUDE.md:49–55`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md:43–48`.

## Verification

Ran Git intake checks and targeted source and record searches. The current shutdown path, A6 assertions, membership check, workspace claim and screen admission were read in source. I did not run the pipeline, a worker, a test suite or a fleet job. Runtime handoff latency, warm multi-trial behavior, current rig health and the screen's reported 30+30 execution artifacts are `UNAVAILABLE` as independent Beta measurements in this review. B38 is the tracked preparation record, and the completion account here comes from Alpha's request. This consultation reports no measured hit rate.
