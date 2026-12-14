# X-U34B-DESIGN R1 · Team Beta design review

## Prior record

**Finding 1 · ALREADY RECORDED.** The request and design omit the owner's file-hash policy from the governing record. It applies to the new per-run provenance and allocation close records, including the bytes a later step verifies and consumes. The cache-policy review also names launch checks the rig starter inherits, and B134 governs the pending facts-file edit. Carry these references into the build plan. `AGENTS.md:101–105`, `CLAUDE.md:158`, `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83–96`, `docs/TODO_CONSOLIDATED.md:356`.

Searched the catalog, rulings, proposals, chapter audits, master list, leads, and exchanges for U-34, allocation identity, `trial_complete`, cumulative recovery, late results, the release barrier, kernel caching, abort/reap, provenance overwrite and file hashes. Cross-checked the local owner record, the operating design, Part B §§5 and 7, the facts file, and the earlier Beta reviews. Read the learning-loop section and the owner build order. The rigs, external archives, live ledgers, host run logs and CuPy internals were outside this search. `CLAUDE.md:43–76`, `docs/TODO_CONSOLIDATED.md:100–115`.

| Item | Label |
|---|---|
| Option (b), backend ownership, kernel policy, failed-study stop, no replacement and rig starter | ALREADY RECORDED |
| A6 gains the non-terminal completion outcome. The 180-second recovery budget restarts after each completed trial. | CHANGES A RULING · owner decided both |
| Held-listener and quarantine observations, abort wait and provenance overwrite | ALREADY RECORDED · Alpha's probes, investigation and Part B |
| Completion can be missed on the socket path that permits reuse. Cancel can reach the reaper too late. Default REGISTER serialization changes the frame. | NEW · design consequences supported by the existing paths and the serialization check below |

Owner and prior-review references are `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302–319`, `docs/TODO_CONSOLIDATED.md:258,326`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318,332–336`, `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148–153,175–191`, and `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:42–48`. B104 remains parked.

## Review record

- Date 2026-12-12, VM101.
- Alpha design base `6ccc4f3`. Reviewed checkout `e8a49536143b18716ab401e2ef7afb480fe52711`. The reviewed miner, sieve worker, PRNG registry, Step 1 integration, transport test and launcher/parity sources have no diff from the design base.
- All six submitted draft SHA-256 digests match the request. Source anchors below refer to the reviewed checkout.
- `git status --porcelain` at first read

```text
?? docs/drafts/selfplay_u34_20261210/
?? docs/exchange/to_beta/X-U34B-DESIGN_R1_ALPHA_DESIGN_REQUEST_persistent_workers.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · CPU build and gates | SUGGESTION | — |
| Q2 · Allocation identity and membership | NO OBJECTION | — |
| Q3 · Busy worker and end frame | OBJECTION | LIVE — A worker that misses the completion frame can take work in trial 2 without resetting its budget or preparing the required cold kernel path. |
| Q4 · Per-trial compilation | NEEDS EVIDENCE | — |
| Q5 · Backend rig starter | SUGGESTION | — |
| Q6 · Cancel, reap and cause | OBJECTION | LIVE — A cancel flag consumed by the serve loop can leave the allocation running when that loop is already waiting on a hung sink. |
| Q7 · Certified behavior and evidence | OBJECTION | LIVE — The proposed defaulted REGISTER fields change routine no-allocation traffic under the current serializer and fail the stated A20 compatibility contract. |

## Q1 · CPU build and gates

Settle how completion reaches a reconnecting worker and what starts the reaper before writing the CPU build. The code review can use CPU evidence for those paths. The held-listener probe gives a useful baseline for one queued worker. In its two arms, a 12-second accept gap with an 8-second budget spent 1.001 and 1.003 seconds in recovery, with one attempt each. Test A14 at the resolved worker count, including the late eligible worker, since the existing coordinator sizes the backlog only when it creates the socket itself. `docs/drafts/selfplay_u34_20261210/probe_output_s195a.txt:1–3`, `miner/range_miner_coordinator.py:9648–9655`.

Add the proposed budget gate. Spend part of a short test budget, confirm one reset for an authorized completion, then show further losses exhaust the remaining allowance cumulatively until the next authorized completion. Cover no reset, reset on ordinary REGISTER/reconnect, duplicate completion including an older completed run after a newer one, wrong allocation, and an unrecognized run for the same allocation. Exercise refusal with the courtesy shutdown frame lost. Mutants should remove the valid reset and allow each invalid reset. Test the first post-completion dial with the route black-holed. The ordinary connect call has no timeout, and the existing recovery path supplies the remaining allowance explicitly. Keep a separate idle-wait gate for a socket with no answering trial, including entry by transport loss. Recovery ends once REGISTER has been sent and then the read is blocking. These tests bound an orphan's retry and idle paths while a healthy allocation may serve successive completed trials. `miner/range_miner_worker.py:2273–2284,2661–2671,2775–2809,2822–2845,2873–2880`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:330–358,485–514`.

Run the two-trial gates through the Step 1 entry point as well as the coordinator seam. Give the two trials distinguishable effective settings. Compare each trial's 22 arrays with its own one-trial control and check which settings and provenance Step 1 actually ingested. Keep A6's existing shutdown and signal arms, and make A20 compare wire payloads in both directions with volatile fields controlled. Alpha's pre-landing plan also owes the owner-directed two-copy full proof because this build touches both `miner/` and the shared Step 1 integration. `window_optimizer_integration_final.py:1374–1409,2174–2198`, `tests/test_s172_defect_a_transport_recovery.py:2125–2132`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:475–510`, `CLAUDE.md:334–356`.

## Q2 · Allocation identity and membership

The placement is sound for the supported peers. Both registration routes converge before the first bind. Reject a missing or mismatched pair for that specific worker ID before touching identity maps, registration counts or ledger rows. The old execution-set check can still quarantine a socket that registers, so `ok` alone cannot authorize an admission acknowledgement or work. Keep the current duplicate, quarantine and frozen-cohort checks. A9 should drive both routes and assert no stale-worker row, no change to the genuine connection, and assignment only after both checks. Include a current allocation-table entry excluded by the execution set. Test mixed versions as the matrix actually defines them. An old coordinator decodes and ignores the new keys, so parity of the deployed coordinator and workers remains part of the run evidence. `miner/range_miner_coordinator.py:9936–9949,10106–10118,11620–11646,11684–11725,9722–9723,4081–4092`, `miner/range_miner_protocol.py:214–227`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:195–219,313–317`.

## Q3 · Busy worker and end frame

A6-TC3 needs to prove the entire trial boundary. The worker executes and sends results in one serial loop. If a send raises while it is busy, it returns transport loss without reading the close frame. Recovery discards old work and can register on the held listener using the same allocation pair. In v2, the budget reset, the idle timer start and the kernel reset depend on receipt of `trial_complete`. The proposed registration therefore admits a live process that may still have its old recovery spend and warm kernels. Alpha's earlier probe observed the underlying send-loss branch reconnect with the old shutdown frame, including with a last sub-stripe in flight. This review infers the new lifecycle consequence from that branch and the design. `miner/range_miner_worker.py:2438–2485,2661–2681,2718–2736,2750–2754,2822–2845`, `docs/drafts/selfplay_u34_20261210/probe_output.txt:2–5`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:172–193,330–358,462–469`.

Make the completed run observable after reconnect and require each worker to confirm it has applied the boundary before the first new assignment. Scope the confirmation to the prior run and current allocation, and make it idempotent. Failing the study with a named cause when that confirmation is missing would also preserve the boundary. Exercise readable completion, send error before any read, and successful send followed by EOF. In the continuation arms, prove the worker is idle, the old assignment and accounting are gone, the authorized budget reset occurred once, and the configured kernel action ran before dispatch. Also exercise the run-prefixed stripe fence on an admitted trial-2 connection so A10 tests the ledger lookup independently of the pre-registration guard. A late result with an old run prefix has no matching stripe in the new run. `miner/range_miner_coordinator.py:4012–4029,4091–4103,9729–9730,10391–10394,11801–11809`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:494–504`.

Send `shutdown` when commit delivery fails, even if the ledger already says `committed`. Use completion only after successful delivery and confirmed commit cleanup, subject to the remaining checks before trial 2. The ledger state is written before delivery. A failing sink returns a failed delivery event and retains reservations. Preserve the ledger state and the delivery cause in the result, and close/reap any peers that could not read shutdown. Extend A22 to assert the wire decision in each arm. `miner/range_miner_coordinator.py:8689–8738,8765–8806,10668–10672,10706–10725`.

## Q4 · Per-trial compilation

Exercise both modes on one VM101 card through the actual Step 1 path. For the same worker PID and family, compare two trials in `keep` and `per_trial` with a fresh-process control. Record the cache directory used for each trial, its initial emptiness, the first-use cache or compiler decision and the kernel launch count. The current “Compiled kernel” log follows construction of `RawKernel`, so that line alone establishes object creation. Capture the compile/cache decision at first use and count actual launches at the executor's launch seam or from GPU evidence. If the reset changes a governed file, measure the synced bytes. `miner/range_miner_worker.py:1250–1252,1277–1284,1397`, `sieve_gpu_worker.py:124–133`, `scripts/gate12_parity_gate.py:174–185`.

A VM101 CUDA result establishes the boundary and instrumentation on that stack. Carry the same cold-path proof to ROCm before treating a fleet measurement as a comparison of the required policy. The first rig measurement should record per-worker PID, allocation and run, device and stack, cache path and compile decision, phase-4 dispatch-to-code timing, faults and recorder loss counters, as well as commits, output hashes, process starts, launches and work per hour. L-7 remains open. Its recorded phase-4 tally on rrig6600 and rrig6600c was four faults in four warm runs and eight clean cold runs. It motivates the policy. The one-card and rig evidence are **UNAVAILABLE**. `docs/LEADS.md:507–510,585–592`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:416–426,448–469,536–551`.

## Q5 · Backend rig starter

Step 8 is in the right place. Carry forward profile and slot resolution, per-device visibility and identity, the three-second startup stagger, detached dispatch with a checked ACK and settle result, exclusive cache creation and exact environment verification, and the complete nonce-bound sentinel/liveness checks before release. Bind those records to the allocation and worker incarnation and retain the start and release evidence by hash. Include a partial-start failure in the attack. Recheck deployed parity against the version that will run the fleet measurement if any governed bytes change after step 6. `scripts/launch_fleet_manual.sh:35–75,168–220,228–256,390–424,487–550`, `scripts/gate12_parity_gate.py:79–104,174–185`, `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83–96`.

The existing dispatch shell waits for an early exit during settle and then exits itself. A PID liveness check later cannot recover the child's exit status. Provide a rig-side wait record tied to allocation, worker, incarnation, host, PID and start time, with exit code or signal, stop cause when observed, and the matching log digest. Test a post-ACK death, an unreachable rig, a reused PID and a startup failure before ACK. Reachable plus gone with missing exit evidence is a known loss with cause `NOT RECORDED`. Unreachable is `UNAVAILABLE`. Both stop admission when readiness cannot be proved. `scripts/launch_fleet_manual.sh:393–413,538–550`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:284–295,360–369`.

## Q6 · Cancel, reap and cause

The reap can proceed while staging remains `STILL_HELD`. Give the allocation's cancel observer a direct, bounded path to close the listener and start reaping even if the serve thread is already inside commit delivery, waiting for abort, or draining an executor. A separate reap thread supplies independence only if the trigger reaches it. §4.1 routes cancel through the serve loop and §4.4 lists flag then close. Today a sink call or `Future.result()` can block that loop before its next flag check. Keep the coordinator as the authority for the trial's terminal state, and preserve the primary failure if reaping also fails. `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:234–256,273–282`, `miner/range_miner_coordinator.py:8718–8738,8820–8832,10724–10743`.

Add the missing time from request to reaper start. M1 ends at abort recorded and M4 starts at close. Include time to final close report, with an explicit unavailable outcome when peer confirmation times out. M2 measures GPU work. A blocked send, a queued socket that never responds and a lost rig transport also need a deadline or a documented failure outcome. Extend A12/A21 to cancel during partial startup, idle between trials, while an abort or commit is already stuck, and during close. Handle partial `open()` failures from within startup. After a parent crash, ensure the backstop can distinguish an old owner by PID and start time and scope recovery to records for that owner. Keep socket closure, worker exit and staging release as individually observed facts. `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:242–282,502–512,538–544`, `miner/range_miner_worker.py:1616–1629,2332–2352,2839–2845`.

The ledger terminal record plus the delivery event's original exception is the right cause. Preserve run and event IDs, delivery and cleanup status, and the primary exception in the trial result and close report, including when cleanup itself raises before a result is returned. A17 should cover a death after the first liveness check but before trial-2 admission. A22 should distinguish abort, delivery failure and cleanup failure at the Step 1 ingress boundary, assert that no next trial starts and verify the original cause after reaping fails too. The present coordinator stores the delivery status and discards the returned event at its call site. Step 1 checks threshold provenance and assembly before ingest. `miner/range_miner_coordinator.py:1926–1945,1968–1975,8725–8738,10668–10672`, `window_optimizer_integration_final.py:1374–1400`.

## Q7 · Certified behavior and evidence

Preserve the default REGISTER frame by omitting the allocation fields when there is no allocation. The pure serialization check reproduced both extra keys with empty/zero defaults and confirmed that the old decoder drops them. Also distinguish A6's additional session outcome from its existing explicit-shutdown and signal arms. The facts-file change should follow B134. `miner/range_miner_protocol.py:67–72,214–227,263–265`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:117–127,392–408,510`, `docs/TODO_CONSOLIDATED.md:356`.

Require the prior run's terminal commit, successful delivery, completed cleanup and successful Step 1 ingest/checkpoint, along with the global zero-held check, worker readiness and proof that the old coordinator's readers, staging/fetch work and executors have stopped. Today the reader joins have a timeout and orphan fetches can remain. The study must stop if it cannot observe a clean boundary. Keep retained reservations for the authorized cleanup path. The capacity count is global and both failed commit delivery and unsuccessful discard protect their files. `miner/range_miner_coordinator.py:1505–1523,8725–8738,8834–8847,10714–10744`, `window_optimizer_integration_final.py:1394–1409`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:371–382`.

“Long-lived” describes the many-trial Step 1 run and its candidate list. One startup barrier per study satisfies the original startup-sentinel rule for unchanged worker processes. Each trial still owes its own admission and confirmed readiness before dispatch. `docs/PHASE7_PREREQUISITES.md:34–47`, `miner/range_miner_worker.py:3050–3078`.

Include per-run threshold provenance in this build. The overwrite is a recorded Phase-7 blocker, and the second trial is exactly where it recurs. Keep the compatibility basename for its existing readers. Publish each run's own record atomically and have the trial result identify its finalized bytes by run ID and SHA-256. Missing or mismatched evidence must fail the evidence gate for that trial. A13 should verify both per-run files after trial 2 and show that neither was substituted by the compatibility file. Part B scoped out the earlier staging patch. This exchange can name the per-run change explicitly for review. `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148–153`, `miner/range_miner_coordinator.py:10793–10799,10821–10836`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v2.md:410–414,503`, `AGENTS.md:101–105`.

## Checks and limits

Ran Git, targeted source searches, SHA-256 checks and one pure-Python protocol serialization check after activating `~/venvs/torch`. Read Alpha's probe source and recorded outputs. The new loopback gates, GPU behavior, committed hybrid handoff, rig behavior, bounds and speed are **UNAVAILABLE** in this design review. No workload or worker was launched and no unseen-draw hit rate was measured. This review concerns lifecycle and the integrity of future trial evidence. Michael decides.
