# X-U34B-DESIGN R2 · Team Beta design review

## Prior record

**Finding 1 · ALREADY RECORDED · Governing references missing from the R2 record.** Add the D6.1 checkpoint failure contract and the Step 1 resume review that exercised it. The forced flush can return after a failed write. That ruling governs Q5's new `record_ingest` proof. Also cite the Defect A report directly for the cumulative budget and the A6 shutdown and signal results. The earlier search names the Defect A submission, and the operating design cites its A6 result. Both belong in the governing table where v3 lists the certified behavior it changes. `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73–79`, `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:83–89`, `docs/TODO_CONSOLIDATED.md:154,333`, `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:158–179,320–324`.

I searched the catalog, rulings, proposals, chapter audits, master list, exchange and sync records for U-34, boundary confirmation and sequence, cancel and reaper ordering, checkpoint durability, per-run provenance and the launch checks. I checked the owner ruling, the learning-loop section, the operating design, Part B, the R1 review and the cache-policy review. The rigs, live ledgers and host run logs, ser8, the private remote, and Optuna and CuPy internals were outside the search. `CLAUDE.md:43–76,158,334–356`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318–336`, `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148–153,175–191`, `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83–96`.

| Item | Label |
|---|---|
| Option (b), A6 completion outcome, per-trial rig compilation, failed-commit and dead-worker disposition, rig starter | ALREADY RECORDED · owner decisions |
| Restart recovery after a completed trial | CHANGES A RULING · Michael decided the change to the certified cumulative rule. The two-frame delivery mechanism is NEW. |
| Missed completion, serve-loop cancellation dependency, default REGISTER bytes, provenance overwrite and launch/hash obligations | ALREADY RECORDED · R1, Part B and the cache-policy review |
| Boundary publication order and send-path coverage, cancellation during an in-flight start, and what proves the seven checks | NEW · v3 design review. The underlying Step 1 checkpoint failure behavior is already recorded. |

Owner decision 1 is at `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302–312`. The one-frame trigger at line 319 is the lead's note. The current master-list anchors are B37 at line 262, B104 at line 330 and B134 at line 360. B104 remains parked.

## Review record

- Date 2026-12-13 PST, VM101. Design base `e8a49536143b18716ab401e2ef7afb480fe52711`. Reviewed main `ec24a0bd9e95c73b80950db22a5fe5805293a420`. The source paths in Alpha's base recheck have an empty diff across those commits.
- All eight submitted draft SHA-256 digests match. The R1 review digest matches the v3 record. Below, **v3** means `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v3.md`.
- `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-U34B-DESIGN_R2_ALPHA_REPLY_persistent_workers.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Boundary and end frame | OBJECTION | LIVE — On a normal completion the fast path needs the next boundary before the design creates it, and a reconnect can reach the physical send path through a previously claimed stripe before its ACK. |
| Q2 · Budget restart | SUGGESTION | — |
| Q3 · Cancel and reap | OBJECTION | LIVE — An in-flight worker start can complete after the reaper has taken its inventory, leaving a worker alive after close. |
| Q4 · Default REGISTER bytes | NO OBJECTION | — |
| Q5 · Trial 2 preconditions and provenance | OBJECTION | LIVE — A failed checkpoint write can return normally, so the specified post-flush call site can record a successful checkpoint while trial 1 still has undurable candidates. |
| Q6 · Kernel evidence | NEEDS EVIDENCE | — |
| Q7 · Rig starter and protocol pin | SUGGESTION | — |

## Q1 · Boundary and end frame

Confirmation at admission addresses R1's missed-frame case in principle. Specify when the tuple is minted and when it becomes admissible. Sections 3.5 and 3.6 say `trial_complete` carries the same tuple as `trial_boundary`, but publish the next boundary only from `begin_trial()` after the inter-trial checks. This includes Step 1 ingest, which runs after the coordinator returns. Today the end frame goes out during coordinator teardown. Reserve the completed run's immutable next tuple once commit, delivery and commit cleanup are confirmed, then promote that same tuple for admission only after all seven checks pass. A worker can apply the reserved tuple on the fast path and report `repeat` at admission. If an inter-trial check fails, close the allocation and admit no next trial. Pin the seq-0 ACK values for a fresh worker and reconcile §2.3's pair claim with §2.2's frame fields. `v3:141–148,161–170,263–288,296–307,462–473`, `miner/range_miner_coordinator.py:10706–10725`, `window_optimizer_integration_final.py:1394–1409,2179–2198`.

Gate the actual `StripeAssignMessage` send on the current socket's confirmation. A change to `_eligible()` covers cohort selection and fresh claims. `_dispatch_pending` separately reads existing `CLAIMED` rows and sends using `fs_by_worker`, which registration populates before the new ACK. A send failure leaves the attempt outside `dispatched`, so it can be tried again against a newly registered socket. My stub check executed the current dispatch method with a pre-claimed stripe and a socket-map entry and observed one send. The v3 bypass is an inference from that path. Make confirmation belong to the bound connection and discard it on disconnect. Extend A6-TC3/A24 with a previously claimed, undispatched stripe and a reconnect whose ACK is delayed. A10's admitted-connection check covers the old run prefix independently. `miner/range_miner_coordinator.py:4012–4020,10087–10105,10257–10270,10552–10558,11718–11722,12048–12097`, `v3:279–288,567–572,586`.

The end-frame table is right for the listed commit outcomes. Keep the original delivery or cleanup cause and the recorded ledger state. Add the new provenance I/O failure to the terminal ordering in Q5. `miner/range_miner_coordinator.py:8705–8738,8802–8806`, `v3:296–307,584`.

## Q2 · Budget restart

I read the same completed boundary delivered twice as within Michael's decision 1. A23 is the right test of cumulative recovery between authorized resets, including the lost refusal frame and bounded post-completion dial. Define what rejects an older or unrelated run carrying the next numerical sequence. The `applied + 1` row currently accepts it by number and allocation alone. Test that case separately from a skipped sequence and from an exact repeat. Use the authorized completed-run tuple from Q1 and test refusing an invalid tuple before changing spend, accounting or the kernel cache. The orphan bound also needs A11's no-answer registered-wait case. A23 measures recovery, and a healthy worker can stay up across successive completed trials as intended. `v3:193–202,267–294,442–455,573,585`, `miner/range_miner_worker.py:2775–2809,2822–2845`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302–319`.

## Q3 · Cancel and reap

The observer removes the dependency on the serve thread's sink, abort and executor waits. Define a single close transition shared by the observer, partial-open error path and `finally`. A cancel can land after the launch operation starts but before it returns a PID or ACK. Register starts in progress before dispatch and resolve each against the closing allocation, including a late ACK or lost dispatch response. A21/A25 should hold a spawn across the first reap pass, then return it and prove that it is accounted for before a clean close report. Start reaping before any potentially blocking record write, and ensure a write failure cannot suppress it. V3 currently writes `CANCEL_SEEN` before setting the flag and starting the thread. `v3:105–106,311–339,373–381,583,587`, `miner/range_miner_coordinator.py:8718–8738,8832,10731–10738`, `scripts/launch_fleet_manual.sh:393–413`.

The three deadline categories are right. Give the reaper a total deadline for courtesy sends and remote commands. A socket send timeout alone leaves the framing lock wait and serial accumulation outside that timeout. The 15-second unregistered-read deadline runs on the coordinator's accepted sockets, so cancel must be able to close a silent queued socket independently. Measure time to reap start and to the final report, keeping unconfirmed release `UNAVAILABLE`. The PID-plus-start-time rule is correctly scoped. Preserve a matching owner and leave an unreadable identity or unreachable peer unresolved. Keep listener closure, worker exit and staging release as separate observations. `v3:328–369,381–382,614–619`, `miner/range_miner_worker.py:1616–1624`, `miner/range_miner_coordinator.py:9645–9655,9873–9880,10206–10227`.

## Q4 · Default REGISTER bytes

The per-class `to_dict` override is sufficient. Both send entry points call it, and the decoder filters additional fields by the destination dataclass. A pure serialization check with the proposed override on a test subclass reproduced byte equality with a fixed timestamp, emitted both populated fields and decoded with the old class. A20 still owes the actual two-way comparison through the built default route. Keep the existing A6 shutdown and signal arms. `miner/range_miner_protocol.py:67–72,214–227,234–239,263–271`, `v3:151–156,488–501,582`.

## Q5 · Trial 2 preconditions and provenance

The seven categories cover the boundary. Make two proofs explicit. Record checkpoint success from the validated installed checkpoint and pending-record state, including a legitimate empty tail. `_flush_npz_incremental` returns normally after a write or validation error, and Step 1 already has `_flush_pending_count` and durability recording. Keep the existing nonfatal behavior on the default route. For allocation mode, inject a failed write with a nonempty tail and require A15 to stop trial 2. Also track reader handles after socket eviction until actual exit. The current EOF, deadline and duplicate paths remove them from the map that teardown joins. A test should hold an evicted reader alive and prove that the boundary refuses it. Keep the global zero-held check and the authorized reservation cleanup path. `window_optimizer_integration_final.py:773–803,837–855,867–909,1394–1409`, `window_optimizer_bayesian.py:117–151`, `miner/range_miner_coordinator.py:1505–1523,8843–8847,10087–10096,10206–10227,10714–10743,11658–11668`, `v3:462–477,577`.

Allocation mode should fail closed on absent or bad per-run provenance. Preserve the default best-effort write and the compatibility basename. The existing audit write runs after the end frame. Define the allocation-mode order so an atomic per-run write failure reaches the terminal path without reporting `trial_complete`, and preserve the ledger's recorded commit and the separate evidence failure. At Step 1, validate the run ID and digest on the bytes used for the ingress decision. A13/A15 should inject a writer failure, remove a record and substitute another run's valid record, and assert that the affected trial contributes nothing to ingest and no next trial dispatches. `miner/range_miner_coordinator.py:10706–10710,10793–10836`, `window_optimizer_integration_final.py:1374–1400`, `v3:296–307,503–511,575–577`.

## Q6 · Kernel evidence

Steps 7 and 9a put the evidence in the right order. GPU evidence can be owed while the CPU build proceeds once the design issues above are resolved. At first use on CUDA and ROCm, record a positive compile or cache decision for the same family on the same PID across both trials. Validate the observation with `keep` and the fresh-process control, and treat an ambiguous decision as `UNAVAILABLE`. Folder listings and timings can corroborate the decision. The current log follows `RawKernel` construction, and `_gpu_launch` is the launch-count seam. Keep parity on the bytes actually used at steps 9a and 9. The cold-path result and speed evidence are **UNAVAILABLE**. L-7 remains open. `sieve_gpu_worker.py:124–133`, `miner/range_miner_worker.py:1250–1252,1277–1284`, `scripts/gate12_parity_gate.py:174–185`, `v3:531–547,601–605`, `docs/LEADS.md:507–515,585–592`.

## Q7 · Rig starter and protocol pin

Keep three message types. The completion frame ends the session, the admission frame preserves it, and the ACK travels in the other direction. Eleven registry entries are appropriate with declared test changes. Keep A20's default envelope and A9d's mixed-version matrix. The old decoder refuses unknown message types, so the allocation checks and deployed parity must precede sending them. `miner/range_miner_protocol.py:62–72,202–227`, `tests/test_s172_phase2_protocol.py:122–138,144–150`, `v3:141–159,424–431,571,582`.

Step 8's wait record and its four cases cover the requested exit evidence. Name the existing cache join and evidence freeze in the carry-forward list. Gate 12 joins the original cache ACK to the nonce-, slot- and PID-matched parked liveness row and rereads the process environment before release. Carry that proof into the new starter and freeze the joined evidence before logs can be reused. Test a correct initial ACK followed by a wrong PID or cache path at release and require refusal. Carry forward the distinction between a reachable worker gone with no exit evidence (`NOT RECORDED`) and an unreachable peer (`UNAVAILABLE`). Use Q3's late-start case for the wait record as well. `scripts/launch_fleet_manual.sh:393–413,538–551`, `gate12_launch.sh:406–432,487–503`, `scripts/gate12_cache_join_gate.py:19–33`, `v3:392–397,603`.

## Checks and limits

Ran Git status and diff, SHA-256 checks, targeted repository searches, and the two pure-Python checks described above after activating `~/venvs/torch`. Read the current implementation, v3, the change table and the prior evidence. The proposed loopback gates, actual worker lifecycle, cancellation timings, GPU compilation and rig behavior are **UNAVAILABLE** in this design review. No worker or pipeline was launched. The review addresses lifecycle and trial evidence. It contains no speed or unseen-draw hit-rate measurement. Michael decides whether to proceed.
