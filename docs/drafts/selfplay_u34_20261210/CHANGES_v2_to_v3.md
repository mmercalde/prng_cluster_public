# Changes from DESIGN_NOTE_U34B_v2.md to DESIGN_NOTE_U34B_v3.md (s322a, 2026-12-12)

v2 sha256 `da0c6cb3f49c8b2aa6e89cf4311038c2e6d2c20282ad7fc9c3460747ee84b8d2`, base `6ccc4f3`. v3 base `e8a4953` (no diff in the cited
code files between the two; checked with `git diff --stat`). Driver: Beta's R1 review,
`docs/exchange/from_beta/X-U34B-DESIGN_R1_BETA_REVIEW.md` (sha256 `2d50b3cd8585c9d70c302ab6cee417439a66d7f610d9a3e0611872c2923dd708`).
Documents only. In v3 every change is marked **[v3 Qn]** or **[v3 F1]** where it is made.

One row per Beta point. "Agree" means Alpha takes Beta's point as written. No point is declined; where Alpha's answer goes further or
narrows it, the row says so.

## Finding 1 (ALREADY RECORDED)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| F1.1 | The file-hash policy governs the new per-run provenance, allocation and close records, and the bytes a later step verifies (`AGENTS.md:101-105`, `CLAUDE.md:158`) | Agree | Named in the governing record; new section listing each new record, how it is written and where its sha256 goes; "check by hash, never by name" | Prior record 2 (last row); 4.6 (new) |
| F1.2 | The cache-policy review's launch checks bind the rig starter (`X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`) | Agree | Named in the governing record and in step 8 | Prior record 2; 8.2 step 8 |
| F1.3 | B134 governs the pending FF edit (`docs/TODO_CONSOLIDATED.md:356`) | Agree | The FF edit for decision 1 waits on B134 and the owner's word | Prior record 2; Q7 "Text that follows"; Q12 |

## Q1 (SUGGESTION)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q1.1 | Settle how completion reaches a reconnecting worker and what starts the reaper before the CPU build | Agree | Both settled in the design: boundary at admission (3.5); cancel observer starts the reaper (4.1). Build waits for R2 | 3.5, 4.1, 8.2 step 2 |
| Q1.2 | The held-listener probe is a baseline for one queued worker; test A14 at the resolved worker count, with a late eligible worker; the coordinator sizes the backlog only for its own socket (COORD:9648-9655) | Agree | A14 runs at the resolved count with a late worker; the allocation sizes its own backlog; mutant "backlog of 1" | 2.4, A14 |
| Q1.3 | Add the budget gate: partial spend, one reset, cumulative after; no reset on REGISTER/reconnect, duplicate, older run after newer, wrong allocation, unknown run; refusal with the courtesy `shutdown` lost; mutants for the valid reset and each invalid one | Agree | New gate A23 with every listed case and one mutant per invalid reset | A23; 3.5 (the rule it tests) |
| Q1.4 | Test the first dial after completion with the route black-holed; the ordinary `connect` has no timeout | Agree. Verified: WORKER:2279-2280 (no timeout), recovery passes one at WORKER:2827 | The post-completion dial uses the recovery path's two bounds in a new routine; `_recover_session` unchanged; A23 arm (iii) | 3.1 "The dial after `trial_complete` is bounded"; A23 |
| Q1.5 | A separate idle-wait gate, including entry by transport loss; recovery ends once REGISTER is sent | Agree. v2's timer started only at `trial_complete`, so the transport-loss entry had no idle bound | Idle timer starts at every allocation-mode REGISTER; A11 gains the transport-loss entry and its mutant | 3.1 "The idle timer"; A11 |
| Q1.6 | Run the two-trial gates through the Step 1 entry point as well; distinguishable settings; each trial against its own one-trial control; check what Step 1 ingested | Agree | Stated for A6-TC3, A13, A18, A22 | 8.1 preamble; section 7 |
| Q1.7 | Keep A6's existing shutdown and signal arms; A20 compares wire payloads both ways with volatile fields controlled | Agree | A6-TC2 is separate from the existing arms; A20 rewritten | A6-TC2, A20; section 7; Q12 |
| Q1.8 | The pre-landing plan owes the owner's two-copy full proof (touches `miner/` and Step 1) | Agree | New step 4a; step 5 names the hand landing | 8.2 steps 4a, 5 |

## Q2 (NO OBJECTION)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q2.1 | Both registration routes converge before the first bind; reject a missing or wrong pair before identity maps, counts or ledger rows | Agree. Verified: COORD:9936-9949 and 10106-10118 both call `_serve_register_frame` | Written into the rule | 3.3 |
| Q2.2 | The execution-set check can still quarantine after `ok`; `ok` alone cannot authorize admission or work | Agree | Work only to `_eligible()` workers (COORD:9722-9723), which also need a confirmed boundary in allocation mode | 3.3 "`ok` is not admission"; 3.5 |
| Q2.3 | A9 drives both routes; no stale row; genuine connection unchanged; assignment only after both checks | Agree | A9 rewritten; mutant (iii) "check after the bind" | A9 |
| Q2.4 | Include a table entry excluded by the execution set; test mixed versions as the matrix defines | Agree | New gate A9d | A9d; Q3 |
| Q2.5 | An old coordinator ignores the new keys, so deployed parity stays part of the run evidence | Agree | Stated; step 6 re-check | 3.3; 8.2 step 6 |

## Q3 (OBJECTION, LIVE)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q3.1 | A worker that misses `trial_complete` (send raises, or send then EOF) re-registers with its old budget spend and warm kernels | **Agree; v2 was wrong** ("all three end in the same state"). Verified: WORKER:2672-2681 classifies a send error as transport loss without reading; `probe_output.txt:2-5` showed the reconnect | v2's sentence corrected; the gap named | 3.2 |
| Q3.2 | Make the completed run observable after reconnect; each worker confirms the boundary before its first new assignment, scoped to the prior run and the allocation, idempotent | Agree | New `trial_boundary` frame at every admission and `boundary_ack` reply; boundary record with `boundary_seq`; worker rule (applied / repeat / refused); no stripe before the ack | 1 (line 9), 2.2, 3.5 (new) |
| Q3.3 | Failing the study with a named cause when confirmation is missing also preserves the boundary | Agree; Alpha does both (confirmation required **and** a miss ends the study) | Terminal class `boundary_unconfirmed`; gate A24 | 3.5; 4.5; A24 |
| Q3.4 | Exercise readable completion, send error before read, send then EOF; prove idle, old work gone, one reset, kernel action before dispatch | Agree | A6-TC3 rewritten with three arms and four mutants | A6-TC3 |
| Q3.5 | Exercise the run-prefixed stripe fence on an admitted trial-2 connection | Agree. Verified: COORD:4018-4020 | A10 sends on an admitted, confirmed connection | 3.2; A10 |
| Q3.6 | Send `shutdown` when commit delivery fails, even if the ledger says `committed`; `trial_complete` only after delivery and clean-up are done | Agree. Verified: ledger marks committed before delivery (COORD:8705-8710); a failing sink returns `delivery = failed` (COORD:8718-8738) | End-frame table; answers v2's open request Q3 | 1 (lines 6-7), 3.6 (new) |
| Q3.7 | Keep the ledger state and the delivery cause in the result; close/reap peers that could not read `shutdown`; A22 asserts the wire decision in each arm | Agree | 3.6; 4.2 step 2 (`SHUTDOWN_NOT_DELIVERED`); A22 mutant (iv) | 3.6, 4.2, A22 |
| Q3.8 | (Consequence for decision 1) the reset depended on receiving `trial_complete` | Agree | Reset now once per `boundary_seq`, from either frame; the owner's decision is unchanged, only its trigger is made exact | 3.5 "Why the budget restart stays safe"; Q7 |

## Q4 (NEEDS EVIDENCE)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q4.1 | Exercise `keep` and `per_trial` on one VM101 card through the Step 1 path, same pid and family, with a fresh-process control | Agree. Running `per_trial` on the 3080 Ti is a test only; the owner's `keep` decision for that card stands | Step 7 and 6.1 list the three arms | 6.1; 8.2 step 7 |
| Q4.2 | Record the cache folder, its initial emptiness, the first-use compile/cache decision and the launch count | Agree | Listed; a `per_trial` trial with no new cache file and no compile time stops the rig run | 6.1 |
| Q4.3 | "Compiled kernel" follows `RawKernel` construction, so it only proves object creation | Agree. Verified: `sieve_gpu_worker.py:130-132` | Stated; the log is not used as evidence | 6.1 |
| Q4.4 | Count launches at the executor's launch seam or from GPU evidence | Agree. Seam: `_gpu_launch`, WORKER:1250-1252 | Q14 and A19 count there | Q14; A19 |
| Q4.5 | If the reset changes a governed file, measure the synced bytes | Agree. `sieve_gpu_worker.py` is governed (`scripts/gate12_parity_gate.py:184`) | Stated | 2.1 import rule; 6.1; 8.2 step 6 |
| Q4.6 | Carry the cold-path proof to ROCm before treating a fleet run as a test of the policy | Agree | New step 9a | 6.1; 8.2 step 9a |
| Q4.7 | What the first rig measurement records | Agree | List copied into step 9 | 8.2 step 9 |
| Q4.8 | L-7 stays open; the evidence is UNAVAILABLE | Agree | Unchanged | 6.1; 9 |

## Q5 (SUGGESTION)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q5.1 | Step 8 is in the right place; carry forward profile/slot resolution, device visibility and identity, 3 s stagger, detached dispatch with checked ACK and settle, exclusive cache creation, exact environment check, nonce-bound sentinel and liveness | Agree | Carry-forward list in step 8 with the launcher's line ranges | 8.2 step 8 |
| Q5.2 | Bind those records to the allocation and incarnation; keep start and release evidence by hash | Agree | Step 8; 4.6 | 8.2 step 8; 4.6 |
| Q5.3 | Include a partial-start failure in the attack | Agree | Step 8 | 8.2 step 8 |
| Q5.4 | Re-check deployed parity if governed bytes change after step 6 | Agree | Step 6 | 8.2 step 6 |
| Q5.5 | A rig-side wait record (allocation, worker, incarnation, host, pid, start time, exit code or signal, stop cause, log digest), because the dispatch shell exits after settle | Agree | Step 8; used by 4.5 | 8.2 step 8; 4.5 |
| Q5.6 | Test post-ACK death, unreachable rig, reused pid, failure before ACK; reachable-but-gone without exit evidence = `NOT RECORDED`; unreachable = `UNAVAILABLE`; both stop admission | Agree | Step 8 tests; 4.5 text | 8.2 step 8; 4.5 |

## Q6 (OBJECTION, LIVE)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q6.1 | A cancel consumed only by the serve loop can leave the allocation running while that loop waits on a hung sink, an abort or an executor | **Agree.** Verified: sink call COORD:8718-8738; `submit_abort(...).result()` COORD:8832; executor drains COORD:10732-10738 | Cancel observer thread, started first in `open()`, starts the reaper directly; serve loop is the slower path | 1 (line 11), 2.1, 4.1 (rewritten), 4.2 |
| Q6.2 | Keep the coordinator as the authority for the trial's terminal state | Agree | The reaper never writes a trial row | 2.1; 4.1 |
| Q6.3 | Keep the primary failure if reaping also fails | Agree | `primary_cause` set once; `reap_errors` separate; reap exception attached, never raised instead | 4.2 "Primary cause kept"; A22 mutant (v) |
| Q6.4 | Add the time from request to reaper start; time to final close report; `UNAVAILABLE` when peer confirmation times out | Agree | New M6; M4 extended; per-peer confirmation deadline | 4.2 step 4; 4.3; 8.3 |
| Q6.5 | Deadlines or documented outcomes for a blocked send, a queued socket that never answers, a lost rig transport | Agree | Send timeout (starting value 2 s, a setting) → `SHUTDOWN_NOT_DELIVERED`; unregistered read deadline 15 s (COORD:9646); rig ssh timeout → `UNAVAILABLE` | 4.2 step 2; 4.3 |
| Q6.6 | A12/A21 cancel during partial startup, idle between trials, with abort or commit stuck, and during close | Agree | A21 arms | A21 |
| Q6.7 | Handle partial `open()` failures | Agree | `open()` runs the close routine on what it started, records `OPEN_FAILED`, re-raises; observer starts first | 4.4; 4.5; A25 (new) |
| Q6.8 | Backstop must tell an old owner by pid **and** start time, and scope recovery to that owner's records | Agree | Owner pid and start time in the record; orphaned only if no live process matches both; reap and leftover listing scoped to that record | 2.3; 4.4; A12 |
| Q6.9 | Socket closure, worker exit and staging release as separately observed facts | Agree | Close step 5 | 4.2 step 5 |
| Q6.10 | Keep run and event ids, delivery and clean-up status and the primary exception in the result and close report, even when clean-up raises before a result | Agree. Verified: COORD:10670 drops the event | The event is copied onto the coordinator before teardown | 4.5 rows and "Carried to Step 1" |
| Q6.11 | A17 covers a death after the first liveness check, before trial-2 admission | Agree | A17 | A17; Q8 |
| Q6.12 | A22 tells abort, delivery failure and clean-up failure apart at the Step 1 ingress boundary, no next trial, original cause after reap failure | Agree | A22 arms and mutants | A22 |

## Q7 (OBJECTION, LIVE)

| # | Beta's point | Alpha | What changed | Where in v3 |
|---|---|---|---|---|
| Q7.1 | Defaulted REGISTER fields serialise on every no-allocation frame (Beta reproduced it) and fail A20 | **Agree.** Verified by reading: `to_dict` = `asdict` (PROTO:67-72) | Fields omitted when there is no allocation; `RegisterMessage.to_dict` override; A20 byte-compares both ways | 1 (line 12), 2.2, A20 |
| Q7.2 | Distinguish A6's new outcome from its explicit-shutdown and signal arms | Agree | A6-TC2; Q12 | A6-TC2; Q12 |
| Q7.3 | The FF change follows B134 | Agree | Same as F1.3 | Q7; Q12 |
| Q7.4 | Before trial 2: terminal commit, delivery, clean-up, successful Step 1 ingest/checkpoint, global zero-held, worker readiness, old readers, staging/fetch work and executors stopped | Agree. Verified: reader joins time out (COORD:10724-10725); orphan fetches only warned (COORD:10741-10745) | Q9 rewritten as a numbered list of seven; `record_ingest()` added to STEP1's calls | 2.1; Q9 |
| Q7.5 | The study stops if it cannot observe a clean boundary | Agree | Q9 opening sentence | Q9 |
| Q7.6 | Keep retained reservations for the authorized clean-up path | Agree (already v2) | Wording made explicit for failed delivery and failed clean-up | Q9 |
| Q7.7 | "Long-lived" describes the run; one barrier per study is enough for unchanged processes, but each trial still owes admission and readiness | Agree | Q12 release-barrier row | Q12 |
| Q7.8 | Per-run threshold provenance in this build: keep the compatibility name, atomic per-run file, trial result names it by run id and sha256, a mismatch fails the evidence gate, A13 checks both files | Agree | Q13 rewritten "now in this build"; step 2; A13; Q9 item 7 | Q13; 8.2 step 2; A13; Q9 |

## Other changes found while doing this (not from Beta)

| Change | Where |
|---|---|
| Anchors moved on main: B37 `:246` → `:258`, B104 `:314` → `:326` | Prior record 2 |
| FF is off limits to this session; its anchors are quoted from v2 and marked so | Prior record 2, 4; Q7; 9 |
| Message type count in the protocol pin: v2 said nine; v3 needs eleven | Q12 |
| A few line numbers in v3's own new citations were corrected after a re-read (all listed anchors re-read on `e8a4953`) | throughout |
