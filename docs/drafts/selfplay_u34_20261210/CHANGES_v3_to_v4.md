# Changes from DESIGN_NOTE_U34B_v3.md to DESIGN_NOTE_U34B_v4.md (s336a, 2026-12-13)

v3 sha256 `970d7dc9aca02b310bda2f29800876b136243dba884e18b8feddc35705c9da37`, base `e8a4953`. v4 base `73e0f5d` (no diff in the cited code
files between the two; checked by s333a with `git diff --stat`). Driver: Beta's R2 review,
`docs/exchange/from_beta/X-U34B-DESIGN_R2_BETA_REVIEW.md` (sha256 `fe6f5b4ea68b6aa98930c9e060191d5357679662f65e3e2872bbbc072f7fcfb7`), after
s333a verified its three LIVE objections against the code (`VERIFY_R2_LIVE_s333a.md`, copied into this folder unchanged). Owner ruling
2026-12-13 16:33, item 2 (quoted from brief s336a).

Documents only. No code, no test run. In v4 every change is marked **[v4 Qn]** or **[v4 F1]** where it is made. "Agree" means Alpha takes
Beta's point as written. No point is declined.

**Structure change.** v4 opens with `## Prior record` (CLAUDE.md "Prior record first"); v3's header, owner quote and decision table move
to a new section "About this version" right after it.

## Finding 1 (ALREADY RECORDED)

| # | Point | Alpha | What changed | Where in v4 |
|---|---|---|---|---|
| F1.1 | The D6.1 checkpoint failure contract governs Q5's `record_ingest` proof: `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79` | Agree (s333a: found at 73-79) | Added to the governing table; used in Q9 item 2 and Q12 | Prior record 2; Q9 item 2; Q12; section 10 |
| F1.2 | The Step 1 resume review that exercised it: `X-STEP1-RESUME_R1_BETA_REVIEW.md:83-89` | Agree (s333a: 83-89) | Added; "forced flush is an attempt" quoted | Prior record 2; Q9 item 2; section 10 |
| F1.3 | `docs/TODO_CONSOLIDATED.md:154, 333` | Agree (s333a: 154, 333) | Added (`:154` the omission record; `:333` B107) | Prior record 2; Q9 item 2 |
| F1.4 | The Defect A report for the cumulative budget and A6 arms: Beta cited `:158-179, 320-324` | Agree; s333a found the passages at **`:156-179, 322-325`** (`:320-321` are A5), and v4 cites those | Added; Q7 now quotes section 14 from the report (`:169-171`), not from FF | Prior record 2, 3; Q7; Q12; 2.2 (Q4 note) |
| F1.5 | Master-list anchors: B37 `:262`, B104 `:330`, B134 `:360` | Agree | Anchors moved from `:258`, `:326`, `:356` | Prior record 2; Q7 |

## Q1 (OBJECTION, LIVE) — s333a: HOLDS

| # | Point | s333a | Alpha | What changed | Where in v4 |
|---|---|---|---|---|---|
| Q1a.1 | The fast path needs the next tuple before the design creates it | HOLDS (reading; COORD:10706-10710, STEP1:1397-1409, 2179) | Agree | Tuple has a **reserved** and an **admissible** state. Minted (reserved) in `serve_trial` after commit, delivery and clean-up read back done and the per-run provenance is written, before the end frame | 3.5 ("What v3 got wrong", table rows Reserve, Carry); 3.6 order steps 1-5; line 6 of section 1 |
| Q1a.2 | `trial_complete` carries that tuple | — | Agree | `trial_complete` carries exactly the reserved tuple | 2.2; 3.5 row Carry |
| Q1a.3 | Admissible only after all seven checks | — | Agree | `begin_trial()` promotes the same tuple only after all seven pass | 3.5 row Promote; Q9 "What passing does" |
| Q1a.4 | A failed check closes the allocation; no `trial_boundary` for that tuple | — | Agree | Tuple marked `void`; no coordinator started, so it is never sent; cause named | 3.5 row Void; 4.5 new row; A6-TC3 (f) |
| Q1a.5 | Pin the seq-0 values (run_id at seq 0, ACK fields) | HOLDS IN PART (`resets_for_seq` was pinned; run_id was not) | Agree | Seq-0 tuple `(allocation_id, 0, "", -1, "")`; full seq-0 `boundary_ack` listed; new field `kernel_action_seq` (0 for a fresh process) so the kernel check is exact at seq 0 | 3.5 "Seq-0 values, pinned"; 2.2 |
| Q1a.6 | §2.3 says `trial_boundary` carries the token; §2.2 lists no `incarnation` on it | HOLDS | Agree | `incarnation` only on `register` and `boundary_ack`; 2.3 wording fixed | 2.2 note "Which frames carry `incarnation`"; 2.3 Boundary row |
| Q1a.7 | A reserved tuple may be applied on the fast path, then `repeat` at admission | — | Agree | Stated, with the safety argument rewritten for a tuple that may later be voided | 3.5 "Why the budget restart stays safe"; A6-TC3 (e) |
| Q1b.1 | Confirmation belongs to the bound connection and is dropped on disconnect | HOLDS (probe, VERIFY Appendix A) | Agree | Field on `WorkerConnection`, new per REGISTER (COORD:3973, 3983), removed by `_drop_conn` (COORD:11553-11557); an ack counts only on the socket it is bound to | 3.5 "Confirmation belongs to the connection" |
| Q1b.2 | Gate the `StripeAssignMessage` send itself (`_dispatch_pending`, COORD:12061-12097), not only `_eligible()` | HOLDS (probe) | Agree | Allocation-mode check of `self.connections.get(wid)` after the `fs is None` test, before payload build and threshold record; unsent stripe stays `CLAIMED`, retried or lease-expired as today | 3.5 "The send itself is gated"; 3.3; 2.1; Q12 |
| Q1b.3 | A6-TC3/A24 gain the claimed-undispatched stripe plus delayed-ACK reconnect; mutant = send without the gate | — | Agree | A6-TC3 arm (d); mutants (v) and (vi); A24 adds "ack on another socket" | 8.1 A6-TC3 more; A24 |
| Q1c | End-frame table right; keep the original delivery or clean-up cause and ledger state; add the provenance I/O failure to the terminal order | — | Agree | Two rows added (`provenance_write_failed`, `boundary_reserve_failed`); primary-cause list extended | 3.6; 4.2 primary cause; 4.5; A22 |

## Q2 (SUGGESTION)

| # | Point | Alpha | What changed | Where in v4 |
|---|---|---|---|---|
| Q2.1 | Define what refuses an older or unrelated run carrying `applied + 1` | Agree | Tuple gains `prev_run_id`; `trial_boundary` gains `admitting_run_id`; worker keeps its admitted run and its applied run list. `applied + 1` now also needs: chain continues, run is the admitted run, run not already applied | 2.2; 3.5 worker rule row 4; "What refuses an older or unrelated run" |
| Q2.2 | Test it apart from a skipped seq and an exact repeat | Agree | Four separate A23 arms | A23 |
| Q2.3 | Refuse an invalid tuple before any spend, accounting or kernel-cache change | Agree | "Every check runs before anything changes"; A23 checks state byte-for-byte unchanged; mutant (v) | 3.5; 3.1 row 2; A23 |
| Q2.4 | Add A11's no-answer registered-wait case to the orphan bound | Agree | "What bounds an orphan" (a)-(c); A11 and A23 cross-referenced | 3.5; A11; A23 |
| Q2.5 | Same completed boundary delivered twice is within decision 1; A23 is the right test | Agree (no change needed) | Noted | Q7 |

## Q3 (OBJECTION, LIVE) — s333a: HOLDS

| # | Point | s333a | Alpha | What changed | Where in v4 |
|---|---|---|---|---|---|
| Q3.0 | One close transition shared by the observer, the partial-open error path and `finally` | — | Agree | `begin_close(trigger)`: one reaper, later callers join it, triggers listed | 4.2 "One close transition"; A25 |
| Q3a.1 | Register starts in progress before dispatch | HOLDS (reading; `launch_fleet_manual.sh:399-414`) | Agree | `starting` row written under the lock while state is `OPEN`; no dispatch once `CLOSING` | 4.2 "Starts in progress"; 2.1; 4.6; section 1 line 13 |
| Q3a.2 | Resolve each against the closing allocation (late pid or ACK, lost dispatch response) before the close report | — | Agree | Start-resolution deadline; late pid reaped; lost response searched by token; one resolution per start; report not written while unresolved | 4.2; 4.3 new row; 4.4 cancel-during-open row |
| Q3a.3 | A21/A25 hold one start across the first reap pass | — | Agree | A21 arm (f); A25 arm | 8.1 |
| Q3b.1 | Flag and reaper first, then the `CANCEL_SEEN` write | HOLDS (reading; v3 4.1 steps 1-3) | Agree | Order reversed | 4.1; section 1 line 11; 4.3 first row |
| Q3b.2 | A write failure is a recorded `reap_error` that cannot stop the reap | — | Agree | `cancel_seen_write_failed`; same for every close-time record write | 4.1; 4.2 step 1; 4.6; A21 (g) |
| Q3b.3 | A total reaper deadline for courtesy sends and remote commands | — | Agree | One total deadline, helpers joined with time left | 4.2 "One total reaper deadline"; 4.3; A21 (i) |
| Q3b.4 | Framing lock wait outside the socket send timeout | UNVERIFIED (`send_msg` not located) | **Now verified:** `with self._send_lock:` blocking, WORKER:1616-1620; coordinator uses the same class, COORD:9878 | Stated with anchors | 4.2; 4.3 send row |
| Q3b.5 | Cancel can close a silent queued socket on its own (15 s deadline is serve-loop local, COORD:9646) | HOLDS (COORD:9646, 10205-10227) | Agree | Socket registry at accept (COORD:9874-9880); reaper closes registered sockets and drains the listener queue itself | 2.1; 4.2 step 2; 4.3 queued-connection row; A21 (h) |
| Q3c | Measure time to reap start and to the final report; keep unconfirmed release `UNAVAILABLE`; preserve matching owner, leave unreadable identity unresolved; listener, exit, staging as separate observations | Agree (already v3) | One sentence added on matching owner and unresolved identity | 4.2 step 5 |

## Q4 (NO OBJECTION)

| # | Point | Alpha | What changed | Where in v4 |
|---|---|---|---|---|
| Q4.1 | The per-class `to_dict` override is enough; A20 still owes the real two-way comparison; keep A6's shutdown and signal arms | Agree | No design change; a note records Beta's check and what A20 still owes | 2.2 "[v4 Q4] No change" |

## Q5 (OBJECTION, LIVE) — s333a: HOLDS

| # | Point | s333a | Alpha | What changed | Where in v4 |
|---|---|---|---|---|---|
| Q5a.1 | `record_ingest` success from the validated installed checkpoint and the pending state, including a legitimate empty tail | HOLDS (probe, one branch; VERIFY Appendix B) | Agree | `ok` = pending count 0 and no failure-count rise; records sequence, digest, pending count; empty tail passes | Q9 item 2; 4.6 |
| Q5a.2 | Keep the default route non-fatal | — | Agree | Stated; A15 checks it | Q9 item 2; Q12; A15 |
| Q5a.3 | A15 injects a failed write with a nonempty tail and requires no trial 2 | — | Agree | A15 extended | A15 |
| Q5a.4 | (Alpha) Stopping the study on an undurable checkpoint vs the D6.1 "non-fatal" contract | — | Put to Michael, not decided | Section 10 question 1; design default stop | 10 |
| Q5b.1 | Keep evicted reader handles until observed dead; check 4 counts them | HOLDS (reading; COORD:9903, 10095, 10226, 11666, 10724-10725) | Agree | `evicted_readers` list in allocation mode; teardown joins both; result reports both | Q9 item 4; 4.2 step 5; Q12 |
| Q5b.2 | A test holds an evicted reader alive and proves the boundary refuses it | — | Agree | New gate A26 | A26 |
| Q5b.3 | Keep the global zero-held check and the authorized reservation clean-up path | Agree (already v3) | None | Q9 item 3 and the paragraph after |
| Q5c.1 | Allocation mode: per-run provenance written atomically before the end frame is chosen | HOLDS (COORD:10670, 10706-10710, 10797-10799, 10834-10836) | Agree | 3.6 order steps 1-5; Q13 | 3.6; Q13; section 1 line 6 |
| Q5c.2 | Failure sends `shutdown`, keeps the ledger commit, own named cause in 4.2's primary-cause list and A22 | — | Agree | `provenance_write_failed` | 3.6; 4.2; 4.5; A22 |
| Q5c.3 | Step 1 hashes the bytes it decides on | HOLDS IN PART (v3 `:507-508` checked hash, not "same bytes") | Agree | One read; hash, parse, run id (COORD:9158), equality with the result's dict, then the wall, all on those bytes, before `require_assembly` | Q13; Q9 item 7 |
| Q5c.4 | A13/A15 inject writer failure, removed record, another run's valid record; nothing ingested, no next trial | — | Agree | A13 and A15 extended | A13; A15 |
| Q5c.5 | Keep the default best-effort write and the compatibility basename | Agree (already v3) | Restated | Q13 |

## Q6 (NEEDS EVIDENCE)

| # | Point | Alpha | What changed | Where in v4 |
|---|---|---|---|---|
| Q6.1 | Steps 7 and 9a are in the right order; GPU evidence can be owed while the CPU build proceeds once Q1, Q3, Q5 are resolved | Agree | No change in substance. Restated in Beta's words; step 2 now names that condition | 6.1 "[v4 Q6]"; 8.2 step 2 |
| Q6.2 | Positive compile or cache decision, same family, same pid, both trials, CUDA and ROCm, validated with `keep` and the fresh control; ambiguous = `UNAVAILABLE`; parity on bytes used at 9a and 9; cold path and speed evidence `UNAVAILABLE`; L-7 open | Agree | Restated | 6.1 |

## Q7 (SUGGESTION)

| # | Point | Alpha | What changed | Where in v4 |
|---|---|---|---|---|
| Q7.1 | Keep three message types; eleven registry entries with declared test changes; keep A20's envelope and A9d's matrix; old decoder refuses unknown types, so checks and parity first | Agree | Restated in step 8 | 8.2 step 8 |
| Q7.2 | Add Gate 12's cache join (nonce-, slot-, PID-matched liveness row; environment re-read before release) to step 8's carry-forward list | Agree | Added, bound also to allocation and incarnation (`gate12_launch.sh:406-418`; `scripts/gate12_cache_join_gate.py:19-33`) | 8.2 step 8 (a) |
| Q7.3 | Add the evidence freeze | Agree | Added (`gate12_launch.sh:419-428`); plus join timing in the first-run report (`X-CACHE-POLICY_R2_BETA_REVIEW.md:96`) | 8.2 step 8 (b), (c) |
| Q7.4 | Test a correct first ACK then a wrong PID or cache path at release: refusal | Agree | Added to step 8 tests | 8.2 step 8 |
| Q7.5 | Keep `NOT RECORDED` vs `UNAVAILABLE` | Agree (already v3 4.5) | Restated in step 8 | 8.2 step 8; 4.5 |
| Q7.6 | Use Q3a's late start for the wait record | Agree | Added to step 8 tests | 8.2 step 8 |

## Other changes found while doing this (not from Beta)

| Change | Where |
|---|---|
| v4 opens with `## Prior record`; header moved to "About this version" | top of v4 |
| New section 10, "Questions for Michael" (one question: D6.1 contract vs stopping the study) | 10 |
| New field `kernel_action_seq` on `boundary_ack`, so the kernel-action check is exact for both policies and at seq 0 | 2.2; 3.5 |
| Q12 declares `_dispatch_pending` (already in `DECLARED_CHANGED`, mp1 `:1440`, r1 `:2153`), `WorkerConnection` and the new `serve_trial` sites | Q12 |
| A worker that missed a whole trial is refused at the next one (v3's skipped-seq rule, now stated) | 3.5; A24 |
| New UNVERIFIED items: `threshold_provenance()` before vs after teardown; pin treatment of `_dispatch_pending`; missed-whole-trial reachability; the two new deadlines; closed-listener queue behaviour | 9 |
| `_record_checkpoint_durability` (BAYES:117-151) cited as the existing reading Step 1 already makes | Q9 item 2 |

## SHA256SUMS

The CHANGES line is the sha256 of this file **above** the `## SHA256SUMS` heading (a file cannot carry its own full hash). Check with
`sed '/^## SHA256SUMS/,$d' CHANGES_v3_to_v4.md | sha256sum`.

```text
ccc5c021a3628a0e5eaa0340010e23c8ed279cd75033195a6f88cd783d480327  DESIGN_NOTE_U34B_v4.md
e7163c961b47c480e2fd4be1ded7e8cd07bcf6a41a3f764c1619d0829f8e70da  VERIFY_R2_LIVE_s333a.md
297a359debf52acbe6bd35ca8a0876b4a70b6d94d911abcd08183401cd7e9eb9  CHANGES_v3_to_v4.md (content above the SHA256SUMS heading)
```
