# Attack on design note U-34 (b) v6 (s352a, 2026-12-13)

## Prior record

1. **Searches run** (s352a, worktree on main `7f92422`, `/bin/grep -rl` so `.json` is not skipped), scope `docs/PROJECT_FILE_CATALOG.md
   docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
   docs/LEADS.md docs/exchange/`, for: `X-U34B`; `B148`; `primary_cause`; `close report`; `writer thread\|daemon=True.*writer`;
   `s352a\|accept fence\|record writer\|written_after_deadline`. Hits: `X-U34B` in the R1-R3 requests and reviews, `docs/exchange/LEDGER.md` and
   `docs/TODO_CONSOLIDATED.md` (the U-34 rows); `B148` in `docs/TODO_CONSOLIDATED.md`, the R3 review and the R3 reply; `primary_cause` only in
   the R2/R3 replies; `close report` only in the U-34 exchange. No hit for the record writer, the accept fence or this session. Each hit is
   the U-34 exchange itself. s349a's searches (its Prior record 1, at `73e0f5d`) are not repeated.
2. **Documents that decide or record the subject:** v6 (`DESIGN_NOTE_U34B_v6.md`, this folder, sha256 `289aeed13ab68106773c7af136f9356fcbb375a76afd3987ce6ed7de16d95042`,
   copied from the s350a worktree, matching the brief) and `CHANGES_v5_1_to_v6.md` (sha256 `99aced9088edc7a5e11ce243f949839887aae4326b3988b85a39fe91a6398ca6`);
   Beta R3 (`docs/exchange/from_beta/X-U34B-DESIGN_R3_BETA_REVIEW.md`, "R3"); `VERIFY_R3_LIVE_s349a.md` ("s349a"); v5.1 section 10 with the
   owner answers of 2026-12-13 18:13 (v6 `:1275`); owner 2026-12-11 07:28 decisions 1-4 (quoted at v6 `:163-169`); owner 2026-12-13 18:31
   (quoted in the brief and at v6 `:13-16`); `OWNER_QUESTIONS_v5_1.md` (rows 6a-6c, questions 2a-2d).
3. **Labels.** The R3 defects (Q3, Q4a, Q4b) are ALREADY RECORDED (R3; s349a HOLDS). Every finding below is **NEW** (raised on v6's text, no
   earlier record). None **CHANGES A RULING**; section 3 checks that v6 changes none either.
4. **Not searched / not read:** the host and rigs, ser8 archives, the private repository, project files outside the repository,
   `logs/e2e_session/` (git-ignored; the 18:31 ruling is quoted from the brief). Rig Python was not probed.

Short names as in v6: **COORD** = `miner/range_miner_coordinator.py` at `7f92422` (unchanged from `73e0f5d` for every line cited).
"v6 `:n`" = line of `DESIGN_NOTE_U34B_v6.md`; "R3 `:n`" = line of the R3 review.

**Probes.** `logs/s352a/probe_s352a.py` (git-ignored) sha256 `880b67737f2b701aa9f99c0dd9d39bf9b3a22178798f700ebdcbe07a07b1e5ea`; output
`logs/s352a/probe_s352a_output.txt` sha256 `d051b05eb2ec265089877df30c1795b8fdcbe3eadbc17840ae8e8501e159af64`; rc 0; VM101, Python 3.10.12
(`~/venvs/torch`). s349a's P1-P3 rebuilt to v6's ordering, real loopback sockets, real child processes, stub coordinator logic, time scaled
1 design s = 20 ms in P1. They show what an ordering produces; they do not run the coordinator (v6 is not built). One traceback in the
output (`ConnectionResetError` in `Thread-5`) is P1c's worker thread arriving after that arm had already decided and closed its listener;
it touches no result. Nothing here bears on hit rate: this is lifecycle and speed, and the effects named below are on which study-ending
cause is recorded, the stated bounds, and the evidence the close record leaves.

## Verdict in one paragraph

**No BREAK.** All three LIVE answers hold under the probes in the form the brief set: P1 (register 175 s, ack 181 s) now **admits**; a
blocked `CLOSING` write delays neither listener close, socket close, SIGTERM nor process reap; and no accepted socket is outside the
inventory when the close report is written, with the pause inside the fence, after it, or before it. Every suggestion row and Finding 1
are answered as R3 and s349a ask. The new rules add **seven GAPs** and **five NITs**. The GAPs: the "expire only after an empty drain"
deferral is not bounded by what v6 says bounds it (G1); "qualifies after the cutoff" is timed by the send, not by arrival, so a held serve
pass now aborts a registration that today's code admits (G2); the earliest-wins rule never names one clock (G3); a close report written
after its deadline reads clean on disk (G4); the writer thread's lifetime at process exit is undesigned (G5); two file reads still on the
reaper thread break the close-report deadline (G6); and the post-fence wrap raises on a socket the reaper closed (G7). v6 changes no owner
decision.

## 1. Each CHANGES row against R3 and s349a

| CHANGES item | R3 / s349a | v6 | Answered? |
|---|---|---|---|
| X0 this round | — | `:5-25`, `:127`, `:141` | Yes |
| **Q3 LIVE** join rule | R3 `:66`; s349a `:65-96` | `:492-521`; `:352-353` | **Yes** (P1a admits, P1b `boundary_unconfirmed` at 190, P1c `worker_admission_timeout` at 180). Gaps G1, G2 |
| Q3 monotonic deadlines | R3 `:68`; s349a `:72-73` | `:522-525` | Yes for the stage and ack clocks; the cause comparison it relies on is G3 |
| Q3 failed send; ack dequeued after expiry | R3 `:68` | `:526-532` | Yes (P1d: ack arriving 181, dequeued 195, admitted). The deferral's bound is G1 |
| Q3 M7 records timeouts; named in steps | R3 `:68` | `:533-535`, `:1202`, `:1204`, `:1220` | Yes |
| Q3 reconnect to same id | R3 `:64`; s349a `:172` | `:458-462` | Yes |
| Q3 A24 175/181 arm | R3 `:66` | `:1186` | Yes; add G1's and G2's arms |
| Q3 bounds, declared changes | R3 `:66` | `:841`, Q12, `:1247` | Row present; its "at most cutoff + `boundary_ack_timeout`" is false under G1 |
| **Q4a LIVE** close-record I/O | R3 `:72`; s349a `:98-122` | `:645-658`, `:750-753`, `:814-816`, `:620` | **Yes for the reap path** (P2a: listener, sockets, SIGTERM, disposition at 0.000-0.001 s with the store blocked). Gaps G4, G5, G6 |
| Q4a A21(g) | R3 `:72` | `:1183` | Yes |
| Q4a bounds, M6 | R3 `:72` | `:839-840`, `:1219` | Yes; `:840` "close report on disk ... time left" fails under G6 |
| **Q4b LIVE** accept fence | R3 `:74`; s349a `:124-155` | `:759-782` | **Yes** (P3a/b/c: inventory complete, peer closed before the report in all three). Gap G7 |
| Q4b A21(h2) | R3 `:74` | `:1183` | Partly: the hook sits **inside** the fence only; the post-fence window is G7 |
| Q4b exit on `CLOSING` | R3 `:76` | `:792-797` | Yes, at pass granularity (N1) |
| Q4b UNVERIFIED blocking mode | — | `:1243` | **Resolved on VM101** (P3d): accepted socket from a non-blocking listener has `gettimeout() None`, fd without `O_NONBLOCK`, the same as today's `settimeout(poll)` listener gives. Rigs not probed; keep the build's explicit set and assert |
| Q1 Step 1 strict encoding, causes, `is True` | R3 `:50, :52` | `:1077-1082` | Yes |
| Q1 NaN and TypeError arms | R3 `:52` | `:576`, `:1184` | Yes |
| Q2 (a) status + two-stream transcript | R3 `:56` | `:682-693`, `:907`, `:1183` | Yes. Read against `scripts/launch_fleet_manual.sh:196, 393-413`: the `[cache] REFUSE` line and the settle marker are both stderr, as v6 says |
| Q2 (b) argv, NUL, recheck, failed probe | R3 `:58` | `:709-720`, `:1183` | Yes |
| Q2 (c) addendum, empty sweep, late success, slot, A12 | R3 `:60` | `:729-738`, `:908`, `:1173` | Yes |
| Q5 A26 both outcomes | R3 `:80` | `:1177` | Yes |
| Q5 checkpoint file sha256 | R3 `:82` | `:982`, `:902` | Yes |
| Q6 (a) slots, provenance, release order | R3 `:86` | `:1203` (d)-(f) | Yes |
| Q6 (b) raw per-start record | R3 `:88` | `:1203`, `:907` | Yes |
| Finding 1 citations | R3 `:5` | `:101-103` | Yes; all three references read at `7f92422` and say what the table says (OPDESIGN `:318-322, :332`; delegated fleet `:50-63, :118-124`; cache-policy R2 `:93-96`) |
| O1 owner 18:31 | — | `:1277-1278` | Yes, verbatim to the brief's quotation |
| Finding 2 (B148) | R3 `:92` | not in v6 | Out of v6's scope by the 18:31 ruling; carried with the exchange (`B148_ROW_s348a.md`). B148 is on main at `7f92422` (`docs/TODO_CONSOLIDATED.md`) |

## 2. The three LIVE answers, attacked

### 2.1 Q3 join rule (v6 `:492-538`)

Probe P1 models v6: a reader stamps each frame with `perf_counter` at decode, the serve pass drains to `empty` or a count guard,
"qualified" = `trial_boundary` sent, cutoff on the qualified count, lateness by arrival stamp, expiry only after an `empty` drain.

```
P1a reg@175 ack@181                      -> ADMITTED 181.0 (deadline 190.0)
P1b reg@175 no ack                       -> boundary_unconfirmed (expired) 190.1
P1c reg@181                              -> worker_admission_timeout 180.2
P1d reg@175, ack arrives 181, serve held 180.5-195 -> ADMITTED 195.0 (ack_arr 181.0, ack_deq 195.0)
P1e REGISTER arrives 179.5, serve held 179-182, ack 183, qualified at send (v6 text) -> worker_admission_timeout 182.0
P1e' same, qualified at REGISTER's arrival stamp            -> ADMITTED 183.0
P1f reg@175 no ack, inbound kept 40-58 deep (max 1024) by a confirmed worker -> NO DECISION at 320.0
    passes: empty 44 (all before the stream began), count_guard 2896
P1g cause A (cancel) at time.time() 1797217285.376, cause B 50 ms later at perf_counter 74144.708 -> raw "earliest" = B
```

**G1 · GAP · The expiry deferral is unbounded; the bound v6 cites does not apply.** v6 `:530-532`: "an expiry is declared only on a serve
pass whose inbound drain ended `empty` ... a pass that ended on its drain budget defers the expiry by one pass, and the existing inbound
saturation budget bounds that." The saturation budget `S` is charged only when a reader's `put` into the **full** bounded `inbound` is
refused (`charge_inbound_saturation`, COORD:7187-7215: "Only `inbound` is bounded ... nothing downstream of a successful `admission.put`
is ingress saturation"). A drain that ends on `count_guard` or `deadline` (COORD:9993, 9997) with a queue far from full charges nothing.
P1f: with other workers keeping 40-58 frames queued (never near 1024), the drain never ends `empty`, and a worker with no ack is still
undecided at 320 s against a deadline of 190.7 s. The realistic case is the **mid-trial** arm (v6 `:536-538`): one worker reconnects while
the others stream results, which is exactly when drains end on the guard. Effect: the 4.3 bound (v6 `:841`, "at most cutoff +
`boundary_ack_timeout`") does not hold; mid-trial the unconfirmed connection holds no stripe, so the trial runs on and ends as "unconfirmed
at trial end" (2d) instead of `boundary_unconfirmed` at its deadline; at admission the stage stays unassigned until the stream stops or
`serve_trial_timeout`. No hit-rate effect; the recorded cause and the bound change. **Measurement/fix:** declare expiry when the drain has
dequeued a frame stamped after the deadline (the queue is FIFO from the readers, so every earlier-stamped frame from that connection is
already out), **or** the drain ended `empty`, **or** after a fixed number of deferred passes, whichever is first; A24 gets the P1f arm (a
confirmed peer streaming while another connection's window runs out).

**G2 · GAP · "Qualifies after the cutoff" is timed by the send, so a held serve pass now aborts a registration today's code admits.**
v6 `:498-503`: "qualified = ... on which `trial_boundary` was sent without error"; "A registration that qualifies after the cutoff does
not count toward it." The send happens when the serve loop dequeues REGISTER. P1e: REGISTER arrives at 179.5 s on an accepted connection,
the serve pass is held 179-182 s (a sink call or a slow control block, both recorded today: COORD:9745-9760), the send is at 182 s, so the
registration does not count and the stage aborts at 182 s. Today's predicate counts `len(_eligible())` at the pass (COORD:10257, 10270), so
the same sequence admits today; and v6 decides an **ack's** lateness by its arrival stamp (v6 `:527-530`), not by dequeue (P1d). P1e' with
the REGISTER's arrival stamp admits. **Fix:** a registration qualifies at its REGISTER frame's `FRAME_ARRIVAL_ATTR`, provided the
boundary send then succeeds; state that a connection the serve loop has not yet **accepted** has no stamp (the reader is started by the
accept, COORD:9874-9904), so that case stays as today. A24 gets the held-pass arm.

**G3 · GAP · The earliest-wins rule has no named clock.** v6 `:510`: each Q3 event "is offered with the monotonic time it happened; the
earliest wins, as in the primary-cause rule (4.2, [v5 N3])". The primary-cause rule (v6 `:820-823`) offers each cause "with the time it
was observed" and names no clock. Today the trial clock is `time.time()` (COORD:9716, 9775) and v6 keeps wall time "for records and
reasons" (v6 `:524-525`). If any offer (the observer's cancel, a commit or delivery failure, a reaper cause) is stamped with wall time and
a boundary event with `perf_counter`, a raw comparison always picks the `perf_counter` cause (P1g: 7.4e4 against 1.8e9), and a cancel that
was first is recorded second. Also v6 `:526` "no ack by <time>" and M7's "send time, arrival stamp, dequeue time" (v6 `:533-535`) do not
say which clock each value is on; the arrival stamp is process-local `perf_counter` and cannot be compared with rig logs. **Fix:** one
sentence in 4.2: every cause offer and every ordering comparison in the allocation uses one monotonic clock of the Step 1 process; wall time
is carried beside it for the record only; each M7 field names its clock.

**Decision limits (brief item "past what decision 1/3 allow").** No conflict found. Decision 1's restart happens at the worker's row-4
apply, at most once per `boundary_seq` (v6 `:540-545`); a pre-cutoff drop and reconnect (row 3) gets `repeat`, not a second reset. Decision 3's
"not replaced" is not touched: row 3's reconnect is the same process with the same pair (3.3), and no slot is refilled. The admission phase
lengthens from 180 s to 180 s + `boundary_ack_timeout` (and, for rig cards under `per_trial`, + the M7 value, v6 `:486-490`); no owner
decision fixes the admission length. G1 is the only way it exceeds that.

### 2.2 Q4a record writer (v6 `:645-658`, `:750-753`, `:814-816`)

```
P2a CLOSING queued, store blocked: listener refuses, peer saw close, listener 0.000 s, sockets 0.000 s, SIGTERM 0.000 s,
    disposition RELEASED(-15) 0.001 s; in-memory outcome "UNAVAILABLE: record storage stalled" at 1.503 s (deadline 1.5 s)
    after release: close report on disk = "close_report primary_cause=cancelled listener_closed=0.000 workers=RELEASED",
    mentions UNAVAILABLE: False
P2b + step-5 ledger read on the reaper thread (same stalled store): steps 2-4 as P2a; reaper still running after the deadline,
    finished at 2.203 s, only when the store was released
P2c daemon writer, process ends while blocked:     exited within 3 s, close report on disk: False
P2d non-daemon writer, process ends while blocked: did not exit within 3 s; exited 3.3 s, after the store was released
```

The brief's P2 test passes: a stalled `CLOSING` write delays neither listener, sockets, SIGTERM nor reap (P2a). The answer to R3 `:72` holds.

**G4 · GAP · A close report written after its deadline reads clean on disk.** v6 `:654-658`: a report not on disk by the deadline is returned
to Step 1 in memory as `UNAVAILABLE ... and no sha256`, "it never reads clean", and "a queued write that completes later is recorded by the
next `open()`'s sweep in the dated addendum". The queued snapshot was taken before the deadline passed, so when storage recovers the writer
renames a complete report into place that says nothing about the stall (P2a after release). The next `open()` (often another process) has
no evidence that this file was late: the in-memory `UNAVAILABLE` went only to Step 1's error. So the claim "never reads clean" holds in
memory and fails on disk. **Fix:** the writer checks, just before the rename of a close report, whether the reaper has already returned
`UNAVAILABLE` (an in-memory flag set under the lock) and, if so, writes the report with `written_after_deadline: <deadline>, <completed>`;
every record carries its own completion time; the sweep rule then has something to read. A21(g) asserts the on-disk report after release.

**G5 · GAP · The writer thread's lifetime at process exit is undesigned.** v6 does not say whether the writer is a daemon or how `close()`
ends it. P2c: a daemon writer dies with the process and the close report never reaches disk (the temp file is never renamed); P2d: a
non-daemon writer keeps Step 1 alive until storage recovers, which turns a stalled disk into a hung Step 1 (WATCHER's 1 s SIGTERM-to-SIGKILL,
v6 `:609`, would then kill it). **Fix:** state it: daemon writer, `close()` joins it with the time left of the total deadline, and an
unflushed queue at exit is part of the in-memory `UNAVAILABLE` cause (with G4's marker for anything that lands later).

**G6 · GAP · Two file reads remain on the reaper thread, after the reap and before the report.** v6 `:654`: "Only two callers ever wait on the
writer"; `:752-753`: "only step 6 waits on storage, with the time left". But step 5 reports "staging release (held reservations by run id,
**read from the ledger**" (v6 `:811`), and step 6 writes "the sha256 of each log it names" (v6 `:814`); both are reads of the same storage,
and v6 does not put either on a helper thread. P2b: with the ledger read on the reaper thread the reaper outlives its deadline and finishes
only when storage returns. Listener, sockets and processes are already handled (steps 2-4), so this does not reopen R3's defect; it breaks
the "close report on disk ... the time left" bound (v6 `:840`) and the total reaper deadline. **Fix:** the ledger read and the log hashing
run on helpers joined with the time left (as courtesy sends and remote commands already do, v6 `:740-747`), each `UNAVAILABLE` on expiry.

### 2.3 Q4b accept fence (v6 `:759-797`)

```
P3a pause inside the fence (A21 h2 hook):        reaper waited on the fence lock; inventory 1; peer closed at report: True; wrap ok
P3b pause after the fence, before the wrap:      inventory 1; peer closed at report: True; wrap -> OSError errno 9 (Bad file descriptor)
P3c CLOSING while serve loop between select and lock: serve loop declined accept; reaper drained 1; peer closed at report: True
P3d accepted socket from non-blocking listener (VM101, 3.10.12): gettimeout None, O_NONBLOCK False; today's form: gettimeout None
```

The brief's P3 test passes in all three placements: no socket is outside the inventory when the report is written. The answer to R3 `:74`
holds, and the serve-loop-wins and reaper-wins cases are disjoint because `begin_close` sets `CLOSING` under the same lock (v6 `:635-638`).

**G7 · GAP · The wrap after the fence meets a socket the reaper has closed.** v6 `:766-768` releases the lock and then wraps, and "the wrap
first sets the accepted socket's blocking mode explicitly". If the reaper runs in between (registry snapshot, `shutdown`, `close`, which v6
requires), the serve loop's `setblocking` raises `OSError` EBADF (P3b). Today's wrap block (COORD:9877-9904) has no `try`, so the exception
leaves the accept path; v6 does not say where it goes. With G3 unresolved, a resulting `coordinator_error` offer could even outrank the
cancel. A21(h2)'s hook is **inside** the fence (v6 `:1183`), so it never exercises this window. **Fix:** after the fence, the wrap treats a
socket whose `fileno()` is -1 or that raises `OSError`, while the state is `CLOSING`, as "closed by the reaper": no reader, no maps, no cause;
A21(h2) gets the after-fence pause arm.

**N1 · NIT · Exit on `CLOSING` is per pass, not per frame.** v6 `:793`: the state is read "at the top of each pass". Within the pass that is
running when `CLOSING` is set, the drain can still bind a REGISTER (COORD:9938, 10112) and send it `trial_boundary` (a `per_trial` worker then
starts its kernel-table reset and cache `mkdir`, only to be SIGTERMed by step 3), and `_dispatch_pending` (COORD:10552, same pass) can still
send stripes to confirmed workers if the reaper has not reached step 2 (d). It is bounded by one pass, the trial is aborted with the original
cause, and the reaper kills the work. **Fix:** in allocation mode, `_dispatch_pending`'s confirmation gate (v6 `:467-472`) and the REGISTER
disposition also refuse on `CLOSING`.

## 3. Other NITs

- **N2 · Unstamped ack.** v6 `:529` refuses an ack "that carries no stamp" as late. `stamp_frame_arrival` leaves a frame unstamped when the
  message type refuses attributes (COORD:6061-6066). If the new `boundary_ack` type did (for example a slotted dataclass), every ack would be
  refused and every study would end `boundary_unconfirmed`. A24's accepted-ack arm would show it; add an assertion that the new type takes
  the stamp (v6 `:1247` already lists coverage as UNVERIFIED).
- **N3 · A death during admission is named differently from 2b.** A worker that dies after `begin_trial()`'s between-trial check (Q9 item 6)
  but before its ack is reported by row 3/4 as `worker_admission_timeout` naming `dropped awaiting boundary_ack` (v6 `:515-521`), without the
  exit code, last stop cause and log sha256 that the 2b default names (OWNER_QUESTIONS_v5_1 2b). The study still ends with a named cause, so
  owner answer 2b is kept; the reason could carry the same process facts when the starter has them.
- **N4 · Rig admission bound.** `:841` gives "180 s + 15 s at the starting values"; for rig cards under `per_trial` the window is M7's value
  (v6 `:486-490`), so the bound row should say "cutoff + that card's `boundary_ack_timeout`".
- **N5 · A21(h2) wording.** "the reaper's drain waits for the fence" is what the **test hook** causes (it waits under the lock on purpose);
  the production fence "never waits" (v6 `:769-770`). Say that the hook is a test-only exception to the lock rule.

## 4. Owner decisions (brief item 3)

- **v5.1 section 10 and the 18:13 answers** (v6 `:1254-1276`): unchanged; `diff` of section 10 v5.1 against v6 shows only the added O1 line
  (`:1277-1278`). Answers 1 (stop on a failed checkpoint), 2a-2d (study ends, named; 2c and 2d flags off), 3 ("completed" = read-back
  before ingest) and 4 (CPU build on his go) are all still what the text does. Row 3's reconnect before the cutoff is a transport recovery of
  the same process, not a replacement (2b, decision 3). Quarantined connections are outside "qualified" (v6 `:498-499`), which matches 2c's
  default.
- **Decisions 1-4 of 2026-12-11 07:28:** 1, budget restart once per `boundary_seq` after a completed trial: unchanged (2.1 above).
  2, `per_trial` on rigs, `keep` on the 3080 Ti: unchanged; M7 per card and action (v6 `:1202`, `:1204`). 3, failed commit ends the study,
  no replacement: unchanged. 4, own exchange, rig starter in the build order: unchanged; Q6 (a)-(b) add checks to step 8, not steps.
- **18:31:** v6 records no R4 round and the CPU build on his go (v6 `:1277-1278`); this attack is the one agent the ruling names.

**No owner decision is changed by v6.** None of G1-G7 or N1-N5 needs one: each is a sentence or a test arm inside a decided design.

## 5. Summary

| ID | Rating | Where in v6 | Probe | One-line fix |
|---|---|---|---|---|
| G1 | GAP | `:530-532`, `:841` | P1f | expire on a later-stamped dequeue, an empty drain, or N deferred passes; A24 arm |
| G2 | GAP | `:498-503` | P1e/P1e' | qualify at the REGISTER's arrival stamp; A24 held-pass arm |
| G3 | GAP | `:510`, `:820-823`, `:533-535` | P1g | one monotonic clock for every cause offer; name each M7 field's clock |
| G4 | GAP | `:654-658` | P2a | late close report written with `written_after_deadline`; A21(g) checks the disk |
| G5 | GAP | `:650-658` | P2c/P2d | daemon writer, bounded join in `close()`, unflushed queue in the cause |
| G6 | GAP | `:811`, `:814`, `:840` | P2b | ledger read and log hashing on helpers with the time left |
| G7 | GAP | `:766-768`, `:1183` | P3b | post-fence wrap tolerates a reaper-closed socket; A21(h2) after-fence arm |
| N1 | NIT | `:793` | reading | `CLOSING` also refused at REGISTER disposition and in the dispatch gate |
| N2 | NIT | `:529` | reading | assert `boundary_ack` takes the arrival stamp |
| N3 | NIT | `:515-521` | reading | admission-loss reason carries the process facts 2b names |
| N4 | NIT | `:841` | reading | bound row per card's `boundary_ack_timeout` |
| N5 | NIT | `:1183` | reading | mark the h2 hook as a test-only lock exception |

Not done, by the brief: no design edits, no code, no commit, no Beta round.
