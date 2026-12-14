# s349a · Verification of Beta's R3 LIVE objections on X-U34B-DESIGN (Q3, Q4a, Q4b)

Brief s349a. Same method as s333a (`VERIFY_R2_LIVE_s333a.md`). Read only. The design is not changed, no code was changed and nothing was
committed. `v5.1` below means `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v5_1.md` in the staging worktree
`/home/michael/tfm_worktrees/land-u34b-r3-20261213/`. `COORD` means `miner/range_miner_coordinator.py` at main `73e0f5d`.

## Prior record

**1. Searches run** (worktree at main `73e0f5d`, 2026-12-13, `/bin/grep -rl` so `.json` is not skipped). Scope:
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Then the same terms over the staging worktree's
`docs/exchange/`, `docs/TODO_CONSOLIDATED.md` and `docs/drafts/selfplay_u34_20261210/` (the R3 exchange is staged there, not on main).

| Term | Hits on main `73e0f5d` | Extra hits in the staging tree |
|---|---|---|
| `X-U34B` | R1, R2 request and review; `docs/exchange/LEDGER.md` | R3 request and review |
| `boundary_ack_timeout` | none | R3 request; v5, v5.1; `CHANGES_v4_to_v5.md`; `OWNER_QUESTIONS_v5_1.md`; `REATTACK_v5_s342a.md` |
| `admission_timeout\|WORKER_ADMISSION_TIMEOUT` | `X-SELFPLAY-ENGINE_R1_CHAT_BETA_20261204.md:16` (an import line only) | — |
| `begin_close\|reaper` | U34B R1/R2 review and R2 request; `X-PWC-STAGE2` R2/R3 (PWC teardown, another subsystem) | v5.1; s342a |
| `CLOSING` | 35 files, all other subjects (closing notes, PWC shutdown); `TODO_CONSOLIDATED.md:212,390,437` are "closing note" rows | v5.1 4.2; s342a G3, R4 |
| `B148` | none | R3 request, R3 review, v5.1 |
| `s349a` | none | none |

Read in context: the R3 review in full; v5.1 `:306-330, 410-456, 519-640, 726-733, 1002, 1005, 1036-1039`; s342a `:51, 65, 170-184`;
`OWNER_QUESTIONS_v5_1.md:14`; `CHANGES_v5_to_v5_1.md:28`; the R3 request's Q3/Q4 lines (`:128, 141, 186, 192`).

**2. What already decides or records the subject.**
- The 180 s stage admission window and its terminal class: COORD:405-417 (comment and constant), COORD:10257-10301.
- v5.1's ack-deadline rule: v5.1:443-453 ([v5 G2], [v5.1 R6]); M7 v5.1:1039; A24 v5.1:1005.
- v5.1's close transition and registry fence: v5.1:545-640 (4.2), records v5.1:726-733 (4.6), A21 v5.1:1002, M6 v5.1:1038.
- s342a re-attack closed G3 by reading and raised R4 (the `select` spin), answered in `CHANGES_v5_to_v5_1.md:28`; it did not test a pause
  between `accept()` and the registry add (`REATTACK_v5_s342a.md:65, 176-184`).
- B148 (recovery from study-ending causes): owner instruction cited by Beta (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1160-1166`);
  no row on main's `docs/TODO_CONSOLIDATED.md` (search above), which is Beta's Finding 2.

**3. Labels.**

| Item | Label |
|---|---|
| Q3: 180 s stage cutoff vs per-connection ack window | NEW (Beta R3 Q3). The cutoff itself is ALREADY RECORDED as code (COORD:417, 10257-10301) |
| Q4a: synchronous `CLOSING` write before the physical reap | NEW (Beta R3 Q4). The `CANCEL_SEEN` ordering it extends is ALREADY RECORDED (s333a Q3b, v5.1:531-536) |
| Q4b: accepted socket not yet in the registry | NEW (Beta R3 Q4). G3's fence is ALREADY RECORDED (v5.1:616-619; s342a G3 CLOSED by reading, without this pause) |
| Suggestion list below | ALREADY RECORDED as Beta R3 text; listed only so v6 can answer them |
| Finding 1 | ALREADY RECORDED (Beta's own label) |
| Finding 2 (B148 row absent on main) | NEW (Beta's label); confirmed by this search |

Nothing here CHANGES A RULING.

**4. Not searched.** The host and rigs; ser8 archives; the private repository; project files not in the repository; `logs/e2e_session/`
(git-ignored, absent from this worktree), so no owner ruling file was re-read.

## Record

- Worktree main `73e0f5d`, clean. The code line numbers below are those Beta cites (the R3 review records an empty source diff against `e8a4953`).
- Inputs (sha256):
  R3 review `51135fbb49e7dceb9aa35f83d011780dcf4d65157b63a8b78052cbb8c567dfd2`;
  R3 request `8de8b74f459236b57e8ce035949749a673bfde3aea4c606997399600e1290115`;
  v5.1 `5e1bbffbae223c9ea147cda64194c85311a2af80e503ea901f36302b5fb5206b`.
- Probe (CPU only, real kernel sockets on 127.0.0.1, Python 3.10.12 in `~/venvs/torch`, run with `-I`), in git-ignored `logs/s349a/`
  of this worktree: `probe_s349a.py` `2a46d6929805b7f011f109e3b2d4093f6ef6c91f504d76b5d97777ac1c21f975`,
  `probe_s349a_output.txt` `d51bc375d1eed16354f644d756629e2864908ff757ad73d372a781221874df21`. rc 0.
- **What the probes are.** Each one is a stub that models the ordering v5.1 describes, with real sockets. None of them runs
  `run_trial_miner`; the design is not built. They show that the ordering produces the outcome. They do not measure the real coordinator.

## Q3 · 180 s stage cutoff vs the per-connection ack window — **HOLDS**

**Code at 73e0f5d.**
- `_eligible()` is `[w for w in wconn_by_worker.values() if not w.quarantined]` (COORD:9722-9723).
- The window is armed once per stage (`admission_started_at = now`, COORD:10267-10269). When `len(eligible) < expected_workers` and
  `now - admission_started_at > worker_admission_timeout` (default 180.0, COORD:417), the serve loop calls `fail_trial` with
  `TC_WORKER_ADMISSION_TIMEOUT` (COORD:10270-10301; the call at COORD:10281). This is tested on every pass while the stage is unassigned.
- The stage clock is wall time: `start = time.time()` (COORD:9716), `now = time.time()` (COORD:9775). Beta's "use monotonic deadlines"
  (R3 Q3, third paragraph) applies to this clock too if the ack deadline is joined to it.

**v5.1.** "In allocation mode `_eligible()` also requires a confirmed boundary" (v5.1:319-320). The ack deadline starts when
`trial_boundary` is sent on that connection and lasts `boundary_ack_timeout`, starting at 15 s (v5.1:443-447). "The admission window
(COORD:417) keeps its present role, unchanged: how long trial start waits for enough registrations" (v5.1:448).

**Reading.** The two statements conflict in the code as it is. The window does not count registrations; it counts `len(_eligible())`
(COORD:10257, 10270). Once confirmation is inside `_eligible()`, the window counts confirmations. So a required worker that registers at 175 s
gets `trial_boundary` at about 175 s, has until about 190 s to ack, and the stage aborts at the first pass after 180 s with
`worker_admission_timeout`, not `boundary_unconfirmed`. v5.1 contains no join rule between the two clocks. A24's arms (v5.1:1005) test a
missing ack and a mid-trial reconnect at 200 s; none places a registration within 15 s of the stage cutoff.

**Probe P1** (time scaled 1/100; the predicate of COORD:10257, 10270-10281 with the confirmation term of v5.1:319-320):

```
P1 Q3 reg@175 ack@181 timeout 180 ack window 15 -> (('ABORT worker_admission_timeout', 180.4), 175.4, 190.4)
P1 control reg@160 ack@170 -> (('ADMITTED', 170.2), 160.2, 175.2)
```

Registration at 175.4, ack deadline 190.4, abort at 180.4 with the ack still due at 181. The control admits. Effect on the yardstick: a
trial that could have run is ended, which ends the study under option A, so fewer trials are scored; no hit-rate change is claimed.

**Not covered here:** which cause should win when the ack later expires or the connection drops (Beta asks the design to define it); and
`per_trial` ack latency on rig hardware (M7, UNAVAILABLE).

## Q4a · the reaper's synchronous `CLOSING` write blocks the reap — **HOLDS** (as v5.1 reads)

**v5.1.** The reaper starts at once (v5.1:532). Its step 1 is "Refuse new trials and new starts ... Write the record file as `CLOSING`,
with the triggers. A failed write is a reap error; the reap goes on" (v5.1:613-614). Step 2, listener and sockets, comes after it
(v5.1:615-640); step 3, SIGTERM, after that. The record file is written "atomically (temp file, fsync, rename) at each state change"
(v5.1:731). The total reaper deadline covers "every courtesy send and every remote command" on helper threads (v5.1:603-605); the record
write is not in that list. A21(g) blocks only the `CANCEL_SEEN` write (v5.1:1002); M6 measures request to reaper **start** (v5.1:1038).

**Reading.** "A failed write ... the reap goes on" covers a write that raises. A write that blocks (fsync on stalled storage) holds the
reaper thread at step 1, so the listener, the sockets and the processes are not touched, while M6 still shows a prompt reaper start. No
code at 73e0f5d is involved: the reaper and its record file are new.

**Probe P2** (the `CLOSING` write is an `open()` for writing on a FIFO with no reader, which blocks in the kernel like a stalled write;
then listener close and registry close as 4.2 step 2 (c)-(d)):

```
P2 Q4a CLOSING write synchronous on reaper -> {'after_2s_listener_accepts': True, 'after_2s_accepted_socket_closed': False,
   'after_2s_reaper_reached_step2': False, 'after_release_sockets_closed': True, 'write_done': True, 'reap_start_s': 2.203}
P2 control CLOSING write on helper thread -> {'after_2s_listener_accepts': False, 'after_2s_accepted_socket_closed': True,
   'after_2s_reaper_reached_step2': True, 'after_release_sockets_closed': True, 'write_done': True, 'reap_start_s': 0.0}
```

While the write is held (2 s), the listener still accepts a new connection and the accepted socket is open; the reap starts only when the
write is released. With the write moved off the path (helper thread), the listener and socket close at 0.0 s. A FIFO is a proxy for an
fsync stall; the stall duration on VM101 or rig storage is UNAVAILABLE.

## Q4b · accepted socket not yet in the registry when the reaper drains — **HOLDS** (outside the inventory); closed later by the serve loop

**Code at 73e0f5d.** The serve loop calls `select` then `csock, _ = listen_sock.accept()` (COORD:9868, 9874) and only then fills
`fs_by_sock`, `conn_meta`, `conn_state` and starts the reader (COORD:9877-9904). There is no lock today.

**v5.1.** The coordinator adds each accepted socket to the registry "at the accept, COORD:9874-9880, under the allocation lock"; an add made
while `CLOSING` is refused and the socket is closed at once (v5.1:616-619). The reaper drains the queue with non-blocking `accept`
(v5.1:620-626), closes the listener (v5.1:627), then closes every socket in the registry (v5.1:634). v5.1:625-626: "Each queued connection
is therefore taken by exactly one of the two, and closed either way." A21(h2) covers queued connections and "one accepted by the serve loop
after the reaper's registry pass" (v5.1:1002); it does not pause between `accept()` and the add.

**Reading.** `accept()` returning and the lock being taken are two steps. If the serve loop is paused between them (thread preemption, or
waiting for the allocation lock), the reaper finds an empty queue, closes the listener and closes an empty registry. The accepted socket is
held only in the serve loop's local variable. It is closed when the serve loop resumes and its add is refused, so "closed either way" holds
only as "closed by the serve loop, later", and the reaper's close report can be written while it is still open and not listed. Beta's
statement "outside the reaper's inventory" holds; Beta also says it is closed eventually, which the probe agrees with.

**Probe P3** (serve-loop thread: `select`, `accept`, pause on an event, then the locked add of v5.1 step 2 (a); reaper: `CLOSING`, drain,
close listener, close registry):

```
P3 Q4b accept, pause before registry lock -> {'drained': 0, 'inventory': 0, 'client_closed_at_close_report': False,
   'serve_loop_closed_late': True, 'client_closed_after_resume': True}
P3 control accept+insert serialized under lock -> {'reaper_blocked_on_lock_while_paused': True, 'drained': 0, 'inventory': 1,
   'client_closed_at_close_report': True, 'client_closed_after_resume': True}
```

The reaper drained nothing, saw an empty registry, and the peer's socket was still open when the reaper finished; the serve loop closed it
after it resumed. The control puts accept and insert under one lock: the reaper then lists and closes the socket, but in this stub the lock
was also held across `select` and the pause, so the reaper waited on it. That is the cost Beta names ("Keep `select`, reader startup, I/O
and joins outside the critical section"; non-blocking accept and insert serialized against close, or one listener owner). The control shows
the inventory gap closes; it is not a proposed implementation.

## Beta's SUGGESTION items and references, for v6 to answer (one line each; R3 review line)

- **Q1 (NO OBJECTION; suggestions)** `:52` — same strict encoding (`allow_nan=False`) for Step 1's normalization; read-back, decode and
  normalization failures keep file, run and failing operation in the cause; put the NaN `ValueError` arm in the A22 table as well as 3.6;
  **add a non-serializable `TypeError` arm**; both preserve the ledger commit, produce `shutdown`, give zero ingress candidates.
- **Q1** `:50` — keep the existing `validated is True` test on the parsed record.
- **Q2 (a)** `:56` — require the returned status and a complete per-start dispatch transcript (both streams) before treating "no `[dispatch]`"
  as evidence; test child-returns-14 vs pre-launch 14 collision alongside 11, 12, 14; incomplete transcript or lost transport = `UNAVAILABLE`;
  local failure qualifies only if the spawn failed before creating the worker.
- **Q2 (b)** `:58` — exact flag/value pairs on NUL-split argv, script matched by resolved path or path component, NUL boundaries kept through
  the remote helper, recheck process start time and identity before signalling on both hosts; failed probe ≠ empty match; add reused-PID and
  incomplete-probe cases beside the argv decoy (precedent `scripts/gate12_cache_join_gate.py:48-61,90-99,191-216`).
- **Q2 (c)** `:60` — dated addendum beside the immutable close report; an empty sweep at the next `open()` keeps a start unresolved; a late
  success triggers targeted verify and reap; carry an unresolved disposition into the next admission of that slot; extend A12 to sweep before
  the delayed start.
- **Q3 (non-LIVE parts)** `:64, :68` — keep socket confirmation and the per-connection end frame across a reconnect to the same worker id;
  monotonic deadlines (see Q3 above: the stage clock is `time.time()`); define failed boundary send and ACK dequeued after expiry; M7 records
  timeouts as well as latencies; name M7 in the one-card build steps that set the timeout.
- **Q4 (preference)** `:76` — exit the accept/poll path on `CLOSING` and take the existing terminal path with the original cause; sleeping
  `poll` (v5.1 R4) acceptable as fallback.
- **Q5 (NO OBJECTION; suggestions)** `:80` — A26 exercises both outcomes for an evicted handle: still alive at the admission check, and exited
  after teardown but before the check.
- **Q5** `:82` — keep A15's nonempty failed-write and empty-tail cases and the owner's stop-with-named-cause; where Step 1 checks installed
  checkpoint files, record their file sha256 as well as `canonical_state_digest`.
- **Q6 (a)** `:86` — carry-forward makes explicit: verify the full configured slot set independently of dispatch rows; record entry point,
  starter and gate hashes with checked Git identity before first dispatch; release parked workers only after those checks and listener ready
  (Gate 12 precedent `gate12_launch.sh:271-318,406-437,487-503`).
- **Q6 (b)** `:88` — keep raw per-start return code, terminal source, ACK or refusal and both streams before aggregating; keep the child's raw
  exit in the rig-side wait record; test zero status without a positive ACK and a missing configured slot.
- **Finding 1** `:5` — add to the request's reference table: `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318-322,332`;
  `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:50-63,118-124`; `docs/exchange/from_beta/X-CACHE-POLICY_R2_BETA_REVIEW.md:93-96`
  (clean committed harness, deployed parity, verified freeze); against v5.1:58-60, 1022.
- **Finding 2** `:92` — B148 row absent from main's `docs/TODO_CONSOLIDATED.md` (confirmed: no `B148` hit at 73e0f5d); carry the row with
  the exchange.

## Summary

| Part | Verdict | Code (73e0f5d) | v5.1 | Probe |
|---|---|---|---|---|
| Q3 | HOLDS | COORD:417, 9722-9723, 10257-10301 | :319-320, :443-448, A24 :1005 | P1 abort at 180.4, ack due to 190.4 |
| Q4a | HOLDS | (new code) | :532, :603-605, :613-614, :731, A21(g) :1002, M6 :1038 | P2 reap held 2.2 s by the write |
| Q4b | HOLDS (inventory); closed later by the serve loop | COORD:9868-9904 | :616-626, :634, A21(h2) :1002 | P3 inventory 0, socket open at close report |
