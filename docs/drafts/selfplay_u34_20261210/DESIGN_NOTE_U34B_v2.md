# Design note, U-34 option (b): RANGE-MINER workers that stay up across trials (v2)

2026-12-11, s257a. Base: main `6ccc4f3`. v1 was written by s195a on `9d17f3a` (2026-12-10). **v2 enters the owner's four
decisions of 2026-12-11 07:28 and corrects the anchors.** Every change is listed in `CHANGES_v1_to_v2.md`.
**Plan only. No code is written or changed.** No GPU, no rig, nothing launched except
two CPU loopback probes (section 2.4), run by s195a on `9d17f3a` and not run again. The miner and Step 1 files are the same
bytes on both commits. Nothing here says anything about hit rate. This is a speed and lifecycle change.

**The owner's words, 2026-12-11 07:28** (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302-318`, git-ignored):

> Persistent workers: yes to all four.
> 1. The 180-second recovery budget restarts after each completed trial. Record that this changes the certified cumulative
>    rule, and why.
> 2. Rig workers recompile kernels every trial; the 3080 Ti keeps its kernels. Record the 4-of-4 warm / 0-of-8 cold fault
>    lead as the reason.
> 3. First build: a failed commit ends the study, and a worker that dies between trials is not replaced. Both name the cause.
> 4. Send the design note to Beta as its own exchange, after the current queue. Include the rig starter in the build order.

| Decision | Where it is entered |
|---|---|
| 1 | section 5 Q7, Q12; section 7 |
| 2 | section 6.1 |
| 3 | section 3.4, section 5 Q8, section 4.5 (the cause), gates A17 and A22 |
| 4 | section 8.2, step 8 |

Short names: **COORD** = `miner/range_miner_coordinator.py`, **WORKER** = `miner/range_miner_worker.py`, **PROTO** =
`miner/range_miner_protocol.py`, **STEP1** = `window_optimizer_integration_final.py`, **PWC** =
`persistent_worker_coordinator.py`, **INV** = `PARTB_S7_PWC_INVESTIGATION_s180d.md`, **PLAN** = the 12-05 plan (s103i),
**FF** = `docs/TFM_PROJECT_FACTS_SKILL.md`, **OPDESIGN** = `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`.
"Allocation" = one set of workers started for one Step 1 study.

## Prior record

### 1. Searches run (by s195a on `9d17f3a`; the first two lines repeated by s257a on `6ccc4f3`)
- `grep -rln` for `allocation_id`, `allocation.token`, `trial_complete`, `persistent worker` and `phase5_abort_timeout` over
  `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md
  docs/BACKLOG.md docs/LEADS.md docs/exchange/ miner tests`, FF and OPDESIGN.
- `grep -n 'U-34\|B37'` over the catalog, BACKLOG and LEADS (no hits); `grep -n 'B37\|B104\|GCVM\|warm' docs/TODO_CONSOLIDATED.md`;
  `grep -n 'warm' docs/LEADS.md`; `grep -i 'daemon\|between trials' docs/PROPOSAL_S172_RANGE_MINER_v1_4_{4,5}.md`.
- `grep -n 'NO_TOUCH\|DECLARED_CHANGED\|DECLARED_ADDED' tests/test_s172_*.py`; `grep -rn 'threshold_provenance.json' --include=*.py .`.
- s257a on `6ccc4f3`: the repeat found no new governing document. Also
  `grep -rln 'cumulative across all episodes\|per-episode reset' docs miner tests CLAUDE.md AGENTS.md` (the fact file, the Defect A
  submission, one COORD comment), and `git diff --stat 9d17f3a 6ccc4f3`: of the files this note cites, only
  `agents/watcher_agent.py` and `docs/TODO_CONSOLIDATED.md` changed. Every file:line anchor was read again on `6ccc4f3`.

### 2. Documents that already decide or record the subject

| Document | What it settles |
|---|---|
| Owner 2026-12-07 19:33, item 12 (`OWNER_RULING_owner_questions_batch1_20261207.txt:12`; row B37, `docs/TODO_CONSOLIDATED.md:246`) | Option (b), persistent workers |
| Owner 2026-12-11 07:28 (`OWNER_RULING_four_track_lanes_20261209.txt:302-318`; lead note `:319`) | The four decisions quoted above |
| Owner 2026-12-09 (`OWNER_RULING_selfplay_drawtimes_20261209.txt`; OPDESIGN:332) | D3: gate A6 gains a third, non-terminal outcome, `trial_complete`. Explicit `shutdown` keeps its meaning |
| OPDESIGN:101, :318, :336 | One exchange with the cancel and reaping bounds; build order; the "long-lived" question is settled here |
| `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:175-191` | Worker lifecycle belongs to the backend. Adopt PWC's responsibility, never its code |
| INV (s180d worktree, **not on main**) | The section 7 investigation, the busy-worker probe, the 14 questions |
| PLAN section B `:84-144` (s103i worktree, sha256 `5dd5c818...`, **not on main**) | First draft: frame, `allocation_id`, token reaping, gate names A6-TC1/2, A9-A14 |
| `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:42-48`, `X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md` Q2, Q4 | What Beta wants proven |
| FF 2.27, 2.32, 2.40, 2.50 and `:1409-1412` | Lease rules, Defect A, reader-exit records, launch-count rule, "one active trial per coordinator process" |
| `docs/LEADS.md` L-7 (`:507`, tally `:590-592`), **OPEN** | Rig GPU faults follow a warm kernel path. It bears directly on (b); INV does not mention it |
| `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:128-150, :302-312` | One pool per Step 1 session, owned by the Step 1 integration layer; two success measures |
| Row B104 (`docs/TODO_CONSOLIDATED.md:314`) | The Q3 reply (how long TFM may wait for a hand-back) is **PARKED** by the owner, 2026-12-09 13:49. Not reopened here |

### 3. Label per item

| Item | Label |
|---|---|
| Option (b), `trial_complete`, `allocation_id`, token reap, gates A6-TC1/2 and A9-A14 | ALREADY RECORDED (PLAN B, OPDESIGN:101) |
| Gate A6 and the "three causes" gate gain a fourth session outcome | CHANGES A RULING, **already accepted** by the owner (D3) |
| Recovery budget restarts after a completed trial (section 5, Q7) | **CHANGES A RULING** (FF 2.32 section 14, `:1883-1884`: "cumulative across all episodes"). **DECIDED** by the owner, 2026-12-11 07:28 item 1 |
| `per_trial` kernels on the rigs, `keep` on the 3080 Ti (6.1) | **DECIDED**, same entry, item 2 |
| A failed commit ends the study; a worker dead between trials is not replaced; both name the cause (3.4, Q8, 4.5) | **DECIDED**, same entry, item 3 |
| The backend's rig starter is in the build order (8.2 step 8) | **DECIDED**, same entry, item 4 |
| The error text of a failed commit delivery is recorded nowhere today (4.5) | NEW (by reading) |
| Token check placed before the id is bound, not beside the execution-set check as PLAN says | NEW (measured, 2.4) |
| Allocation keeps the listening socket open, so a waiting worker spends no budget | Socket reuse ALREADY RECORDED (PLAN B step 5); the budget result is NEW (measured, 2.4) |
| A trial can **commit** while an old worker is still busy (hybrid stage) | NEW (by reading, 3.2). Corrects INV 2.3, "a committed trial has no busy stripe worker" |
| A warm second trial meets the L-7 fault condition on the rigs | The lead is ALREADY RECORDED; the link to (b) is NEW |
| Parity gate: the new module must stay out of the worker's import closure | NEW (by reading, 2.1) |
| `threshold_provenance.json` is overwritten by the next trial | ALREADY RECORDED (Part B brief `:151-153`, Phase-7 blocker) |
| `phase5_abort_timeout` is never read | ALREADY RECORDED (INV) |

### 4. Not searched
The rigs, ser8 archives, the private repository, host run logs, project files outside the repository (except INV, PLAN and
the owner ruling files named above), Optuna and CuPy internals.

---

## 1. The design in ten lines

1. Step 1 opens one **allocation** per study. The code lives in a new backend module, `miner/allocation.py`.
2. Opening it mints an id, binds the listening socket, writes a record file and then starts the workers.
3. The listening socket stays open until the study ends. Each trial still gets a **new coordinator** and a new `run_id`.
4. Each worker carries the allocation id and its start number on its command line, and sends both when it registers.
5. The coordinator refuses a worker whose pair is not the current one, **before** it binds the worker id.
6. After a **committed** trial the coordinator sends `trial_complete`. The worker drops its session and registers again.
7. After any other ending it sends `shutdown`, exactly as today, and the allocation closes.
8. Between trials the allocation checks that everything is clean and every worker is alive. If not, there is no next trial.
9. Cancel and reap both name the allocation id. Neither ever kills by process name.
10. With no allocation, every path behaves as it does today. The current per-launch route stays as the baseline.

## 2. Parts

### 2.1 Who owns what

| Part | Owns | Does not own |
|---|---|---|
| `miner/allocation.py` (new) | id, record file, listening socket, worker table, start, between-trial check, cancel flag, reap | leases, stripes, cohort, retries |
| Coordinator (one per trial, as today) | everything it owns today, plus the register-time pair check and the choice of end frame | worker processes |
| Worker | GPU, its session, its idle timer | any decision about work |
| STEP1 | calls `open()` before the study and `close()` in a `finally` | anything inside |

**Import rule.** The rig parity gate governs every file the worker can import, deferred imports included
(`scripts/gate12_parity_gate.py:45-66`, list `:174-185`), and the worker reaches COORD. So COORD must **not** import
`miner/allocation.py`. Step 1 imports it and passes the object through a new keyword-only `allocation=None` on
`run_trial_miner`. It must be explicit: that function has a `**kwargs` tail that swallows unknown names (COORD:12521). PROTO, WORKER and COORD are governed files, so the rigs need the code sync.

### 2.2 What goes on the wire

| Message | Change | Old peer |
|---|---|---|
| `register` | two new defaulted fields: `allocation_id=""`, `incarnation=0` | an old coordinator drops unknown fields (PROTO `from_dict`) |
| `trial_complete` (new, ninth type) | `allocation_id`, `run_id`, `trial_number` | never sent to an old worker (Q3) |
| `status` query | existing type; sent once after a good registration, only in allocation mode, to stop the idle timer (Q6) | unchanged |
| `shutdown` | unchanged | unchanged |

`IDENTITY_FIELDS` (WORKER, the enumerated list) does **not** gain the new fields. The pair is fixed on the command line for
the life of the process, so gate A7 and the frozen identity frame stay as they are.

### 2.3 The shared token

`(allocation_id, incarnation)`. The id is a fresh uuid4, never reused. The incarnation is the start number of that worker id
inside the allocation, from 1. It is an identifier, not a secret. PWC's `--launch-token` is the working example (PWC:258-273).

| User | How it uses the token |
|---|---|
| Registration | the pair must equal the allocation's table entry for that worker id |
| Cancel | the request must name the current `allocation_id`; any other id is refused and logged |
| Reap | matches only processes whose command line carries this id |
| Crash clean-up at the next open | reads old record files and reaps by the id written there, never by name |

### 2.4 Two probes behind this design

CPU loopback with the real worker and the real `_serve_register`. Files: `probe_held_listener_and_quarantine_s195a.py.txt`,
`probe_output_s195a.txt`. One run.

| Probe | Result |
|---|---|
| Listener held open; session lost; nobody accepts for 12 s; recovery budget only 8 s | Idle and busy workers both stayed alive and were first in the queue with a `register` frame. **Budget spent: 1.0 s**, one attempt |
| A worker refused by quarantine (today's execution-set path) registers first; the right worker, same id, second | First: `ok`, quarantined. Second: **`reject_dup_worker`** |

So (1) the gap between trials costs no recovery budget if the socket stays open, and (2) a refusal through the existing
quarantine path would let a stale worker **block** the right one. The token check must come before the id is bound.
**Limits:** the execution-set answer in probe 2 was supplied by the probe; fake executor, one worker, session 2 read by a plain socket, the loss in probe 1 had no `trial_complete` frame.

## 3. The worker's life across trials

### 3.1 States

| Now | Event | Next | Recovery budget |
|---|---|---|---|
| in session, idle | `trial_complete` with its own `allocation_id` | close the session, connect, register again | not charged |
| in session, idle | `trial_complete` from a different allocation, or the worker has no token | treated as `shutdown` | not used |
| in session | `shutdown` frame | exit, zero reconnects (A6, unchanged) | not used |
| any | SIGTERM or SIGINT | exit, zero reconnects (A6, unchanged) | not used |
| in session | socket lost, no stop set | Defect A recovery, unchanged | charged |
| re-registering after `trial_complete` | the connect fails | Defect A recovery, unchanged | charged |
| waiting for a trial | idle limit reached | exit, cause `idle_limit` | not used |

In code terms: `_dispatch` gains one branch (WORKER:2882-2891), `_run_session` gains one outcome, and `serve_forever` gains
one branch before the exit test (WORKER:2634-2657). `trial_complete` never touches `_stop`.

### 3.2 A busy worker

A worker is serial. It cannot read `trial_complete` while it computes. Two cases leave it busy:

- **An aborted trial.** The study ends (3.4), so no `trial_complete` is sent.
- **A committed hybrid trial.** When a hybrid stripe's lease expires it is placed on another worker (COORD:8593-8599). The
  first worker is not told. The trial can commit while that worker is still computing the old attempt. By reading; not run.

In the second case the socket closes under it. It finishes the current sub-stripe. Then one of three things happens:

| What it meets | What it does | Where it ends |
|---|---|---|
| the send fails | transport loss; drops the assignment without replay (WORKER:2718-2736); reconnects | idle, in the held socket's queue |
| the send lands in a dead socket, then the read fails | same | same |
| the send lands and `trial_complete` is still readable | reads it | same |

All three end in the same state. **No old result can reach the new trial,** for two separate reasons. The worker sends only on
its current socket and drops unsent work before it reconnects. And a stripe id belongs to one run: the new coordinator does
not know it and refuses without touching the ledger (COORD:4018-4020).

This worker may register late. Trial 2 then waits inside its normal 180 s admission window. If one sub-stripe takes longer
than that, trial 2 fails as it would today. The longest sub-stripe per card is measurement M2.

### 3.3 The stale same-id worker, impossible by construction

**Rule.** A coordinator binds a worker id only if the presented pair equals its own expected pair. "No token" equals only "no
token". The check sits at the top of `_serve_register_frame` (COORD:11620), before `_serve_register` (COORD:11673).

**Why timing does not matter:**
- *From an earlier allocation:* its id is on its command line and cannot change. The new id is a fresh uuid4. They are never
  equal, whether it connects first, last or in the middle.
- *From this allocation, but replaced:* its incarnation is lower than the table's. Refused. (The first build replaces nobody;
  the field is there so the wire format need not change later.)
- *From this allocation, not replaced:* it is the right process. Two sockets from it are the existing A5 case, unchanged.

**What a refusal does:** sends `shutdown`, records a close intent, drops the socket. It binds no id and writes **no worker
row**, because that write is `INSERT OR REPLACE` by worker id (COORD:2049) and would overwrite the right worker's row. The
`shutdown` frame is a courtesy so the stale worker leaves at once. Safety does not depend on it: if it is lost, the worker
is refused again until its 180 s budget ends.

**Why `shutdown` is right here:** an allocation holds its port for its whole life. A worker of allocation A can reach
allocation B on that port only if A no longer holds it.

**Assignment.** Beta asked for frozen membership *and* allocation identity before assignment. Stripes go only to workers in
`wconn_by_worker`. Nothing enters that map without passing the pair check, and the execution-set check still applies after it.

**Remaining gap:** a worker **without** a token reaching a coordinator **without** an allocation. That is today's launch
route, and it behaves as today. Coordinators running old code also ignore the token.

### 3.4 When a trial does not commit

| Option | Effect |
|---|---|
| **A. The allocation closes. DECIDED for the first build** | Same as today in effect: a miner trial without validated provenance raises (STEP1:1385) and the study has no `catch=` (`window_optimizer_bayesian.py:1256-1258`), so by reading the study ends anyway. Trial 2 never meets a failed clean-up or a lost worker |
| B. Continue if the abort was clean | Longer unattended studies. Needs a study-level rule for failed trials, plus proof of the abort path |

**DECIDED (owner, 2026-12-11 07:28 item 3): option A.** "a failed commit ends the study [...] Both name the cause." The close
report therefore names the cause of the failed commit (4.5); gate A22 covers it. B is not built now.
B can follow later without a protocol change. WATCHER may start a new run under its own rules; that is unchanged.

## 4. Cancel and reaping

### 4.1 Cancel
- **Request:** a small file in the allocation's record folder that names the `allocation_id`. A SIGTERM handler in the Step 1
  process raises the same flag. The file is the main route, because WATCHER waits only 1 s between SIGTERM and SIGKILL
  (`agents/watcher_agent.py:3771-3780`).
- **Effect:** no new trial starts. In a running trial the serve loop sees the flag beside its other terminal tests and calls
  the existing `fail_trial` with a new terminal class, `cancelled`. Then the allocation closes.
- **Who may ask, and how long the asker may wait, is Q3. It is parked (B104) and not designed here.**

### 4.2 Closing (one routine for every exit path)
1. Refuse new trials. Set the record file to `CLOSING`.
2. Answer every worker queued on the socket with `shutdown`. Close the socket.
3. SIGTERM the allocation's processes by token. Wait the grace period. SIGKILL what is left.
4. Check each process is gone. Report per worker `RELEASED`, `STILL_HELD` or `UNAVAILABLE`. An unreachable rig is
   `UNAVAILABLE`, never clean.
5. Write the result to the record file with the sha256 of each log it names, **and the cause of the close (4.5)**. A failed reap
   never replaces the study's own error.

**The reap runs on its own thread.** `fail_trial` waits on the abort with no limit (COORD:8832), and the teardown waits on two
executors with no limit (COORD:10733-10738). A stuck abort must not keep the GPUs busy, so the allocation can close the
socket and reap without it. The staging space is then reported as `STILL_HELD`, not freed.

**Local workers** start in Step 1's process group, so WATCHER's group kill reaches them too. (PWC gives its local workers
their own session; this differs on purpose.)

### 4.3 Bounds. Numbers come only from code or a record; otherwise the measurement is named

| Step | Bound | Source, or measurement |
|---|---|---|
| Cancel seen by the serve loop | one loop pass, **no enforced number** | message and control-block times are measured, not bounded (FF 2.40): **M1** |
| Abort clean-up | **none today** | `phase5_abort_timeout` is never read (COORD:628-630). A limit on the wait alone would not help: teardown would still wait for the same thread. Left as is, with its own to-do row; release does not depend on it |
| Reader threads | 1 s each, up to 25 s for 25 workers | COORD:10724-10725 |
| Busy worker leaves after SIGTERM | end of the current sub-stripe (by reading: Python runs the handler only after the GPU call returns) | longest sub-stripe per card: **M2**. Recorded so far: longest **stripe** 22.6 s on the 3080 Ti (PLAN C) |
| Grace before SIGKILL | starting value 15 s, PWC's (PWC:285) | must exceed M2 on that card, or the rig is killed inside a kernel. Final value after M2 |
| After SIGKILL, local check | 10 s | PWC `:1817-1822` |
| Idle worker with no trial | `--idle-limit`, **no number yet** | must exceed the longest real gap between trials: **M3** |
| Worker whose Step 1 process died | current sub-stripe, then at most the remaining 180 s budget | WORKER:1790-1809; gate A8 |
| Parked worker never released | 900 s | WORKER:2961 |
| Whole close, cancel to all `RELEASED` | **no number yet** | **M4**, reported to the owner before unattended use |

### 4.4 Exit paths

| Path | What reaches the reap | Backstop |
|---|---|---|
| Last trial done | `close()` in STEP1's `finally` | idle limit |
| Exception out of the study, or ingest refused after commit | same | idle limit |
| Cancel file or SIGTERM | flag, then `close()` | group kill |
| Lost ownership of the resources | same flag. Who decides that is Q3, parked | idle limit |
| SIGKILL or crash of Step 1 | no code runs. The kernel closes the socket; local workers die with the group if WATCHER killed it | others spend at most 180 s in recovery and exit; the next `open()` finds the old record, checks the owner process is gone (pid and start time), and reaps by that old id |
| Host or network of a rig lost | `UNAVAILABLE` in the close report | idle limit on the rig. With no keepalive set, a dead path is noticed only by the operating system: UNVERIFIED |

### 4.5 The cause, by name (owner, 2026-12-11 07:28 item 3)
A close that follows a failed commit or a dead worker records its cause. These are the two cases the owner named.

| What ended the study | What the close report names | Where it is read |
|---|---|---|
| The trial was aborted | run id, trial number, terminal class, reason; stripe, worker and attempt when recorded | the trial's ledger row, written in the same statement as the abort (COORD:1930-1945). **Not** the Step 1 error: for an abort of any other kind that error still speaks of missing threshold provenance (STEP1:1385-1393) |
| The commit was recorded but its delivery failed | run id, trial number, `commit_delivery_status`, the error text | the status is in the ledger (COORD:1968-1975). **The text is in no record today:** it is only on the event that `commit_trial` returns (COORD:8725-8738), and `serve_trial` drops that return value (COORD:10670). The build must carry it into the trial result |
| The commit clean-up is not `done` | run id, trial number, `commit_cleanup_status`, and the exception if one was raised | the ledger row (COORD:8806) |
| A worker died between trials | worker id, incarnation, host, pid; exit code or signal; the worker's own last stop cause if its log has one; the log's sha256 | the allocation's worker table, the process handle of a local worker, the worker's log. For a rig worker, what the rig starter (8.2 step 8) can read |

If a cause cannot be read, the report says `NOT RECORDED` and lists what was looked at. It is never blank and never guessed. The
error that ends the study carries the same cause.

## 5. The 14 questions

**Q1. Who owns the pool, and for how long?**
One allocation per Step 1 study, inside the backend. STEP1 only opens and closes it. That meets Part B section 7 (`:177-179`):
WATCHER, Chapter 13 and selfplay own nothing. It also agrees with S156, which put the owner in the Step 1 integration layer
(`:132-134`). Rejected: a hidden module-level pool closed by `atexit`. It cannot see the study end, and nothing runs on a kill.
*Open:* nothing for one card. Starting **rig** workers from the backend is part of the build order (section 8.2, step 8;
DECIDED, owner 2026-12-11 07:28 item 4).

**Q2. What is the trial-complete signal, and how does a busy worker learn of it?**
A new frame, sent only after a commit. A busy worker does not need to learn of it (3.2): it loses the socket and ends in the
same queue. Evidence: INV 2.3 and probe 1.
*Open:* the committed-hybrid case has been read, not run. Gate A6-TC3 covers it.

**Q3. What happens when coordinator and worker versions differ?**

| | Old worker | New worker |
|---|---|---|
| **Old coordinator** | today | extra fields dropped; gets `shutdown`; exits |
| **New, no allocation** | today | with no token: today. With a token: refused |
| **New, with allocation** | refused at register (no token), so it can never receive the new frame | this design |

This avoids the trap INV found: an old worker would read an unknown frame type as a lost socket and reconnect.
*Rejected:* a field on `shutdown`. It is smaller, but it blurs the two meanings D3 keeps apart.

**Q4. How is a worker bound to the current allocation?**
By the pair check at registration, before binding (3.3), plus the unchanged execution-set membership.
*Open:* nothing known.

**Q5. If old and new workers share an id, which wins?**
The one with the current pair, in either order of arrival. Today the first wins (COORD:11692-11698).
*Open:* nothing known.

**Q6. What does a worker do between trials, and for how long?**
It registers at once and waits in the queue of the held socket. The wait costs no recovery budget (probe 1). The idle timer
starts at `trial_complete` and stops at the first frame from the next coordinator. That frame is a `status` query, because a
worker can be admitted and still get no stripe in a short stage. The worker's reply is already ignored by
the dispatcher (COORD:11836-11837). The timer is a separate clock, **not** a socket timeout:
gate A8-B3 requires a restored session to block normally (WORKER:2839-2845).
*Open:* the number (M3). The gap includes ingest, checkpoint and the sampler, and has never been measured.

**Q7. Does the recovery budget restart per trial? DECIDED: option B** (owner, 2026-12-11 07:28 item 1).

| Option | For | Against |
|---|---|---|
| A. Never (today). Not chosen | certified text unchanged | a healthy worker in a long study leaves once its losses add up to 180 s |
| **B. It restarts only on a `trial_complete` with its own `allocation_id` and a `run_id` it has not seen. DECIDED** | it cannot revive an orphan: an orphan or a refused duplicate never receives that frame | **CHANGES A RULING** (FF 2.32 section 14, "cumulative across all episodes") |

Within a trial both are identical, and 180 s is never redefined. The first two-trial run does not need B.

**This changes a certified rule. The record:**
- *The rule:* FF 2.32 section 14 (`:1883-1884`): the budget is "positive-finite, cumulative across all episodes", because "a
  per-episode reset re-creates the immortal orphan under duplicate-rejection ping-pong".
- *The owner:* "The 180-second recovery budget restarts after each completed trial. Record that this changes the certified
  cumulative rule, and why."
- *Why* (the lead's note under that entry, not the owner's words): "without it a healthy worker in a long study leaves once its
  small losses add up to 180 s; the restart happens only on a trial_complete frame carrying the worker's own allocation id and an
  unseen run id, which an orphan or refused duplicate never receives."
- *What stays:* the budget is positive and finite, is still read from the 180 s admission constant, and is still cumulative across
  all episodes **between** two completed trials. It is not a per-episode reset.
- *Text that follows the code when it lands, not now:* FF 2.32 section 14 and the comment at WORKER:1918-1921 ("total wall time
  this worker has ever spent inside recovery").

**Q8. What replaces a worker that dies between trials? DECIDED: option A, nobody, in the first build** (owner, 2026-12-11 07:28
item 3: "a worker that dies between trials is not replaced. Both name the cause.")

| Option | Effect |
|---|---|
| **A. Nobody, in the first build. DECIDED** | the between-trial check finds it, names it and the cause of its death (4.5), and closes the allocation at once, instead of a 180 s admission failure |
| B. One restart per id per gap, with incarnation + 1 | longer studies; more process starts; may hide a GPU fault. The old process must first be confirmed gone. The next preflight re-freezes the cohort |

Never mid-trial in either option: a same-id worker would re-enter the frozen cohort on its capability signature alone
(COORD:5093-5125).

**Q9. What must be proven clean before trial 2?**
All of these, read back, not assumed:
- trial 1 is `committed` and its `commit_cleanup_status` is `done` (COORD:8806);
- held reservations are **zero across all runs** in that ledger. The sum is global (COORD:1514-1523), while the derived file
  ceiling covers one trial (COORD:5256-5258);
- both executors are shut down, and no orphan fetch thread is left (COORD:10741 counts them);
- the listening socket is open and is the same one;
- every worker in the table is alive.

Any miss means no trial 2. Retained reservations are **never** released to make room: keeping them after a failed clean-up is
the certified rule (COORD:8845-8847). At `open()`, leftovers from an earlier crash also refuse the open and are listed by run id.
*Open:* whether WATCHER may clear such leftovers by a rule of its own. Not designed here.

**Q10. How does every exit path reach the reap, and within what limit?**
Section 4.4 for the paths, 4.3 for the limits. *Open:* M1, M2 and M4.

**Q11. How is release confirmed before hand-off?**
By the close report (4.2 step 4): every process gone, socket closed, zero held reservations. Anything else is not released.
*Open:* the claim that is then handed over, across selfplay, WATCHER and manual launches, belongs to OPDESIGN section 16
item 8 and to Q3. **Parked.** This design only supplies the report that a claim would read.

**Q12. Which certified text changes?**

| Text | Change |
|---|---|
| Gate A6 (`tests/test_s172_defect_a_transport_recovery.py:1208-1335`) | its existing arms stay byte-identical; new arms A6-TC1 to TC3 are added. CHANGES A RULING, accepted (D3) |
| "Three causes, one discriminator" (`g_state_machine_three_way`) | stays for the three; the fourth outcome gets its own arm |
| Section 14, cumulative budget (FF `:1883-1884`) | restarts at a completed trial (Q7). CHANGES A RULING, DECIDED by the owner 2026-12-11 07:28 |
| "One active trial per coordinator process" (FF:1409-1412) | **unchanged**: strictly one after another, with a new coordinator each. New and uncertified: one worker process that serves two coordinators in turn |
| "Long-lived" in `docs/PHASE7_PREREQUISITES.md:34-39` | reads as the **run** whose candidate list grows, not the worker. No change. Its text says the in-memory clear is off; the code now has it on (STEP1:475) |
| Release barrier | one per study. It exists so that no worker registers before its start-up record is checked (WORKER:3050-3058), and that happens once per process |
| Fresh rig kernel cache | the policy's own words are "at worker start-up, nothing more" (`scripts/launch_fleet_manual.sh:177`). One per study meets the words but **not the reason**: see 6.1 |

Test pins that must move with a declared reason: nine message types, not eight (`tests/test_s172_phase2_protocol.py:122-138`);
three close intents, not two (`tests/test_s172_attempt6_remediation.py:1165`); `_serve_register_frame` and
`_write_threshold_provenance` in the declared-changed lists (`tests/test_s172_mp1_drain_attribution.py:1407`,
`tests/test_s172_r1_drain_remedy.py:2129`). Aim: no new `def` in COORD. `tests/test_s172_admission_stall.py:502-520` pins a
changed set too; whether it is green today is UNVERIFIED.

**Q13. Is each trial's evidence its own?**
Run id, ledger rows, plan, manifests and results already are. `threshold_provenance.json` is not (COORD:10828). Change: write
`threshold_provenance_<run_id>.json` and record its sha256 in the trial result. Keep writing the old name as well, because two
readers use it (`scripts/extract_miner_bundle.py:693`, `tests/smoke_s172_phase5_d6_zeus_single_gpu.py:670`).
*Open:* this closes a recorded Phase-7 blocker inside this build. Beta may prefer it separate.

**Q14. What is measured before any speed claim?**

| Count | How |
|---|---|
| Worker process starts per study | the allocation's record file |
| GPU kernel launches per trial | `subs_computed` in the stripe record (WORKER:2462): one executor call is one launch (WORKER:1397). No new counter |
| Idle time between trials | last `trial_complete` to first `stripe_assign`, per worker (M3) |
| Work per hour | seeds swept over wall time, never a sum of per-stripe rates (FF:1405-1408) |
| S156's two checks | worker count stays at the table size; memory and PageTables do not climb from trial to trial |

No speed claim is made here.

## 6. Second-trial state, item by item

| State | Treatment | Shown by |
|---|---|---|
| Coordinator, ledger handle, `run_id`, cohort, leases, credits | new per trial, as today | A13 |
| Reservations after a commit | must be zero | A15 |
| Reservations after a failed clean-up | retained; no trial 2 | A15 |
| Spool files of an aborted trial | the allocation ends; leftovers listed in the close report. No sweep is added | A12 |
| 180 s budget | the gap is free; it restarts at a completed trial (Q7, DECIDED) | A14 (the gap only; see 8.1) |
| Stop flags | never set by `trial_complete` | A6-TC1 |
| Current stripe, progress, unsent results | dropped by the existing no-replay routine | A6-TC3, A10 |
| `_last_stripe_acct` | cleared at `trial_complete`, so a later record cannot quote the old trial | A6-TC1 |
| `stripes_done`, `stripes_error` | stay cumulative for the process. Nothing decides on them (heartbeat and status only, by reading) | none |
| `session_events` (unbounded, WORKER:1924) | cap with the existing 4096 rule used for stripe events (WORKER:1763) | A16 |
| Residue window cache | one small list per new window. Keep; the dataset hash is checked before every hit (WORKER:1009-1042) | A16 |
| GPU buffers | freed per sub-stripe already (INV 2.4) | M5 |
| Host memory, VRAM, PageTables | **unknown** | M5, over more than two trials |
| Heartbeat thread | may send one heartbeat before `register` on the new socket. Existing race; by reading the frame is dropped as unbound (COORD:11801-11806) | A6-TC1 with a fast heartbeat |
| Dead worker | Q8 | A17 |

### 6.1 Compiled kernels on the rigs (the main fleet risk). DECIDED: `per_trial` on the rigs, `keep` on the 3080 Ti

Owner, 2026-12-11 07:28 item 2: "Rig workers recompile kernels every trial; the 3080 Ti keeps its kernels. Record the 4-of-4 warm /
0-of-8 cold fault lead as the reason." **The reason is lead L-7** (`docs/LEADS.md:507`, tally `:590-592`): warm faulted 4 of 4, cold
faulted 0 of 8 (clean 8 of 8).

Lead L-7 is **open**. On rrig6600 and rrig6600c, phase 4: cold kernel path clean 8 of 8, warm path faulted 4 of 4
(`docs/LEADS.md:590-592`). The launch policy therefore gives every rig worker a fresh cache. A worker that stays up has its
kernels in memory (`sieve_gpu_worker.py:124-131`), so **trial 2 starts every phase warm**. A fresh disk cache at start-up does
nothing for it.

What is not known: whether a kernel already in memory behaves like one loaded from disk. No such run exists. The lead also
notes an old in-process pre-compile that "made crashes worse" (`docs/LEADS.md:528-529`).

| Option (a worker flag; the same geometry either way) | Effect |
|---|---|
| `keep` | kernels stay in memory. Fastest |
| **`per_trial`** | at `trial_complete` the worker forgets its sieve kernels and points at a new empty cache folder. Each phase compiles again, as in a one-trial launch. Recorded cold gap: about 280 to 1,430 ms per worker |

**DECIDED:** `keep` on the 3080 Ti, `per_trial` on the rigs. `keep` on a rig would depart from this and needs the owner's word.
Compiling is not a kernel launch, so the launch count does not move. *Open:* that CuPy re-reads the cache folder within a process, and that forgetting
the kernel really recreates the cold gap. Both UNVERIFIED; a one-card check comes first. L-7 stays open either way.

## 7. What must not change, and how that is shown

| Certified behaviour | How it is shown unchanged |
|---|---|
| F1/F2 leases: one active claim, backlog without a lease, constant phase terminal, one hybrid retry (FF 2.27) | the pinned functions stay byte-identical: `claim_stripe`, `schedule_pending_stripes`, `renew_lease`, `_renew_active_lease`, `process_lease_expiry`, `_handle_stripe_failure_locked`, `_execution_set_expected_workers` (`tests/test_s172_attempt6_remediation.py:4387-4391`). Gates A3 and A4 unchanged |
| Frozen cohort is the authority; full count, never lowered | `freeze_trial_cohort`, `cohort_eligible` and the live-eligibility rule untouched; A2 and A7 unchanged; trial 2 freezes its own |
| Defect A: three-way state machine, no replay, one live socket per id, bounded recovery (FF 2.32) | A1-A8 run unchanged; `_classify_session_end` and `_recover_session` byte-identical (the Q7 reset sits outside them) |
| Reader-exit records (FF 2.40) | `_conn_reader_loop` untouched; one new close-intent word |
| `_serve_register`, and its single caller | byte-identical; the check is in the caller |
| 180 s admission, unlimited execution | not touched |
| The 22-array output (`utils/canonical_arrays.py:98`) | A18: two trials in one allocation against two one-trial runs with the same inputs: every array equal by sha256 |
| Kernel launches per trial not raised (FF 2.50) | A19: executor calls per trial equal in both routes, same geometry |
| Default route | A20: with no allocation, the frames sent are the same as on `9d17f3a` |

## 8. Tests and build order

### 8.1 CPU loopback gates, each with a mutant that must fail
Real coordinator, real worker, stub executor, no GPU. A6-TC1 to A14 keep PLAN's names; the rest are new.
**Known gap, not filled in v2:** A14 shows that the gap costs no budget. No gate here drives the Q7 restart itself, in either
direction. v1 had the same gap while Q7 was open. Beta is asked what it wants proven (request, Q1).

| Gate | Proves | Mutant |
|---|---|---|
| A6-TC1 | `trial_complete`: no recovery attempt, no stop flag, same identity registers again (heartbeat set very fast) | the frame sets `_stop` |
| A6-TC2 | `shutdown` after a `trial_complete` still exits with zero reconnects | `shutdown` handled as `trial_complete` |
| A6-TC3 | committed hybrid trial with the first worker still busy: it joins trial 2 idle; its old work is never sent | replay of the unsent result |
| A9 | stale worker, same id, old allocation, arriving **first**, **last** and **during** trial 2: refused; the right worker admitted each time; no worker row changed | (i) check removed; (ii) refusal by quarantine, which probe 2 shows blocks the id |
| A9b | same id, same allocation, older incarnation: refused | only the allocation id compared |
| A9c | token against no token, both ways: refused | an empty token accepted as "any" |
| A10 | a late result for a trial-1 stripe changes no trial-2 row | stripe ids without the run prefix |
| A11 | idle limit: the process exits; an admitted worker with **no stripe** does not | timer not stopped by the `status` frame |
| A12 | every row of 4.4 reaches a close report; SIGKILL of the parent is covered by the next `open()`; a second allocation's workers survive the reap | reap by process name |
| A13 | two committed trials in one process: N worker starts, not 2N; two cohorts, two run ids, two provenance files, each trial's own settings | `shutdown` sent at every trial end |
| A14 | a gap longer than the recovery budget costs none of it | socket closed between trials |
| A15 | one held reservation, or a failed clean-up, stops trial 2, and nothing is released | check counts only the current run |
| A16 | 100 short trials: event list capped, thread and file counts flat | cap removed |
| A17 | a worker killed between trials: named, allocation closed, before the 180 s window; **the close report names the cause** (4.5: worker id, incarnation, exit code or signal) | (i) liveness check removed; (ii) the worker is named but the cause is left out |
| A18 | 22 arrays equal (section 7) | one changed threshold in trial 2 |
| A19 | launches per trial equal | sub-stripe size halved in trial 2 |
| A20 | default route unchanged | `trial_complete` sent without an allocation |
| A21 | cancel with the right id stops the trial and closes; with a wrong id does nothing; a hung abort does not delay the worker reap | reap waits for the abort |
| A22 | a failed commit ends the study and **names the cause** (4.5). Three arms: the trial aborts; the commit delivery fails; the clean-up is not `done`. Each time: no trial 2, and the close report and the study's error carry the cause of that arm | (i) the next trial starts; (ii) the report repeats the Step 1 provenance message instead of the recorded cause; (iii) the delivery error text is dropped, as today |

**These gates cannot show** anything about a GPU, a rig, real gap times or memory growth on a card.

### 8.2 Order (OPDESIGN section 16 item 4, with step 8 added by the owner, 2026-12-11 07:28 item 4)

| Step | Who or what starts it |
|---|---|
| 1. Beta reviews this note | the lead, as its own exchange, after the current relay queue (owner, same entry, item 4) |
| 2. Build on CPU loopback: PROTO, WORKER, COORD, `miner/allocation.py` with the **local** starter, STEP1's miner branch | after 1 |
| 3. Attack by an agent that did not write it | after 2 |
| 4. Beta before commit (coordinator, worker and launch path) | after 3 |
| 5. Land | the owner commits and pushes |
| 6. Rig code sync of the governed files, then the parity gate | **OWNER GO** (touches the rigs) |
| 7. Two-trial run on one VM101 card: M1 to M5 for that card, 22-array comparison, both kernel options | **OWNER GO** (GPU) |
| 8. The **rig** starter in the backend (3 s stagger, start-up record check, cache rule, token on the command line): build, attack, Beta before commit | no GPU |
| 9. Fleet measurement: first two trials with `per_trial` kernels and the fault recorder on. `keep` on the rigs is a separate, later test, and departs from decision 2 | **OWNER GO** (rigs) for each |

**Step 8 is DECIDED** (owner: "Include the rig starter in the build order."). It is added to the recorded order. Nothing in
`miner/` starts a worker today, so without it the fleet run would use the operator script. *Not chosen:* passing the id through
`scripts/launch_fleet_manual.sh` for step 9. Smaller, but it leaves Part B section 7's "backend-owned startup" unmet for the fleet.

`n_parallel` greater than 1 with an allocation is refused at `open()`.

### 8.3 Measurements owed

| Id | What | Sets |
|---|---|---|
| M1 | cancel request to abort recorded, 20 or more repeats per arrival point | cancel bound |
| M2 | longest sub-stripe per card type and family | SIGTERM grace |
| M3 | gap between trials, median and maximum | idle limit |
| M4 | close start to all `RELEASED`, idle and busy | release bound, taken to the owner |
| M5 | host memory, VRAM and PageTables per trial, over 10 or more trials | any limit on study length |

## 9. UNVERIFIED
- A real second trial on a surviving worker, on any GPU.
- The busy worker in a committed hybrid trial (3.2), and the heartbeat-before-register race: by reading.
- How a busy worker ends after SIGTERM. By reading, its next send hits an assertion and the process exits with an error code.
- How CuPy treats a changed cache folder inside a running process.
- Whether a kernel kept in memory carries the L-7 risk.
- PLAN C's timings: quoted, not measured again.
- That the error text of a failed commit delivery is recorded nowhere (4.5): by reading.
