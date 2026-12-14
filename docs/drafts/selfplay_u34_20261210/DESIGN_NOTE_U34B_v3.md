# Design note, U-34 option (b): RANGE-MINER workers that stay up across trials (v3)

2026-12-12, s322a. Base: main `e8a4953`. v2 (s257a, base `6ccc4f3`, sha256 `da0c6cb3f49c8b2aa6e89cf4311038c2e6d2c20282ad7fc9c3460747ee84b8d2`)
went to Beta as `X-U34B-DESIGN` R1. **v3 answers Beta's R1 review** (`docs/exchange/from_beta/X-U34B-DESIGN_R1_BETA_REVIEW.md`,
sha256 `2d50b3cd8585c9d70c302ab6cee417439a66d7f610d9a3e0611872c2923dd708`): three LIVE objections (Q3, Q6, Q7), one NEEDS EVIDENCE
(Q4), three suggestions (Q1, Q2, Q5) and Finding 1. Every change against v2 is marked in the text as **[v3 Qn]** or
**[v3 F1]** and listed row by row in `CHANGES_v2_to_v3.md`.

**Plan only. No code is written or changed.** No GPU, no rig, nothing launched; the two CPU probes of section 2.4 were run by
s195a on `9d17f3a` and not run again. `git diff --stat 6ccc4f3 e8a4953` over `miner/`, `window_optimizer_integration_final.py`,
`window_optimizer_bayesian.py`, `sieve_gpu_worker.py`, `scripts/launch_fleet_manual.sh`, `scripts/gate12_parity_gate.py` and
`tests/test_s172_defect_a_transport_recovery.py` is empty (run by s322a, 2026-12-12), so v2's code anchors hold on `e8a4953`.
**Nothing here says anything about hit rate. This is a speed and lifecycle change.**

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
| 1 | section 3.5 (when the restart happens) **[v3 Q3]**, section 5 Q7, Q12; section 7 |
| 2 | section 3.5 (when the kernel action runs) **[v3 Q3]**, section 6.1 |
| 3 | section 3.4, 3.6 **[v3 Q3]**, section 5 Q8, Q9, section 4.5 (the cause), gates A17 and A22 |
| 4 | section 8.2, step 8 |

Short names: **COORD** = `miner/range_miner_coordinator.py`, **WORKER** = `miner/range_miner_worker.py`, **PROTO** =
`miner/range_miner_protocol.py`, **STEP1** = `window_optimizer_integration_final.py`, **PWC** =
`persistent_worker_coordinator.py`, **INV** = `PARTB_S7_PWC_INVESTIGATION_s180d.md`, **PLAN** = the 12-05 plan (s103i),
**FF** = `docs/TFM_PROJECT_FACTS_SKILL.md`, **OPDESIGN** = `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`,
**BETA-R1** = Beta's R1 review named above. "Allocation" = one set of workers started for one Step 1 study.

## Prior record

### 1. Searches run
- By s195a on `9d17f3a` and s257a on `6ccc4f3`: as listed in v2, Prior record 1 (unchanged; v2 is in this folder).
- **[v3] By s322a on `e8a4953`, 2026-12-12:** `/bin/grep -rln` for `X-U34B`, `U-34`, `trial_boundary\|boundary_ack\|boundary_seq`,
  `threshold_provenance_<run\|per-run threshold provenance`, `cancel observer\|reaper start` and `owner PID and start time\|pid and
  start time` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
  docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Hits: `U-34` only, in the master list, the selfplay
  engine and opdesign exchanges, `X-STEP1-RESUME_R1` and `docs/exchange/LEDGER.md:120`; each read in context, none decides anything
  new. `X-U34B` has no hit in the tracked tree because the R1 request and review are untracked in the main tree today (`git status
  --porcelain` there, 2026-12-12). The new terms have no hit. Also read: BETA-R1 in full; the owner entry `:302-319`;
  `docs/TODO_CONSOLIDATED.md:100` (build order), `:258` (B37), `:326` (B104), `:356` (B134); OPDESIGN `:318`, `:332-336`;
  `AGENTS.md:101-105`; `CLAUDE.md:158`; `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`.

### 2. Documents that already decide or record the subject

| Document | What it settles |
|---|---|
| Owner 2026-12-07 19:33, item 12 (`OWNER_RULING_owner_questions_batch1_20261207.txt:12`; row B37, `docs/TODO_CONSOLIDATED.md:258` **[v3: anchor moved from :246]**) | Option (b), persistent workers |
| Owner 2026-12-11 07:28 (`OWNER_RULING_four_track_lanes_20261209.txt:302-318`; lead note `:319`) | The four decisions quoted above |
| Owner 2026-12-09 (`OWNER_RULING_selfplay_drawtimes_20261209.txt`; OPDESIGN:332) | D3: gate A6 gains a non-terminal outcome, `trial_complete`. Explicit `shutdown` keeps its meaning |
| OPDESIGN:101, :318, :336 | One exchange with the cancel and reaping bounds; build order; the "long-lived" question is settled in this note |
| `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148-153`, `:175-191` | Provenance overwrite is a Phase-7 blocker that Part B scoped out (`:148-153`) **[v3 Q7]**; worker lifecycle belongs to the backend, adopt PWC's responsibility, never its code (`:175-191`) |
| INV (s180d, **not on main**, in this folder) | The section 7 investigation, the busy-worker probe, the 14 questions |
| PLAN section B `:84-144` (s103i, sha256 `5dd5c818...`, **not on main**, in this folder) | First draft: frame, `allocation_id`, token reaping, gate names A6-TC1/2, A9-A14 |
| `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:42-48`, `X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md` Q2, Q4 | What Beta wants proven |
| **[v3] BETA-R1** | Q2 NO OBJECTION; Q1, Q5 SUGGESTION; Q4 NEEDS EVIDENCE; Q3, Q6, Q7 OBJECTION LIVE; Finding 1 ALREADY RECORDED. Answered in this version |
| FF 2.27, 2.32, 2.40, 2.50 and `:1409-1412` | Lease rules, Defect A, reader-exit records, launch-count rule, "one active trial per coordinator process". **[v3] Quoted from v2; FF is off limits to this session and was not re-read** |
| `docs/LEADS.md` L-7 (`:507`, tally `:590-592`), **OPEN** | Rig GPU faults follow a warm kernel path |
| `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:128-150, :302-312` | One pool per Step 1 session, owned by the Step 1 integration layer; two success measures |
| Row B104 (`docs/TODO_CONSOLIDATED.md:326` **[v3: anchor moved from :314]**) | The Q3 reply (how long TFM may wait for a hand-back) is **PARKED** by the owner, 2026-12-09 13:49. Not reopened here |
| **[v3 F1] Governing record named by Beta's Finding 1** | (a) the file-hash policy, `AGENTS.md:101-105` and `CLAUDE.md:158` (owner 2026-12-02): it governs the per-run provenance file, the allocation record, the close report and the boundary records of this design, and every byte a later step verifies (section 4.6); (b) the cache-policy launch checks, `docs/exchange/from_beta/X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`: the backend rig starter inherits them (8.2 step 8); (c) row B134 (`docs/TODO_CONSOLIDATED.md:356`): the FF edit for decision 1 waits on B134 and on the owner's word (Q7, Q12) |

### 3. Label per item

| Item | Label |
|---|---|
| Option (b), `trial_complete`, `allocation_id`, token reap, gates A6-TC1/2 and A9-A14 | ALREADY RECORDED (PLAN B, OPDESIGN:101) |
| Gate A6 gains a fourth session outcome | CHANGES A RULING, **already accepted** by the owner (D3) |
| Recovery budget restarts after a completed trial (section 5, Q7) | **CHANGES A RULING** (FF 2.32 section 14: "cumulative across all episodes"). **DECIDED** by the owner, 2026-12-11 07:28 item 1 |
| `per_trial` kernels on the rigs, `keep` on the 3080 Ti (6.1) | **DECIDED**, same entry, item 2 |
| A failed commit ends the study; a worker dead between trials is not replaced; both name the cause | **DECIDED**, same entry, item 3 |
| The backend's rig starter is in the build order (8.2 step 8) | **DECIDED**, same entry, item 4 |
| The error text of a failed commit delivery is recorded nowhere today (4.5) | NEW in v2 (by reading); ALREADY RECORDED by BETA-R1 Q6 |
| Token check before the id is bound | NEW in v2 (measured, 2.4); BETA-R1 Q2 NO OBJECTION |
| A trial can commit while an old worker is still busy (3.2) | NEW in v2 (by reading) |
| **[v3 Q3]** A worker that misses `trial_complete` re-registers on the held socket without its boundary; boundary confirmed at admission (3.5) | ALREADY RECORDED (BETA-R1 Q3, LIVE). Design answer NEW |
| **[v3 Q3]** `shutdown` when commit delivery or clean-up fails, even if the ledger says `committed` (3.6) | ALREADY RECORDED (BETA-R1 Q3) |
| **[v3 Q6]** A direct cancel path to the reaper that does not need the serve thread (4.1, 4.2) | ALREADY RECORDED (BETA-R1 Q6, LIVE). Design answer NEW |
| **[v3 Q7]** REGISTER keeps today's bytes when there is no allocation (2.2) | ALREADY RECORDED (BETA-R1 Q7, LIVE). Design answer NEW |
| **[v3 Q7]** Per-run threshold provenance inside this build (Q13) | ALREADY RECORDED (Part B `:148-153`, Phase-7 blocker; BETA-R1 Q7) |
| **[v3 Q1]** The allocation-owned socket must size its backlog itself (A14) | ALREADY RECORDED (BETA-R1 Q1; COORD:9648-9655) |
| **[v3 Q1]** The first dial after `trial_complete` must be bounded (3.1) | ALREADY RECORDED (BETA-R1 Q1; WORKER:2279-2282) |
| **[v3 Q4]** "Compiled kernel" log is not a compile decision (6.1) | ALREADY RECORDED (BETA-R1 Q4; `sieve_gpu_worker.py:124-133`) |
| **[v3 Q5]** Rig-side wait record (8.2 step 8) | ALREADY RECORDED (BETA-R1 Q5) |
| Provenance overwrite; `phase5_abort_timeout` never read | ALREADY RECORDED (Part B; INV) |

No item in v3 changes a ruling beyond the ones already decided above.

### 4. Not searched
The rigs, ser8 archives, the private repository, host run logs, project files outside the repository (except INV, PLAN and
the owner ruling file named above), Optuna and CuPy internals, and FF (off limits to this session).

---

## 1. The design in twelve lines **[v3: was ten; lines 6, 7, 9 and 11-12 changed or added]**

1. Step 1 opens one **allocation** per study. The code lives in a new backend module, `miner/allocation.py`.
2. Opening it mints an id, starts its cancel observer, binds the listening socket, writes a record file and then starts the workers.
3. The listening socket stays open until the study ends. Each trial still gets a **new coordinator** and a new `run_id`.
4. Each worker carries the allocation id and its start number on its command line, and sends both when it registers.
5. The coordinator refuses a worker whose pair is not the current one, **before** it binds the worker id.
6. After a trial whose commit, delivery **and** clean-up are all read back as done, the coordinator sends `trial_complete`. The
   worker drops its session and registers again. **[v3 Q3]**
7. After any other ending, **including a committed trial whose delivery or clean-up failed**, it sends `shutdown`, and the
   allocation closes. **[v3 Q3]**
8. Between trials the allocation checks that everything is clean and every worker is alive. If not, there is no next trial.
9. **[v3 Q3]** Every admitted worker must confirm the current trial boundary before it can get a stripe. The boundary is sent again
   at admission, so a worker that missed `trial_complete` still applies it. A missing or wrong confirmation ends the study and names
   the worker.
10. Cancel and reap both name the allocation id. Neither ever kills by process name.
11. **[v3 Q6]** A cancel reaches the reaper directly, from the allocation's own observer thread. It never waits for the serve loop.
12. With no allocation, every path behaves as it does today, **byte for byte on the wire [v3 Q7]**. The per-launch route stays as the
    baseline.

## 2. Parts

### 2.1 Who owns what

| Part | Owns | Does not own |
|---|---|---|
| `miner/allocation.py` (new) | id, record file, listening socket, worker table, start, **boundary table [v3 Q3]**, between-trial check, **cancel observer and reaper thread [v3 Q6]**, reap, close report | leases, stripes, cohort, retries, **the trial's terminal state [v3 Q6]** |
| Coordinator (one per trial, as today) | everything it owns today, plus the register-time pair check, **the boundary check at admission [v3 Q3]**, the choice of end frame, **the trial's terminal state (it stays the only authority) [v3 Q6]** | worker processes |
| Worker | GPU, its session, its idle timer, **its applied boundary [v3 Q3]** | any decision about work |
| STEP1 | calls `open()` before the study, `begin_trial()` before each trial, **`record_ingest()` after each trial's ingest and checkpoint [v3 Q7]**, and `close()` in a `finally` | anything inside |

**Import rule.** Unchanged from v2. The rig parity gate governs every file the worker can import (`scripts/gate12_parity_gate.py:45-66`,
list `:174-185`), and the worker reaches COORD. So COORD must **not** import `miner/allocation.py`. Step 1 imports it and passes the object
through a new keyword-only `allocation=None` on `run_trial_miner` (explicit, because of the `**kwargs` tail at COORD:12521). PROTO, WORKER
and COORD are governed files, so the rigs need the code sync. **[v3 Q4]** The `per_trial` kernel action touches the in-memory kernel table
in `sieve_gpu_worker.py` (`:124-133`), also a governed file (`scripts/gate12_parity_gate.py:184`); if the build changes that file, its bytes
are synced and the parity gate is re-run (8.2 step 6).

### 2.2 What goes on the wire

| Message | Change | Old peer |
|---|---|---|
| `register` | **[v3 Q7]** two new fields, `allocation_id` and `incarnation`, **present only when the worker has an allocation**. With no allocation the frame's keys and values are exactly today's | an old coordinator drops unknown fields (PROTO `from_dict`, `:214-227`) |
| `trial_complete` (new) | `allocation_id`, `run_id`, `trial_number`, **`boundary_seq` [v3 Q3]**. Ends the session | never sent to an old worker (Q3) |
| **`trial_boundary` (new) [v3 Q3]** | `allocation_id`, `run_id`, `trial_number`, `boundary_seq`. Sent once to every admitted worker in allocation mode, before any stripe. Does not end the session. Replaces v2's `status` query as the frame that stops the idle timer | never sent to an old worker |
| **`boundary_ack` (new, worker to coordinator) [v3 Q3]** | `allocation_id`, `incarnation`, `run_id`, `boundary_seq`, `outcome` (`applied` / `repeat` / `refused`), `resets_for_seq`, `kernel_action`, `cache_dir`, `state`, `current_stripe_id`, `pid` | an old coordinator never sends `trial_boundary`, so never receives it |
| `shutdown` | unchanged | unchanged |

**[v3 Q7] How the REGISTER bytes stay the same.** PROTO serialises every dataclass field (`to_dict` = `asdict`, PROTO:67-72; also
`message_to_bytes`, `:263-265`). BETA-R1 Q7 reproduced that defaulted fields would add two keys to every no-allocation REGISTER. So the
two fields are **not** declared as plain defaulted fields that always serialise. `RegisterMessage.to_dict` drops both keys when
`allocation_id` is empty; the coordinator reads them with a default when absent. `from_dict` is unchanged. A20 compares the wire payloads
in both directions against `e8a4953` with the volatile `timestamp` fixed (8.1). The new frame types appear only in allocation mode.
If the build finds that overriding `to_dict` on one class moves a pinned protocol gate, it stops and reports; it does not widen the change.

`IDENTITY_FIELDS` (WORKER) does **not** gain the new fields. The pair is fixed on the command line for the life of the process, so gate A7
and the frozen identity frame stay as they are.

### 2.3 The shared token
Unchanged from v2: `(allocation_id, incarnation)`, a fresh uuid4 and a start number from 1, an identifier and not a secret (PWC:258-273).

| User | How it uses the token |
|---|---|
| Registration | the pair must equal the allocation's table entry for that worker id |
| Boundary **[v3 Q3]** | `trial_boundary` and `boundary_ack` carry it; a mismatch ends the study (3.5) |
| Cancel | the request must name the current `allocation_id`; any other id is refused and logged |
| Reap | matches only processes whose command line carries this id **and**, for local workers, whose pid and start time are in the worker table **[v3 Q6]** |
| Crash clean-up at the next open | reads old record files and reaps by the id written there, **only when that record's owner pid and owner start time no longer name a live process [v3 Q6]**, never by name |

### 2.4 Two probes behind this design
Unchanged from v2 (`probe_held_listener_and_quarantine_s195a.py.txt`, `probe_output_s195a.txt`, one run on `9d17f3a`): a held listener
with a 12 s accept gap and an 8 s budget cost 1.0 s of budget in each arm (`probe_output_s195a.txt:1-3`); a stale worker refused through
the quarantine path keeps its id and the right worker is then `reject_dup_worker`. **[v3 Q1]** BETA-R1 Q1 accepts this as a baseline for one
queued worker. It is not a proof at the resolved worker count; A14 now runs at that count (8.1).

## 3. The worker's life across trials

### 3.1 States

| Now | Event | Next | Recovery budget |
|---|---|---|---|
| in session, idle | `trial_complete` with its own `allocation_id` and a valid `boundary_seq` (3.5) | apply the boundary; close the session; dial and register again through the **bounded** dial (below) **[v3 Q1, Q3]** | reset once per boundary (3.5); the dial and REGISTER are charged, the wait after REGISTER is not **[v3 Q1]** |
| in session, idle | `trial_complete` from a different allocation, a refused `boundary_seq`, or the worker has no token | treated as `shutdown`; the worker's log names why | not used |
| in session | `trial_boundary` (3.5) **[v3 Q3]** | apply it if new; reply `boundary_ack`; stay in session | reset once per boundary |
| in session | `shutdown` frame | exit, zero reconnects (A6, unchanged) | not used |
| any | SIGTERM or SIGINT | exit, zero reconnects (A6, unchanged) | not used |
| in session | socket lost, no stop set | Defect A recovery, unchanged | charged |
| re-registering after `trial_complete` | the bounded dial or REGISTER fails | Defect A recovery, unchanged | charged |
| registered in allocation mode, waiting **[v3 Q1]** | idle limit reached with no frame from a coordinator | exit, cause `idle_limit` | not used |

**[v3 Q1] The dial after `trial_complete` is bounded.** The plain `connect()` has no timeout (WORKER:2279-2280); only the recovery path
passes one (WORKER:2824-2827, `timeout=remaining`) and bounds REGISTER with the residue (WORKER:2828-2843). The post-completion dial uses the
same two bounds, with the remaining budget after the boundary's reset, and then clears the socket timeout (as WORKER:2845). It is a new
small routine, not `_recover_session`, which stays byte-identical (section 7). Recovery accounting ends when REGISTER has been sent; the
read that follows blocks normally and is not charged. A failure here is ordinary Defect A recovery.

**[v3 Q1] The idle timer.** It starts at **every** REGISTER sent in allocation mode, whatever led to it: `trial_complete`, or a transport
loss followed by recovery. It stops at the first frame from a coordinator (in allocation mode that frame is `trial_boundary`). It is a
separate clock, not a socket timeout: gate A8-B3 requires a restored session to block normally (WORKER:2839-2845). v2 started it only at
`trial_complete`, which left a worker that reached the queue by transport loss without an idle bound.

In code terms: `_dispatch` gains two branches (`trial_complete`, `trial_boundary`), `_run_session` gains one outcome, and `serve_forever`
gains one branch before the exit test (WORKER:2634-2657). Neither new frame touches `_stop`.

### 3.2 A busy worker
Unchanged facts from v2, one consequence corrected.

A worker is serial. It cannot read a frame while it computes. Two cases leave it busy: an aborted trial (the study ends, 3.4) and a
**committed hybrid trial** whose lease moved a stripe to another worker while the first was still computing (COORD:8593-8599; by reading).
In the second case the socket closes under it. It finishes the current sub-stripe. Then:

| What it meets | What it does | Where it ends |
|---|---|---|
| the send fails | transport loss; drops the assignment without replay (WORKER:2672-2681, 2718-2736); reconnects | registered on the held socket **without having read `trial_complete`** |
| the send lands, then the read fails (EOF) | same | same |
| the send lands and `trial_complete` is still readable | reads it | registered, boundary applied |

**[v3 Q3] v2 said "all three end in the same state". That was wrong**, as BETA-R1 Q3 shows: in the first two rows the worker never sees
`trial_complete`, so in v2 it would have joined trial 2 with its old recovery spend and its warm kernels. Alpha's own probe had already shown
the send-loss branch reconnecting (`probe_output.txt:2-5`). v3 closes this with the admission-time boundary (3.5): whichever row it took,
the worker cannot get a stripe in trial 2 until it has applied and confirmed the boundary.

**No old result can reach the new trial**, for two separate reasons (unchanged): the worker sends only on its current socket and drops
unsent work before it reconnects; and a stripe id carries its run id (`{run_id}__st{i}_s{idx}`, COORD:9729-9730, 10391-10394), so the new
coordinator finds no such stripe and refuses without touching the ledger (`get_stripe(run_id, stripe_id)` is None, COORD:4018-4020).
**[v3 Q3]** A10 now tests that fence on an **admitted** trial-2 connection, so it does not lean on the pre-registration pair check.

This worker may register late. Trial 2 then waits inside its normal admission window (`DEFAULT_WORKER_ADMISSION_TIMEOUT = 180.0`,
COORD:417). If one sub-stripe takes longer than that, trial 2 fails as it would today, and the study ends with that cause. The longest
sub-stripe per card is measurement M2.

### 3.3 The stale same-id worker, impossible by construction
Unchanged from v2, with BETA-R1 Q2's placement points written in. **[v3 Q2]**

**Rule.** A coordinator binds a worker id only if the presented pair equals its own expected pair. "No token" equals only "no token". The
check sits at the top of `_serve_register_frame` (COORD:11620), before `_serve_register` (COORD:11673). Both registration routes, the
admission drain (COORD:9936-9949) and the message path (COORD:10106-10118), reach `_serve_register_frame` before the first bind. **[v3 Q2]**
A missing or wrong pair for that worker id is refused **before** any identity map, registration count or ledger row is touched.

**[v3 Q2] `ok` is not admission.** The existing execution-set check can still quarantine a socket that registered (`_serve_register`, COORD:11684-11725).
Work goes only to `_eligible()` workers, which already excludes the quarantined (COORD:9722-9723). In allocation mode `_eligible()` also
requires a confirmed boundary (3.5). So a worker gets a stripe only after: pair check, execution-set check, not quarantined, boundary confirmed.
The duplicate, quarantine and frozen-cohort checks stay as they are.

**Why timing does not matter, what a refusal does, why `shutdown` is the courtesy frame:** as v2 3.3. A refusal binds no id and writes no
worker row (`INSERT OR REPLACE` by worker id, COORD:2049).

**Remaining gap (unchanged):** a worker without a token reaching a coordinator without an allocation is today's route. **[v3 Q2]** An old
coordinator decodes and ignores the new keys, so the parity of the deployed coordinator and workers stays part of the run evidence (8.2 step 6).

### 3.4 When a trial does not commit
Unchanged from v2. **DECIDED (owner, 2026-12-11 07:28 item 3): option A**, the allocation closes and the cause is named (4.5). B is not
built now.

### 3.5 The trial boundary, confirmed at admission **[v3 Q3, new section]**

**What it fixes.** BETA-R1 Q3: a worker that missed `trial_complete` (3.2, first two rows) re-registers on the held socket with its old budget
spend and warm kernels. The design must make the completed trial visible after a reconnect and must not give that worker work until it
has applied the boundary.

**The boundary.** The allocation keeps one boundary record: `boundary_seq` (0 at `open()`), `run_id` and `trial_number` of the last trial
that passed the between-trial check (Q9), and that trial's commit event id (`{run_id}:commit`, COORD:8695). `begin_trial()` advances it
only after the check passes. The record is written into the allocation's record file with its sha256 (4.6).

**The worker's rule, for both `trial_complete` and `trial_boundary`** (idempotent, scoped to the allocation and the prior run):

| Frame names | Worker does | `outcome` |
|---|---|---|
| another `allocation_id` | nothing applied; for `trial_complete` treat as `shutdown`; for `trial_boundary` reply then exit | `refused` |
| `boundary_seq` = applied + 1 | **apply once:** reset the recovery budget (decision 1), clear `_last_stripe_acct`, check it is idle with no assignment, run the configured kernel action (`keep` or `per_trial`, decision 2; 6.1), then record the applied seq and run id | `applied` |
| `boundary_seq` = applied, same `run_id` | nothing new | `repeat` |
| any other seq, or the applied seq with another `run_id` | nothing applied; no reset; no kernel action | `refused` |

A worker starts with applied seq 0 and an empty run id, so trial 1's `trial_boundary` (seq 0) is a `repeat`. The same rule then serves the
first trial and every later one.

**The coordinator's rule (allocation mode only).** After the pair check, the execution-set check and the quarantine check pass, it sends
`trial_boundary` with the allocation's current boundary and marks the connection unconfirmed. `_eligible()` (COORD:9722-9723, not a pinned
function) leaves unconfirmed workers out. On `boundary_ack` it checks: same `allocation_id`, `incarnation`, `boundary_seq` and `run_id`;
`outcome` is `applied` or `repeat`; `resets_for_seq` is exactly 1 when seq > 0 and 0 when seq = 0; `state` is `idle` and
`current_stripe_id` is empty; `kernel_action` is the one configured for that worker. Then the worker is confirmed.

**A missing or wrong confirmation ends the study.** Any failed check, a `refused` outcome, or no `boundary_ack` from an admitted worker within
the existing admission window (COORD:417; no new number) calls `fail_trial` with a new terminal class, `boundary_unconfirmed`. The cause
names the worker id, incarnation, host and pid, the expected `(boundary_seq, run_id)` and what arrived, or "no ack by <time>". Option A
then closes the allocation (3.4).

**Why the budget restart stays safe (decision 1).** The reset happens at most once per `boundary_seq` per process (`resets_for_seq`), only
for its own allocation, and only for a seq the coordinator sends. The coordinator sends `trial_complete` only after a commit read back as
fully done (3.6), and `trial_boundary` only for the allocation's current record, which advances only after the between-trial check. An
orphan of another allocation, a refused duplicate, a repeated or older run and an unknown seq never reset it. Gate A23 drives every one
of those (8.1).

### 3.6 Which end frame **[v3 Q3, new section]**

| What the ledger and the commit event show at the end of `serve_trial` | Frame | Then |
|---|---|---|
| `committed`, `commit_delivery_status = done`, `commit_cleanup_status = done`, all read back | `trial_complete` | the between-trial check (Q9) decides whether trial 2 starts |
| `committed`, delivery `failed` | **`shutdown`** | the study ends; the ledger state and the delivery event's error are kept (4.5) |
| `committed`, delivery done, clean-up not `done` (or it raised) | **`shutdown`** | the study ends; the clean-up status and the exception are kept |
| `aborted`, or anything else | `shutdown`, as today | the study ends |

This answers v2's open question (request Q3). The ledger marks `committed` before delivery (COORD:8705-8710), and a failing sink returns an
event with `delivery = failed` and keeps the reservations (COORD:8718-8738). Both are kept as they are. A peer that cannot read the
`shutdown` frame is closed and reaped by the allocation (4.2). A22 asserts the frame sent in every arm.

## 4. Cancel and reaping

### 4.1 Cancel **[v3 Q6: rewritten]**
- **Request:** a small file in the allocation's record folder that names the `allocation_id`, or SIGTERM to the Step 1 process. The file
  is the main route, because WATCHER waits only 1 s between SIGTERM and SIGKILL (`agents/watcher_agent.py:3771-3780`). The SIGTERM handler
  only sets a `threading.Event`; it does no work itself.
- **Who sees it: the allocation's cancel observer**, a thread started first in `open()`, before the socket is bound and before any worker
  starts. It polls the file and waits on the event, with a period that is a setting (starting value 0.5 s; final value after M6).
- **What it does, without the serve thread:** (1) writes `CANCEL_SEEN` with the time to the record file; (2) sets the allocation's cancel
  flag; (3) **starts the reaper thread at once**, which runs the close routine (4.2) from step 1. It does not wait for the serve thread,
  the abort, a sink call, `Future.result()` or an executor drain.
- **The serve loop** still sees the flag beside its other terminal tests and calls `fail_trial` with the terminal class `cancelled`, as in
  v2. It is now the slower of two paths, not the only one. **The coordinator stays the only authority for the trial's terminal state**: the
  reaper never writes a trial row.
- **Why v2 was not enough:** v2 routed cancel only through the serve loop (v2 4.1) and listed "flag, then `close()`" (v2 4.4). A sink call
  inside commit delivery (COORD:8718-8738) or the wait in `fail_trial` (`submit_abort(...).result()`, COORD:8832) can hold that loop before
  its next flag check, with the GPUs still busy (BETA-R1 Q6).
- **Who may ask, and how long the asker may wait, is Q3. It is parked (B104) and not designed here.**

### 4.2 Closing (one routine for every exit path, run on the reaper thread)
1. Refuse new trials. Set the record file to `CLOSING`, with the trigger (cancel, end of study, error, open failure).
2. **[v3 Q6]** Stop the listener: `shutdown(SHUT_RDWR)` then close. Answer each queued connection with `shutdown`, each send bounded by a
   send timeout (a setting, starting value 2 s); a send that times out or fails is recorded per connection as `SHUTDOWN_NOT_DELIVERED`,
   never retried, and does not hold the close.
3. SIGTERM the allocation's processes by token (and, for local workers, pid plus start time). Wait the grace period. SIGKILL what is left.
4. Check each process is gone. Report per worker `RELEASED`, `STILL_HELD` or `UNAVAILABLE`. An unreachable rig is `UNAVAILABLE`, never clean.
   **[v3 Q6]** Peer confirmation has its own deadline (a setting); when it passes, the worker reads `UNAVAILABLE: no confirmation by <time>`.
5. **[v3 Q6]** Report these as **separate observed facts**, never one "clean" flag: listener closed (time); each worker's exit (time, exit code
   or signal, or `NOT RECORDED`); staging release (held reservations by run id, read from the ledger, or `STILL_HELD`); orphan fetch threads
   and reader threads still alive (count).
6. Write the close report with the sha256 of each log it names, **the primary cause (4.5)** and the reap errors (4.6).

**Primary cause kept.** The close report has one `primary_cause` field, set once, by the first of: the trial's own terminal record, the
commit delivery or clean-up failure, the boundary failure, the dead worker, the cancel, the open failure. A reap failure goes into
`reap_errors` and never replaces it. The exception that ends the study is the primary one; a reap exception is attached to it as context,
never raised in its place (the same pattern as the provenance path today, COORD:10661-10667).

**The reap does not wait for a stuck abort.** `fail_trial` waits on the abort with no limit (COORD:8832); the teardown waits on two executors
with no limit (COORD:10733-10738). The reaper thread runs regardless. The staging space is then reported as `STILL_HELD`, not freed
(BETA-R1 Q6 agrees).

**Local workers** start in Step 1's process group, so WATCHER's group kill reaches them too (unchanged from v2).

### 4.3 Bounds. Numbers come only from code or a record; otherwise the measurement is named

| Step | Bound | Source, or measurement |
|---|---|---|
| **[v3 Q6] Cancel request to reaper start** | observer period plus one record write; **no enforced number yet** | **M6** (new). Does not depend on the serve thread |
| Cancel seen by the serve loop | one loop pass, no enforced number | **M1**. Now only bounds when the trial row says `cancelled`, not when the GPUs stop |
| Abort clean-up | **none today** | `phase5_abort_timeout` is never read (COORD:628-630). Release does not depend on it |
| Reader threads | 1 s each, up to 25 s for 25 workers | COORD:10724-10725 |
| **[v3 Q6] `shutdown` send to a queued or blocked peer** | send timeout, starting value 2 s, a setting | outcome `SHUTDOWN_NOT_DELIVERED` |
| **[v3 Q6] Queued connection that never sends REGISTER** | the existing read deadline for unregistered connections, 15 s default | COORD:9646 (`serve_read_deadline`) |
| Busy worker leaves after SIGTERM | end of the current sub-stripe (by reading) | **M2**. Recorded so far: longest **stripe** 22.6 s on the 3080 Ti (PLAN C) |
| Grace before SIGKILL | starting value 15 s, PWC's (PWC:285) | must exceed M2 on that card. Final value after M2 |
| After SIGKILL, local check | 10 s | PWC `:1817-1822` |
| **[v3 Q6] Lost rig transport during reap** | the rig starter's ssh call timeout (8.2 step 8) | outcome `UNAVAILABLE` |
| Idle worker with no trial | `--idle-limit`, no number yet | **M3** |
| Worker whose Step 1 process died | current sub-stripe, then at most the remaining 180 s budget | WORKER:1790-1809; gate A8 |
| Parked worker never released | 900 s | WORKER:2961 |
| Whole close, cancel to all `RELEASED` **and to the final close report [v3 Q6]** | no number yet | **M4**, reported to the owner before unattended use |

### 4.4 Exit paths **[v3 Q6: rows for partial open and cancel changed]**

| Path | What reaches the reap | Backstop |
|---|---|---|
| Last trial done | `close()` in STEP1's `finally` | idle limit |
| Exception out of the study, or ingest refused after commit | same | idle limit |
| Cancel file or SIGTERM | **the cancel observer starts the reaper directly (4.1)**; `close()` in the `finally` joins it | group kill |
| **[v3 Q6] Failure inside `open()` after some workers started** | `open()` runs the same close routine on what it started, writes `CLOSED` with cause `OPEN_FAILED: <step>`, then re-raises the original error | idle limit |
| **[v3 Q6] Cancel during `open()`** | the observer is already running (started first); it stops further starts and reaps what started | idle limit |
| Lost ownership of the resources | same flag. Who decides that is Q3, parked | idle limit |
| SIGKILL or crash of Step 1 | no code runs. The kernel closes the socket; local workers die with the group if WATCHER killed it | the next `open()` reads each old record; **it treats the record as orphaned only if no process has that owner pid with that owner start time [v3 Q6]**; it reaps only processes carrying that record's allocation id and lists only that record's run ids for leftover reservations |
| Host or network of a rig lost | `UNAVAILABLE` in the close report | idle limit on the rig. With no keepalive set, a dead path is noticed only by the operating system: UNVERIFIED |

### 4.5 The cause, by name (owner, 2026-12-11 07:28 item 3)

| What ended the study | What the close report names | Where it is read |
|---|---|---|
| The trial was aborted | run id, trial number, terminal class, reason; stripe, worker and attempt when recorded | the trial's ledger row (COORD:1930-1945). **Not** the Step 1 error (STEP1:1385-1393) |
| The commit was recorded but its delivery failed | run id, **event id [v3 Q6]**, trial number, `commit_delivery_status`, the error text | ledger (COORD:1968-1975) for the status; the event that `commit_trial` returns (COORD:8725-8738) for the text. **[v3 Q6]** The build keeps that event at the call site (COORD:10670 drops it today) and copies it onto the coordinator **before** teardown starts, so the cause survives a later raise in teardown |
| The commit clean-up is not `done` | run id, event id, trial number, `commit_cleanup_status`, and the exception if one was raised | the ledger row (COORD:8806); the exception kept as above |
| **[v3 Q3] A worker did not confirm the boundary** | worker id, incarnation, host, pid, expected `(boundary_seq, run_id)`, what arrived or "no ack by <time>" | the coordinator's terminal record, class `boundary_unconfirmed` |
| A worker died between trials | worker id, incarnation, host, pid; exit code or signal; the worker's own last stop cause if its log has one; the log's sha256 | the allocation's worker table, the local process handle, the worker's log; for a rig worker, the rig-side wait record (8.2 step 8) **[v3 Q5]** |
| **[v3 Q6] The open failed partway** | the step, the error, the workers started and their reap outcome | the allocation record |

If a cause cannot be read, the report says `NOT RECORDED` and lists what was looked at. It is never blank and never guessed. **[v3 Q5]** A
rig that is reachable but whose worker is gone with no exit evidence is a known loss with cause `NOT RECORDED`; an unreachable rig is
`UNAVAILABLE`. Both stop admission.

**[v3 Q6] Carried to Step 1.** The trial result and the close report both carry the run id, event ids, delivery and clean-up status and the
primary exception, including when clean-up itself raises before `serve_trial` returns a result.

### 4.6 Records and hashes **[v3 F1, new section]**
The file-hash policy (`AGENTS.md:101-105`, `CLAUDE.md:158`) governs every record this design adds:

| Record | Written | Hash |
|---|---|---|
| Allocation record file (id, owner pid and start time, worker table, boundary record, state, close report) | atomically (temp file, fsync, rename) at each state change | sha256 of each version written goes into the study's Step 1 record |
| `threshold_provenance_<run_id>.json` (Q13) | atomically, once per trial | sha256 on the trial result; checked by Step 1 at ingest |
| `boundary_ack` per worker per trial | in the trial's own record | the record's sha256 on the trial result |
| Close report | in the allocation record | names the sha256 of every log it cites |
| Rig start and release records (8.2 step 8) | by the rig starter | sha256 kept by the allocation |

A later step that checks one of these files checks it by sha256, never by name, size or date.

## 5. The 14 questions

**Q1. Who owns the pool, and for how long?** Unchanged from v2: one allocation per Step 1 study, inside the backend; STEP1 only opens,
begins each trial, records ingest and closes it **[v3 Q7]**. Rig workers are started by the backend's rig starter (8.2 step 8; DECIDED).

**Q2. What is the trial-complete signal, and how does a busy worker learn of it?** **[v3 Q3: answer changed]** Two frames. `trial_complete`
after a fully done commit (3.6) is the fast path. `trial_boundary` at every admission is the sure path: a busy worker that missed the first
learns of the boundary from the second, before it can get work (3.5). Gate A6-TC3 now proves the whole boundary in three arms (8.1).

**Q3. What happens when coordinator and worker versions differ?** Unchanged from v2. **[v3 Q7]** An old coordinator still receives, from a new
worker with no allocation, exactly today's REGISTER bytes. **[v3 Q2]** Mixed versions are tested as this matrix defines them (A9d).

| | Old worker | New worker |
|---|---|---|
| **Old coordinator** | today | no allocation: today's bytes. With an allocation: extra keys dropped; gets `shutdown`; exits |
| **New, no allocation** | today | with no token: today. With a token: refused |
| **New, with allocation** | refused at register (no token), so it never receives a new frame | this design |

**Q4. How is a worker bound to the current allocation?** By the pair check before binding (3.3), the unchanged execution-set check, and
**[v3 Q3] the confirmed boundary** before any stripe.

**Q5. If old and new workers share an id, which wins?** Unchanged: the one with the current pair, in either order.

**Q6. What does a worker do between trials, and for how long?** It registers at once and waits in the held socket's queue. The wait costs no
recovery budget (probe 1). **[v3 Q1]** The idle timer starts at every allocation-mode REGISTER and stops at the first coordinator frame,
`trial_boundary`. *Open:* the number (M3).

**Q7. Does the recovery budget restart per trial? DECIDED: option B** (owner, 2026-12-11 07:28 item 1).

**[v3 Q3] The trigger is now exact:** the budget restarts once per `boundary_seq`, when the worker first applies that boundary, from either
`trial_complete` or `trial_boundary`, only for its own allocation and only for seq = applied + 1 (3.5). v2 tied it to "a `trial_complete` with
a `run_id` it has not seen", which a worker that missed the frame never received (BETA-R1 Q3).

**This changes a certified rule. The record** (unchanged from v2 except the trigger):
- *The rule:* FF 2.32 section 14: the budget is "positive-finite, cumulative across all episodes", because "a per-episode reset re-creates the
  immortal orphan under duplicate-rejection ping-pong" (quoted from v2; FF not re-read).
- *The owner:* "The 180-second recovery budget restarts after each completed trial. Record that this changes the certified cumulative rule,
  and why."
- *Why* (lead's note `:319`, not the owner's words): a healthy worker in a long study would otherwise leave once small losses add up to 180 s;
  the restart needs a boundary from its own allocation that an orphan or refused duplicate never receives.
- *What stays:* positive and finite, read from the 180 s admission constant, cumulative across all episodes between two boundaries.
- *Text that follows the code when it lands, not now:* FF 2.32 section 14 and the comment at WORKER:1918-1921. **[v3 F1]** The FF edit waits on
  row B134 (`docs/TODO_CONSOLIDATED.md:356`: no session edits FF without telling the owner first) and on his word.

**Q8. What replaces a worker that dies between trials? DECIDED: nobody, in the first build.** Unchanged. **[v3 Q6]** A17 adds a death after the
first liveness check but before trial-2 admission.

**Q9. What must be proven clean before trial 2? [v3 Q7: list extended]** All of these, read back, not assumed. Any miss, or any item that cannot be
observed, means no trial 2: the study stops with that item named.
1. Trial 1 is `committed`, `commit_delivery_status = done` and `commit_cleanup_status = done` (COORD:1968-1975, 8806).
2. **[v3 Q7]** Step 1's ingest and checkpoint of trial 1 succeeded: STEP1 calls `allocation.record_ingest(run_id, ok, record_sha256)` after the
   provenance wall, the assembly check (STEP1:1374-1398) and the forced flush (STEP1:1400-1409); `begin_trial()` refuses without it.
3. Held reservations are **zero across all runs** in that ledger (the sum is global, COORD:1505-1523).
4. **[v3 Q7]** The old coordinator has stopped: every reader thread is no longer alive (the joins at COORD:10724-10725 have a 1 s timeout, so
   a join alone proves nothing); the staging and clean-up executors are shut down (COORD:10732-10738); the residual orphan fetch count is zero
   (COORD:10741-10745; today only a warning). The coordinator returns these as facts on the trial result.
5. The listening socket is open and is the same one.
6. Every worker in the table is alive (and, from trial 2 on, will confirm the boundary before work, 3.5).
7. **[v3 Q7]** Trial 1's per-run provenance file exists and matches the sha256 on its trial result (Q13).

Retained reservations are **never** released to make room. Keeping them after a failed delivery or clean-up is the certified rule
(COORD:8845-8847); the authorized clean-up path stays the only release. At `open()`, leftovers from an earlier crash refuse the open and are
listed by run id. *Open:* whether WATCHER may clear such leftovers by a rule of its own. Not designed here.

**Q10. How does every exit path reach the reap, and within what limit?** Section 4.4, 4.3. *Open:* M1, M2, M4, **M6 [v3 Q6]**.

**Q11. How is release confirmed before hand-off?** By the close report's separate facts (4.2 step 5). Anything else is not released. The claim
itself is parked (OPDESIGN section 16 item 8, Q3).

**Q12. Which certified text changes?**

| Text | Change |
|---|---|
| Gate A6 (`tests/test_s172_defect_a_transport_recovery.py:1208-1335`) | its existing arms stay byte-identical, **including its explicit-shutdown and signal arms [v3 Q7]**; new arms A6-TC1 to TC3 are separate. CHANGES A RULING, accepted (D3) |
| "Three causes, one discriminator" (`g_state_machine_three_way`) | stays for the three; the fourth outcome gets its own arm |
| Section 14, cumulative budget (FF) | restarts once per confirmed boundary (Q7). DECIDED. FF edit after B134 and the owner's word **[v3 F1]** |
| "One active trial per coordinator process" (FF:1409-1412) | unchanged |
| "Long-lived" in `docs/PHASE7_PREREQUISITES.md:34-39` | reads as the run, not the worker. No change. **[v3 Q7]** BETA-R1 Q7 agrees |
| Release barrier | **[v3 Q7]** one per study satisfies the start-up sentinel rule for unchanged worker processes (WORKER:3050-3078; BETA-R1 Q7 agrees). **Each trial still owes its own admission and confirmed readiness before dispatch**: that is the pair check plus the boundary confirmation (3.5) |
| Fresh rig kernel cache | `per_trial` (6.1) |

Test pins that must move with a declared reason: **[v3 Q3] eleven message types, not eight** (`tests/test_s172_phase2_protocol.py:122-138`;
`trial_complete`, `trial_boundary`, `boundary_ack`); three close intents, not two (`tests/test_s172_attempt6_remediation.py:1165`);
`_serve_register_frame`, `_write_threshold_provenance` **and the commit call site in `serve_trial` [v3 Q6]** in the declared-changed lists
(`tests/test_s172_mp1_drain_attribution.py:1407`, `tests/test_s172_r1_drain_remedy.py:2129`); **[v3 Q7] `RegisterMessage.to_dict`** where a
protocol pin lists it. Aim: no new `def` in COORD beyond what the build declares. `tests/test_s172_admission_stall.py:502-520` pins a changed
set too; whether it is green today is UNVERIFIED.

**Q13. Is each trial's evidence its own? [v3 Q7: now in this build]**
Run id, ledger rows, plan, manifests and results already are. `threshold_provenance.json` is not (COORD:10828). **In this build:**
`_write_threshold_provenance` also writes `threshold_provenance_<run_id>.json`, atomically (temp, fsync, rename), and returns its path
and sha256; the trial result carries both, next to the record itself (COORD:10797-10799, 10816). The compatibility basename is still written
for its two readers (`scripts/extract_miner_bundle.py:693`, `tests/smoke_s172_phase5_d6_zeus_single_gpu.py:670`). STEP1 checks the per-run
file by run id and sha256 before ingest; a missing file or a mismatch refuses that trial's evidence (it fails the trial, it is not a warning).
In allocation mode a failed per-run write fails the trial; with no allocation the best-effort behaviour of today (COORD:10821-10836) is
unchanged. A13 checks both per-run files after trial 2 and that neither was replaced by the compatibility file's bytes.
This is a change Part B scoped out (`docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:148-153`); this exchange names it for review.

**Q14. What is measured before any speed claim?** Unchanged from v2, plus: **[v3 Q4]** kernel launches are counted at the executor's launch
seam `_gpu_launch` (WORKER:1250-1252), not inferred from `subs_computed`; and the compile or cache decision is recorded at first use (6.1).
No speed claim is made here.

## 6. Second-trial state, item by item
As v2, with these rows changed:

| State | Treatment | Shown by |
|---|---|---|
| 180 s budget | the gap is free; **restarts once per confirmed boundary (3.5) [v3 Q3]** | A14, **A23 [v3 Q1]** |
| Current stripe, progress, unsent results | dropped by the existing no-replay routine; **idle state confirmed in `boundary_ack` [v3 Q3]** | A6-TC3, A10 |
| `_last_stripe_acct` | cleared **when the boundary is applied [v3 Q3]** | A6-TC1, A6-TC3 |
| Compiled kernels | **`per_trial` action runs when the boundary is applied, before `boundary_ack`, so before any dispatch [v3 Q3]** | A6-TC3 (stub), step 7 (card) |
| Heartbeat thread | may send one heartbeat before `register` on the new socket; dropped as unbound (COORD:11801-11806) | A6-TC1 |
| Provenance file | **per run, in this build [v3 Q7]** | A13 |

All other rows as v2 section 6.

### 6.1 Compiled kernels on the rigs. DECIDED: `per_trial` on the rigs, `keep` on the 3080 Ti
Decision and reason unchanged from v2: owner 2026-12-11 07:28 item 2; lead L-7 (`docs/LEADS.md:507`, tally `:590-592`), OPEN: warm faulted
4 of 4, cold clean 8 of 8, on rrig6600 and rrig6600c, phase 4. A worker that stays up keeps its kernels in the in-memory table
(`sieve_gpu_worker.py:124-133`), so trial 2 would start every phase warm.

**`per_trial`** at boundary apply: empty the in-memory kernel table, point `CUPY_CACHE_DIR` at a new empty folder, and record both in
`boundary_ack`. **[v3 Q4] What is still unknown, and why the log is not evidence.** `_get_kernel` logs "Compiled kernel" right after it
constructs `cp.RawKernel` (`sieve_gpu_worker.py:130-132`). That line proves an object was created, not that anything was compiled: whether
CuPy compiles, reads its disk cache or reuses an in-process module is decided at first launch, inside CuPy (UNVERIFIED; CuPy internals not
read). So the one-card check (8.2 step 7) must record, per trial, for the same worker pid and family, in `keep`, `per_trial` and a fresh-process
control: the cache folder used; whether it was empty at the start; the compile or cache decision at first use (folder listing and timing
before and after the first launch); and the launch count at `_gpu_launch` (WORKER:1250-1252). If a `per_trial` trial shows no new cache file
and no compile time, the reset did not recreate the cold path and the rig run does not go ahead. **[v3 Q4]** If the reset changes
`sieve_gpu_worker.py`, the synced bytes are recorded and the parity gate re-run.

**[v3 Q4] Carried to ROCm.** A VM101 CUDA result proves the boundary and the instrumentation on that stack only. The same cold-path proof is
repeated on one rig card before the fleet measurement is treated as a test of the decided policy (8.2 step 9a). L-7 stays open either way.

## 7. What must not change, and how that is shown
As v2 section 7, with: **[v3 Q7]** A20 compares the wire payloads in **both directions** (worker to coordinator and back) against `e8a4953`,
with `timestamp` fixed, for a no-allocation trial; **[v3 Q1]** A18 and A13 run through the Step 1 entry point as well as the coordinator seam
(8.1). `_recover_session` and `_classify_session_end` stay byte-identical: the post-completion dial is its own routine (3.1) and the
budget reset sits outside both.

## 8. Tests and build order

### 8.1 CPU loopback gates, each with a mutant that must fail
Real coordinator, real worker, stub executor, no GPU. **[v3 Q1]** The two-trial gates (A6-TC3, A13, A18, A22) run twice: through the
coordinator seam and through the Step 1 entry point (`run_trial_miner` from STEP1:2174-2198), with **two trials whose effective settings
differ**; each trial's 22 arrays are compared with its own one-trial control, and the gate checks which settings and which provenance
record Step 1 actually ingested.

| Gate | Proves | Mutant |
|---|---|---|
| A6-TC1 | `trial_complete`: no recovery attempt, no stop flag, same identity registers again (heartbeat set very fast) | the frame sets `_stop` |
| A6-TC2 | `shutdown` after a `trial_complete` still exits with zero reconnects. **[v3 Q7]** Separate from A6's existing explicit-shutdown and signal arms, which stay as they are | `shutdown` handled as `trial_complete` |
| A6-TC3 **[v3 Q3: rewritten]** | the whole boundary, three arms: (a) `trial_complete` readable; (b) send error before any read; (c) send succeeds, then EOF. In every arm: the worker joins trial 2 idle; its old assignment and accounting are gone; the budget reset happened exactly once; the configured kernel action ran before its first dispatch; no stripe before `boundary_ack` | (i) replay of the unsent result; (ii) stripe dispatched before the ack; (iii) reset applied twice for one seq; (iv) kernel action skipped in arms (b) and (c) |
| A9 **[v3 Q2]** | stale worker, same id, old allocation, arriving first, last and during trial 2, **through both registration routes** (admission drain and message path): refused; no stale-worker row; the genuine connection unchanged; the right worker admitted; **assignment only after both the pair and the execution-set checks** | (i) check removed; (ii) refusal by quarantine; (iii) check placed after the bind |
| A9b | same id, same allocation, older incarnation: refused | only the allocation id compared |
| A9c | token against no token, both ways: refused | an empty token accepted as "any" |
| A9d **[v3 Q2, new]** | a worker in the current allocation table but **excluded by the execution set**: quarantined, never assigned; and the mixed-version matrix of Q3, cell by cell | `ok` from the pair check treated as admission |
| A10 **[v3 Q3]** | a late result with a trial-1 stripe id, **sent on an admitted, boundary-confirmed trial-2 connection**, changes no trial-2 row (refused at COORD:4018-4020) | stripe ids without the run prefix |
| A11 **[v3 Q1]** | idle limit: the process exits; entered both after `trial_complete` and after a transport loss; an admitted worker with no stripe does not exit | timer not started on the transport-loss entry |
| A12 | every row of 4.4 reaches a close report; parent SIGKILL covered by the next `open()`; a second allocation's workers survive the reap; **[v3 Q6] a record whose owner pid is live but whose start time differs is treated as orphaned, and one whose pid and start time match is left alone** | reap by process name; backstop by pid alone |
| A13 **[v3 Q7]** | two committed trials in one process: N worker starts, not 2N; two cohorts, two run ids; **both per-run provenance files present after trial 2, each matching its trial result's sha256, neither replaced by the compatibility file**; each trial's own settings | `shutdown` at every trial end; per-run file not written |
| A14 **[v3 Q1]** | a gap longer than the recovery budget costs none of it, **at the resolved worker count, including a late eligible worker; the allocation sizes the backlog itself** (COORD:9648-9655 sizes it only for its own socket) | socket closed between trials; backlog of 1 |
| A15 | one held reservation, or a failed clean-up, stops trial 2, and nothing is released | check counts only the current run |
| A16 | 100 short trials: event list capped, thread and file counts flat | cap removed |
| A17 **[v3 Q6]** | a worker killed between trials, **and one killed after the first liveness check but before trial-2 admission**: named, allocation closed, before the 180 s window; the close report names the cause | (i) liveness check removed; (ii) cause left out |
| A18 | 22 arrays equal to the one-trial controls (section 7) | one changed threshold in trial 2 |
| A19 **[v3 Q4]** | launches per trial equal in both routes, **counted at `_gpu_launch`** | sub-stripe size halved in trial 2 |
| A20 **[v3 Q7]** | default route: **wire payloads in both directions byte-equal to `e8a4953`** with `timestamp` fixed; REGISTER has no allocation keys | `trial_complete` sent without an allocation; empty allocation keys serialised |
| A21 **[v3 Q6]** | cancel with the right id stops the trial and closes; with a wrong id does nothing; **arms: during partial startup, idle between trials, while an abort is stuck, while commit delivery is stuck in the sink, and during close**. In each: reaper start time recorded (M6) and independent of the serve thread; listener close, worker exits and staging release reported as separate facts | reaper started only from the serve loop; reap waits for the abort |
| A22 **[v3 Q3, Q6]** | a failed commit ends the study and names the cause. Arms: the trial aborts; the commit delivery fails; the clean-up is not `done`; **the clean-up raises before a result is returned; reaping also fails**. Each time: **the frame sent is `shutdown`**; no next trial starts; at the Step 1 ingress boundary the three causes are told apart; the close report and the study's error carry the primary cause, which survives the reap failure | (i) the next trial starts; (ii) the Step 1 provenance message reported instead; (iii) delivery error dropped; (iv) `trial_complete` sent after a failed delivery; (v) reap error replaces the primary |
| **A23 [v3 Q1, new]** | the budget restart. Spend part of a short budget; one boundary resets it once; further losses use the rest cumulatively until the next boundary. No reset: on plain REGISTER or reconnect; on a repeated seq; on an older run after a newer one; on another allocation's id; on an unknown seq for the same allocation. Refusal with the courtesy `shutdown` lost: the stale worker still exits within its budget. The first post-completion dial to a black-holed route ends within the remaining allowance | (i) valid reset removed; (ii) each invalid reset allowed, one mutant each; (iii) unbounded post-completion dial |
| **A24 [v3 Q3, new]** | a missing or wrong `boundary_ack` (no ack, wrong seq, wrong run, `refused`, not idle, wrong kernel action) fails the study with class `boundary_unconfirmed` and names the worker | the trial runs without the ack |
| **A25 [v3 Q6, new]** | failure inside `open()` after k of n workers started: those k reaped; record `CLOSED` with `OPEN_FAILED`; the original error raised | reap skipped on open failure |

**These gates cannot show** anything about a GPU, a rig, real gap times or memory growth on a card.

### 8.2 Order (OPDESIGN section 16 item 4, with step 8 added by the owner, 2026-12-11 07:28 item 4)

| Step | Who or what starts it |
|---|---|
| 1. Beta reviews this note (R1 done; R2 is this version) | the lead |
| 2. Build on CPU loopback: PROTO, WORKER, COORD, `miner/allocation.py` with the **local** starter, STEP1's miner branch, **the per-run provenance file [v3 Q7]** | after Beta's R2 |
| 3. Attack by an agent that did not write it | after 2 |
| 4. Beta before commit (coordinator, worker and launch path) | after 3 |
| 4a. **[v3 Q1] Full two-copy fresh-copy proof** (the build touches `miner/` and the Step 1 integration, both shared paths; `CLAUDE.md` "API-credit agents", owner rule 2026-12-11 22:05) | before 5 |
| 5. Land: a **hand landing** (`miner/`, `scripts/owner_land.py:86-87`), one commit, with the master-list change in the same commit | the owner commits and pushes |
| 6. Rig code sync of the governed files, then the parity gate. **[v3 Q5]** Re-check parity against the exact bytes of step 9 if any governed byte changes after this step | **OWNER GO** (touches the rigs) |
| 7. Two-trial run on one VM101 card through the Step 1 path: M1 to M6 for that card, 22-array comparison, both kernel options, **the 6.1 instrumentation [v3 Q4]** | **OWNER GO** (GPU) |
| 8. The **rig** starter in the backend: build, attack (**including a partial-start failure [v3 Q5]**), Beta before commit. Carries forward (**[v3 Q5]**, from `scripts/launch_fleet_manual.sh:35-75, 168-220, 228-256, 390-424, 487-550` and the cache-policy launch checks, `X-CACHE-POLICY-D6_R1_BETA_REVIEW.md:83-96`): profile and slot resolution; per-device visibility and identity; the 3 s stagger; detached dispatch with a checked ACK and settle result; exclusive cache creation and exact environment verification; the complete nonce-bound sentinel and liveness checks before release. All bound to the allocation and the worker incarnation, with start and release evidence kept by sha256. **A rig-side wait record** per worker (allocation, worker, incarnation, host, pid, start time; exit code or signal; stop cause when seen; log sha256), because the dispatch shell exits after settle (`launch_fleet_manual.sh:393-413, 538-550`) and a later pid check cannot recover an exit status. Tests: death after ACK, unreachable rig, reused pid, failure before ACK | no GPU |
| 9a. **[v3 Q4]** One rig card: the 6.1 cold-path proof on ROCm | **OWNER GO** (rig) |
| 9. Fleet measurement: first two trials with `per_trial` and the fault recorder on. **[v3 Q4] Records** per worker: pid, allocation and run, device and stack, cache path and compile decision, phase-4 dispatch-to-code timing, faults and recorder loss counters; and per run: commits, output hashes, process starts, launches and work per hour. `keep` on the rigs is a separate, later test and departs from decision 2 | **OWNER GO** (rigs) |

**Step 8 is DECIDED.** *Not chosen:* passing the id through `scripts/launch_fleet_manual.sh` for step 9.
`n_parallel` greater than 1 with an allocation is refused at `open()`.

### 8.3 Measurements owed

| Id | What | Sets |
|---|---|---|
| M1 | cancel request to abort recorded, 20 or more repeats per arrival point | when the trial row says `cancelled` |
| M2 | longest sub-stripe per card type and family | SIGTERM grace |
| M3 | gap between trials, median and maximum | idle limit |
| M4 | close start to all `RELEASED` **and to the final close report, with the `UNAVAILABLE` count when peer confirmation times out [v3 Q6]** | release bound, taken to the owner |
| M5 | host memory, VRAM and PageTables per trial, over 10 or more trials | any limit on study length |
| **M6 [v3 Q6, new]** | cancel request to reaper start, in each A21 arm, 20 or more repeats | the observer period |

## 9. UNVERIFIED
- A real second trial on a surviving worker, on any GPU.
- The busy worker in a committed hybrid trial (3.2), and the heartbeat-before-register race: by reading.
- How a busy worker ends after SIGTERM: by reading.
- How CuPy treats a changed cache folder and an emptied kernel table inside a running process; where its compile decision is made.
- Whether a kernel kept in memory carries the L-7 risk.
- PLAN C's timings: quoted, not measured again.
- **[v3]** That overriding `to_dict` on `RegisterMessage` moves no pinned protocol gate (2.2).
- **[v3]** FF anchors (2.27, 2.32 section 14, 2.40, 2.50, `:1409-1412`): quoted from v2; FF is off limits to this session.
- **[v3]** The starting values 0.5 s (observer period) and 2 s (send timeout) are design choices, not measurements; M6 and M4 set them.
