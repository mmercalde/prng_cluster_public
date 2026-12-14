# Part B section 7: how PWC owns its workers, and what U-34 option (b) would have to handle (s180d)

2026-12-10. Base: main `dcbd478`. Read-only investigation: no code changed, no design, no GPU, no rig, nothing launched
except one CPU loopback probe (section 2.3). Short names: **COORD** = `miner/range_miner_coordinator.py`, **WORKER** =
`miner/range_miner_worker.py`, **PWC** = `persistent_worker_coordinator.py`, **PWCW** = `persistent/pwc_worker_service.py`,
**PWCT** = `persistent/pwc_transport_tcp.py`, **PLAN** = the s103i plan (Prior record, item 2).

## Prior record

### 1. Searches run
- `grep -n 'B37\|B104' docs/TODO_CONSOLIDATED.md`; `grep -n 'S156\|lifecycle' docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md`;
  `grep -n 'worker-launch\|worker launch' docs/TODO_CONSOLIDATED.md`; `grep -rn 'S156' docs/TB_RULING_* docs/LEADS.md docs/BACKLOG.md docs/TFM_PROJECT_FACTS_SKILL.md docs/CHAPTER_9*.md docs/REGISTER_GPU_FAULT_PRIOR_WORK.md`.
- `git ls-files | grep -i 's103i\|part_b\|partb\|pwc\|persistent_w'`; `grep -rl 's103i\|PLAN_SELFPLAY_OPEN_ITEMS' docs`;
  `find / -name 'PLAN_SELFPLAY_OPEN_ITEMS*'`.
- `grep -rn -i 'session-scoped' docs/*.md PWC`; `grep -rn 'reset_for_new_trial' --include=*.py .`; `git log -S'reset_for_new_trial'`.
- `grep -rn 'phase5_abort_timeout' --include=*.py --include=*.md .`; `grep -rn 'threshold_provenance.json' .`;
  `grep -rn 'explicit_shutdown' docs | grep -i 'abort\|busy\|mining\|reconnect'`; `grep -rn '~52' docs/*.md`;
  `grep -i 'allocation token\|cancel\|reap'` over the design doc and `docs/exchange/*/X-SELFPLAY*`.

### 2. Documents that already decide or record the subject

| Document | What it settles |
|---|---|
| `docs/CLAUDE_CODE_INSTRUCTIONS_STAGING_DIR_PART_B.md:174-191` | **This is "Part B section 7".** Worker lifecycle is owned inside the backend; the PWC investigation comes first; "adopt the RESPONSIBILITY, never the code"; Phase-7 certification needs backend-owned startup |
| PLAN section B (`:84-144`) and C (`:146-188`) | Draft of this brief and of the fix. **Not on main.** Read at `/mnt/scratch/tfm_worktrees/s103i/PLAN_SELFPLAY_OPEN_ITEMS_20261205.md`, sha256 `5dd5c818…4fa8f4c`, matching B104. It has no "Part B section 7" of its own: its section B drafts that brief. On main it is only named or summarised (B104; design doc) |
| `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md` sections 4, 5.3, 16 item 4, 17 D3 | Option (b) chosen; the non-terminal `trial_complete` outcome accepted (D3); explicit `shutdown` keeps its meaning; brief first, then the note with the cancel and reaping bounds. (Sections 8.2 and 10 hold nothing on worker lifecycle) |
| `docs/drafts/item6_v1/PRIOR_RECORD_U34_MULTI_TRIAL_20261204.md`; `docs/drafts/item7_v1/U34_MINER_SECOND_TRIAL_20261203.md` | Mechanism of U-34; options (a)-(d); no recorded miner run ever finished a second trial in one process |
| `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md` Q2; `X-SELFPLAY-OPDESIGN_R1_BETA_REVIEW.md` Q2, Q4 | What Beta wants proven (section 5) |
| `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:29-47, 128-300` | One pool per Step 1 session for PWC, with `reset_for_new_trial()`. Catalog: APPROVED WITH MODIFICATIONS (`docs/PROJECT_FILE_CATALOG.md:606`). Phase B never built: "deferred … Superseded by ZMQ" (`docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:712`) |
| `docs/TFM_PROJECT_FACTS_SKILL.md:1409-1412`, `:2607-2619` | Certification boundary; launch-count constraint |

### 3. Label per item

| Item | Label |
|---|---|
| PWC starts and stops its workers once per trial; Chapter 9 `:1301` ("kept alive between trials") is wrong | ALREADY RECORDED (PLAN B). Chapter 9 still unfixed on main |
| Every miner trial end sends `shutdown`; idle workers exit | ALREADY RECORDED (U-34) |
| S156 Phase B is a recorded design for worker survival across trials, so PLAN's "no precedent for surviving a trial end" holds for PWC **code**, not for the record | NEW to this thread (PLAN, the U-34 prior record and the design doc do not mention S156) |
| A worker still **busy** at teardown does not exit: it reconnects and registers with whatever listens next | NEW (probe, 2.3) |
| `phase5_abort_timeout` is declared and never read, so the "up to 600 s" abort cleanup in design doc 5.3 and PLAN C is not an enforced limit | NEW |
| Held staging reservations are summed across all runs in the ledger, while the derived file ceiling covers one trial | NEW as a U-34 item; the success path is already gated |
| PWC's SSH route sends `{"cmd": "shutdown"}`; its worker reads `"command"` | NEW (by reading; PWC only) |
| `threshold_provenance.json` is overwritten by the next trial | ALREADY RECORDED, Phase-7 blocker (Part B `:151-153`) |
| No miner worker launcher; host-wide `pkill` in `gate12_launch.sh` | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:544`; PLAN B) |

Nothing here changes a ruling.

### 4. Not searched
The rigs, ser8 archives, the private repository, project files outside the repo, host run logs, Optuna internals, and any
PWC or miner function not cited below.

---

## 1. How PWC keeps a worker alive

**It keeps workers alive across the passes and jobs of one trial. It does not keep them alive between trials.**
`run_trial_persistent` builds a coordinator (PWC:2796), calls `startup()` (PWC:2809) and calls `shutdown()` in a `finally`
(PWC:3008-3009). Step 1 calls it once per trial (`window_optimizer_integration_final.py:2338`).

| Stage | TCP route | SSH route |
|---|---|---|
| **Start** | `startup()` (PWC:1157): pre-spawn stale-worker cleanup over SSH (:1163-1224); bind the listener with an **empty** allow-list (:1244-1245); then launch (:1408). Each id is admitted just before its launch and revoked if no PID comes back (:1573-1597). Local workers are `Popen` children in their own session (:1640-1648). Stagger 1 s (:118) | One `ssh` child per GPU, stdin/stdout pipes (:1340-1383), stagger 4 s (:117) |
| **Ready** | Three steps: online, `init` broadcast, ready (:1664-1673). Worker side: connect, `online`, wait for `init`, import, device check, `ready` (PWCW:196-206). Waits 60 s then 180 s; below `min_workers` (default 1) it shuts down and raises before any dispatch (PWC:1708-1745). A late joiner gets `init` on connect (PWCT:522-535) | Waits for a `"status": "ready"` line, 120 s limit (PWC:1384-1400) |
| **Hand-off** | Per **job**, not per trial. The worker loops on `request_job` (PWCW:409-446); each job carries its whole configuration, so the worker holds no trial state. No frame means "trial over" | One JSON line in, one out (PWC:1853-1870) |
| **Shutdown** | `stop()` sends `shutdown` and closes (PWCT:241-261). The worker sets `_shutdown_requested` and leaves with no reconnect (PWCW:188-193, :429-432). The coordinator then waits 15 s, kills by its own `--launch-token`, and verifies none are left; anything else is logged as `shutdown INCOMPLETE` (PWC:258-316, :1787-1800, :1804-1848) | Writes `{"cmd": "shutdown"}`, waits 10 s, then kills the local `ssh` (PWC:1777-1785) |
| **Worker crash** | No respawn. Disconnect or 300 s silence requeues its job, at most 3 attempts (PWCT:32-36, :375-450). A late result is dropped unless lease and connection match (PWCT:361-373) | Respawn under a per-node lock with a 4 s stagger; a failed respawn quarantines the GPU (PWC:1747-1767) |
| **Coordinator crash** | The worker retries every 5 s and exits after 60 refusals, about 5 min (PWCW:39, :182-185, :219-232). The next `startup()` also clears leftovers by name, host-wide (PWC:258-264) | The worker's stdin closes, its loop ends (`sieve_gpu_worker.py:461`) |

Three points from PWC's history bear on (b):

1. **PWC once had cross-trial survival by accident.** Before `b9b990c`, `shutdown` ended only the session and the worker
   went on reconnecting (PWCW:166-171). The controls added around that behaviour were the launch allow-list
   (PWCT:183-221, :485), the lease-and-connection check and the launch token.
2. **The allow-list is by worker id only.** Ids repeat from trial to trial, so a stale worker with a current id is still
   accepted once that id is added (PWCT:187-192, :219-221). PWC binds its **reap** to a launch, not its **registration**. It
   does not answer Beta's same-id question.
3. **S156 named per-trial respawn as the "most likely reason"** one rig crashed (`…S156_v2_0.md:29-47`) and specified one
   pool per Step 1 session. That cause was never isolated by a run in the sources read. S156 asked for two measurements
   that still apply: worker count bounded, and PageTables not climbing from trial to trial (`:302-312`).

The SSH shutdown mismatch: the worker reads `msg.get("command", "sieve")` (`sieve_gpu_worker.py:471`), so
`{"cmd": "shutdown"}` is handled as a sieve job. By reading, each SSH worker then costs the full 10 s wait. Not run.

## 2. What ends a RANGE-MINER worker, and the state a second trial meets

### 2.1 The exact path
1. Step 1 calls `run_trial_miner` per trial (`window_optimizer_integration_final.py:2179`; older records say `:2120`, the file has moved). It builds a **new** coordinator and ledger
   handle (COORD:12593-12616), a new `run_id` (:12620) and runs `serve_trial` (:9443).
2. The `finally` of `serve_trial`, for committed and aborted trials alike, sends `MinerShutdownMessage` to every registered
   worker (:10706-10710), stops the readers, shuts down and closes every socket (:10714-10725), closes the listener if it
   owns it (:10726-10730) and waits for both executors (:10733-10738).
3. **Idle worker:** reads the frame and sets `explicit_shutdown` and `_stop` (WORKER:2886-2891). `serve_forever` returns
   with no reconnect (:2634-2657) and `main` returns 0 (:3076-3079).

### 2.2 A trial failure also matters
`study.optimize` is called with no `catch=` (`window_optimizer_bayesian.py:1256-1258`), and a miner trial without validated
provenance raises (`window_optimizer_integration_final.py:1385`). By reading, one failed trial therefore ends the study by exception.
That path was not run. A fleet that outlives a trial must be released on it too.

### 2.3 NEW: a worker that is busy at teardown does not exit
The worker is serial: it reads the `shutdown` frame only after `handle_stripe` returns. If it is computing at teardown, its
next send hits a closed socket first. That is classified as a transport loss because `_stop` is still clear
(WORKER:2672-2681, :2689-2696), so it reconnects for up to the recovery budget, 180 s by default (:1790-1809).

**Probe:** real `RangeMinerWorker`, fake executor, a copy of the teardown sequence, then a second listener on the same port.
CPU loopback, 3 runs, same outcome each time. Files beside this report: `probe_busy_worker_at_teardown.py.txt`, `probe_output.txt`.

| Worker at teardown | Result |
|---|---|
| Idle | 0 reconnects, `explicit_shutdown` |
| Busy, sub-stripe 1 of 4 | Registered with the second listener under the same worker id, 1.9 s after teardown |
| Busy, only sub-stripe | Same, 1.3 s |
| Busy, no second listener | 7 failed attempts, then `RECONNECT_EXHAUSTED` at 8.9 s (the probe's budget was 8 s) |

**Limits:** the second listener was a plain socket, not a real coordinator. By reading, a real one accepts it: the id is in the
frozen set and the REGISTER frame is unchanged (COORD:11692-11721). A committed trial has no busy stripe worker, since
every stripe is done, so this concerns aborted trials. Within one study 2.2 limits it today; it remains reachable by a **new
launch** on the same port inside the budget, unless the launcher kills workers first, as `gate12_launch.sh:203-205` does.

**Consequence for (b):** the same-id stale worker in Beta Q2 already exists, and a `trial_complete` frame has the same
gap. A busy worker will not read that frame either.

### 2.4 State, item by item

**Worker process**

| State | Where | Second trial |
|---|---|---|
| GPU context, `gpu_info` | WORKER:2109-2123 | **Safe to keep** |
| Compiled kernels in memory, keyed by family | `sieve_gpu_worker.py:124-131`; used at WORKER:1283 | **Safe to keep**: skip range, window and thresholds are arguments, not part of the key |
| GPU buffers | freed after every sub-stripe, WORKER:1431-1460 | **Nothing to reset** |
| Residue window cache | key carries content hash, window, sessions, anchor, phase; hash checked before any cache hit (WORKER:1000-1044) | **Safe to keep**; grows by one entry per new window, never trimmed |
| Frozen identity frame | WORKER:2303-2330 | **Safe to keep** (gate A7) |
| argv: host, port, seed caps, cleanup mode | WORKER:2927-2970 | **Safe to keep** only while the study keeps the same values |
| Socket and heartbeat binding | WORKER:2705-2716, :2738-2743 | **Must reset** |
| `state`, current stripe, progress | set idle after each stripe (WORKER:2520, :2553) and in `_abandon_assignment_no_replay` (:2728-2731) | **Must reset** |
| Unsent results of the old trial | never replayed (WORKER:2718-2736) | **Must reset** (drop) |
| `_stop`, `_stop_cause` (first writer wins) | WORKER:2907-2917 | **Must stay clear** at a trial end |
| `_last_stripe_acct` | WORKER:1940; emitted at session end | **Must reset** or carry its run id |
| `_recovery_spent_s`, cumulative for the process | WORKER:1917-1921 | Idle wait **must not** charge it. Whether it restarts per trial: **unknown** (the comment says "run-scoped") |
| `stripes_done`, `stripes_error` | WORKER:1904-1905 | **Unknown**: cumulative, reported with no run id |
| `session_events` | unbounded list, WORKER:1924; stripe events are capped at 4096 (:1763) | **Unknown** over a long study |
| Run nonce and release barrier | once per process, before connect (WORKER:3068-3076) | **Unknown**: is one release per study enough? |
| Spool files of an aborted trial | written at WORKER:2616; deleted only after verified staging (COORD:8292-8305) | **Unknown**: no sweep found in `miner/` |
| VRAM, RSS, PageTables over many trials | no record | **Unknown**; needs measurement |
| Rig on-disk kernel cache, fresh per launch by policy | `scripts/launch_fleet_manual.sh:167-223` | **Unknown**: the policy would become once per study |

**Coordinator, ledger and Step 1**

| State | Where | Second trial |
|---|---|---|
| Coordinator object (connections, deferred queue, credits, grace, provenance) | rebuilt per trial, COORD:12593 | **Must reset**; already happens |
| Stripe rows and ledger claims | keyed by `run_id`; terminal trials cancel active rows (COORD:8953) | **Must reset**; the new `run_id` does it |
| Compute lease | on the stripe row; renewed only for that stripe, worker and attempt (COORD:11987-12047) | **Must reset**; same |
| Late results from the old trial | unknown stripe refused, no ledger write (COORD:4018-4020) | **Covered by reading**; no cross-trial gate found |
| Staging reservations | `held` summed over **all** runs (COORD:1514-1523). Commit releases them (:8803-8806). Abort releases them only if the sink's abort succeeds; otherwise they are retained (:8957-8973) | **Must reset.** The derived ceiling is one trial's need (:5256-5257), so leftovers shrink trial 2's room. Success path gated by G-SEQUENTIAL-TRIAL-REUSE (`tests/test_s172_staging_backpressure.py:4907`). After a failed cleanup or a crash: **unknown** |
| Cohort freeze | per `run_id`, after that trial's preflight (COORD:5064-5085, :5300) | **Must reset** (re-freeze); already happens |
| Frozen execution set | per process (`execution_set.py:730-736`); membership by id (:930-950) | **Safe to keep**; it cannot tell an old worker from a new one |
| `expected_workers` | fixed by that set (COORD:9630; `execution_set.py:953-995`) | **Safe to keep**. If one worker dies between trials, trial 2 cannot fill and fails after 180 s. Today's full relaunch hides this |
| Admission window | per stage, 180 s (COORD:417, :10267-10296) | **Must reset**; already happens |
| Listen socket | per trial; a caller may supply one (COORD:9648-9656, :12513) | **Either**. If held across the gap, connections queue unread and the holder must set the backlog (:9654 runs only for an owned socket) |
| Dataset hash | run-start freeze (COORD:9581-9588) | **Safe to keep** |
| `threshold_provenance.json` | one fixed name (COORD:10828) | **Must reset** (name per run); recorded Phase-7 blocker |
| Step 1 candidate list | grows until D6.2 (`docs/PHASE7_PREREQUISITES.md:32-39`) | **Safe to keep** for correctness; RAM limits study length |

## 3. What carries over from PWC, and what conflicts

**Carries over as a responsibility** (never as an import, Part B `:186-188`):

| PWC practice | Use to RANGE-MINER |
|---|---|
| The backend itself starts, readies and reaps workers | The §7 requirement; nothing in `miner/` starts a worker today |
| Listener bound before the first launch | Avoids the miner worker's single first-connect attempt (WORKER:2279-2280) |
| An id is admitted only once its launch is issued, revoked with no PID | Closes the gap before the launch is confirmed |
| Ready gate that fails before dispatch and cleans up | The miner's 180 s admission already fails; cleanup of workers does not exist |
| Planned stop recorded separately from a dropped connection | The miner already has this (gate A6); `trial_complete` adds a third case |
| Token on argv; grace, kill, verify; "INCOMPLETE" when not confirmed | No miner equivalent |
| A failed reap never hides the trial's own outcome (PWC:1804-1811) | Matches the miner's primary-error rule |
| Staggered, per-node serialised starts | The launch script has a 3 s stagger; the backend has none |

**Conflicts with RANGE-MINER's certified boundaries**

| PWC practice | Conflict |
|---|---|
| Starts with `min_workers` (default 1) and works with whoever is ready | The miner waits for the full frozen count and never lowers it (COORD:9617-9632) |
| Requeues a lost job up to 3 times to anyone | Miner: a constant-phase loss ends the trial; a hybrid stripe gets one retry on another worker (gates A3, A4) |
| Respawns a worker mid-trial (SSH) | Frozen cohort: a same-id worker re-enters on an identical capability signature (COORD:5093-5125), so a mid-trial respawn would be admitted without a decision that it should be. Between trials, the next preflight re-freezes |
| Workers pull jobs; any ready worker takes the next | The miner's coordinator owns the backlog and claims one stripe per worker with an active lease |
| Startup kill by process name, host-wide | Would kill another allocation's workers |
| One `init` per session | The miner worker warms its GPU before it connects; no such frame exists |

**One active trial per coordinator:** PWC agrees (one coordinator per trial). (b) stays inside the boundary if trials remain
strictly sequential with a new coordinator each. What is not covered by any certified run is a **worker process that
serves two coordinators in turn**.

**Launch count.** The rule is "Persistent daemons that pull work. Never launch-per-unit" (`docs/TFM_PROJECT_FACTS_SKILL.md:2609`).
Two counts must stay separate, as Beta Q2 says:
- **Process starts:** today one fleet per trial; under (b) one per study. PWC is at one fleet per trial too, so copying its
  lifecycle as it stands would not meet this.
- **GPU kernel launches:** one per sub-stripe (WORKER:1397, one call per `execute`). (b) does not change launches per trial.
  It can raise launches per hour by removing idle time. The skill gives about 52 per trial; the one sized example read here
  is 504 and 524 files for two stages of 16 stripes (COORD:618-622), at one file and one launch per sub-stripe. The count
  therefore depends on geometry, and the basis of the 52 was not found. No launch counter exists in `miner/` (PLAN B).

## 4. Cancel and reaping bounds today

**There is no allocation token today.** REGISTER has no such field (`miner/range_miner_protocol.py:81-92`). The nearest thing
is the run nonce, which is on the worker's argv and checked only against the release file; it never reaches the coordinator.
In the miner the token exists only in PLAN B. PWC's `--launch-token` (PWC:265-273) is the working example for reaping.

| Step | Bound today | Where |
|---|---|---|
| Ask a running trial to stop | **None.** No signal handler in the coordinator or the three Step 1 files; `serve_timeout` defaults to no limit | COORD:9636-9641; grep |
| WATCHER stops a step on its timeout | SIGTERM to the process group, 1 s, SIGKILL. No miner teardown runs on that path, and script-launched workers are not in that group | `agents/watcher_agent.py:3393, :3434-3443` |
| Fail a trial | **No limit**: `fail_trial` waits on the abort result with no timeout | COORD:8832 |
| Phase-5 abort inside it | **No enforced limit.** `phase5_abort_timeout` is declared with a 600 s fallback in its comment, but this is its only occurrence in code; the sink call is direct | COORD:628-630, :8959 |
| Teardown: reader threads | 1 s each, one after another: up to 25 s for 25 workers | COORD:10724-10725 |
| Teardown: staging and cleanup executors | **No limit of their own** (`wait=True`) | COORD:10733-10738 |
| Idle worker after `shutdown` | Prompt in the probe; no declared limit | 2.3 |
| Busy worker after an abort | Current sub-stripe, then up to 180 s of reconnecting | 2.3; WORKER:2750-2800 |
| Worker after a coordinator crash | Same 180 s, cumulative over the process's life | WORKER:1790-1809 |
| Idle worker on a silently dead network path | No keepalive set in `miner/`; relies on the operating system failing a heartbeat send. **UNVERIFIED** | grep; WORKER:2339-2352 |
| Parked worker never released | 900 s | WORKER:2961 |
| Reaping by the backend | **None.** `gate12_launch.sh:203-210` kills by process name, host-wide | |
| Claim on port, GPU, `/dev/shm` | **None** beyond the port already being in use. WATCHER's claim is per workspace and closed in children | COORD:9650-9654; `agents/watcher_loop.py:427-436` |

**Correction to carry forward:** design doc 5.3 and PLAN C say abort cleanup takes "up to 600 s". The code enforces no such
limit. The Q3 draft answer (worktree s103i, line 46, parked by the owner) says the same and needs the same correction
before it is ever sent. Measured so far, one VM101 card, screen trial 1 (PLAN C, not re-measured here): teardown 0.001 s;
longest stripe 22.6 s; last coordinator line to process end up to 10.6 s. None of these includes an abort, a rig or a reap.

## 5. Questions the U-34 (b) design note must answer for Beta

1. **Who owns the pool, and for how long?** One authorised study or allocation, inside the backend. *In hand:* Part B §7;
   Beta Q2; S156 placed the owner in the Step 1 integration layer, which must be squared with "inside the backend".
2. **What is the trial-complete signal, and how does a busy worker learn of it?** *In hand:* D3; the probe (2.3). On the
   present teardown order the frame alone cannot reach a busy worker.
3. **What happens when coordinator and worker versions differ?** *In hand:* an unknown message type raises `ValueError`
   (protocol `from_dict`), which the worker treats as a transport loss, so it would **reconnect, not exit**
   (WORKER:1771, :2670-2671). An extra field on the existing `shutdown` frame is dropped instead, and an old worker exits.
4. **How is a worker bound to the current allocation?** Beta requires frozen membership **and** allocation identity.
   *In hand:* membership is by id only; PWC's allow-list has the same gap; a same-id stale worker can occur today.
5. **If old and new workers share an id, which wins?** *In hand:* the first to register is kept and the second is dropped
   (COORD:11692-11698), then retries. A stale worker arriving first would block the right one.
6. **What does a worker do between trials, and for how long?** It needs its own idle limit, not charged to the 180 s
   recovery budget. *In hand:* the budget is cumulative; the gap between trials has **not been measured**.
7. **Does the recovery budget restart per trial?** *In hand:* "run-scoped" comment; gate A8. Over a long study a never-reset
   budget makes a healthy worker exit after 180 s of total losses.
8. **What replaces a worker that dies between trials?** *In hand:* admission needs the full count; there is no respawn. The
   choices carry different launch counts and cohort effects.
9. **What must be proven clean before trial 2 is admitted?** Zero held reservations, no live executor, old stripes cancelled.
   *In hand:* commit path gated; abort-with-failed-cleanup and crash paths open.
10. **How does every exit path reach the reap, and within what limit?** Last trial, exception out of the study, cancel, lost
    ownership, crash. *In hand:* section 4; PWC's 15 s grace, kill and verify; no miner limit exists for abort or teardown.
11. **How is the resource confirmed released before hand-off?** *In hand:* Beta OPDESIGN Q2: the old allocation and its
    children confirmed gone before the claim moves; PWC's reap reports `unavailable` rather than assuming clean.
12. **Which certified text changes?** A6 gains a third outcome; explicit shutdown and signals keep zero reconnects
    (`tests/test_s172_defect_a_transport_recovery.py:1206-1264`). Also whether "long-lived" in
    `docs/PHASE7_PREREQUISITES.md:34-39` covers the worker process (design doc section 17 leaves it to this note), and
    whether one release barrier and one fresh rig kernel cache per study satisfy their rules.
13. **Is each trial's evidence its own?** Beta wants a second committed trial with the expected settings and independent
    artifacts. *In hand:* `threshold_provenance.json` is overwritten today.
14. **What is measured before any speed claim?** Process starts, kernel launches per trial, idle time between trials and
    work per hour, separately (Beta Q2). Add from S156: worker count bounded, and memory and PageTables not climbing.
    *In hand:* none of these for a warm miner fleet.

## 6. UNVERIFIED
- Any real second trial on a surviving worker, on GPU or rig.
- The probe's busy-worker result against a real second coordinator (read, not run).
- How a failed trial ends the study (2.2), and the SSH shutdown cost (section 1): by reading only.
- The basis of the "about 52 launches per trial" figure.
- The wait on a silently dead network path.
- PLAN C's timings: quoted, not re-measured.
