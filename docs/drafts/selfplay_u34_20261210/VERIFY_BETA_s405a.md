# s405a: verification of Beta's X-U34B-CODE R1 objections Q2, Q3, Q4 (U-34 staging tree)

Agent s405a, 2026-12-16. Verification only: no fixes, no commit, no push, no pipeline, no GPU, no rig, no worker fleet.
Beta's review is not binding. This file reports what reproduces. Whether to fix anything is the owner's decision.

## Prior record

**Searches run.**
- Lead (VM101 main `5250961`, 2026-12-16), as quoted in the brief: `grep -rlE 'U-34|U34B'` and
  `grep -rlE 'boundary_ack|dropped_after_accept|prior_kernel_action_failure|TrialBoundaryGate'` over `docs/PROJECT_FILE_CATALOG.md
  docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
  docs/LEADS.md docs/exchange`.
- s405a, on the staging tree (`5250961` + `package_s403a.diff`), over the same scope plus `docs/drafts/selfplay_u34_20261210`, using
  `grep -rlE <pattern>` with each of these patterns:
  - `expiry_max_deferred_passes|deferred pass|Pass-count deferral` found `ATTACK_v6_s352a.md`, `READY_s398a.md` and `EVIDENCE_s356a_revert_each.py.txt`.
  - `admission_bound_s|cutoff \+ .boundary_ack_timeout` found `ATTACK_v6_s352a.md`, `CHANGES_v5_1_to_v6.md`, `READY_s398a.md` and `DESIGN_NOTE_U34B_v6.md`.
  - `late_losses|latest post-cutoff|first shortage` found nothing.
  - `read_proc_identity|procfs` found `EVIDENCE_s365a_revert_each.py.txt`, which is test code only.
  - `startup sweep|_sweep_siblings|cancel during` found `CHANGES_v2_to_v3.md:88`, `X-U34B-DESIGN_R1_BETA_REVIEW.md:78` and `X-U34B-DESIGN_R2_ALPHA_REPLY…:164`.
  - `second readback|second read-back|corrective write|landed_by_deadline` found `READY_s398a.md`, `READY_s403a.md` and `EVIDENCE_s403a_mutants.py.txt`.
  - `closing_write|CLOSING write` found `VERIFY_R3_LIVE_s349a.md:114-116`.
- I also searched the tests: `grep -rnE 'partial startup|partial_startup|cancel.*open\(|during open'` over `tests/test_u34b_*.py`,
  `tests/attack_s385a` and `tests/attack_s401a`. It found nothing.

**Documents that already record part of a subject. I read the surrounding text of each.**
- `READY_s398a.md:86` (§4 Open) says the pass-count deferral (`expiry_max_deferred_passes`, `allocation.py:94`) is "counted in passes, not
  time" and goes with the owner's M7 numbers. `ATTACK_v6_s352a.md:108` and `:235` (G1) chose the fixed number of deferred passes. Beta also
  cites this choice (review `:101`). Neither record says that the cap can expire an ack that was stamped in time and is still queued.
- `ATTACK_v6_s352a.md:56` says the bound "at most cutoff + `boundary_ack_timeout`" (`v6:841`) "is false under G1" (the pass deferral).
  `READY_s398a.md:89` (N4) says `admission_bound_s()` is "reported, not enforced". Neither names the cause Beta gives: the send happening
  later than the REGISTER's arrival.
- `DESIGN_NOTE_U34B_v6.md:1183` (A21) requires a cancel arm "during partial startup". No test in the package exercises a cancel inside
  `open()` (my test search above found none).
- `READY_s403a.md:37-39` records the F1 instant (the race of the successful I/O). Q4a and Q4b need no such race. I keep F1 as a status
  and do not report it.
- `VERIFY_R3_LIVE_s349a.md:114-116` records the old synchronous CLOSING write (P2). The package moved that write to the writer
  thread. Q4c concerns what happens to that write's error, which P2 did not cover.

**Labels.**
- NEW: Q2a, Q2b, Q2c, Q3a, Q3b, Q4a, Q4b and Q4c, as Beta's R1 objections verified here.
- Q2a and Q2b sit next to the recorded open items above (the pass-count deferral, and the bound being false under G1). The cause of
  each, as reproduced, is not stated in those records.
- CHANGES A RULING: none.
- ALREADY RECORDED (statuses, not reported): B37, B148, L1, L2, the F1 instant, the three worker-log-only cases, Gate 22, G-SCOPE red
  on main, and `test_a25` red under load.

**Not searched:** the rigs, the SER8 archives, the private repository, and project files that are not in the repository.

## Tree and inputs

- `git checkout --detach 5250961` then `git apply --index ~/u34_inputs/beta1/package_s403a.diff`. `sha256sum -c SHA256SUMS_beta1` gives OK for all three inputs.
- `miner/allocation.py` is `97f80f7e…003730c`, `miner/range_miner_coordinator.py` is `91695857…09d8d807` and
  `miner/range_miner_worker.py` is `3f0a9eea…0792ec6fc`. All three equal the request (lines 42-54).
- The anchors below are lines of those files. `v6` means `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v6.md` on this tree.
- I changed nothing under `miner/`, `window_optimizer_integration_final.py` or the existing tests.

## Results

| Claim | Verdict | Test (`tests/verify_s405a/test_verify_s405a.py`) | Code file:line | Reach | Consequence |
|---|---|---|---|---|---|
| **Q2a** An ack stamped at 189 for a deadline of 190, still queued, is expired after nine budget-ended passes. On delivery it is `ignored`. | **REAL** | `test_q2a_queued_in_time_ack_not_overtaken_by_pass_cap` (xfail). Control `test_q2a_control_silent_peer_under_same_load_still_expires` passes: a silent peer under the same load expires at its own deadline (1190) within 8 deferred passes. | `miner/allocation.py:94` (cap 8); `:2097-2103` (expires on `deferred_passes >= cap` with no evidence about the queued frame); `:1985-1988` (`ignored`); `miner/range_miner_coordinator.py:10335-10341` (`fail_trial`) | Normal run with the switch on, under a sustained backlog: nine consecutive drains end on their budget and do not reach the ack. A drain that ends on `count_guard` dequeues 256 frames and the queue holds at most 1,024 (COORD:438, :9686), so a FIFO-queued ack would be reached within 4 such passes. Reaching nine passes needs drains that end on `deadline` with slow dispositions (0.25 s budget, COORD:433). How often that happens is not measured. | The trial fails as `boundary_unconfirmed` (`no ack by 1190`) although the worker acked in time. That ends the study. |
| **Q2b** REGISTER at 179.5, send at 182, ack at 196 is accepted, although `admission_bound_s()` returns 195. | **REAL.** The stated bound is wrong. The window code follows the window rule. | `test_q2b_admission_phase_ends_by_stated_bound` (xfail). Control `test_q2b_control_window_runs_from_send` passes: the deadline is 1197, the gate answers `wait` at 196, then `accepted`, then `proceed`. | `miner/allocation.py:2138-2142` (`admission_bound_s` = cutoff + longest window); `:1944` (the window runs from the send); `:1941` (qualifies at the REGISTER stamp). `v6:505-506` and `v6:841` state the same maximum. `v6:504-505` (a window from the send, not cut by the cutoff) is what the code does. | Normal run with the switch on, whenever the serve pass that sends `trial_boundary` runs after the cutoff for a REGISTER stamped before it (the G2 case). The deferred passes (`ATTACK_v6_s352a.md:56`) extend it further. | No trial fails. `admission_bound_s()` is reported and not enforced (`READY_s398a.md:89`). The stated maximum understates how long the admission phase lasts by the send delay plus the deferral, so a bound read from it, for example in M7 sizing, is wrong. |
| **Q2c** Two expected. One accepted at 176. The second registered at 181 and refused at 182. The first dropped at 183. The gate names the refusal, although the shortage existed at 180. | **REAL** | `test_q2c_shortage_at_cutoff_wins_over_later_refusal` (xfail): gives `boundary_unconfirmed` at 1182 for `h:gpu1`. Supporting test `test_q2c_shortage_time_is_cutoff_not_later_drop` (xfail): without the refusal the class is right but the cause time is 1183, not 1180. | `miner/allocation.py:2160-2163`: when any post-cutoff loss exists, the cutoff candidate's time becomes the latest such loss, whatever the count was at the cutoff. Against `v6:510-522` (earliest wins; row 4 at the cutoff). COORD:11917-11926 sends `trial_boundary` to a post-cutoff registration without checking the cutoff, so the refusal can arise. | Normal run with the switch on, when no `decide` runs between the cutoff and the later events: a serve pass held across the cutoff. G2 is the same condition. | The trial still fails, but under the wrong class and at the wrong time. `boundary_unconfirmed` names the refused worker, when the cause was `worker_admission_timeout` at the cutoff. The study's primary cause and the M7/record reason are wrong. |
| **Q3a** A procfs read under the allocation lock on the close path. Delayed past the reaper deadline, it leaves the listener open and no outcome. | **REAL** (injected delay) | `test_q3a_listener_closed_by_reaper_deadline_despite_procfs_stall` (xfail). With a real loopback listener, `read_proc_identity` is delayed 0.9 s on the reaper thread with a 0.4 s deadline. At deadline + 0.1 s: lock held (`acquire(blocking=False)` fails), listener open (a real `connect()` succeeds), `close_outcome is None`. | `miner/allocation.py:1590` → `queue_record` `:970-971` (`with self._lock: _snapshot_locked`) → `:953` → `read_proc_identity` `:462-469` (opens `/proc/<pid>/cmdline` and `/stat`). The timed acquire at `:1594` comes after it. | Only under an injected fault: a procfs read of the process's own `cmdline`/`stat` stalling for longer than the reaper deadline. A real stall of that length is not measured (UNAVAILABLE here, as for Beta). The listener closes once the read returns, because `:1621-1628` runs whatever time is left. | Close takes as long as the procfs stall. Until the read returns, the listener keeps accepting and the reaper misses its deadline with no outcome, and every other lock user (the serve thread's fence) waits. No resource leaks once the read returns. |
| **Q3b** A cancel during the startup sweep: the reap finishes before `open` publishes the listener, and the listener stays open after `close()` returns CLOSED. | **REAL** | `test_q3b_cancel_during_startup_sweep_listener_closed_after_close` (xfail). Real `open(sweep=True)` with a sibling record folder; the sweep is wrapped so it writes the real CANCEL file and waits for the reaper. The reap finishes inside the sweep. `open()` then binds the listener and returns with state `CLOSING`. `start_local_worker` is refused (as Step 1's next call would be). `close()` returns and state is `CLOSED`, yet a real `connect()` to the listener's port succeeds. | `miner/allocation.py:796-799` (observer started first); `:825` (sweep); `:835-840` (listener bound and published with no state check); `:1542-1544` (a reaper starts only from NEW/OPEN, so `close()` gets no second reap); `:1561` (joins the finished one). Step 1: `window_optimizer_integration_final.py:1377-1380` (`sweep=True`), `:1391` (refused start), `:1397-1398` (`close`). | Normal run with the switch on: a cancel (CANCEL file or SIGTERM) seen by the observer between `:799` and `:840`. The sweep widens that window, and it grows with every past record (X6, `READY_s398a.md:88`). | The listener leaks (bound port, default 5700) until the Step 1 process exits. Step 1 raises from the refused start (the study was being cancelled anyway). A new open on the same port in the same process would fail. |
| **Q4a** An `OSError` on only the second close-report read-back, after the real rename: the reaper returns UNAVAILABLE while the file says `landed_by_deadline`. | **REAL** (injected I/O error) | `test_q4a_second_readback_error_file_and_outcome_agree` (xfail). Real files; read #2 of `close_report.json` raises. The outcome is `UNAVAILABLE: OSError: injected: second readback`. The file holds `landed_by_deadline` with completed ≤ deadline. No deadline race is involved: it fails well inside a 3 s deadline. | `miner/allocation.py:363-364` (rename, then read) inside `_land`, called at `:393`; `:345-347` (the exception becomes `job.ok=False`); `:355` (`done.set()`); `:1683-1696` (UNAVAILABLE with `job.error`). | Only under an I/O error on the read-back after a successful rename (EIO or similar). Not the F1 instant. | The record on disk and the returned outcome contradict each other: the file claims a verified on-time landing that was never read back. No trial fails. |
| **Q4b** A failed corrective write before the third rename leaves the second version visible. | **REAL** (two injected faults) | `test_q4b_failed_corrective_write_leaves_no_landed_marker` (xfail). The second close-report rename is stalled 1.5 s on a 1.0 s deadline, so the reaper sets the late flag and returns `UNAVAILABLE: record storage stalled`. The third temp write then raises. The file keeps `landed_by_deadline`. Call counts: tmp 3, commit 2, read 2. | `miner/allocation.py:404-414` (the third landing); `:345-347` (its error is only kept on the job). | Only under faults: the second rename stalls past the deadline, and then the corrective temp write fails. The stall alone is the recorded F1-adjacent path (handled by the third landing). The added write failure is what leaves the file wrong. | The same contradiction as Q4a: the file reads `landed_by_deadline` while the outcome is UNAVAILABLE. |
| **Q4c** A failed CLOSING write: the job records the exception, but the report says `reap_errors: []` and the outcome is `written`. | **REAL** (injected write failure) | `test_q4c_failed_closing_write_is_a_reap_error_in_report` (xfail). Real files; only the CLOSING record's temp write raises. The CLOSING job has `ok=False` and `error='OSError: injected: CLOSING record write'`. `close_report.json` has `reap_errors: []`. The outcome is `written`. | `miner/allocation.py:1589-1592` (catches only submission errors); `:345-347` (the writer keeps the error on the job); `:1665` (`rep["reap_errors"] = list(self.reap_errors)`; the writer's errors are never merged). Required by `v6:900` ("A write made during close that fails is a reap error"). | Only under a storage failure on the CLOSING write. Any write error on the record file at close, real or injected, takes this path. | A record is lost: the CLOSING version is missing, and the close report omits that failure. The report reads clean. |

## Test runs

All runs used `~/venvs/torch/bin/python` with `CUDA_VISIBLE_DEVICES=""` and `TMPDIR=/tmp/s405a`, on the staging tree above. The Kamrui has 16 cores.

1. **Plain run.** `python -m pytest tests/verify_s405a/test_verify_s405a.py -q -p no:cacheprovider --basetemp=/tmp/s405a/bt1`
   gave exit **0**: **2 passed, 9 xfailed** in 2.76 s.
2. **With `--runxfail`.** `python -m pytest tests/verify_s405a/test_verify_s405a.py -q -s -p no:cacheprovider --runxfail --basetemp=/tmp/s405a/bt2`
   gave exit **1**: **9 failed, 2 passed** in 2.68 s. Each failure is at its own requirement assertion:
   - **Q2a:** `('ignored', ['awaiting' x8, 'expired'])`; decision `boundary_unconfirmed … no ack by 1190.000`.
   - **Q2b:** `admission phase still open at 196 s, bound 195.0` (the decision is `wait`).
   - **Q2c:** `boundary_unconfirmed`, `observed_mono=1182.0`, `worker_id='h:gpu1'`.
   - **Q2c (supporting):** `worker_admission_timeout`, `observed_mono=1183.0`.
   - **Q3a:** lock held `True`, listener open `True`, outcome `None`.
   - **Q3b:** reap finished inside the sweep `True`, state after open `CLOSING`, close state `CLOSED`, listener open after close `True`.
   - **Q4a:** `UNAVAILABLE: OSError: injected: second readback`; the file holds `landed_by_deadline`.
   - **Q4b:** `UNAVAILABLE: record storage stalled since …`; the file holds `landed_by_deadline`; calls `{'read_cr': 2, 'commit_cr': 2, 'tmp_cr': 3}`.
   - **Q4c:** CLOSING job error `OSError: injected: CLOSING record write`; report `reap_errors: []`; outcome `written`.
3. **Stability.** The plain run was repeated three times side by side (`--basetemp=/tmp/s405a/rep{1,2,3}`). Each gave exit **0**: 2 passed, 9 xfailed, 2.73 s.

4. **Final file** (after line citations in the xfail reasons were corrected; assertions unchanged). The plain run (`--basetemp=/tmp/s405a/bt3`) gave exit **0**: 2 passed, 9 xfailed, 2.70 s. The `--runxfail` run (`--basetemp=/tmp/s405a/bt4`) gave exit **1**: 9 failed, 2 passed, 2.69 s.

Logs: `/tmp/s405a/run_plain.log`, `/tmp/s405a/run_runxfail.log`, `/tmp/s405a/rep{1,2,3}.log`. These are in /tmp and are not committed.

## Files added

| File | sha256 |
|---|---|
| `tests/verify_s405a/test_verify_s405a.py` | `744960ee1519c0b39121e0e644fbaa742e31d75fcb952114ec388c739c6fbd2f` |
| `docs/drafts/selfplay_u34_20261210/VERIFY_BETA_s405a.md` | this file; its hash is in the lead's handoff (a file cannot carry its own hash) |

## Limits

- **The Q2 probes are at gate level,** with a scripted clock and synthetic messages, as Beta's were. Each one's path through the serve
  loop is given by file:line (COORD:10335-10341, :11917-11926). They were not driven through `serve_trial`.
- **How often Q2a and Q2c happen is not measured.** Both need a serve loop held or saturated over seconds. The code allows it; the
  frequency in a real run is unknown.
- **Q3a uses an injected delay.** A real procfs stall of that length is UNAVAILABLE here.

## Count

- **REAL: 8** (Q2a, Q2b, Q2c, Q3a, Q3b, Q4a, Q4b, Q4c). Of these, Q2a, Q2b, Q2c and Q3b are reachable in a normal run. Q3a, Q4a, Q4b and
  Q4c need an injected fault (a delay or an I/O error).
- **NOT REPRODUCED: 0.**
- **NEEDS LIVE WORKER: 0.**
