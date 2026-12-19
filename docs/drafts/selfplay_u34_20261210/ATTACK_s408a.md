# ATTACK_s408a: attack on U-34 fix round 3 (s407a)

Attack agent s408a (Kamrui, Opus 5.5, CPU only), 2026-12-18. Wrote none of the code under attack. Nothing committed or pushed, no
production file changed, no pipeline, GPU, rig or network run. Work only in this worktree and `/tmp/s408a/`.

**Verdict: NOT CLEAN.** 3 BREAK, 6 GAP, 8 NIT (list below; item 16 records that no F2b break was found). Each BREAK is shown by a failing test (strict xfail in
`tests/attack_s408a/test_attack_s408a.py`).

## Prior record

### Searches run
Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, on this tree (5250961 + package_s407a.diff + u34_sr1.diff),
plus `docs/drafts/selfplay_u34_20261210/`:
```
grep -rlE 'U-34|U34B' $SC                                   # the lead's 16 files (as READY_s407a)
grep -rlE '_final_record_queued|final record version' $SC   # none
grep -rlE 'KeyboardInterrupt|SIGINT' $SC docs/drafts/selfplay_u34_20261210  # none on U-34 open()
grep -rn  'admission_bound|admission_end_if_sent' --include=*.py --include=*.md --include=*.json .   # read, see item 13
grep -rn  'u34_allocation' --include=*.py --include=*.json --include=*.sh .                         # read, see section 5
grep -rn  'miner.allocation' --include=*.py .                                                        # read, see section 5
grep -rn  'ALLOC_CLOSING|ALLOC_CLOSED' miner window_optimizer_integration_final.py tests            # read, see section 4
```
Read: `READY_s407a.md` (whole), `VERIFY_BETA_s405a.md` Q2c row (:63), `DESIGN_NOTE_U34B_v6.md` 3.5 (:495-525) and 4.3 row (:848),
`X-U34B-CODE_R1_BETA_REVIEW.md` index lines for Q2b/Q2c only.

### Documents that already decide or record the subject
- Owner ruling 2026-12-16 2:34 PM (as quoted in the brief): eight fix-now items; row B169 (Q2a, Q3a, Q4a, Q4b, Q4c, F3 both arms, F5);
  no fourth round.
- Known statuses (brief): Gate 22 red while new test files are untracked; G-SCOPE red on main (`validate_skip_delivery` added;
  `_dispatch_pending`, `build_stripe_assign_payload`, `run_trial_miner` changed); `test_a25` load race (B167); the three
  worker-log-only cases of a retried kernel failure (B168).
- READY_s407a "Stated limits": a failure entry or cancel trigger arriving after the last record write and before SIGKILL is memory
  only; a cancel trigger appended after the final snapshot is not in the final version.

### Label for each item below
| Item | Label |
|---|---|
| 1 (F4 race), 2-3 (BaseException in open), 4 (storage failure before the try), 7 (surviving mutants), 8 (Q3b tests pass by GC), 9 (SR-1 hidden names), 11-17 | NEW |
| 5 (Q6 ack after the final snapshot) | NEW, but may overlap B168 "study ends" and READY's limit "after the last record write"; the owner judges |
| 6 (Q2c post-cutoff send failure) | NEW (a consequence of the Q2c fix; on the s403a tree the same input gave a different class) |
| 10 (Gate 22 lists the SR-1 file) | close to the known Gate 22 status; it names an EDITED file, not a new one |
| Changes a ruling | none |

### What was not searched
The rigs, the SER8 archives, the private repository, project files not in the repository, and `logs/` (git-ignored) on VM 101.

## 1. Reproduction of READY_s407a

Tree: `git checkout -q 5250961`, `git apply package_s407a.diff`, `git apply u34_sr1.diff` (both clean; one whitespace warning on the
first). Input sha256 all match the brief. Payload sums: `sha256sum -c SHA256SUMS_s407a` run from `docs/drafts/selfplay_u34_20261210/`:
13 of 14 OK; the 14th line is `package_s407a.diff` itself, not in the tree (its sum matches the brief's list in `~/u34_inputs/attack3`).

Environment: `~/venvs/torch/bin/python` 3.10, `CUDA_VISIBLE_DEVICES=""`, `TMPDIR=/tmp/s408a/tmp`, own `--basetemp` per lane; all lanes
side by side.

| Suite | READY_s407a | s408a | |
|---|---|---|---|
| `pytest tests/verify_s405a` | 6 passed, 5 xfailed | exit 0 · 6 passed, 5 xfailed | reproduced |
| `... --runxfail` | 5 failed (Q2a, Q3a, Q4a, Q4b, Q4c), 6 passed | exit 1 · same 5 failed, 6 passed | reproduced |
| `pytest tests/verify_s406a` | 5 passed, 3 xfailed | exit 0 · 5 passed, 3 xfailed | reproduced |
| `... --runxfail` | 3 failed (F3, F3 search-error, F5) | exit 1 · `test_q9_3_…`, `test_q9_3b_…`, `test_q9_5_…` failed, 5 passed | reproduced |
| `pytest tests/attack_s385a` | 6 passed | exit 0 · 6 passed | reproduced |
| `pytest tests/attack_s401a` | 11 passed, 1 xfailed | exit 0 · 11 passed, 1 xfailed | reproduced |
| `pytest tests/test_u34b_allocation.py` | 42 passed | exit 0 · 42 passed | reproduced |
| `pytest tests/test_u34b_worker.py` | 16 passed | exit 0 · 16 passed | reproduced |
| `pytest tests/test_u34b_step1.py` | 29 passed | exit 0 · 29 passed | reproduced |
| `pytest tests/test_u34b_fix3_s407a.py` | 14 passed | exit 0 · 14 passed | reproduced |
| `python tests/test_s172_r1_drain_remedy.py` | 44/44 | exit 0 · 44/44 | reproduced |
| `python tests/test_s172_mp1_drain_attribution.py` | 38/38, sentinel PASS | exit 0 · 38/38, sentinel PASS | reproduced |
| `python tests/test_s172_phase4_coordinator.py` | exit 1 · 62/63 (Gate 22) | exit 1 · 62/63 (Gate 22) | count reproduced; Gate 22's set differs, item 10 |

Gate 22 here: `unexpected changed .py files: {'tests/test_s172_admission_stall.py', 'tests/test_u34b_fix3_s407a.py'}`. READY's tree
had `git add -A` (index), so it listed the two attack files; here the attack and verify folders are untracked folders, which
`git status --porcelain` shows as folders (not `.py` lines). The SR-1 edit is item 10.

**READY's 8 mutants** (`EVIDENCE_s407a_mutants.py.txt`, run unchanged from a copy of this tree with git history): baseline
**113 passed, 9 xfailed**; **8 of 8 KILLED**, new-failure counts 3, 2, 11, 2, 5, 2, 5, 2 for Q6a, Q6b, F4, Q3b, F2a, F2b, Q2c, Q2b:
identical to READY's table. Reproduced.
(A first run from a copy without `.git` had a baseline of 111 passed, 2 failed: `test_a20_default_route_wire_bytes_identical` and
`test_step1_hookup_order_and_off_route_unchanged` call `git show`. Discarded; the figures above are from the history-carrying copy.)

## 2. s403a's 21-mutant script on this tree

`EVIDENCE_s403a_mutants.py.txt`, unchanged, run from the history-carrying copy. Baseline **104 passed, 1 xfailed**.
**20 of 21 KILLED, 1 SURVIVED (`MX4a_run_ignores_prepared_folder`).**

KILLED: MX1a, MX1b, MX1c, MX1d, MX1e, MX4b, MX4c, MX4d, MX4e, MX4f, MX4g, MF1, MF2a, MF2b, ML3a, ML3b, ML3c, ML3d, ML3e, MN1.
New-failure counts: 1, 1, 2, 2, 2, 5, 1, 3, 2, 6, 2, 1, 4, 2, 2, 2, 1, 2, 1, 3. These are identical to
`EVIDENCE_s407a_s403a_mutants_rerun_summary.json.txt`. The lead's figures are reproduced.

## 3. Attacks on the eight fixes, and the findings list

Each item gives: kind, file:line, test, N of M, reachability.

1. **BREAK (F4): a record version snapshotted before the final CLOSED version can land after it.**
   `miner/allocation.py:1013-1029` (`queue_record`): the `_final_record_queued` check and the snapshot are under the lock, but
   `_submit_record` runs after the lock is released. The reaper sets the flag and snapshots under the lock at `:1767-1769` and submits at `:1779`. A caller whose snapshot was taken just
   before the reaper set the flag, and whose submit comes after the reaper's, queues its version **behind** the final one. Measured
   end state: `allocation_record.json` = label `TRIAL_RESULT` (or `RACE`), `state` `OPEN`/`CLOSING`, while `close_report.json` says
   `final_record: {written: true, state: CLOSED, sha256: S}` and `S` is not the file's hash. F4's promise (record and report agree)
   fails.
   - Test: `test_s408a_f4_version_snapshotted_before_final_lands_after_it` (pause injected on the instance's `_submit_record` for the
     racing label only, standing for the thread being descheduled): fails **3 of 3**.
   - With nothing patched (`tests/attack_s408a/probe_f4_race.py`; a second thread calls `queue_record` in a loop, as Step 1's main
     thread does, while a close runs): **7 of 300** runs at `sys.setswitchinterval(1e-6)`; **0 of 200** and **0 of 500** at the
     default interval.
   - Reachable in a normal run only when a Step 1 record write (TRIAL_RESULT, INGEST, RESERVED, ...) or the observer's CANCEL_SEEN
     is between its lock release and its submit while the reaper takes and submits the final version. The rate in a normal run is not
     measured; it was 0 of 700 under default scheduling here. The shipped test `test_f4_cancel_seen_after_final_does_not_replace_it`
     calls `queue_record` only after `close()` has returned, so it does not cover this interleaving (and mutant MS1, item 7, which
     keeps the guard for CANCEL_SEEN only, survives).

2. **BREAK (F2a): a KeyboardInterrupt during `open()` leaves the allocation half open.** `miner/allocation.py:881` unwinds on
   `except Exception` only. A `BaseException` that is not an `Exception` (SIGINT's `KeyboardInterrupt`, `SystemExit`) raised in the
   sweep leaves `state OPEN`, the observer thread and the writer thread alive, and the allocation's SIGTERM handler installed.
   Step 1 calls `alloc.open(...)` at `window_optimizer_integration_final.py:1377`, **before** its own `try` at `:1381`, so its
   `except BaseException` (`:1403`) does not run either, and no allocation is returned to the `finally` at `:4297-4300`.
   - Test: `test_s408a_f2a_keyboardinterrupt_during_open_sweep_unwinds`: fails **3 of 3** with
     `{'state': 'OPEN', 'observer_alive': True, 'writer_alive': True, 'handler_restored': False}`.
   - Reachable when Step 1 gets SIGINT during `open()` (an operator's Ctrl-C, or a supervisor that stops with SIGINT); the test
     raises it at a chosen point (the startup sweep).

3. **BREAK (Q3b): a KeyboardInterrupt after the listener is published leaves it bound and accepting.** Same cause as item 2: the
   publish is at `miner/allocation.py:860-864`, `add_worker` at `:877`; a `KeyboardInterrupt` there escapes `except Exception`, no
   close runs, and the published listener keeps accepting connections. Q3b's goal ("no listener left bound after close, whatever the
   cancel point") is not met for this exit.
   - Test: `test_s408a_q3b_keyboardinterrupt_after_publish_leaves_no_listener`: fails **3 of 3** (`listener still accepting on
     <port>; state OPEN`).
   - Reachable as item 2 (SIGINT during `open()`); injected in the test at `add_worker`.

4. **GAP (F2a): a storage failure at the record folder leaves the object OPEN, with no record and no cause.**
   `miner/allocation.py:805` sets `state = OPEN` and mints the id; `os.makedirs(self.record_dir)` at `:806` runs **before** the
   `try` at `:815`. A storage failure there (here: a path component that is a file) raises `OSError` out of `open()` with the object in
   state OPEN, `primary_cause None`, nothing on disk. No thread is left and no handler is installed (the observer and handler come
   after), so the measured effect is the half-open object and the missing OPEN_FAILED cause.
   - Test: `test_s408a_f2a_record_folder_storage_failure_is_not_half_open`: fails **3 of 3**
     (`{'state': 'OPEN', 'allocation_id_set': True, 'primary_cause': None, 'threads': []}`).
   - Reachable under a storage fault (full or read-only disk, permissions) in a normal run; injected here by the path.
   - Not tested: a thread-start failure (`RuntimeError: can't start new thread`) of the observer at `:810`, which would leave the writer
     thread started at `:807` running. Same region, before the `try`.

5. **GAP (Q6): a retried kernel failure handled after the reaper's final snapshot reaches no file.** `TrialBoundaryGate.note_ack`
   (`miner/allocation.py:2104-2132`) does not check CLOSING or CLOSED. An ack handled after the final snapshot is `accepted`, and its
   `prior_kernel_action_failure` is handed to `Allocation.note_kernel_action_failures` (memory only): the final record and the close
   report are already built, and no `reap_errors` entry says anything was added later.
   - Test: `test_s408a_q6_failure_noted_after_final_snapshot_reaches_a_file` (direct calls: close joined, then `note_ack`): fails
     **3 of 3** (`ack_outcome 'accepted'`, `record []`, `report []`, in memory one entry).
   - Reachable only if the serve thread dequeues such an ack after the reaper has finished (the serve loop checks `closing()` at the
     top of a pass, `miner/range_miner_coordinator.py:9814`, but not inside the drain at `:10181`); that needs the reaper to finish within
     one serve pass. The rate is not measured. It may be the same case as B168's "study ends" or READY's "after the last record write";
     the owner judges.

6. **GAP (Q2c): a failed boundary send after the cutoff makes a shortage at the cutoff, earlier than the event that causes it.**
   `_qualified_workers_at` (`miner/allocation.py:2283-2297`) skips any connection whose `qualified_mono` is None. A REGISTER that
   arrived in time (175) but whose `trial_boundary` send, delayed by a held serve pass, fails at 183, therefore counts as missing **at
   the cutoff** (180, row 4). Earliest-wins then lets this shortage beat a refusal at 182 (row 1), although the send failure that
   creates the shortage happened at 183. Measured: `worker_admission_timeout` at 1180, reason "1 by the cutoff". On the s403a tree the
   same input gives `boundary_unconfirmed` at 1182, naming the refused worker. v6 3.5 row 3 names "the `trial_boundary` send fails"
   with the rule "After the cutoff, if the qualified count is now below expected"; v6 G2 says a registration qualifies at its
   REGISTER stamp "provided the boundary send then succeeds". The two readings give different classes for this input.
   - Test: `test_s408a_q2c_post_cutoff_send_failure_counts_as_shortage_at_cutoff_FACT` (passes; it asserts what the code does) **3 of 3**;
     fails on the s403a tree (1 of 1) with `('boundary_unconfirmed', 1182.0, ...)`.
   - Reachable in a normal run with the switch on and a serve pass held across the cutoff (the condition Beta gave for Q2c).

7. **GAP (tests): six mutants of my own against the fixes survive the shipped kill set.** Script `tests/attack_s408a/mutants_s408a.py`
   (READY's harness and kill set unchanged). Baseline 113 passed, 9 xfailed. **6 of 6 SURVIVED**, each `113 passed, 9 xfailed`:
   - `MS1_F4_final_guard_only_for_cancel_seen`: the final-version guard applies to CANCEL_SEEN only (any other label may replace
     CLOSED). No shipped test queues another label after the final version.
   - `MS2_Q3b_disposed_listener_not_closed`: the disposed listener is not closed. See item 8 for why the tests still pass.
   - `MS3_F2a_observer_not_joined`: `close()` does not join the observer. `_assert_unwound` sees it dead because it has exited by
     then (writer join comes first); the join itself is not proven.
   - `MS4_F2a_stop_wake_read_as_cancel`: the observer's stop check (`:969-970`) removed. No test checks the causes or triggers after
     `close()`. (In memory a `cancelled via SIGTERM` cause and trigger are added after the close; no file changes, because the
     final version is already queued.)
   - `MS5_Q6b_handover_only_on_good_ack`: the gate hands the failure to the allocation only when the retry ack's outcome is
     `applied`/`repeat`. Q6b says "whatever this ack's outcome"; the shipped Q6b tests use an accepted ack only, and the refused/failed
     retry tests reach the list through `note_trial_result` (M7), so a raised trial whose retry ack was refused or kernel_action_failed
     is untested.
   - `MS6_F4_final_wait_full_deadline`: the final-record wait uses the whole reaper deadline instead of the time left.
     `test_f4_final_record_stalled_reaper_keeps_its_deadline` stalls the final write at the start of the reap, so the two waits are
     the same length and its `took < deadline + 0.5` check passes.

8. **GAP (tests): the Q3b tests pass under MS2 through garbage collection, not the fix.** With the disposed listener left open
   (MS2), the port keeps accepting **as long as the raised exception or its traceback is referenced** (measured: `listening = True`
   inside the `except` and while the exception is kept in a variable; `False` only after `del` and `gc.collect()`). The shipped tests
   (`test_q3b_cancel_during_startup_sweep_listener_closed_after_close`, `test_q3b_cancel_via_sigterm_route_during_open_port_refuses`) use
   `pytest.raises(...)` without keeping the exception, so CPython's refcount frees the socket before `_listening(port)`. In production
   the exception travels up through `optimize_window`; a caller that keeps or logs it with its traceback would keep the socket open
   under MS2. The real fix closes it explicitly; the tests do not prove that.

9. **GAP (SR-1): two U-34 coordinator changes are not declared and G-SCOPE cannot see them; one-by-one reverts are masked.**
   `tests/attack_s408a/sr1_scope_probe.py` evaluates each G-SCOPE condition separately (G-SCOPE stops at its first failing `ok_`).
   - The declarations are exactly U-34's three named definitions (changed `_serve_register_frame`, `serve_trial`; added
     `_allocation_reserve_after_commit`), with provenance comments, and both comparisons stay exact (`==`). As the brief asks.
   - U-34 changes **five** coordinator definitions against 5250961: the three above plus `RangeMinerCoordinator._dispatch_pending` (the
     send gate, `miner/range_miner_coordinator.py:12342-12344`) and `run_trial_miner` (the `allocation=` keyword, `:12797`, and the context key,
     `:12979-12980`). Both are already in main's own undeclared set against 7b9184a, so U-34's edits to them are invisible: reverting
     either one leaves every G-SCOPE set and message unchanged.
   - Reverting `_serve_register_frame` or `serve_trial` to 5250961 turns the changed-check to `declared but unchanged [<name>]`,
     and removing `_allocation_reserve_after_commit` turns the added-check to `declared added but absent [<name>]`. But on this tree
     G-SCOPE's printed message is the added-check's (`added ['validate_skip_delivery'] ...`, main's known red), so only the removal
     changes what the gate prints. The two `changed` reverts give the same printed line as the unreverted tree.
   - Full G-SCOPE line on this tree: `[FAIL] G-SCOPE (0s): Fail: added ['validate_skip_delivery'] removed []; declared added but absent []`
     (main gives `... declared added but absent ['RangeMinerCoordinator._allocation_reserve_after_commit']`).

10. **NIT (Gate 22): the SR-1 edit adds `tests/test_s172_admission_stall.py` to Gate 22's unexpected set.**
    `tests/test_s172_phase4_coordinator.py:1630-2443` (the allowed set and its assert) does not list it, so the phase-4 battery names it in Gate 22's red
    (62/63 on both copies, as recorded). Unlike the recorded status, this file is an edit of an existing file.

11. **NIT (F4): with the final version late, the report says `written: false` while the record file holds the CLOSED version.**
    `miner/allocation.py:1779-1792`: when the final write does not land by the deadline, the report says
    `final_record: {written: false, detail: "UNAVAILABLE: not landed by <t> (mono)"}`; the writer lands the CLOSED version later, before the
    report (FIFO). The text is right about the time; the boolean disagrees with the file. The shipped test
    `test_f4_final_record_stalled_reaper_keeps_its_deadline` asserts this pair as the expected end state. Storage stall only.

12. **NIT (tests): none of the nine shipped strict xfails pins `raises=`.** `tests/verify_s405a/test_verify_s405a.py:108, 297, 437, 459,
    483`, `tests/verify_s406a/test_verify_s406a.py:370, 404, 474`, `tests/attack_s401a/test_attack_s401a.py:139`. A later unrelated error
    (an `AttributeError` after a rename, say) would still count as the expected failure. Today each fails with `AssertionError`
    (checked with `--runxfail`, 9 of 9), so none passes for the wrong reason now. The s408a xfails pin `raises=AssertionError`.

13. **NIT (Q2b): "reported, not enforced", but nothing reports the number.** `admission_end_if_sent_by_cutoff_s()` is called only by
    tests (`tests/test_u34b_allocation.py:477`, `tests/verify_s405a/test_verify_s405a.py:218`). No record, close report, M7 row or log
    carries it. The docstring (`miner/allocation.py:2277`) and the dated design note (`DESIGN_NOTE_U34B_v6.md:513`) say "reported". The
    rename itself is consistent: the old name appears only in comments of the verify test (`:174`, `:200`) and in history documents
    (`READY_s398a.md:89`, `ATTACK_v6_s352a.md:56`); v6:505-506 keeps the old sentence with the dated note after it, and v6:848 carries the
    dated correction. The number (cutoff + longest per-card window) and which acks are accepted are unchanged.

14. **NIT (Q2c): one line of `_qualified_workers_at` never acts.** `miner/allocation.py:2292` (`if cb.qualified_mono > t: continue`):
    every call passes `t >= cutoff`, and the line before it already skips `qualified_mono > cutoff`.

15. **NIT (switch off): a few U-34 lines run with the switch off; behaviour for today's peers is unchanged.** Section 5.

16. **NIT (F2b): no break found.** Attempts: a failure of the second start after a real first start (the shipped test covers it); the
    log file's `open()` failing (inside the spawn `try`, so `start_failed`, `miner/allocation.py:1598-1606`); `read_proc_identity`
    raising after a successful spawn (it catches `OSError` and returns None, `:462-477`, so it cannot strand a started process); a
    cancel during the starts (`start_local_worker` refuses on any state but OPEN, `:1589-1590`, and Step 1's `except BaseException` closes).
    A child that spawns and then exits at once is not a `start_failed` row; it is an admission timeout later (not F2b's subject).

17. **NIT (suite under load): G-SF-25 was INCOMPLETE once.** `tests/test_s172_admission_stall.py` G-SF-25, in the whole-suite run
    made while 8 mutant lanes were running: ordering not forced in 1 of 20 runs (`staging wait timed out` on three stripes). Rerun
    alone: PASS 20/20 on this tree and on main. Seen 1 time in 2 batteries on this tree, only under load; not attributed to U-34
    (the off route runs there, and the coordinator is byte-identical to s403a's).

## 4. READY's three owner points: what a caller sees, and what depends on the old behaviour

1. **Q3b: `open()` refuses on a cancel during open.** A caller now gets `AllocationError("close won during open() (state CLOSED|CLOSING,
   first trigger ...): listener h:p disposed unpublished")`, fully unwound (except item 2-3's BaseException exits). In Step 1 it leaves
   `_u34_open_allocation` from `window_optimizer_integration_final.py:1377` (outside its `try`) and `optimize_window` from `:4274`,
   before the `try` at `:4277`, so `_s1_chunk.record_uncredited("search_raised", ...)` (in the `except` around `optimizer.optimize`)
   does not run and `self.u34_close_outcome` is not set (the outcome stays on the Allocation object). Before s407a, `open()` returned
   and the next line (`alloc.listener.getsockname()`, `:1387`, or `start_local_worker` refusing CLOSING) raised inside the `try`, was
   closed and re-raised, and also left `optimize_window` before `:4277`. So Step 1 raised in both versions; the type and message
   change. Dependents searched: `alloc.listener` is read at `:1387` (not reached now) and by the coordinator at
   `miner/range_miner_coordinator.py:9657` (only after a successful open). Nothing in the tree depends on `open()` returning in this case;
   the one test that did (`test_q3b_cancel_during_startup_sweep_listener_closed_after_close`) was changed by s407a.
2. **F4: CLOSED is set in the reaper.** A caller sees `state == CLOSED` once the reaper has taken the final version, while
   `close()` has not yet stopped the observer and writer or restored the handler. Readers of the state: `closing` and `is_closing()`
   (`miner/allocation.py:908, 912`) treat CLOSING and CLOSED alike; `begin_close` starts a reaper only from NEW or OPEN (`:1632-1634`);
   `start_local_worker` refuses any state but OPEN (`:1589-1590`); the next-open sweep decides by owner liveness, not by the record's state
   (`_sweep_one`, `:1477-1478`). No production line compares with `ALLOC_CLOSED` or `ALLOC_CLOSING` alone; no test does either
   (`grep`). No dependent found.
3. **Q2b: a rename, not a bound.** No production caller of `admission_bound_s` existed (`grep`, see item 13); the two test uses were
   changed. Which acks are accepted is unchanged (the control test passes). Nothing depends on the old name.

## 5. The switch-off route

- **Byte identity checked.** I built the s403a tree (`git archive 5250961` + `package_s403a.diff`) and ran `cmp`:
  `miner/range_miner_coordinator.py`, `miner/range_miner_worker.py`, `miner/range_miner_protocol.py` are identical to this tree.
  `window_optimizer_integration_final.py` differs by one hunk (`1393c1393`, `1395a1396,1402`), inside `_u34_open_allocation` after
  the off-route `return None` (`:1342`).
- **Off-route tests on this tree:** `test_a20_default_route_wire_bytes_identical` and `test_step1_hookup_order_and_off_route_unchanged`
  pass (in the 42 and 29 above); phase-4 off-route battery 62/63, Gate 22 only.
- **What runs with the switch off.** `miner.allocation` is never imported (only `window_optimizer_integration_final.py:1347`, after the
  switch test; importing the coordinator, worker and protocol does not import it, checked). Literally, some U-34 lines do run: the
  coordinator's `_serve_register_frame` reads `self._alloc_gate` and `msg.allocation_id` on every REGISTER; the worker's constructor sets
  the new attributes (and reads `CUPY_CACHE_DIR` for `kernel_cache_root`); the protocol module defines the new message classes at import.
  For today's peers this changes nothing measured (wire bytes test, off-route Step 1 test).
- **Behaviour that differs from main with the switch off:** a REGISTER that carries an `allocation_id` (only a U-34 worker sends one) is
  refused before any bind (`reject_allocation`, v6 Q3 matrix, A9c). On main the same frame's unknown key is dropped by `from_dict` and the
  peer registers as an ordinary worker. The case: an orphan persistent worker from an earlier switched-on run, still inside its idle limit,
  dialling the same `miner_port` (5700 by default) of a switched-off study. The new behaviour refuses it; the design records it.
- **Accidental switch-on:** the only switch read is `getattr(coordinator, 'u34_allocation', False)` (`:1342`). No production code sets it
  (`grep` over `*.py`, `*.json`, `*.sh`: tests only); no environment variable or config file is read for it; no production code copies
  config keys onto the coordinator (`__dict__.update` / `setattr` search: tests only). A stale state file of an earlier switched-on run
  is read only by the next-open sweep, which runs only with the switch on; a stale cancel file names its own allocation id and is refused
  for any other.
- **Stale object:** `_u34_allocation_obj` is set only on the on route (`:4276`) and cleared in the `finally` (`:4300`) after
  `_u34_close_allocation`. If `close()` raised, the clearing line would not run and a later switched-off trial on the same coordinator
  object would pick the old object up at `:2421`. I found no route by which `close()` raises; not tested.

## 6. u34_sr1.diff and the full admission-stall suite

SR-1 content: item 9. Whole suite, once, to `/tmp/s408a/logs/admission_stall_full.log` (sha256 prefix in the evidence list), run
side by side with the mutant lanes:

Exit 1, `GATES 9/11  MUTANTS 4/4 detected`, `COMPLETION SENTINEL: FAIL`. Every gate by name:

```text
[PASS] G-UNIT (0s): s0 done, admission released, s1 staged; pumps after SC: 3 on ['miner-staging']; 0 called from _serve_dispatch
[PASS] G-OFFTHREAD (0s): StripeComplete branch: finalize, then ONE hand-off `self._staging_exec().submit(self._pump_deferred)`; no direct pump call; no admission surface or state named
[FAIL] G-SCOPE (0s): Fail: added ['validate_skip_delivery'] removed []; declared added but absent []
[PASS] G-ONE (4s): 16 stripes, 16 assigns, 7 tables / 84 rows byte-equal to 7b9184a (49ac9f233215)
[PASS] G-SF-2 (51s): 20/20 committed, 8 stripes each, ordering forced on every stripe; max 7.3s
[PASS] G-SF-4 (87s): 20/20 committed, 16 stripes each, ordering forced on every stripe; max 10.7s
[FAIL] G-SF-25 (608s): Fail: INCOMPLETE — ordering not forced in 1/20 runs: [(13, 95, 100, [('stall_t1_6962295d__st1_s8', 0, 'staging wait timed out'), ('stall_t1_6962295d__st1_s9', 0, 'staging wait timed out'), ('stall_t1_6962295d__st1_s25', 0, 'staging wait timed out')])]
[PASS] G-CF-2 (43s): 20/20 committed, 8 stripes each, ordering forced on every stripe; max 2.7s
[PASS] G-CF-4 (57s): 20/20 committed, 16 stripes each, ordering forced on every stripe; max 10.2s
[PASS] G-CF-25 (217s): 20/20 committed, 100 stripes each, ordering forced on every stripe; max 15.7s
[PASS] G-RUN4 (595s): 25 workers, 4 phases x 32 stripes over [2^31, 2^32), production caps, committed: free 177s, staging_first 220s, complete_first 198s
[RED (detected)] MU1 repair removed (base behaviour): unit: RED: Fail: STALL: done stripe s0 still holds admission [('run', 'run_s0', 0)]; deferred [('run_s1', 0)]
[RED (detected)] MU1 repair removed (base behaviour): staging_first x3, 2 workers: RED: Fail: 3/3 runs failed: [(0, ["not committed (aborted, {'done': 1, 'cancelled': 3})", "stripes {'done': 1, 'cancelled': 3}"]), (1, ["not committed (aborted, {'done': 1, 'cancelled': 3})", "stripes {'done': 1, 'cancelled': 3}"]), (2, ["not comm …
[RED (detected)] MU2 pump called on the dispatch thread: RED: Fail: _pump_deferred called directly from _serve_dispatch: [('_serve_dispatch', 'MainThread')]
[RED (detected)] MU3 hand-off condition inverted (pump only when NOT complete): RED: Fail: STALL: done stripe s0 still holds admission [('run', 'run_s0', 0)]; deferred [('run_s1', 0)]
GATES 9/11  MUTANTS 4/4 detected
COMPLETION SENTINEL: FAIL
EXIT 1
```

- **G-SCOPE** red with main's known message (item 9 for what it hides).
- **G-SF-25** red: `INCOMPLETE — ordering not forced in 1/20 runs` (run 13: 95 of 100 stripes, three `staging wait timed out`). This is not among the brief's known statuses. It ran while my mutant lanes (8 pytest processes) were loading the box. Rerun alone afterwards, this tree and main (5250961, `git archive`) side by side with nothing else running: **PASS on both** (`20/20 committed, 100 stripes each, ordering forced on every stripe`; tree 561 s, max 33.9 s; main 558 s, max 31.4 s). 1 of 21 G-SF-25 batteries on this tree was INCOMPLETE, and that one was under load (item 17).
- All other gates PASS, and the suite's own four mutants are detected.

## 7. Tests the package ships: wrong reasons

- Q3b tests pass under a mutant that does not close the listener (item 8).
- `test_f4_cancel_seen_after_final_does_not_replace_it` tests the guard only after `close()` returned (item 1, MS1).
- `test_f4_final_record_stalled_reaper_keeps_its_deadline` cannot tell "time left" from "full deadline" (MS6) and asserts the
  `written: false` / CLOSED-on-disk pair (item 11).
- `_assert_unwound`'s observer check passes without the join (MS3).
- The nine strict xfails do not pin `raises=` (item 12); today each fails for its stated reason.
- No shipped test asserts nothing, and none stubs the unit under test (read: the 14 s407a tests and the changed verify tests).

## What I did not check

- The rate of items 1 and 5 in a real run: no Step 1 run, no worker fleet, no GPU; item 1's rate is measured only on a loopback probe.
- Items 2-4 on a real SIGINT (the tests raise `KeyboardInterrupt` at chosen points) and on a real full or read-only disk.
- The coordinator's serve loop end to end for item 5 (direct calls only).
- The worker side under the eight fixes, beyond the shipped worker suite (16 passed): none of the eight fixes changes the worker.
- `tests/test_u34b_worker.py` is not in READY's mutant kill set; I did not add it.
- A restart of Step 1 between the reaper's final version and `close()`'s end (SIGKILL there): the sweep reads owner liveness, not the
  state, so I expect no change, but did not test it.
- The private repository, rigs, SER8 archives, `logs/` on VM 101.

## New files (sha256)

~~~text
ad03153bdad4639969824fa6e9f5cbbbbe55ec30318710add0511d2b848c476c  tests/attack_s408a/test_attack_s408a.py
2b9428743ab71ac261fdcfb2acaa8038bb528f8793dc0e100f485ff1828b3999  tests/attack_s408a/probe_f4_race.py
9e5b4ce3ba3d743edd25f33f78fba67a847d9604ffdf0cbe8e513e5cb1926670  tests/attack_s408a/mutants_s408a.py
39c4915d299b8f5e90aa520a74f29ddfb696f65e07a6af7e9335200cd7ecedf5  tests/attack_s408a/sr1_scope_probe.py
~~~

This report (`docs/drafts/selfplay_u34_20261210/ATTACK_s408a.md`) is new too; its own sha256 cannot be written inside it. No other file in the worktree was added or changed by s408a; the production files still match `SHA256SUMS_s407a` (13 of 13 tree files OK).

Evidence logs, outside the worktree in `/tmp/s408a/logs/` (not deliverables; sha256 for tracing):

~~~text
d745410b407b6cbdb3b755d6dce4d30fd1fbda6bc0c6af88f9b9d5911b96f7b6  mut_s407a_git.log
e1d564e28a5b4cd1df736a6514a0aae6e1c88512e0cf71caeb51190d64b35ae4  mut_s403a_git.log
be0a35f4549b3259dccceedea04e9f875313f57317d5e1c4646476e308ee9571  mut_s408a.log
135a94d51979f7d546fc4934bfdbf870478c5b848f17327fc56925c81cfe3045  admission_stall_full.log
23b81dab88376104f76959e30077cdd310d3ca806e61b96ca2b06bec44786588  sf25_tree.log
3c3bfd8441eb52c82c46a991dd8f794b55e52fdc22072d7ff22ef1f2cbb08675  sf25_main.log
41bfae90ca8a4ccd2322c786133db3d686f52dee0e3d142dd41e75b4b3802d1e  sr1_probe.log
6dffe943bc46aed00f9273abe24a5a5cc671ee5534ddce495b6e0291e4755c1a  probe_f4_default_500.log
~~~
The 7-of-300 probe run at `sys.setswitchinterval(1e-6)` and the 0-of-200 default run printed to the terminal only (no log file).
