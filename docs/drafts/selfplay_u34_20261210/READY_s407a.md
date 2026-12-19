# READY_s407a: U-34 option (b), fix round 3 of 3 (the last)

Build agent s407a (Kamrui, CPU only), 2026-12-16. Nothing committed or pushed, no pipeline started, no GPU, rig or worker fleet used. `docs/TODO_CONSOLIDATED.md` and `CLAUDE.md` are not touched. An attack agent that wrote none of this follows, then Beta R2.

## Prior record

### Searches run
- The lead's searches, as quoted in the brief: VM101 main `5250961`, 2026-12-16, `grep -rlE 'U-34|U34B'` and `grep -rlE 'boundary_ack|dropped_after_accept|prior_kernel_action_failure|TrialBoundaryGate'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.
- s405a's and s406a's searches, as listed in `VERIFY_BETA_s405a.md` and `VERIFY_BETA_s406a.md` (Prior record of each).
- s407a's own searches, on this tree, same scope (`SC` = the list above):
```
grep -rlE 'U-34|U34B' $SC                                          # 16 files (the lead's set)
grep -rlE 'admission_bound_s|admission_end_if_sent' $SC            # none
grep -rlE 'unpromoted_at_close|final record|kernel_action_failures' $SC
    # 1: docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:35. Read: it is about a different subject (the canonical record of an `on` run), so it is not a finding
grep -rlE 'start_failed|OPEN_FAILED' $SC
    # 1: docs/exchange/to_beta/X-U34B-DESIGN_R2_ALPHA_REPLY_persistent_workers.md:164 (the A25 design text: a partial open failure reaps what started, records OPEN_FAILED, re-raises)
grep -rlE 'listener_disposed|close won during open' $SC            # none
grep -rlE 'X-U34B-CODE' $SC                                         # none
```
I also read `DESIGN_NOTE_U34B_v6.md` 3.5 (lines 495-522), 4.3 (835-845) and 4.4 (855-870), plus rows A21, A25 (1183, 1187).

### Documents that already decide, schedule or record the subject
- Owner ruling 2026-12-16 2:34 PM (the eight fix-now items; the "before U-34 is switched on" row; no fourth round). Also 2:11 PM (Q6 is fix-now if real) and the L3 ruling of 12:18 PM. All three are quoted in the brief.
- `VERIFY_BETA_s405a.md` and `VERIFY_BETA_s406a.md`: 16 claims, all REAL, each with a strict-xfail test.
- Design v6 4.4: "Failure inside `open()` after some workers started" and "Cancel during `open()`". Design v6 A25 ("`unpromoted_at_close` in the record and the close report"). Design v6 3.5, rows 1-4 (earliest wins).
- ALREADY RECORDED in the brief, and statuses rather than findings: rows B37 and B148; fix rounds s398a and s403a; limits L1 and L2; the F1 instant; the three worker-log-only cases of a retried kernel failure; Gate 22 red when new test files count as changed; G-SCOPE red on main; `test_a25` red under load; the owner's reading of 1:28 PM.

### Label for each item
| Item | Label |
|---|---|
| Q6a, Q6b, F4, Q3b, F2a, F2b, Q2c, Q2b (fixed here) | NEW (Beta R1, verified in s405a and s406a; fix ordered 2:34 PM) |
| Q2a, Q3a, Q4a, Q4b, Q4c, F3 (both arms), F5 | ALREADY RECORDED for the "before U-34 is switched on" row (owner 2:34 PM). Not fixed here and still strict xfail |
| Changes a ruling | none |

### What was not searched
The rigs, the SER8 archives, the private repository, and project files that are not in the repository.

## Tree
`git checkout --detach 5250961`, then `git apply --index ~/u34_inputs/beta2/package_s403a.diff`. Inputs were checked with `sha256sum -c SHA256SUMS_beta2`: all OK. I then copied `tests/verify_s405a/`, `tests/verify_s406a/` and the two VERIFY reports, as the brief directs. The copies arrived read-only (mode 0444 from the inputs folder), so I set `u+w` on the worktree copies only, to remove the markers. The inputs themselves are untouched.

The files this round changes are `miner/allocation.py`, `window_optimizer_integration_final.py` (one hunk), `tests/test_u34b_allocation.py` (one line, a rename), `tests/verify_s405a/test_verify_s405a.py`, `tests/verify_s406a/test_verify_s406a.py` and `DESIGN_NOTE_U34B_v6.md` (a dated note). This round adds `tests/test_u34b_fix3_s407a.py` and the evidence files below. **`miner/range_miner_coordinator.py`, `range_miner_worker.py` and `range_miner_protocol.py` are byte-identical to the s403a tree** (`cmp`).

Line numbers below refer to this tree.

## 1. Q6a: a retried kernel failure stays on disk
- `miner/allocation.py:746-750`: `Allocation.kernel_action_failures`, one list for the whole study.
- `:1038-1066`: `_kernel_failure_key` and `note_kernel_action_failures`. One entry is kept per failure. The key is the failed frame's worker, incarnation, boundary seq, run, cause and time. A reconnect or an M7 row that repeats the failure adds nothing, so the list is bounded by the number of failures, not by the number of snapshots.
- `:1008-1009`: `_snapshot_locked` writes the list into **every** record version (TRIAL_RESULT, INGEST, RESERVED, PROMOTED, VOID, CANCEL_SEEN, CLOSING and the final CLOSED). A later snapshot can therefore no longer drop it.
- `:1205-1206`: `note_trial_result` merges the result's M7 entries into the list. The TRIAL_RESULT extra keeps its per-trial list as before.
- `:1775`: the close report carries the list.
- Each entry already holds the run (`failed_run_id`, `retried_by_run_id`), the worker (`worker_id`, `failed_worker_id`), the original cause (`why`) and the retry ack's outcome (`retry_ack_outcome`). These are the gate's fields from s403a (`:2141-2155`).

## 2. Q6b: a raised trial keeps the failure
- `miner/allocation.py:2158-2161`: `TrialBoundaryGate._note_prior_kernel_failure` hands the entry to the allocation **at the ack**, with this trial's run id as `retried_by_run_id`. It no longer depends on a result being built. The next record version (at the latest, the final CLOSED version written by the reaper, §3) and the close report then carry it.
- **SR-1: no coordinator definition changed.** The fix lives in the gate (`miner/allocation.py`), and the coordinator only calls the gate's existing methods. `miner/range_miner_coordinator.py` is byte-identical to the s403a tree, so no historical `DECLARED_CHANGED` set is touched, no anchor moved and no comparison loosened.
- Stated limit (carried, not new): if Step 1 is killed (SIGKILL or a crash) between the ack and the next record write, the entry is in memory only. The worker log still has it.

## 3. F4: the record file and the close report agree at the end of a close
- `miner/allocation.py:1752-1793` (`_reap`, after step 6). The order is:
  1. Read the owner's start time from procfs **before** taking the lock.
  2. Under the lock: set the reserved tuple to `unpromoted_at_close`, set `state = CLOSED`, take the final snapshot (label `CLOSED`, via `_snapshot_locked(..., owner_start=...)`, `:986-993`, so this snapshot does no file I/O under the lock), set `_final_record_queued`, and copy into the report the same triggers, causes, boundary and failures.
  3. Release the lock and queue the final version.
  4. Wait for it with **the time left** of the reaper deadline only.
  5. Only then queue the close report.
- If the final version did not land, `close_report.json` says so: `final_record: {written: false, detail: "UNAVAILABLE: not landed by <t> (mono)" | "UNAVAILABLE: <error>"}`, and the same text goes into `reap_errors` (v6:900). If it landed: `final_record: {written: true, state: CLOSED, sha256}`.
- `:1013-1036`: once the final version is queued, `queue_record` writes no record file (it returns a job marked not written). A CANCEL_SEEN that races the close cannot replace the final version.
- `:1006` (snapshot `boundary`): each entry is now copied under the lock (`dict(b)`). Before, the snapshot shared the live dicts, so what the file showed depended on when the writer ran.
- `close()` (`:1646-1672`) still stops the writer, sets CLOSED (already set) and restores the handler. Nothing new runs under the allocation lock on the reaper's path.
- Stated limit: a cancel trigger appended after the final snapshot is in memory only (as before; it is no longer written over the final version).

## 4. Q3b: a cancel during `open()` before the listener is published
- `miner/allocation.py:847-878`. After the bind, the listener is published (`self.listener`, `_listener_at_open`) **only while the state is OPEN, under the same lock as the state**. If close has already won, `open()` closes the unpublished listener itself, keeps its address in `listener_disposed_at_open`, and raises `AllocationError("close won during open() ...: listener h:p disposed unpublished")`. The `except` then unwinds fully (§5). The primary cause stays the cancel, because it was earlier.
- **Why `open()` refuses rather than returns.** v6 4.4's row "Cancel during `open()`" does not require `open()` to return. Returning an allocation with no listener would make Step 1's next line (`alloc.listener.getsockname()`) fail with an unrelated `AttributeError`.
- `:1586-1593` (`start_local_worker`): the state is checked before the worker-table lookup. After a refused open the table may be empty, and the refusal must name the state rather than raise a `KeyError`.
- After `close()` the disposed listener's port refuses a real `connect()`: the verify test, plus `test_q3b_cancel_via_sigterm_route_during_open_port_refuses` for the SIGTERM route.
- Not covered here (unchanged): a cancel after the publish is handled by the reaper's step 2 as before.

## 5. F2a: every refused `open()` unwinds fully
- `miner/allocation.py:880-887`: the `except` now calls `self.close("OPEN_FAILED: ...")`, the same routine as Step 1's `finally`. Before it ran only `begin_close` and `join_close`. `close()` joins the reaper (state CLOSED, recorded by §3), stops the observer and **joins it** (`:1657-1659`, bounded by the time left), stops and joins the writer, and restores the previous SIGTERM handler.
- `:965-970`: the observer returns when it was woken by `close()` (stop set). Before this, the stop wake-up could be read as a SIGTERM cancel.
- `:847-853`: a failed `bind`, `listen` or `setsockopt` closes the socket before re-raising, so no file descriptor leaks.
- Refusals covered: `n_parallel > 1` (verify `test_q9_2a`, real Step 1 subprocess), no `staging_dir`, a listener bind failure (a port held by another listening socket) and held reservations (own tests). The unresolved-slot refusal takes the same `except` and is not separately tested here.
- `close()` is idempotent: a second call joins the finished reaper and writes nothing (§3 guard).

## 6. F2b: a failed worker start fails the open
- `window_optimizer_integration_final.py:1393-1402` (inside `_u34_open_allocation`, which is reached only with the switch on). A start row in state `start_failed` raises `U34AllocationRefused("worker <id> start failed (start <sid>, NEVER_STARTED): <spawn error>")`. The existing `except BaseException` then calls `begin_close("OPEN_FAILED: start: ...")` and `close()`, and re-raises. So:
  - the primary cause is `open_failed`, naming the spawn error (v6 4.4);
  - the workers started earlier are reaped by the close (the final record shows `REAPED`, and the report's `workers` shows `RELEASED`);
  - no allocation is returned, so no trial is admitted.
- Covered by the verify test (first start fails) and by `test_f2b_failure_after_an_earlier_start_reaps_it` (the second start fails after a real first start).

## 7. Q2c: cause order at the stage cutoff
- `miner/allocation.py:2283-2298`: `_qualified_workers_at(t)` gives the distinct workers qualified by the cutoff whose connection was not lost at `t`.
- `:2314-2348` (`decide`):
  - If the count **at the cutoff** is short, the cause is `worker_admission_timeout` at the cutoff, with the count at the cutoff (row 4).
  - Otherwise, the post-cutoff losses are applied in time order, and the first one that takes the count below expected sets the time (row 3).
  - A later loss never moves an earlier cause.
  - The reason lists the losses in time order, each with its time.
- Earliest-wins between rows 1-4 is unchanged.
- The fallback branch (no single loss found, `:2331-2333`) should be unreachable: the qualified sets agree on lost connections. It keeps a candidate rather than dropping the cause.

## 8. Q2b: text and reported number only
- `miner/allocation.py:2265-2280`: `admission_bound_s()` is **renamed** `admission_end_if_sent_by_cutoff_s()`. The number is unchanged (cutoff plus the longest per-card window). Its text now says the number is **not** a bound:
  - each window runs from its own send;
  - a serve pass held past the cutoff adds the send delay;
  - an expired window can be deferred by up to `expiry_max_deferred_passes` passes, which are counted in passes, not time, so no number in seconds bounds the phase.
- No caller outside tests used the old name (`grep`). Which acks are accepted is unchanged; the control test `test_q2b_control_window_runs_from_send` still passes.
- `DESIGN_NOTE_U34B_v6.md`: a dated note `[s407a Q2b, 2026-12-16]` after the 3.5 sentence (now lines 507-513), and a dated correction in the 4.3 table row (the former line 841, now 848). Both are notes, not rewrites.
- `tests/test_u34b_allocation.py:477` (`test_n4`): only the call is renamed. The value it asserts (220.0) is unchanged.

## The switch-off path
- `_u34_open_allocation` returns `None` at `window_optimizer_integration_final.py:1342` when `u34_allocation` is absent or False, before `miner.allocation` is imported (`:1347`, the module's only import site in Step 1).
- The only Step 1 hunk of this round lies after that return, inside the `try` that starts workers (`diff` against the s403a tree shows one hunk, `1393c1393` and `1395a1396,1402`).
- The coordinator, worker and protocol are byte-identical to the s403a tree.
- `tests/test_u34b_step1.py::test_step1_hookup_order_and_off_route_unchanged` passes, and the off-route phase4 gates are the same as on base (62/63 both; Gate 22 below).

## Tests

### Strict-xfail markers removed (8 tests; each claim is kept as a comment above its test)
- `tests/verify_s406a`: `test_q6a_…`, `test_q6b_…`, `test_q9_2a_refused_open_unwinds_fully`, `test_q9_2b_spawn_oserror_fails_the_open`, `test_q9_4_record_agrees_with_close_report`.
- `tests/verify_s405a`: `test_q2b_admission_phase_ends_by_stated_bound`, both Q2c tests, and `test_q3b_cancel_during_startup_sweep_listener_closed_after_close`.

### Verify tests whose expectation was wrong for a sound fix (changed lines; no assertion weakened)
1. **`test_q2b_admission_phase_ends_by_stated_bound`** (`test_verify_s405a.py:199-238`, was 199-222). The old test asserted that the gate does not wait at 196 s, given a bound of 195 s. Passing it would change which acks are accepted, and the owner's ruling forbids that ("text and reported number only"). The test now asserts:
   - no method named `admission_bound_s` remains;
   - the renamed number is 195.0;
   - its text says "NOT a bound", "from its own send" and names `expiry_max_deferred_passes`;
   - at 196 s the gate still answers `wait` (196 > 195, which shows the number is not a bound);
   - the design note carries the dated note.
2. **`test_q3b_cancel_during_startup_sweep_listener_closed_after_close`** (`:365-372`, `:379`, `:389-390`). `open()` now refuses (§4), so `a.open(...)` sits under `pytest.raises(AllocationError, match="close won during open")`. The port comes from `a.listener_disposed_at_open` and the test asserts `a.listener is None`. The open check is now a real `connect()` only (`_listening(port)`), which is stronger than the old `fileno() != -1 and connect`. The `finally` closes the listener only if it was published. The three original assertions are unchanged.
3. **`test_q9_2a_refused_open_unwinds_fully`** (probe `:256-262`; test `:289-291`). The probe printed its facts **after** sending itself SIGTERM. With the handler correctly restored to `SIG_DFL`, the process now dies on that signal, so the print never ran and the precondition `assert line` failed. The print now comes before the signal. Two assertions are added: the probe ended on SIGTERM (`returncode == -SIGTERM`), and the "survived" line is absent.

### Added: `tests/test_u34b_fix3_s407a.py` (14 tests)
`test_q6a_two_failures_two_trials_and_close_one_entry_each`, `test_q6b_gate_hands_failure_to_allocation_without_a_result`, `test_f4_final_record_agrees_with_report_no_hook`, `test_f4_final_record_failure_is_in_the_close_report`, `test_f4_final_record_stalled_reaper_keeps_its_deadline`, `test_f4_cancel_seen_after_final_does_not_replace_it`, `test_q3b_cancel_via_sigterm_route_during_open_port_refuses`, `test_f2a_no_staging_dir_unwinds_fully`, `test_f2a_listener_bind_failure_unwinds_fully`, `test_f2a_held_reservations_unwinds_fully`, `test_f2b_failure_after_an_earlier_start_reaps_it`, `test_q2c_losses_after_cutoff_applied_in_order`, `test_q2c_earlier_refusal_still_wins_over_later_shortage`, `test_q2c_shortage_at_cutoff_reports_count_at_cutoff`. The file passed three times side by side: 14 passed each time.

### Still strict xfail, not fixed (the eight row items)
`test_q2a_…`, `test_q3a_…`, `test_q4a_…`, `test_q4b_…`, `test_q4c_…` (s405a), and `test_q9_3_…`, `test_q9_3b_…`, `test_q9_5_…` (s406a). None of them turned green. `--runxfail` shows exactly these eight failing.

Note on Q3a: my F4 snapshot avoids procfs under the lock **only for the final version**. The CLOSING snapshot still reads procfs under the lock, which is Q3a's subject and is left to the row (its test still fails). Q4c is also untouched: the final-record failure goes into `reap_errors`, but a failed CLOSING write still does not (its test still fails).

## Proof

Environment: `~/venvs/torch/bin/python` (3.10), `CUDA_VISIBLE_DEVICES=""`, `TMPDIR=/tmp/s407a/tmp`, `--basetemp=/tmp/s407a/...`. Kamrui, 16 cores; suites ran side by side. Base is a throwaway clone at `5250961` plus `package_s403a.diff` plus the verify tests (`/tmp/s407a/base`, `miner/allocation.py` `97f80f7e…3730c`).

| Suite | Base (s403a tree) | This tree |
|---|---|---|
| `pytest tests/verify_s405a` | exit 0 · 2 passed, 9 xfailed | exit 0 · 6 passed, 5 xfailed |
| `pytest tests/verify_s405a --runxfail` | (s405a: 9 failed, 2 passed) | exit 1 · 5 failed (Q2a, Q3a, Q4a, Q4b, Q4c), 6 passed |
| `pytest tests/verify_s406a` | exit 0 · 8 xfailed | exit 0 · 5 passed, 3 xfailed |
| `pytest tests/verify_s406a --runxfail` | (s406a: 8 failed) | exit 1 · 3 failed (F3, F3 search-error arm, F5), 5 passed |
| `pytest tests/attack_s385a` | exit 0 · 6 passed | exit 0 · 6 passed |
| `pytest tests/attack_s401a` | exit 0 · 11 passed, 1 xfailed | exit 0 · 11 passed, 1 xfailed (the recorded LIMIT xfail) |
| `pytest tests/test_u34b_allocation.py` | exit 0 · 42 passed | exit 0 · 42 passed |
| `pytest tests/test_u34b_worker.py` | exit 0 · 16 passed | exit 0 · 16 passed |
| `pytest tests/test_u34b_step1.py` | exit 0 · 29 passed | exit 0 · 29 passed |
| `pytest tests/test_u34b_fix3_s407a.py` | (does not exist) | exit 0 · 14 passed |
| `python tests/test_s172_r1_drain_remedy.py` | exit 0 · 44/44 | exit 0 · 44/44 |
| `python tests/test_s172_mp1_drain_attribution.py` | exit 0 · 38/38, sentinel PASS | exit 0 · 38/38, sentinel PASS |
| `python tests/test_s172_phase4_coordinator.py` | exit 1 · 62/63 | exit 1 · 62/63 |

**Gate 22** (the only red, on both copies; not counted, its list not edited) fails with `AssertionError: unexpected changed .py files: {...}`:
- base: `{'tests/attack_s385a/test_attack_s385a.py', 'tests/attack_s401a/test_attack_s401a.py'}`;
- this tree: the same two plus `'tests/test_u34b_fix3_s407a.py'`.

New test files count as changed, as recorded. `tests/test_s172_admission_stall.py` was not run, as the brief directs.

Note: an earlier base attempt that used `git archive` (no history) gave red anchor gates (`AnchorUnavailable`) in the three script suites. That copy was discarded, and every base figure above comes from the history-carrying clone.

## Mutants

**This round's eight** (`EVIDENCE_s407a_mutants.py.txt`, harness copied from s403a's). The kill set is both verify suites, the s407a tests, `test_u34b_allocation.py`, `test_u34b_step1.py`, `attack_s385a` and `attack_s401a`. Unmutated baseline: 113 passed, 9 xfailed (green restored). Summary: `EVIDENCE_s407a_mutants_summary.json.txt`.

| Mutant (exact-text replacement) | Fix | Verdict | New failures (count; examples) |
|---|---|---|---|
| `M7_Q6a_snapshot_drops_failures` (snapshot key removed) | Q6a | KILLED | 3; `test_q6a_retried_failure_kept_on_disk…`, own Q6a, Q6b |
| `M7_Q6b_gate_does_not_hand_over` (hand-off line removed) | Q6b | KILLED | 2; `test_q6b_raised_trial_keeps_retried_failure`, own Q6b |
| `M7_F4_no_final_record` (final submit replaced by a raise) | F4 | KILLED | 11; `test_q9_4_record_agrees_with_close_report`, own F4 ×4, F2a ×3, F2b, Q3b, Q6a |
| `M7_Q3b_publish_whatever_the_state` (`won = True`) | Q3b | KILLED | 2; verify Q3b, own Q3b |
| `M7_F2a_old_partial_unwind` (`begin_close` + `join_close` restored) | F2a | KILLED | 5; `test_q9_2a…`, own F2a ×3, own Q3b |
| `M7_F2b_start_failed_ignored` (`if False:`) | F2b | KILLED | 2; `test_q9_2b…`, own F2b |
| `M7_Q2c_count_at_cutoff_ignored` (`n_cut = self.expected`) | Q2c | KILLED | 5; both verify Q2c, own Q2c ×2, `test_s398a_x2_distinct_workers_proceed_and_reason` |
| `M7_Q2b_name_claims_bound_again` (old name restored) | Q2b | KILLED | 2; verify Q2b, `test_n4_bound_per_card_ack_timeout` |

**The s403a script, unchanged** (`EVIDENCE_s403a_mutants.py.txt`), rerun on this tree: **20 of 21 killed, MX4a surviving**, as before. Baseline: 104 passed, 1 xfailed. Summary: `EVIDENCE_s407a_s403a_mutants_rerun_summary.json.txt`.

## Stated limits carried over
- **Unchanged from earlier rounds:** L1, L2, the F1 instant, and the three worker-log-only cases of a retried kernel failure (worker replaced, study ends, ack ignored or the connection drops after the send). Q6b, the raised trial, is **no longer** one of them.
- **New, stated here:**
  - A failure entry, or a cancel trigger, that arrives after the last record write and before a SIGKILL or crash of Step 1 is in memory only. For a failure entry, the worker log still has it.
  - A cancel trigger appended after the final snapshot is not written into the final version (§3).
- **The row's items** (Q2a, Q3a, Q4a, Q4b, Q4c, F3 both arms, F5) are unchanged and still strict xfail.

## Files (sha256 in `SHA256SUMS_s407a`)
`package_s407a.diff` (`git diff --cached --binary 5250961` after `git add -A`; the diff file itself is not in it) · this file · `EVIDENCE_s407a_mutants.py.txt` · `EVIDENCE_s407a_mutants_summary.json.txt` · `EVIDENCE_s407a_s403a_mutants_rerun_summary.json.txt` · the changed source and test files.

## For the owner
1. **Q3b changes what `open()` does on a cancel during open.** It now **refuses** (raises `AllocationError`, fully unwound) instead of returning a CLOSING allocation with no listener. v6 4.4's row for that case does not say which; I chose the refusal so that Step 1 never gets an allocation without a listener. Please confirm, or rule otherwise.
2. **F4 moves the in-memory `CLOSED` state into the reaper.** It is set when the final record version is taken, so the file can say CLOSED before the close report. `close()` still restores the handler and stops the writer afterwards. In the record, CLOSED therefore means "the reap is done", not "the handler is restored".
3. **Q2b is a rename, not a bound.** `admission_bound_s()` is now `admission_end_if_sent_by_cutoff_s()`, and its text and the design note say no number in seconds bounds the admission phase (the pass deferral is counted in passes). If you want a true time bound instead, that needs a change to which acks are accepted, which this round was not allowed to make.
4. **Three verify tests had expectations that conflicted with a sound fix** (Q2b, Q3b, F2a probe). The changes and reasons are listed under Tests. No assertion was weakened; two were added.
5. **For the "before U-34 is switched on" row**, nothing new beyond the brief's list: Q2a, Q3a, Q4a, Q4b, Q4c, F3 (both arms) and F5. All are still strict xfail, and none turned green.
