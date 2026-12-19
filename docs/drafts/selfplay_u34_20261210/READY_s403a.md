# READY s403a: U-34 option (b), fix round 2 of 2 (build agent, CPU only)

## Prior record

### Searches run
- Lead, VM101, 2026-12-16 (from the brief): `grep -n -i kernel_action_failed` in the s398a tree (hits `miner/allocation.py:76`, `:1975-1976`;
  `miner/range_miner_worker.py:1772`, `:3165-3172`, `:3219-3239`; none in `miner/range_miner_coordinator.py`);
  `grep -rln 'kernel_action_failed|trial_complete'` over the master list, LEADS, BACKLOG, `docs/exchange` (master list; X-U34B-DESIGN R1 to R3);
  `READY_s398a.md:30`, `:91`; `ATTACK_s401a.md` sections 5, 7, 9, 10.
- This session (worktree at `c55b5bd` + s398a):
  `grep -rlnE 'dropped_after_accept|prior_kernel_action_failure|kernel_action_failures' docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`: no hit.
  `grep -nE 'U-34|s401a|s403a' docs/TODO_CONSOLIDATED.md`: rows B37, B41, B104, B148 (U-34 open; option (b) chosen). No row names s401a or s403a.
  `grep -rln test_a25_close_routes docs/`: no record of the a25 load race (section 9).

### Documents found
- `docs/TODO_CONSOLIDATED.md` row B37 (U-34, option (b) chosen, OPEN), B148 (recovery from study-ending causes).
- `ATTACK_s401a.md` section 10 (owner list F1-F5, L1-L3, N1, N2); `READY_s398a.md`; owner ruling 2026-12-16 12:18 (verbatim in the brief).

### Labels
- F1, F2, F3, F5, N1, N2, L3 fixes: NEW (ordered by the owner ruling 2026-12-16 12:18).
- F4 (Gate 22 with attack tests staged): ALREADY RECORDED (known untracked-file effect, fact file section 7; owner 2026-12-14 20:21). Status.
- G-SCOPE red on main (`validate_skip_delivery`): ALREADY RECORDED. Status.
- L1, L2: ALREADY RECORDED (`ATTACK_s401a.md` items 1, 7), stated as limits per the ruling.
- `test_a25_close_routes_one_reaper_and_restores_sigterm` red under load (section 9): NEW, for the owner (pre-existing, s365a test).
- CHANGES A RULING: none.

### Not searched
The host, SER8 archives, the private repository, project files not in the repository.

## 0. Inputs and tree
- All 9 inputs in `~/u34_inputs/fix2/` matched the brief's sha256 list before any work.
- Tree: `git checkout --detach c55b5bd`, `git apply --index package_s398a.diff` (one whitespace warning, line 1660, as in s398a). No branch made.
- `tests/attack_s401a/test_attack_s401a.py` is taken into the package unchanged (sha256 `51623ec5…`, equal to the input).
- `miner/range_miner_coordinator.py` is **not changed** by s403a (the package's coordinator lines equal s398a's). SR-1: no definition changed, so no historical `DECLARED_CHANGED` set is touched.

## 1. F1: the close report after the second landing
- `miner/allocation.py:394-414` (`_settle_close_report`): when the second landing was written `landed_by_deadline`, the writer reads the late flag again under the lock (`:405-406`). If it is now set, it lands a third time as `written_after_deadline` with `deadline_mono`, `unavailable_returned_mono` (the reaper's return time) and `completed_mono` = the first landing's completion time (`done`), plus `completed_wall`.
- s401a `test_5b_…_FINDING` passes (it failed on s398a). Mutant MF1 (re-read removed) turns it red.
- **Stated limit (F1 instant).** The reaper sets the flag at `allocation.py:1688-1690`, after `job.done.wait(left())` (`:1674`) times out. `job.done` is set at `:355`, after the re-read. If the re-read runs (flag still unset) and the reaper's wait then times out before `job.done.set()`, the reaper returns UNAVAILABLE and the file reads `landed_by_deadline`. The window is the few bytecodes between the re-read at `:406` and `job.done.set()` at `:355` (no I/O in between: it holds only the `completed` list append). Not measured.

## 2. F2: an accepted connection that drops
- `miner/allocation.py:1954-1976` (`note_drop`): an `accepted` connection that drops becomes `dropped_after_accept` (detail `dropped after boundary_ack accepted (<cause>)`), with process facts. It is recorded in M7 (`_m7`) and `lost_in_stage` (`_lost`).
- It leaves `confirmed_workers()` (the outcome is no longer `accepted`) and `qualified()` / `qualified_workers()` (`:2113`, outcome listed with `dropped` and `send_failed`). It also leaves `is_confirmed` / `dispatch_allowed`.
- "Until that worker's next connection is accepted": the next connection is a new `_ConnBoundary`. It counts under the existing rules: qualified at its REGISTER stamp (design row G2), confirmed at its accepted ack. I did not make a re-registered worker wait for acceptance before it counts as qualified, because that would change G2 for every worker.
- A cutoff failure now names the drop (row 3/4 reason lists `lost_in_stage`).
- s401a `test_5a_…_FINDING` passes. New: `tests/test_u34b_allocation.py::test_s403a_f2_accepted_drop_leaves_counts_until_next_accept`, `::test_s403a_f2_cutoff_failure_names_the_accepted_drop`. Mutants MF2a (drop ignores accepted) and MF2b (qualified keeps it) turn them red.
- **Changed test (s398a's own):** `test_s398a_x2_distinct_workers_proceed_and_reason` asserted `len(confirmed_conns()) == 2` **after** `note_drop("c0")`. That pinned exactly the F2 behaviour. It now asserts `confirmed_conns() == ["c0b"]`. To keep its X2 power, an arm was added: one worker on two **live** accepted connections counts once (`confirmed_workers() == {"h:gpu0"}`, 2 connections, `decide` waits). Under MF2a this test goes red, as it should.
- Mid-stage: `note_drop` on an accepted connection during a running stage now adds an M7 row and a `lost_in_stage` entry. `decide` does not use `qualified` while the stage is assigned; the next stage resets `lost_in_stage` (`arm_stage`). End-of-trial closes do not call `note_drop` (`range_miner_coordinator.py:10910-10913` discards sockets only), so they add nothing.

## 3. F3: the coordinator half of X1
- `test_7_x1_coordinator_feeds_each_connection_only_its_own_stamps_HELD` is in the package (file taken unchanged).
- MX1a: KILLED by `test_7` (new failures `test_7_…`; also `test_a25_…`, the load race of section 9).
- MX1b: KILLED by `test_7` only.

## 4. F5: `test_a12` with two copies at once
Two causes, both in the test (s365a's), both fixed in `tests/test_u34b_step1.py`:
- `:59-78`: one dummy worker file per spawn (`fakeroot<N>/miner/range_miner_worker.py`, opened `"x"`), as ordered.
- `:60-64` (`_AIDSFX`): allocation tokens unique per run (`_AIDSFX`, pid + random). The next-open sweep scans every process on the box. With fixed tokens (`aid_orphan`, `aid_late`, …), one copy's sweep reaped the **other** copy's dummies. In my first 8-lane mutant run the dummy-file fix alone was not enough: `test_a12_sweep_…` and `test_a12_empty_sweep_…` were red in 5 lanes including the baseline. With both fixes the 8-lane baseline is clean (section 8).
- **5 rounds of two clean copies at once** (`EVIDENCE_s403a_f5_pairs.txt`; copies by `EVIDENCE_s403a_mkcopy.sh.txt`):
  - Package test file: 10/10 runs `29 passed`, rc 0.
  - s398a test file, same harness: 5 of 10 runs red (`test_a12_sweep_…` 4, `test_a12_empty_sweep_…` 1).

## 5. N1, N2
- N2: `test_2a` and `test_4a` are in the package (the attack file). MX4e is KILLED by both.
- N1, `tests/test_u34b_allocation.py:121-142` (arm 1 of `test_g1_ack_deferral_bounded`):
  - asserts c1's outcome is still `awaiting` after the first pass past its deadline;
  - asserts `d.observed_mono == 1000 + 190` (the cause time is its deadline).
- Power check: mutant MN1 (any connection's later stamp expires every window, the s385a X1 rule) turns `test_g1_ack_deferral_bounded` red, along with s401a's `test_1a`, `test_1b`.

## 6. L3: a retried kernel failure reaches the trial record
How the fact travels:
1. **Worker**, `miner/range_miner_worker.py:3200-3208`: on `KernelActionFailed` at `trial_complete`, it keeps `_pending_kernel_failure = {frame, worker_id, incarnation, boundary_seq, run_id, why (the worker's reason), failed_wall}`. The retry at the next `trial_boundary` stays as built.
2. `:3232-3246`: the next `boundary_ack` carries it as `prior_kernel_action_failure`, whatever that ack's outcome (`applied`, `repeat`, `refused`, or the retry's own `kernel_action_failed`). It is cleared after a successful send; a send that raises keeps it.
3. **Protocol**, `miner/range_miner_protocol.py:269-273`: the new field on `BoundaryAckMessage`, default `{}` (all fields keep defaults).
4. **Gate**, `miner/allocation.py:1996` and `:2011-2034` (`_note_prior_kernel_failure`), on any ack that passes the envelope check (before the late check):
   - the record `{worker_id, incarnation, frame, failed_worker_id, failed_incarnation, failed_boundary_seq, failed_run_id, why, failed_wall, retried_by_run_id, retry_ack_outcome, retry_ack_arrival_mono}` goes on the connection;
   - into `TrialBoundaryGate.kernel_action_failures`;
   - into every later M7 row of that connection (`:2222`, field `prior_kernel_action_failure`).
5. **The record chosen: the coordinator's trial result, `result["allocation"]["m7"]`.** The coordinator copies M7 at `range_miner_coordinator.py:10913` and returns it at `:10958`; both lines are unchanged.
6. **Written to disk:** Step 1 hands every result to `Allocation.note_trial_result` (`window_optimizer_integration_final.py:2500`). `allocation.py:1114-1134` now writes `trial_result.kernel_action_failures` (distinct entries from M7, `_kernel_failures_from_m7`, `:427-436`) into the allocation record version `TRIAL_RESULT`, which is read back.

Tests:
- Worker: `tests/test_u34b_worker.py::test_s403a_l3_prior_failure_on_ack_when_retry_succeeds` (real socket; also checks a later `repeat` ack carries nothing) and `::…_when_retry_fails`.
- Gate and record: `tests/test_u34b_allocation.py::test_s403a_l3_retried_failure_in_trial_record_when_retry_succeeds` (accepted ack → gate list, M7 row, allocation record file on disk, one entry despite repeated rows), `::…_recorded_when_retry_fails`, `::test_s403a_l3_no_failure_no_entry`.
- Mutants, all KILLED: ML3a (worker does not carry), ML3b (gate drops it), ML3c (record drops it), ML3d (M7 row drops it), ML3e (worker never clears it).

**Where the fact is left when it does not reach the record (stated):**
- The study ends after the failing `trial_complete`, so no boundary follows: the fact stays in the worker's memory and its own log (`boundary_log` and the `KERNEL_ACTION_FAILED` session event, `range_miner_worker.py:3164-3175`). The allocation's close report holds each worker's log sha256 (`allocation.py:1657`). No trial runs after it, so there is no hit-rate effect.
- The worker process is replaced before the next boundary: same as above (log only).
- The carrying ack is `ignored` by the gate (no awaiting window, envelope mismatch), or the connection drops after the worker's send but before the coordinator dequeues it: the worker has already cleared it; log only.
- A caller other than Step 1 that does not call `note_trial_result`: in the returned `allocation.m7` only.

## 7. X1, X2, X4, X5 unchanged
- X1: `note_frame` and `note_drain_pass` are not edited; MX1a-e are all KILLED; s401a `test_1a`-`1d` pass and `1e` stays xfail (L1).
- X2: distinct-worker counting is not edited; the extra arm in section 2 keeps it tested.
- X4: the worker's verdict, prepare/run, stop and budget paths are not edited (L3 only adds a record and an ack field); MX4b-g are KILLED.
- X5: not touched.

## 8. Runs (command, exit code, counts)
`CUDA_VISIBLE_DEVICES=""`; TMPDIR and `--basetemp` under `/tmp/s403a`. Logs are in `/tmp/s403a/logs/`.

**Pytest, final tree**, in a clean clone with the package applied by `git apply --index` (`/tmp/s403a/g22`), five lanes at once:
`python -m pytest -q -p no:cacheprovider -rfE <suite> --basetemp=…`

| Suite | rc | Result | log sha256 (16) |
|---|---|---|---|
| `tests/attack_s385a` | 0 | 6 passed | `a38af0a75e058734` |
| `tests/attack_s401a` | 0 | 11 passed, 1 xfailed (`test_1e`, L1) | `ee994d8c7a7e68a5` |
| `tests/test_u34b_allocation.py` | 0 | 42 passed (s398a 37, plus 5 new) | `5400f8d60cb09139` |
| `tests/test_u34b_worker.py` | 0 | 16 passed (s398a 14, plus 2 new) | `65e6ddcc28d99f50` |
| `tests/test_u34b_step1.py` | 0 | 29 passed | `a89038d509e29462` |

**SR-1, script form** (`python tests/<suite>.py`, a clean clone each, six at once):

| Suite | base `c55b5bd` | package |
|---|---|---|
| `test_s172_r1_drain_remedy` | rc 0, 44/44 | rc 0, 44/44 |
| `test_s172_mp1_drain_attribution` | rc 0, 38/38 | rc 0, 38/38 |
| `test_s172_phase4_coordinator` | rc 0, 63/63 | rc 1, 62/63: Gate 22 (see below) |

- Package overlay with new files untracked: phase-4 rc 0, 63/63. `git status --porcelain` shows the new folders `tests/attack_s385a/` and `tests/attack_s401a/` as one line each, not as `.py` files.
- Package applied with `--index` (as it lands): `FAIL Gate 22: coexistence (use_range_miner, PWC/ZMQ): unexpected changed .py files: {'tests/attack_s385a/test_attack_s385a.py', 'tests/attack_s401a/test_attack_s401a.py'}`. This is the known untracked-file effect: not counted, list not edited. Every other gate is green.
- Log sha256:

  | Log | sha256 |
  |---|---|
  | base r1 | `6c00af22…` |
  | base mp1 | `27ac48cb…` |
  | base phase-4 | `e8866f2e…` |
  | package r1 | `a306f9ff…` |
  | package mp1 | `f717e70a…` |
  | package phase-4 (overlay) | `bc914d4f…` |
  | package phase-4 (`--index`) | `a3885ccf…` |

**Mutants:**
- Command: `python EVIDENCE_s403a_mutants.py.txt <tree> /tmp/s403a/mut`, rc 0, 8 at a time.
- The 12 mutants are s401a's, text unchanged, plus 9 for s403a. The kill set is s401a's plus `tests/test_u34b_step1.py`.
- Summary: `EVIDENCE_s403a_mutants_summary.json.txt`; stdout log sha256 `3376e69d…`.
- BASELINE: 104 passed, 1 xfailed.

| Mutant | Verdict | New failures |
|---|---|---|
| MX1a | KILLED | `test_7` (+ `test_a25`, section 9) |
| MX1b | KILLED | `test_7` |
| MX1c | KILLED | `test_1d`, `test_s398a_x1_…` (+ `test_a25`) |
| MX1d | KILLED | `test_1c`, `test_g1` |
| MX1e | KILLED | `test_x1b_…`, `test_1e` |
| MX4a | **SURVIVED** | (L2, allowed) |
| MX4b | KILLED | `test_2a`, `test_4a`, `test_s398a_x4_…`, both L3 worker tests |
| MX4c | KILLED | `test_s398a_x4_…` |
| MX4d | KILLED | `test_2a`, `test_s398a_x4_…`, L3 worker (retry fails) |
| MX4e | KILLED | `test_2a`, `test_4a` |
| MX4f | KILLED | `test_4a`, A6-TC3 arms, A23, seam |
| MX4g | KILLED | `test_4a`, `test_s398a_x4_…` |
| MF1 | KILLED | `test_5b` |
| MF2a | KILLED | `test_5a`, `test_s398a_x2_…`, both F2 tests |
| MF2b | KILLED | both F2 tests |
| ML3a | KILLED | both L3 worker tests |
| ML3b | KILLED | both L3 gate tests |
| ML3c | KILLED | L3 record test |
| ML3d | KILLED | both L3 gate tests |
| ML3e | KILLED | L3 worker (retry succeeds) |
| MN1 | KILLED | `test_g1`, `test_1a`, `test_1b` |

## 9. Load-only red found this round (pre-existing; for the owner)
- In the 8-lane mutant run, `tests/test_u34b_allocation.py::test_a25_close_routes_one_reaper_and_restores_sigterm` (s365a's test) failed in 2 of 22 lanes (MX1a, MX1c). Neither mutant touches the close path. Message: `assert ['OPEN_FAILED: x'] == ['OPEN_FAILED..., 'cancelled']`. The second `begin_close` trigger is missing from the report.
- Stress, 24 concurrent loops, 96 runs each:
  - s398a tree: 23 red;
  - s403a tree: 20 red;
  - same message on both.
- So it predates s403a.
- Probable mechanism (not proven): with no workers, the reaper finishes and copies `triggers` before the test's second `begin_close` runs. The test assumes the second call lands while the reaper is still running.
- Not fixed here: it is outside the ruling's list. Recommendation: test-only, hold the reaper (a blocking store, as in `_BlockingStore`) until both triggers are in.

## 10. Stated limits
- **L1:** an `empty` drain can expire an ack stamped within about 0.05 ms (s401a measured p99 ≤ 0.042 ms stamp-to-put) of its deadline. `test_1e` stays xfail (strict).
- **L2:** MX4a survives: the prepared-folder hand-off (`_kernel_action_run` uses the folder `_kernel_action_prepare` made) is untested. Under the mutant, a second folder is made after the budget reset; that matters only if that second `makedirs` fails right after the first succeeded.
- **F1 instant:** section 1.
- **L3 residuals:** section 6 (where the fact is left).
- **F2 reading:** a re-registered worker counts as qualified at its new REGISTER, not only once accepted (section 2).

## 11. Owner list (one list)
1. `test_a25_…` load race (section 9): pre-existing; fix test-only in a later round, or accept.
2. F4 / Gate 22: the two attack test files land staged and red Gate 22 (status, list not edited). Choose: allow-list lines, or land the attack tests separately.
3. Limits to accept: L1, L2, the F1 instant, the L3 residuals, the F2 reading (section 10).
4. G-SCOPE red on main (`validate_skip_delivery`): status, unchanged; `tests/test_s172_admission_stall.py` was not run in this round (not in the brief's list).

## 12. Files
- `docs/drafts/selfplay_u34_20261210/`: `package_s403a.diff`, `READY_s403a.md`, `SHA256SUMS_s403a`, `EVIDENCE_s403a_mutants.py.txt`, `EVIDENCE_s403a_mutants_summary.json.txt`, `EVIDENCE_s403a_f5_pairs.txt`, `EVIDENCE_s403a_mkcopy.sh.txt`.
- Code: `miner/allocation.py`, `miner/range_miner_protocol.py`, `miner/range_miner_worker.py`.
- Tests: `tests/test_u34b_allocation.py`, `tests/test_u34b_worker.py`, `tests/test_u34b_step1.py`, `tests/attack_s401a/test_attack_s401a.py` (new, unchanged input).
- Nothing committed, pushed or launched. No GPU, no rig.

READY
