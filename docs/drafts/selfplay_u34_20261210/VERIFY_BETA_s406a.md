# VERIFY_BETA_s406a: Beta's X-U34B-CODE R1 Q6 and Q9 findings, checked on the U-34 staging tree

Agent s406a (Kamrui, CPU only), 2026-12-16. Verification only: no production file changed, no fix written. The only files added are `tests/verify_s406a/test_verify_s406a.py` and this report. Nothing was committed or pushed, no pipeline was started, and no GPU, rig or worker fleet was used.

## Prior record

### Searches run
The lead's searches (VM101 main `5250961`, 2026-12-16, quoted in the brief), scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`:
```
grep -rlE 'U-34|U34B' <scope>
grep -rlE 'boundary_ack|dropped_after_accept|prior_kernel_action_failure|TrialBoundaryGate' <scope>
```
s406a's own searches, run on this staging tree (`5250961` + `package_s403a.diff`), same scope:
```
grep -rlE 'U-34|U34B' <scope>                                     # 16 files
grep -rlE 'prior_kernel_action_failure|kernel_action_failures|_pending|unpromoted_at_close|start_failed|reap_by_token|_sweep_one' <scope>
grep -rlE 'X-U34B-CODE' <scope>                                   # none
grep -nE  'prior_kernel_action_failure|kernel_action_failures|unpromoted_at_close|start_failed|reap_by_token|_sweep_one' \
     docs/exchange/to_beta/X-U34B-DESIGN_R3_ALPHA_REPLY_persistent_workers.md \
     docs/exchange/from_beta/X-U34B-DESIGN_R2_BETA_REVIEW.md docs/TODO_CONSOLIDATED.md docs/LEADS.md   # none
```
Every hit of the second search matched only the generic `_pending`, not any item checked here. I also read `READY_s403a.md` §6 (L3, lines 70-90), `ATTACK_s401a.md` §10 row L3 (`~/u34_inputs/fix2/ATTACK_s401a.md:302`) and `DESIGN_NOTE_U34B_v6.md` (4.1 at 609-613; 4.2 Q2c at 729-738; 4.4 at 862-868; the records table at 896-905; A21, A25 at 1187-1190).

### Documents that already decide or record the subject
- The rows and limits the brief lists: B37, B148, L1, L2, the F1 instant, the three worker-log-only cases of a retried kernel failure (`READY_s403a.md:87-90`), Gate 22, G-SCOPE red on main, `test_a25` red under load, and the owner's reading of 2026-12-16 1:28 PM. They are statuses, not findings. None of them is reported below.
- The owner's L3 ruling ("fix or state", `ATTACK_s401a.md:302`; fixed in `READY_s403a.md` §6). Q6 tests that fix.
- Beta's review `~/u34_inputs/beta1/X-U34B-CODE_R1_BETA_REVIEW.md` §Q6 (127-134) and §Q9 (155-163). Its sha256 was checked against `SHA256SUMS_beta1`: OK.

### Label for each item
| Item | Label |
|---|---|
| Q6a, Q6b, Q9 F2a, F2b, F3 (both arms), F4, F5 | NEW (Beta's, not verified before this report) |
| Anything in the brief's ALREADY RECORDED list | ALREADY RECORDED, not reported |
| Changes a ruling | none |

### What was not searched
The rigs, the SER8 archives, the private repository, and project files that are not in the repository.

### Tree
`git checkout --detach 5250961`, then `git apply --index ~/u34_inputs/beta1/package_s403a.diff`. The applied files match the request's hashes: `miner/allocation.py` `97f80f7e…3730c`, `miner/range_miner_coordinator.py` `91695857…7d8d807`, `window_optimizer_integration_final.py` `aa0eb73b…9c87a`.

## Results

| Claim | Verdict | Test (`tests/verify_s406a/test_verify_s406a.py`) | Code that causes it | Reach | Consequence |
|---|---|---|---|---|---|
| **Q6a.** After a normal return, the retried kernel failure is written to the record version `TRIAL_RESULT` and then lost from disk. | **REAL** | `test_q6a_retried_failure_kept_on_disk_after_ingest_trial_and_close` (:142; fails at :176) | `allocation.py:1118-1134` puts `kernel_action_failures` only in the `extra` of that one version. Every later `queue_record` (`:967-977`) writes a fresh `_snapshot_locked` (`:947-965`, no trial result) to the same `RECORD_FILE` (`:79`). `os.replace` happens at `:230-231`. INGEST (`:1166`), PROMOTED/RESERVED (`:1013,:1000`) and CLOSING (`:1590`) each overwrite it. The close report (`:1661-1673`) carries no trial result. Step 1 keeps no version hash (`record_versions` is not read in `window_optimizer_integration_final.py`). | Normal run with the switch on, whenever a worker's `trial_complete` kernel action failed and the next boundary retried it. No injected fault is needed for the loss. | **A record is lost.** Measured: present on disk after TRIAL_RESULT; absent from `allocation_record.json` after INGEST and after another trial; absent from both JSON files after close. The fact is left only in writer memory and the worker log. This undoes the L3 fix's "written to disk" (`READY_s403a.md:79`). |
| **Q6b.** An exceptional exit after an accepted carrying ack never hands the failure to the allocation. Is this a fourth case? | **REAL**. Yes, a fourth case. | `test_q6b_raised_trial_keeps_retried_failure` (:188; fails at :215) | `range_miner_coordinator.py:10716-10718,10755` re-raises. The `finally` copies M7 to `self._alloc_trial_result` (`:10913`). The result at `:10938-10959` is never built, and `run_trial_miner` (`:12983-12992`) does not catch. Step 1 raises at `window_optimizer_integration_final.py:2417`, so `note_trial_result` at `:2542` is never reached. | Only under an exception out of `serve_trial` after the ack is accepted. The probe injected `ThresholdProvenanceError` (patched `validate_threshold_provenance`). | **A record is lost** and the study ends. Measured: ack `accepted`; the scratch M7 holds the failure; no result; `_last_result` is None; neither JSON file holds it after close. The case is outside `READY_s403a.md:87-90`: the ack was received and accepted, and the worker had already cleared it, so only the worker log keeps it. |
| **Q9 F2a.** A real refused `open(n_parallel=2)` leaves CLOSING, the handler changed, and the observer and writer alive. | **REAL** | `test_q9_2a_refused_open_unwinds_fully` (:270; fails at :282) | `allocation.py:796-809` starts the writer and observer and installs the handler. The `except` at `:847-850` calls only `begin_close` and `join_close`. Setting `CLOSED`, stopping the observer, joining the writer and restoring the handler happen only in `close()` (`:1556-1577`). Step 1 calls `open` outside any cleanup (`window_optimizer_integration_final.py:1377-1381`, reached from `:3334` and `:4267`). | Normal run with the switch on and `n_parallel>1` (a configuration mistake). By reading, every other open refusal (no `staging_dir`, held reservations, unresolved slot, a listener bind failure) takes the same `except`. Only `n_parallel` was measured. | **A resource leaks.** Measured in a real subprocess through Step 1: state `CLOSING`; record file `CLOSING`; SIGTERM handler still `Allocation._on_sigterm` (it was `SIG_DFL`); threads `alloc-cancel-observer` and `alloc-record-writer` alive 1.5 s later; the process **survived its own SIGTERM**. In Step 1's CLI the exception ends the process, so the leak matters to a caller that catches the error and goes on. |
| **Q9 F2b.** A spawn raising `OSError` gives `start_failed`, and the allocation admits the first trial. | **REAL** | `test_q9_2b_spawn_oserror_fails_the_open` (:296; fails at :328) | `allocation.py:1508-1517` records `start_failed`/`NEVER_STARTED` and returns the row. Step 1 ignores it (`window_optimizer_integration_final.py:1393-1396`). The first `begin_trial` checks only for a closing state (`allocation.py:1178-1185`). Design v6 4.4 (`:866`) wants `OPEN_FAILED`. | Only under a spawn fault. The probe injected `OSError(EMFILE)` from `subprocess.Popen`; ENOMEM or a missing interpreter would do the same. | **A trial fails.** Measured: `_u34_open_allocation` returned; state `OPEN`; `begin_trial()` returned seq 0. Not measured, by reading only: the trial then waits for a worker that does not exist until admission times out, and the study ends at the next `begin_trial` with a cause that does not name the spawn error. The arm "failed start after earlier successes" was not run. |
| **Q9 F3.** One live process clears two unresolved slots. | **REAL** | `test_q9_3_one_process_does_not_clear_two_slots` (:371; fails at :395) | `allocation.py:1410-1423`: for each unresolved start, `found` includes every earlier match of the same incarnation (`reaped`), with no slot match and no check that the start itself is resolved. Every local worker is incarnation 1 (`window_optimizer_integration_final.py:1372-1376,1390`). The match is by allocation and incarnation (`allocation.py:480-494,565-567`). | Only after a fault: an earlier allocation must have left two starts unresolved (start resolution past its deadline), and one worker with that token must be alive. | **A slot is wrongly cleared.** Measured with a real process holding the token: both starts `REAPED` from one pid, and `open()` on both slots succeeded. v6 [v6 Q2c] (iii) keeps the second slot refused. Possible effect: GPU contention with a late worker on that card. |
| **Q9 F3, search-error arm.** A search error yields a nonempty list. | **REAL** | `test_q9_3b_search_error_does_not_resolve` (:404; fails at :427) | `reap_by_token` returns `[{"search": "UNAVAILABLE: /proc not readable"}]` (`allocation.py:555-558`). `found += new` adds it unfiltered (`:1416-1418`), so `"REAPED" if found` (`:1420`) is true. | Only under a fault. The probe injected `os.listdir("/proc")` raising `PermissionError`. | **A slot is wrongly cleared.** Measured: the start is recorded `REAPED`, `found: 1`, and the open succeeded. v6 [v6 Q2c] (i) says even an empty search does not resolve a start. |
| **Q9 F4.** The allocation file ends CLOSING with a reserved tuple while the report says `unpromoted_at_close`. | **REAL** | `test_q9_4_record_agrees_with_close_report` (:440; fails at :462) | The CLOSING snapshot holds the boundary list (`allocation.py:962`). It is queued first (`:1590`), and the tuple is changed only at the end of the reap (`:1666-1670`, after the step-5 read at `:1649-1650`). No later record version is written. `close()` stops the writer (`:1567`) before setting `CLOSED` (`:1572-1573`), and `CLOSED` is never written to the file. | **Normal run.** The test holds step 5 until the CLOSING write lands. Without any injected delay, `/tmp/s406a/f4_reach.py` (reserve then close, no workers) gave **50 of 50** record files ending `reserved` with state `CLOSING`. | **Record disagreement** on every study whose last trial reserved a tuple. On disk, `allocation_record.json` reads state `CLOSING` and the tuple `reserved`, while `close_report.json` reads `unpromoted_at_close`. v6 A25 asks for it "in the record and the close report". |
| **Q9 F5.** The record writer keeps every finished job. | **REAL** (counts only) | `test_q9_5_writer_drops_finished_jobs` (:473; fails at :529) | `RecordWriter.submit` appends to `_pending` (`allocation.py:295-302`). `_run` (`:313-355`) never removes from it, and appends to `completed` on every write (`:349-353`). Only `record_versions` is capped (`:975-977`). | Normal run: every record write of every trial. | **A resource leaks** (memory). Exhaustion was not tested. Measured after 100 cycles: see the table below. |

F5 measured on `_Between` plus 100 cycles of reserve, result, ingest and `begin_trial`, with no injected fault:

| after cycle | `_pending` jobs (all done) | unflushed | `completed` | `record_versions` | boundary entries in `_pending` | canonical JSON bytes of `_pending` payloads |
|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 9 | 21 | 9,065 |
| 10 | 45 | 0 | 45 | 45 | 309 | 76,319 |
| 50 | 205 | 0 | 205 | 64 | 5,509 | 965,196 |
| 100 | 405 | 0 | 405 | 64 | 21,009 | 3,435,363 |

The tracemalloc heap freed by dropping the finished jobs from `_pending` and clearing `completed` at cycle 100 was **1,566,198 bytes**. Beta measured 401 jobs and 20,601 entries; my setup adds a few writes. The job count grows linearly with trials. The boundary entries and bytes grow quadratically, because each snapshot copies the whole boundary history.

## Test runs
Environment: `~/venvs/torch/bin/python` (3.10), `CUDA_VISIBLE_DEVICES=""`, `TMPDIR=/tmp/s406a/tmp`. Measurement JSON is in `/tmp/s406a/measure/`.

```
~/venvs/torch/bin/python -m pytest tests/verify_s406a/test_verify_s406a.py -p no:cacheprovider --basetemp=/tmp/s406a/bt7 -q
  exit 0 · 8 xfailed in 7.15s
~/venvs/torch/bin/python -m pytest tests/verify_s406a/test_verify_s406a.py -p no:cacheprovider --basetemp=/tmp/s406a/bt8 -q --runxfail --tb=line
  exit 1 · 8 failed in 6.96s; each fails at its claim assertion, after its preconditions passed:
  :176 Q6a · :215 Q6b · :282 F2a · :328 F2b · :395 F3 · :427 F3b · :462 F4 · :529 F5
~/venvs/torch/bin/python /tmp/s406a/f4_reach.py <tree> /tmp/s406a/f4 50
  exit 0 · {"reserved": 50, "unpromoted_at_close": 0, "other": 0}
```
One correction during the work: on an earlier run the F5 test xfailed for the wrong reason, a `TypeError` in my own measurement dump from mixed int and str keys. I fixed the keys and corrected some line numbers in the xfail reasons; the two runs above are the final ones. The tests import helpers from `tests/test_u34b_allocation.py` and `tests/test_u34b_step1.py` and do not change them.

## Files added (sha256)
```
924a52914ca2c745112022ee04769d5d66900406cb64b3c1854e769bf8e3c7c5  tests/verify_s406a/test_verify_s406a.py
ba45ae4462f9cbb457f627a9896c7b62f8d329c827a8bd0f46556540bca58326  /tmp/s406a/f4_reach.py   (ad-hoc, outside the tree)
```
This report itself is the second file added to the tree. Its hash is not written inside itself.

## Count
REAL 8 (Q6a, Q6b, F2a, F2b, F3, F3 search-error arm, F4, F5) · NOT REPRODUCED 0 · NEEDS LIVE WORKER 0.
