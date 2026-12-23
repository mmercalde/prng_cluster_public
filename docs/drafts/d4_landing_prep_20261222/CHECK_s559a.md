# CHECK s559a: the five last changes in the B166 (d4) landing package (s557a)

Team Alpha check agent s559a, box `kamrui`, CPU only. I wrote none of the package. No commit, push, branch,
pipeline run, GPU, rig, ssh or network. No real dataset, pointer, draw file, ledger or receipt opened. Every run used
synthetic fixtures. Nothing here measures hit rate.

## Prior record

**Searches run** (worktree at BASE `ffdec6d` + `package_d4_land.diff`). Terms:
`s559a|s557a|GAP-3|RecursionError|start time not recorded|d4_last_changes`, case-insensitive.
- `grep -c -i -E` over `docs/PROJECT_FILE_CATALOG.md` (0), `docs/TODO_CONSOLIDATED.md` (3: `:441`, `:442`, `:460`,
  all other rows: s440a's GAP-3, a `RecursionError` list in another row, U0-label's GAP-3; none about B166),
  `docs/BACKLOG.md` (0), `docs/LEADS.md` (0).
- `grep -l -i -E` over `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
  `docs/*_AUDIT.md`: no hit.
- `grep -rl -i -E` over `docs/exchange/`: 5 hits, all X-U0-LABEL, X-F2-POINTER-READ or X-U5A files (other items).
- Row B166: `docs/TODO_CONSOLIDATED.md:426`.

**Documents that decide, authorise, schedule or record the subject:** row B166 (`TODO_CONSOLIDATED.md:426`);
`RULING_1340.txt` part B items 8-11; `RULING_1524.txt` item 1 (this check); `READY_s550a.md`; `ATTACK_s552b.md`
(GAP-1..3, NIT-1..2, "For the owner" 1-6); `READY_D4.md` (s557a).

| Item | Label |
|---|---|
| GAP-1, GAP-3, NIT-1 fixes; GAP-2 test; NIT-2 docstrings | ALREADY RECORDED (ATTACK_s552b; ruled RULING_1524 item 1). This check of them is NEW |
| s418a sweep case changed (READY_D4 "Stopped on" 1) | ALREADY RECORDED (READY_D4). My verdict on it is NEW |
| Check-then-write window from the new guard to the pair's first `mkdir` | ALREADY RECORDED (READY_D4 "Stated limits"). My measurement test of it is NEW |
| G3-d: no shipped test pins the GAP-3 guard after the function's own reads | NEW (GAP, test only) |
| N1-c: no shipped test covers a null start time with a dead pid | NEW (NIT, test only) |
| String start time named "another process" | NEW (NIT, outside the ruled NIT-1; not a change of this package) |

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository, `logs/`.

## Verdicts, one per change

| Change | Verdict | Where | Shown by |
|---|---|---|---|
| GAP-1 | **HOLDS** | `utils/checkpoint_folder_lock.py:435-438` | below, §1 |
| GAP-3 | **HOLDS**, with one test **GAP** (G3-d) | `window_optimizer_bayesian.py:1285-1288` | §2 |
| NIT-1 | **HOLDS**, with one test **NIT** (N1-c) | `utils/checkpoint_folder_lock.py:362-364` | §3 |
| GAP-2's test | **HOLDS** (landed as s552b wrote it) | `tests/test_d4_attack_s552b.py:185` | §4 |
| NIT-2 | **HOLDS** | three docstrings | §5 |
| s418a sweep case | **HOLDS**; one case lost coverage, now covered by my test | `tests/attack_s418a/test_s418a_p1_runs.py:82`, `:119-121` | §6 |
| Discovery-boundary registration | **HOLDS** | `tests/test_discovery_boundary.py:1960-1977` | §7 |
| s552b's tests moved to `tests/` | **HOLDS** | 3 new files | §8 |

No BREAK.

## 0. The package and the hunks

- First command `git rev-parse HEAD`: `ffdec6d21a755b3bac158caca93aa2f76d173315` = BASE_SHA. `sha256sum -c SHA256SUMS_lead`:
  all OK.
- `git apply --check` then `git apply` of `package_d4_land.diff` on BASE: clean. Working tree = exactly the 32 listed
  paths (diff of `git diff --name-only` + untracked against `landing_paths.txt` lines 3-34: empty).
- Second tree `~/s559a_scratch/v2`: BASE + `package_s550a.diff` + `last_changes_only.diff`. `cmp` on all 32 paths: equal.
- `git diff --check`: clean.

Every hunk of `last_changes_only.diff` (10 paths, 14 hunks) maps to one item:

| Hunk | Item |
|---|---|
| `tests/attack_s411a/test_s411a_lock_unit.py @@ -265` | NIT-2 |
| `tests/attack_s418a/test_s418a_p1_runs.py @@ -72` (comment + case row) | s418a sweep case |
| `tests/attack_s418a/test_s418a_p1_runs.py @@ -116` (pair assertion unconditional) | s418a sweep case |
| `tests/s552b_driver.py` (new) | s552b's tests moved |
| `tests/test_d4_attack_s552b.py` (new) | s552b's tests moved; inside it GAP-3's test flipped and GAP-2's test |
| `tests/test_d4_attack_s552b_q7.py` (new) | s552b's tests moved; inside it the GAP-1 and NIT-1 xfails become tests |
| `tests/test_discovery_boundary.py @@ -1957` | discovery-boundary registration |
| `tests/test_step1_b123_d4_s409a_lock.py @@ -6` | NIT-2 |
| `tests/test_step1_b123_s370a_round.py @@ -170` | NIT-2 |
| `utils/checkpoint_folder_lock.py @@ -359` | NIT-1 |
| `utils/checkpoint_folder_lock.py @@ -429` | GAP-1 |
| `window_optimizer_bayesian.py @@ -1282` | GAP-3 |

No hunk fits none of them. The three new files differ from s552b's originals (`diff` against `tests_s552b/`) only in:
the repo path (`REPO`, the tracer path), two docstring path mentions, the two xfail marks removed with the asserts
added (GAP-1, NIT-1), and the GAP-3 test renamed and flipped. GAP-2's test is byte-for-byte s552b's.

## 1. GAP-1 (catch `RecursionError` on the re-take reread; storage refusal)

- Red without the hunk (mutant G1-a, only that branch removed):
  `E RecursionError: maximum recursion depth exceeded while decoding a JSON array from a unicode string`, `1 failed in 0.19s`.
  Green with it: `tests/test_d4_attack_s552b_q7.py` `11 passed in 0.24s`.
- Other exceptions on the same path. `_read_holder_record` (`:317-322`) does a 64 KB `pread`, a UTF-8 decode, a
  `json.loads` and a dict check. Its raises are `OSError`, `UnicodeDecodeError`, `ValueError` (incl. JSONDecodeError,
  the int-digit limit, "not a JSON object") and `RecursionError`. All four are now caught. `MemoryError` cannot come
  from 64 KB. My test `test_gap1_other_shapes_on_the_reread_are_named_storage_refusals` (8 shapes: deep list, deep
  list inside an object, 5000-deep closed object, over 64 KB truncated, 5000-digit int, `1e400`, `NaN`, NUL bytes):
  each gives `REFUSED B148_CAUSE=checkpoint_lock_storage_error`, ends with `STOP_SENTENCE`, and the lock is still held.
- Cause token and sentence: the refusal is built by `storage()` (`:403-409`), which keeps the token and ends with
  `STOP_SENTENCE`; my `test_gap1_refusal_ends_with_the_ruled_sentence` pins it for this branch (the shipped test checks
  the token and "RecursionError", not the ending).
- Nothing more than ruled: one `except` branch. `from None` as the other branches.

## 2. GAP-3 (guard before the settings-pair loop)

- Red without the hunk (G3-a): the shipped test stops at the old place:
  `AssertionError: ['[B123-D4-LOCK] coverage record (prng_analysis.db): REFUSED B148_CAUSE=checkpoint_folder_lock_lost ...']`,
  `1 failed in 2.53s`; the s418a `published-trial settings file` case also `1 failed`. Green: `16 passed in 36.60s`
  and `18 passed in 55.97s`.
- The guard is `stop_unless_held` (os._exit), so the caller's `except Exception` (WOIF `_b123_record_published_trials`)
  cannot swallow it. Its refusal text comes from `lost()`, which keeps the token and `STOP_SENTENCE`.
- `guard_run_write` checks `_RUN_FOLDER`, the WOIF check checks `_d4_lock_dir`. The shipped test proves the new guard is
  live on the real run path: with the loss inside the snapshot the run stops at it.
- Loss between the new guard and the first write (`:1288` to `:1290`): my MEASUREMENT test
  `test_gap3_measured_loss_after_the_second_check_alone_lets_the_pair_land`: the pair (2 files) lands, the coverage
  check stops the run, nothing else changes. This is the stated check-then-write window (READY_D4). Status, not a finding.
- Mutants (my tool, a copy of the tree):

| Mutant | Shipped tests | My `test_s559a_gap3_runs.py` |
|---|---|---|
| G3-a call removed | KILLED (attack `:153`, s418a case) | KILLED |
| G3-b guard after the pair | KILLED (both) | KILLED |
| G3-c guard only between the two files | KILLED (both) | KILLED |
| G3-d guard at the top of `write_published_trials_record` | **SURVIVED (both)** | KILLED |

- **GAP (test only):** G3-d moves the guard before the function's own reads (`_b123_row_groups`,
  `read_row_run_bindings`, the trial and lookup work, `:1177-1284`). The shipped test puts the loss in the caller's
  snapshot read, which is before both places, so it cannot tell them apart. The landed code is right (guard right
  before the loop). My test `test_gap3_loss_inside_the_functions_own_reads_stops_at_the_pair_check` (loss inside
  `read_row_run_bindings` when called from `write_published_trials_record`) kills G3-d and passes on the package.

## 3. NIT-1 (null start time, live pid: no claim)

- Red without the hunk (N1-a): `AssertionError: holder record {... "process_start_ticks": null} (pid 1864968 is now
  another process: the record is from an earlier holder; ...)`, `1 failed in 0.16s`. Green: `11 passed`.
- Shapes: start time 0 → "is now another process" (a real mismatch; right). Missing key → same as null: "alive, start
  time not recorded; holder unknown" (right). pid not alive, start null → "liveness unverified ... holder unknown"
  (right). Recorded start matches → "is alive with the recorded start time" (unchanged). Another host → "not checked"
  (unchanged). All in `test_s559a_check.py`.
- In the real BUSY refusal (a second process holds the lock with a null start in its record): the text has the new
  wording, starts with `REFUSED B148_CAUSE=checkpoint_folder_busy` and ends with `STOP_SENTENCE`
  (`test_nit1_text_inside_the_real_busy_refusal_keeps_token_and_sentence`).
- Mutants: N1-a (branch removed) KILLED, N1-b (says "alive with the recorded start time") KILLED by the shipped q7
  file. **N1-c (drop `ticks is not None`, so a dead pid with a null start is called "alive") SURVIVED the shipped
  tests**; my `test_nit1_null_start_and_a_dead_pid_does_not_say_alive` kills it. The landed code is right. NIT.
- NIT, outside the ruled NIT-1 (which names null only; not changed by this package): a string start time (`"123"`)
  is still called "now another process: the record is from an earlier holder". Pinned as a strict xfail in my file.

## 4. GAP-2's test

`tests/test_d4_attack_s552b.py:185`, identical to s552b's. Passes in NEW (`16 passed`). I did not rerun s552b's
MQ5-once-before-loop mutant (out of the brief's step 3/7 list); s552b measured it killed.

## 5. NIT-2

The three docstrings s552b named (`ATTACK_s552b.md` §"NIT-2") changed, tests only, no code. `grep -n -i "WATCHER
escalates|never-retry|never retries"` over the 32 paths now finds only LOCK:140-141 (the comment quoting the old text
as replaced), the q7 test that strips that comment, and `tests/attack_s418a/test_s418a_proc_locks.py:65`, a historical
reason string ("under s414a ... escalated as never-retry"), which s552b did not list. No action proposed.

## 6. The s418a sweep case (READY_D4 "Stopped on" 1)

- Is the new expectation what GAP-3 was ruled to give? Yes. Ruling: "the guard call before the settings-pair loop".
  With `--lose-after-where "published-trial settings file"` the tracer loses on the first check of that name (WOIF);
  the new guard then stops the run, rc 1, one REFUSED line naming `published-trial settings file`, and no file changes
  (`may_change = ()`). That is the behaviour the fix exists to give.
- Did it weaken any other case? No. Only that row changed. The pair assertion at `:119-121` went from "every case but
  the pair's own" to "every case": stronger. The other 10 rows and their `may_change` are unchanged (diff read).
  Full file: `18 passed in 55.97s`.
- What lost coverage: before, that row put a loss right after the pair's only check and pinned "the pair lands, coverage
  stops". Now no case puts a loss right after the second check alone (the tracer picks by name; both share it).
  Covered by my `test_gap3_measured_loss_after_the_second_check_alone_lets_the_pair_land` (driver hook on
  `guard_run_write`). Passes on the package.

## 7. Discovery-boundary registration

- Anchor: `BASE = "549b73a..."` at `tests/test_discovery_boundary.py:137`, the same as on `ffdec6d`.
- Exact comparison: `check(base == stripped, ...)` unchanged; `git diff ffdec6d` of the file touches only the three
  d4 entries and `_register_nonscreen_hunks`'s d4 branch (all s550a's); `last_changes_only.diff` touches only d4's WOB
  entry (one hunk added, comment added).
- Independent recompute (`tools/recompute_hunks.py`: replays the anchor with every non-d4 entry, then `difflib`
  against the live file, no s550a/s557a tool): 14 hunks; the 12 registered d4 hunks equal 12 of them exactly; the
  other two, `(2249, 0, 2297, 18)` and `(2304, 0, 2370, 9)`, are the s95f screen blocks the gate strips. "registered
  not in difflib: []".
- The 8 moved starts: 1645→1649, 1731→1735, 1751→1755, 2260→2264, 2418→2422, 2431→2435, 2445→2449, 2610→2614: each +4.
  The three before `1284` did not move.
- Script form: `GATES 28/28`, `PASS G-NONSCREEN`, `MUTANTS 83/83 DETECTED`, `COMPLETION SENTINEL: PASS`.

## 8. Suites run in NEW (pytest form unless marked; 6 lanes; `OMP/MKL/OPENBLAS_NUM_THREADS=2`; box has 2 cores)

| File | READY_D4 | s559a |
|---|---|---|
| tests/test_d4_attack_s552b.py | 16 passed | 16 passed in 36.60s |
| tests/test_d4_attack_s552b_q7.py | 11 passed | 11 passed in 0.24s |
| tests/attack_s418a/test_s418a_p1_runs.py | 18 passed | 18 passed in 55.97s |
| tests/attack_s411a/test_s411a_lock_unit.py | 13 passed | 13 passed in 1.12s |
| tests/test_step1_b123_d4_s550a_r5.py | 18 passed | 18 passed in 12.47s |
| tests/test_discovery_boundary.py (script) | MUTANTS 83/83; SENTINEL PASS | GATES 28/28; MUTANTS 83/83 DETECTED; SENTINEL PASS |
| my test_s559a_check.py | — | 14 passed, 1 xfailed |
| my test_s559a_gap3_runs.py | — | 2 passed |

All equal READY_D4's table. No INCOMPLETE gate.

## 9. Mutants (mine; `tools/mutants.py`, `logs/mutants.jsonl` shipped tests, `logs/mutants_mine.jsonl` my tests)

| Mutant | Killed by a shipped test | Killed by my tests |
|---|---|---|
| G1-a branch removed | q7 `:118` | yes |
| G1-b "RecursionError" dropped from the text | q7 `:118` | no (not my target) |
| G1-c fail open (record replaced, no refusal) | q7 `:118` | yes |
| G1-d lock fd closed before the refusal | q7 `:118` (still-held check) | yes |
| N1-a branch removed | q7 `:145` | yes |
| N1-b text claims "alive with the recorded start time" | q7 `:145` | yes |
| N1-c `ticks is not None` dropped | **none** | yes (dead-pid test) |
| G3-a call removed | attack `:153`, s418a case | yes |
| G3-b guard after the pair | attack `:153`, s418a case | yes |
| G3-c guard only between the two files | attack `:153`, s418a case | yes |
| G3-d guard at function top | **none** | yes (in-row-bindings test) |

## For the owner

1. **Land my two GAP-3/NIT-1 position tests with the package, or after it?** `test_s559a_gap3_runs.py` (+ its driver)
   kills G3-d and covers the case the s418a sweep lost; `test_s559a_check.py` kills N1-c. They pass on the package as
   it is. No code changes. Recommendation: land them after d4, as a test-only follow-on (moved to `tests/` with path
   fixes), so the proof and landing command already prepared are not reopened. The landed code is correct without them.
2. **String start time** (NIT, outside the ruled NIT-1): state as a text limit, or a one-line follow-on (treat a non-int
   start time like null). Recommendation: state it as a limit in row B166's text for now; it needs a hand-damaged record.

## Base, folders

- Base: ffdec6d21a755b3bac158caca93aa2f76d173315 (worktree HEAD checked first: equal). Main at start: the same.
- Scratch folder: `/home/michael/s559a_scratch` (`v2/` the BASE + s550a + last-changes tree, `mut/tree/` the mutant
  copy (restored, checked by `cmp`), `bt/` pytest temp roots, `t/` TMPDIRs, `logs/`). Tools copied from
  `/home/michael/s559a_tools`. Both can be removed at landing.
- This folder: `CHECK_s559a.md`, `test_s559a_check.py`, `test_s559a_gap3_runs.py`, `s559a_driver.py`, `tools/`,
  `logs/`, `SHA256SUMS` (does not list itself). The package was not edited.
- Gate 22 red from the new untracked test files is expected; its allowlist was not touched.
