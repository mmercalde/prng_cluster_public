## Prior record

**Searches run** (worktree at `74952394c`):

- `git rev-parse --short=7 HEAD`: `7495239`, as ordered. `sha256sum -c --quiet SHA256SUMS_lead` in `~/s746a_inputs`: nothing printed, exit 0.
- `grep -rlE 'B209|NOTICE_WRITE_FAILED|child_journal|owner_notice\.py'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`,
  `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`: the to-do list, and the X-NOTICE-WRITER
  and X-U4-SCRAPER requests and reviews. Nothing in the others.
- Read: rows B205, B206, B209; `docs/exchange/DEFERRED.md:66-69`; `X-NOTICE-WRITER_R1_BETA_REVIEW.md` from Q1 to the start of its execution record; both READYs and delta notes in the inputs.
- `git grep` for imports of the module in `*.py` and `*.sh`: only its own tests. The READY's "nothing on main calls the module" is right.

| Item | Label |
|---|---|
| Raw memory and stack errors; "not found" after the open; a thousand missing folders; `child_journal` | ALREADY RECORDED (row B209; Beta Q2, Q5, Q8, additional finding) |
| B1: one failed call can write its line twice | NEW |
| G1: a memory failure that comes out as `TypeError` or `RuntimeError` | NEW |
| G2: sentences in the READY, the row and the docstring that B1 and G1 make untrue | NEW |
| One stack error while the scraper checks its waiting notices drops one | ALREADY RECORDED (U4 READY, l025a N4) |
| N1 to N4 | NEW, small |

Nothing here CHANGES A RULING.

**Not searched:** `logs/` (the ruling files), other machines, archives, the private repository, project files outside the repository.

# Attack on B209 (s746a)

**BREAK 1, GAP 2, NIT 4. Ready to land: no, not as written.** Main has the BREAK and G1 too; the change causes neither and is better than main at every point
I tested. Two ways forward: fix B1 (a one-line trial worked, below) and G1, or state both as limits in the READY, the row and the docstring.
Nothing here measures hit rate.

## Findings

### B1 (BREAK, main has it too): one failed call can put the same notice in the file twice

- **Shown:** `scripts/duplicate.py`, `out/duplicate_new.txt`. Python's own allocator was made to refuse one single request. At one request number in each of three
  kinds of append (new notice, new folder, after a cut line) the call gives `NOTICE_WRITE_FAILED` and the file already holds **two** copies. The retry answers `False`; both copies stay.
- **Why:** `_write_append_and_sync` (`utils/owner_notice.py:1468`) writes through a buffered file. The disk takes the line, then memory fails while the write
  is returning. The buffer still counts the line as unwritten, and closing the file writes it again. A planted error right after the raw write gives the same result.
- **Main:** the same two copies, with a raw `MemoryError` (`out/duplicate_base.txt`).
- **How likely:** rare. It takes a failure at one exact request. None of my runs with really low memory hit it.
- **Trial, in scratch only:** `buffering=0` in that `open` call. The allocator sweep then finds no duplicate, and all four test files stay green (T1 in
  `out/my_faults_b.txt`). The planted check still shows two copies there, because my stand-in always buffers; it says nothing about the trial.

### G1 (GAP, main has it too): some memory failures leave as `TypeError` or `RuntimeError`

- **Shown:** `scripts/nomemory.py`, `out/nomemory_new_one.txt`. With one refused request at a time, 27 of 1,355 positions in an append of a new notice and 13 of 519 in a read come out as
  `TypeError: lstat: path should be string...` or `RuntimeError: can't allocate read lock`. Python itself renames the failure inside `os.lstat`, `os.mkdir` and `open`.
- **Main:** 29 and 11 positions, and besides them 1,045 and 383 that leave as a raw `MemoryError` or `RecursionError` or with a context (`out/nomemory_base_one.txt`). With the change that second group is 0. The change does what it was built for; G1 is the rest.
- **Row B209:** its words name `MemoryError` and `RecursionError`, so they are met to the letter. Its reason ("a caller that catches the module's own errors would stop") is not.
- **Effect on the scraper:** see point 4. The run stops and the draws are not handed over in that run.

### G2 (GAP): three texts say more than is true

- READY limit 3, the new row and the docstring of `append_owner_notice` say the next call with the same notice "settles it". After B1 it does not.
- READY: "every memory or stack error is the one write failure" (title); the row: "turn every `MemoryError` or `RecursionError`". Neither mentions G1 or N4.

### NITs

- **N1, a lost Ctrl-C.** If Ctrl-C arrives in a step and the unlock or close then has a memory error, the caller gets `NOTICE_WRITE_FAILED` and the program goes on (38 of 47
  pairs). Main loses the Ctrl-C too, but lets the raw `MemoryError` out.
- **N2, the line sweep does not count open files.** With them counted, a planted error on the last lines of `_safe_open_fd`, `_opener` and `_fsync_file`, among others, leaves one file open.
  In the skipped lines, one `try:` (line 1596) would leave the lock held. These are mostly lines that ask for no memory, and neither the low-stack nor the allocator runs left a file open or a lock held.
- **N3, wording.** Row part (4), "a failed look at a just-opened file no longer leaves it open": on main this was so only for memory and stack errors, and Ctrl-C there still
  leaves it open. "One assertion changed in `tests/test_owner_notice.py`": one was replaced by two. The new B206 text leaves out `notice_for_output`, which can also raise raw.
- **N4, almost no memory left.** The READY states this limit for the stack, not for memory. In one of 52 low-memory reads a raw `MemoryError` came out. When every
  request is refused, a one-line function that only raises an error fails the same way, so no code here can fix it. One sentence is enough.

## The eight points of the delta note

| # | Run | Result |
|---|---|---|
| 1 | `sweep_all.py`, `two_faults.py`, `nomemory.py` | No planted error leaves with a cause or context, and no lock is held, except on lines that make the failure itself or do nothing (N2) |
| 2 | `low_memory.py`, `low_memory_where.py`, `stack_folders_context.py` | **Memory:** 146 real low-memory calls in child processes with their own `RLIMIT_AS`: fixed failure or right answer, except one read (N4). No file open, lock free, one copy after a retry. **Stack:** fixed at 14 to 6 frames left (reader 13 to 6), raw at 5 or fewer, as the READY says |
| 3 | `two_faults.py` | See the next section |
| 4 | the package's test; `nomemory.py`; `small_checks.py` | An absent file reads as empty. No failure after the open reads as empty |
| 5 | `two_faults.py`, `duplicate.py` | No wrong `True` or `False`. One duplicate: B1 |
| 6 | `stack_folders_context.py` | Inside a caller's `except`, the context is the caller's error, as on main |
| 7 | `sweep_all.py` | N2. The author's count of 1,653 plants is right |
| 8 | `my_faults.py` | The changed test still holds its point (below) |

**Missing folders:** 990 or more give the fixed failure and create nothing (tried up to 1,650); fewer are all made. No case made only some.

## Two faults, and a fault followed by a retry

| Case | Runs | Result |
|---|---|---|
| Memory error, then stack error, at every pair of steps | 301 | all fixed; one copy after a retry |
| Disk full, then memory error | 301 | 212 fixed, 89 the planted `OSError`; one copy |
| Memory error, then disk full | 301 | all fixed; one copy |
| Failed call, then a failing retry, then a clean call | 841 | one copy, lock free, every answer right |
| Write cut at each of 321 lengths, then a memory error | 321 | one copy after a retry, every answer right |

The first version of this probe showed `AttributeError`s. They came from the package's stand-in file, which has no `close()`; I added one.

## Good notices

Same results on both trees (`out/good_notices_*.txt`, `out/same_bytes.txt`):

- Four notices written by main's v1 writer read back equal to their lines. The same grades through the new writer answer `False`, and the v1 bytes are untouched.
- A file of 18 lines written by main's module reads and outputs the same here (108 outputs). The author's own check gives the same four lines on both trees.

## The scraper's side

**U4's tests beside this change: 146 of 146.** The 70 notice tests give no red there: 66 pass, 3 are the expected failures, 1 skips itself on a RAM disk. In the probe below (`u4_side.py`) the scraper does the same with and without this change.

| Fault, once | This run | Draws handed over | What is told |
|---|---|---|---|
| `build_notice` or append raises `MemoryError` or `RecursionError` | goes on, exit 5 | yes, 4 of 4 | `NOTICE_NOT_WRITTEN` in the error log; the notice waits and is written by the next run |
| Append gives `NOTICE_WRITE_FAILED` | the same | yes | the same |
| `build_notice` or append raises `TypeError` or `RuntimeError` (G1) | **stops, exit 4** | **no** | one screen line, `UNEXPECTED_ERROR`; no error-log line, no run report. The next run staged all 4 and wrote all 4 notices |

- **The builder's warning** that the scraper "has to allow for that" is already met: it builds the notice inside the same `try` and catches both raw errors in all three places.
- **Row B209 does not cover `build_notice`,** and it was so before this change.
- **One case loses a notice:** a `RecursionError` from `build_notice` while the waiting list is checked drops that entry (3 of 4 written in the end). It is logged as `OWED_NOTICE_NOT_VALID`.
  Already recorded (l025a N4), the scraper's code, reached only by force. A `MemoryError` there loses nothing.

## The tests

16 faults of my own in the changed lines (`out/my_faults_a.txt`, `my_faults_b.txt`): 14 red, 2 green.

- **F05** (`missing_ok and` taken out): changes nothing. Append never gets "not found" from that open; checked with a file that vanishes.
- **F06** (the reader's own memory check): the READY's limit 6. The outer check covers it.
- **`test_HOLD_interrupt_releases_the_lock` is not weakened.** It alone catches F11 (Ctrl-C turned into the fixed failure) and F14 (lock kept after Ctrl-C; the test
  file hangs). F15 (lock kept after a `MemoryError`) is caught by the new test file. The retry must still answer `False` with two notices stored.
- **What no test sees:** B1 and G1. Every planted error is a `MemoryError` or `RecursionError` placed before or instead of a step, never after the disk took the bytes.

| Test file | Main | This change | Beside U4 |
|---|---|---|---|
| `test_owner_notice.py` | 23 pass | 23 pass | 23 pass |
| `test_owner_notice_attack_s572a.py` | 18 pass, 1 expected failure | same | 17 pass, 1 skipped, 1 expected failure |
| `test_owner_notice_attack_s581a.py` | 21, 2 expected failures | same | same |
| `test_owner_notice_b209.py` | not there | 7 pass | 7 pass |
| `test_scraper_u4.py` | not there | not there | 146 pass (146 without this change too) |

One `s572a` test (`test_RED_F3_...`) skips itself on a RAM disk, where most of my runs were. On a normal disk it runs and passes, on main and with the change (`out/disk_*_s572a.txt`).
Beside U4 that file ran on the RAM disk only.

## The READY and the to-do row, sentence by sentence

- **Right:** the file hashes; "applies to a clean tree and gives exactly the five files" (also at `7495239`); 78 step rows, 56 raw before and 0 after; the frame numbers; same bytes; the thousand
  folders; "no setting, switch, notice kind or module"; "on the old module all 7 are red"; limits 1, 2, 4, 5 and 6.
- **Not right or not complete:** the title and limit 3 (G2); "Callers: `test_scraper_u4.py` was not run" is now out of date, it passes.
- **To-do row:** "the next call with the same notice settles it" (G2) and the wording in N3. Every OLD text for B205 and B206 is in the list exactly once. `DEFERRED.md` lines 67 and 69 are the right lines.
- **Not checked:** the READY's peak memory on its own runs, its pytest column, and its 14 mutants (I planted my own).

## How I worked

- One test process at a time, each under a 3 GB address limit. The highest peak of a test file was 110 MB. Nothing was killed for memory.
- **One slip:** a probe command passed the tool's two-minute limit, and the tool moved it to the background by itself. I waited for it to end before I started anything else.
- One of my control functions crashed Python on purpose-made memory failure. It was my own code, not the module; I took it out. This machine's crash reporter may have kept a file about it.
- **Path check before running:** the five test files hold no path into the working folder and no real dataset, pointer, ledger or seal path. `/dev/null` is a link target that must be refused; `/etc/passwd` is text in a notice that must be refused.
- Request numbers differ by a few from run to run, so `duplicate_*.txt` and `nomemory_*.txt` name slightly different ones.
- Trees were `git archive` trees without `docs/drafts` and `logs`, in `/dev/shm/s746a_dJja`; two smaller ones were in `/tmp/s746a_*`. All are removed. No commit, push, branch or stash; no network; no real data file was opened.
- No read or command was refused.
