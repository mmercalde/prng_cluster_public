B209 FIX 1 ATTACK: BREAK 0, GAP 2, NIT 5; one copy after every single failure and a retry yes (one false answer from the system is the exception, N1); good notices unchanged yes; ready to land yes

## Prior record

**Searches run** (worktree at `6f70b93c201bb898f055499b6dd2f2122d0befb3`):

- `git rev-parse --short=7 HEAD`: `6f70b93`, as ordered. `sha256sum -c --quiet SHA256SUMS_lead` in `~/l062a_inputs`: nothing printed, exit 0.
- `grep -rlE 'B209|l062a|s753a'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`: the to-do list and `X-U4-SCRAPER_R1_BETA_REVIEW.md`. Nothing in the others.
- Read: the READY, the delta note and diff, the to-do rows, most of s746a's report, the module from line 1150 to 1700, `docs/exchange/DEFERRED.md:64-70`.
- `git grep` for imports of the module in `*.py` and `*.sh`: its three test files, and one draft test under `docs/drafts/`. No program calls it.

| Item | Label |
|---|---|
| B1, the renamed memory failures, limits 1 to 10 | ALREADY RECORDED (`ATTACK_s746a.md`, `READY_s753a.md`) |
| G1: a caller's own `RuntimeError` or `TypeError` is now hidden at some steps | NEW, made by this round |
| G2: no test sees a closer that is cut short | NEW |
| N1: a look that falsely says "not there" | NEW here; same family as Beta's Q2 (`DEFERRED.md`) |
| N2 to N5 | NEW, small |

Nothing here CHANGES A RULING.

**Not searched:** `logs/` (the ruling files), other machines, archives, the private repository, project files outside the repository.

# Attack on B209, fix round 1 (l062a)

The fix for B1 holds. I made every single system call of an append fail, one at a time, and no failure left two copies. No finding below must be fixed before landing.
G1 needs one sentence in the READY and the row. Nothing here measures hit rate.

**Base:** the package was made on `684a012`. It applies on `6f70b93` with `git apply` and gives exactly the five files of `fix1/files/`; the delta reverses cleanly on top (`out/apply.txt`).

## Findings

### G1 (GAP, new in this round; main and s740a do not have it): a caller's own error can come out as the fixed failure

- **Shown:** `scripts/hidden.py`, `out/hidden_new.txt`. A caller sets a time limit whose signal handler raises its own kind of `RuntimeError` or `TypeError`. If the signal arrives while the module looks
  at a path or makes a folder, the caller gets `NOTICE_WRITE_FAILED` and its own error is gone.

| Call | System calls | Hidden now | Hidden on main and s740a |
|---|---|---|---|
| Append, one notice stored | 47 (48 before) | 20 | 0 |
| Append, new folder | 36 (37 before) | 14 | 0 |
| Read | 17 | 7 | 0 |

- An audit hook of the caller that raises at `os.mkdir` is hidden in the same way.
- **What it contradicts:** the delta note, points 2 and 3: "no error of the caller or the module is hidden". The READY does not mention it.
- **How much it matters:** little today. No notice is lost or doubled. I found no handler in this repository that raises a `RuntimeError` or `TypeError` around a notice call. A handler that raises
  `TimeoutError` was hidden before this change too, because that is an `OSError`; one that raises Ctrl-C is not affected.
- **What would close it:** one sentence in the READY and the row.

### G2 (GAP, tests only; the module is right): no test sees a cut closer

- **Shown:** I let the module accept a short write of the closer (fault L04). All four test files stay green. The damaged module then answers `True` with the notice **not** in the file, at every one of 18 cut lengths (`out/effect_of_L4.txt`).
- **Why:** `test_a_short_write_fails_and_the_next_call_repairs` starts only from a file with whole lines, so the closer is never written there.
- The real module gives the fixed failure at all those lengths, and one copy after a retry.

### NITs

- **N1 (main and s740a have it).** If the look at an existing notice file, under the lock, falsely answers "not there", the append does not read the file. It then writes a second copy, or glues the line to a cut one and answers
  `True` with nothing stored (`out/look_says_missing_*.txt`). This needs a wrong answer from the system about a file that exists, not a failure, so I do not count it as a BREAK.
- **N2 (main and s740a have it).** If the read answers "try again" (`EAGAIN`), a raw `AssertionError` leaves. Ordinary files do not answer that.
- **N3 (new here; far better than main).** The READY says no file is left open in the allocator runs. At one refused request in a read and one in an append, the notice file stays open for as long as the caller keeps the error object, and closes when
  it is dropped (`out/open_file_why_new.txt`). s740a showed none. Main leaves files open for good at 19 requests of a read and 56 of an append.
- **N4 (tests).** If the new `except` in `_lstat_or_none` or `_ensure_parent_dir` also swallowed Ctrl-C (L18, L17), no test would go red. The module does not do this.
- **N5 (wording).** "In four file states" is three file states in four cases. "71 pass" is 70 here, because one `s572a` test skips itself when the disk does not reuse a file number (main skips it too).

## The seven points of the order

**1. The delta note**

| Row | Run | Result |
|---|---|---|
| 1, unbuffered | `libc_faults.py`, `unbuffered.py` | Holds |
| 2, 3, `lstat` and `mkdir` | `hidden.py` | The fixed failure has no cause or context. "No error of the caller is hidden" is not true: G1 |
| 4, 5, the flag around `open()` | `hidden.py`; faults L09 to L16 | Errors from the opener, read and write stay raw. Only errors planted on the flag lines themselves are hidden |
| 6, docstrings | read, and all runs | True with the limits |
| 7, tests | 18 faults | See point 6 |

The five "worth trying": (1) no way to two copies except N1; (2) no difference; (3) G1; (4) none when `open()` fails after the opener, except the known Ctrl-C case; (5) both stand-ins agree with what real system calls do.

**2. Two copies or none.** `libc_faults.py` works on real system calls, not on stand-ins. For each call of an append it tries: six kinds of failure, "done, then an error", Ctrl-C before, after and instead of the call, and
each write cut at every length, with and without Ctrl-C. File states: whole lines, no folder, a cut line, the notice's own line without its end, notice already there.

| | Main | s740a | Now |
|---|---|---|---|
| Runs | 5,926 | 5,926 | 5,872 |
| Two copies after "written, then an error" | in 4 of the 4 states that write | the same | **none** |
| Two copies or a lost line from N1 | 3 | 3 | 3 |
| Any other wrong answer or wrong count after a retry | 0 | 0 | 0 |

The refusal of one memory request at a time, over a whole call in five kinds of call, gives no duplicate; one raw `TypeError` is left per call (the READY's limit 2). s746a's fault pairs give no duplicate either.

**3. Unbuffered writing**

- **Good notices:** ten notices from 329 bytes to 5 MB give the same bytes, answers, writes (1) and syncs (2) on main and now, on a RAM disk and on a normal disk. The only other difference in system calls is one `lseek` fewer.
  s746a's comparison, with version 1 files, is also the same.
- **A disk that is really full:** a 256 KB RAM disk of my own, 20 cases, lines up to 100 KB. Same answers and same bytes on disk as main. Now one write is tried, main tries two or three (limit 6). With room again, every retry leaves one copy and the older notice is intact.

**4. What is hidden:** G1. Nothing of the module's own code, apart from the flag lines.

**5. Open files and the lock:** the lock was free after every one of the 5,872 runs. A file is left open only after Ctrl-C at the open of a file or the look at it (the READY and row say so) and in N3. Ctrl-C at the unlock no longer
leaves a file open; on main it does. Planted errors hold the lock only at the `try:` of limit 4 (line 1619).

**6. The tests:** 18 faults of my own in the changed lines (`out/my_faults_a.txt`, `my_faults_b.txt`): 13 red, 5 green.

| Green | Meaning |
|---|---|
| L01 the closer written buffered again | Harmless: at worst two closers |
| L02 a short write tried again in the same call | Harmless: main's old way |
| L04 a short closer accepted | G2 |
| L17, L18 Ctrl-C swallowed at `mkdir`, `lstat` | N4 |

- All four new tests reach what they name, except that the short-write test never cuts a closer.
- Ten of the author's faults (T1, G1a to G1h, B1b) are red, as the READY says.

**7. The texts**

- **READY, checked and right:** the five file hashes; the changes in the three older test files; "nothing on main calls the module"; B1 and G1 before and after; 38 of 47 pairs; the frame numbers of limit 1; limits 2, 3, 5 and 6.
  Limit 1 for memory showed in 2 of 52 low-memory reads of a 480 KB file. Limit 4 matches my sweep.
- **READY, to change:** G1 is missing; N3 and N5 are small.
- **READY, read only:** limits 7 to 10, the pytest column, the faults F01 to F16 and s740a's 14 faults. I did not rerun them.
- **To-do rows:** each of the eight OLD texts is in the list on this base exactly once. The B209 text is right but lacks G1. I found nothing wrong in the B205 and B206 texts; "was about 13" frames on main I did not measure.
- **Docstrings:** right.

## Test files, script form, normal disk

| Test file | Main | Now |
|---|---|---|
| `test_owner_notice.py` | 23 pass | 23 pass |
| `test_owner_notice_attack_s572a.py` | 17 pass, 1 skipped, 1 expected failure | the same |
| `test_owner_notice_attack_s581a.py` | 19 pass, 2 expected failures | the same |
| `test_owner_notice_b209.py` | not there; run on main's module it is red, as it should be | 11 pass (on a RAM disk too) |

The Codex run has four reds that I do not see, in `test_owner_notice.py` and the `s572a` file, on main as well as on the change. Its trees held only ten files; I did not look for the exact cause.

## How I worked

- **One test process at a time,** in the foreground, under a 3 GB address limit, except three small probes that ran without that limit. Highest peak of a test file: 110 MB. Nothing was killed for memory.
- **Path check before running:** none of the four test files names the working folder. `daily3-...` and ledger or seal names are only text inside made-up notices. Every file they write is under a temporary folder:
  `test_owner_notice.py:406` and its other `TemporaryDirectory` lines, `s572a:93`, `s581a:45`, `b209:283`. `/dev/null` is a link target and `/etc/passwd` is text; both must be refused.
- **Two slips:** my first unbuffered probe used a wrong time format and stopped at once; I corrected it and ran it again. My first look at N3 kept only the error's name and so found nothing; the kept script is the corrected one.
- **Trees:** `git archive` trees without `docs` and `logs`, plus one small scratch copy for the faults and s740a's module, in `/tmp/l062a_work`, and `/dev/shm/l062a_tmp`. All are removed.
- No commit, push, branch or stash; no network; no real data or notice file opened. No read or command was refused.
