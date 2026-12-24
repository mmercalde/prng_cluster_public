## Prior record

**Searches run** (worktree at `684a0129f09bce667f11a50d07d640e5abfd9cc8`):

- `git rev-parse --short=7 HEAD`: `684a012`, as ordered. `sha256sum -c --quiet SHA256SUMS_lead` in `~/s753a_inputs`: nothing printed, exit 0.
- `grep -rlE 'B209|NOTICE_WRITE_FAILED|child_journal|owner_notice\.py'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`,
  `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`.
  Hits: the to-do list, and the X-NOTICE-WRITER and X-U4-SCRAPER requests and reviews. None in the others.
- `grep -niE 'copies|twice|duplicate|buffer'` in `X-NOTICE-WRITER_R1_BETA_REVIEW.md`: its duplicates are Q1 (a seal notice read back) and a replaced file. Neither is B1.
- `git grep` for imports of the module in `*.py`: only its own three test files.

**Documents that already record this:** rows B205, B206 and B209 of `docs/TODO_CONSOLIDATED.md`; s740a's READY and s746a's attack report (both in the inputs, not in the repository).

| Item | Label |
|---|---|
| Memory and stack errors become the fixed failure; "not found"; a thousand folders; `child_journal` | ALREADY RECORDED (row B209) |
| B1, G1, G2, N1 to N4 | ALREADY RECORDED (`ATTACK_s746a.md`); closed or stated here |
| A short write now fails at once; before, Python tried the rest again | NEW, a result of the B1 fix |
| One renamed failure left, in `os.fspath` on the caller's own path | NEW detail of G1, stated as limit 2 |

Nothing here CHANGES A RULING.

**Not searched:** `logs/` (the ruling files), other machines, archives, the private repository, project files outside the repository.

# READY s753a: B209, memory and stack errors in append and read are the one write failure (fix round 1 of 2)

Base: 684a0129f09bce667f11a50d07d640e5abfd9cc8
Proof and scratch folders: `/tmp/s753a_E2ER` and `/dev/shm/s753a_Ir2p` on the machine this session ran on; both removed at the end.
State: built and tested by its author. **This round is not attacked yet.** It replaces `READY_s740a.md`.

## What this round changed

| Point | Result |
|---|---|
| **B1**, one failed call could write its line twice | **Fixed.** The append opens its file unbuffered, so nothing is left to be written again on close |
| **G1**, a memory failure that Python renames | **Fixed narrowly.** A `TypeError` or `RuntimeError` from the module's own `lstat`, `mkdir` or `open` is the fixed failure. One position is left: limit 2 |
| **G2 and N3**, sentences that said too much | Corrected in this READY, the to-do rows and the two docstrings |
| **N1, N4** | Limits 3 and 1 |
| **N2** | Not built: limit 4 |

Files changed since s740a: `utils/owner_notice.py` and `tests/test_owner_notice_b209.py` (4 new tests, 11 in all). The other three test files are s740a's, byte for byte.

## The whole package against main

- `append_owner_notice` and `read_owner_notices` turn a memory or stack error into `NOTICE_WRITE_FAILED`, with no cause and no context of the module's own, and the lock is freed. The limits are below.
- "File not found" reads as an empty file only when the open itself failed.
- About a thousand missing folders (990 or more in the test) give the fixed failure and create nothing.
- `child_journal` is read and not output.
- A memory or stack error in the unlock no longer leaves the lock held. The same error in the look at a just-opened file no longer leaves that file open; Ctrl-C there still does.
- Tests: `test_owner_notice.py` has one assertion replaced by two; `test_owner_notice_attack_s572a.py` has one test changed (a memory error is now the fixed failure, Ctrl-C still leaves raw); `test_owner_notice_attack_s581a.py` has one docstring corrected.
- No setting, switch, notice kind or module is added.

## B1, before and after

| Check | Main | s740a | Now |
|---|---|---|---|
| Python's allocator refuses one request, each in turn, in three kinds of append (`duplicate_own_buffering_*.txt`) | 2 copies at one request in each kind | the same | none |
| An error planted right after the disk took the line | 2 copies | 2 copies | 1 copy |

- **The new test** plants four errors (memory, stack, disk, Ctrl-C) right after the disk took the bytes, in four file states. It is red on main and on s740a, green now.
- **Short write:** a real one, made with the system's file size limit at every length of the line. Each call fails with the fixed failure, and the next call answers `True` and leaves one copy. This test is green on s740a too: it guards, it does not show B1.

## G1, before and after

Raw `TypeError` or `RuntimeError` when one memory request at a time is refused (`nomemory_new_one.txt`; the "before" column is s746a's run):

| Call | s740a | Now |
|---|---|---|
| Append of a new notice | 27 | 1 |
| Read | 13 | 1 |

- In all five kinds of call: no file left open, lock free, one copy.
- **What stays raw, shown by a test:** a `TypeError` or `RuntimeError` from the module's own opener, read, write, line building or parse, and a caller's path object whose `__fspath__` returns a number.
- **How it is kept narrow:** a flag is true only while `open()` itself runs, not while the module's opener or the read or write runs.

## Results

Script form, one file at a time, `git archive` trees, 3 GB address limit. Highest peak of a test file: 110 MB. Nothing was killed for memory.

| Test file | Main | Now, script | Now, pytest |
|---|---|---|---|
| `test_owner_notice.py` | 23 pass | 23 pass | 23 pass |
| `test_owner_notice_attack_s572a.py` | 18 pass, 1 expected failure | the same | the same |
| `test_owner_notice_attack_s581a.py` | 19 pass, 2 expected failures | the same | the same |
| `test_owner_notice_b209.py` | not there | 11 pass | 11 pass |

In all 74 tests: 71 pass, 3 are the pinned expected failures (F9, A2, A4).

- **Good notices:** the same bytes, read-back, answers and outputs as main, by the package's own comparison (`same_bytes_*.txt`) and the attacker's, which includes version 1 files (`good_notices_*.txt`).
- **The attacker's faults F01 to F16:** 14 red, 2 green (F05 and F06), as in the attack. F05 changes nothing; F06 is limit 9. F14 now goes red in a second where it used to hang.
- **10 faults of my own in this round's lines:** all red.
- **s740a's 14 faults:** all red; the unchanged control is green. Two scripts are copies whose search text I had to fit to the new lines (`tools/`).
- **Two faults in one call, low memory, low stack, many folders:** no wrong answer, no duplicate, no lock held. The stack figures are the same as s740a's.

**Path check before running:** no test file names the working folder or a real dataset, pointer, ledger or seal file. Such names are only text inside made-up notices. `/dev/null` is a link target that must be refused, and `/etc/passwd` is text that must be refused.
**Callers:** nothing on main calls the module. `tests/test_scraper_u4.py` is not on this HEAD, so I did not run it; s746a ran it beside s740a's package, 146 of 146.

## Stated limits

1. **Almost no stack or memory left.** With about 5 frames or fewer left a raw `RecursionError` leaves, and with almost no memory left a raw `MemoryError` can (N4): making the fixed failure needs some itself. No duplicate and no held lock was seen.
2. **One renamed failure is left (rest of G1).** `os.fspath` on the caller's own path can turn a memory failure into a `TypeError`. The module has not checked that path yet and cannot tell this from a wrong argument.
   In the scraper such an error stops the run with exit 4; the next run hands the draws over (`ATTACK_s746a.md`).
3. **A lost Ctrl-C (N1).** If Ctrl-C arrives in a step and the unlock or close then has a memory error, the caller gets `NOTICE_WRITE_FAILED` and the program goes on (38 of 47 planted pairs).
4. **Lines the line sweep leaves out (N2).** An error planted on some lines between an open and its close leaves one file open, and on one `try:` in append's clean-up it leaves the lock held.
   These lines ask for almost no memory, and no real low-memory or low-stack run reached them. A guard for that `try:` would need a second `try:` around it with the same gap, so it is not a one-line fix.
5. **After the failure from append, whether the line was written is unknown,** but it is there at most once. The next call that succeeds settles it: `False` if it was there, `True` if it had to be written.
6. **A short write fails at once.** Before, Python tried the rest again inside the same call. The next call closes the cut line and writes the notice whole, as it already did after a full disk.
7. **Only append and read are covered.** `build_notice`, `owner_notice_for_grade` and `notice_for_output` can still raise raw.
8. `KeyboardInterrupt` leaves raw as before (but see 3). A4 is unchanged.
9. The reader's own memory check is also covered by the public one, so taking it out alone turns no test red.
10. Core list and the rest of the landing proof: not run. One machine. Nothing here measures hit rate.

## How I worked

- **One crash:** the attacker's `duplicate.py` ends with a control that starves Python of all memory. On main's tree it aborted Python itself. I removed the two controls in a copy and ran that on all three trees. It left no new file in `/var/crash`; the Python crash file there (08:38) is older than this session.
- **One wrong argument:** the first `good_notices` run on the new tree was given main's test folder and stopped at its own check. The log kept is the correct second run.
- No commit, push, branch or stash; no network; no real data file opened. No read or command was refused.

## Files

```
ee6e33e219f4c6c30a10bd6e007ab21d32b105f61e4ea9a008ea245ac5c56985  utils/owner_notice.py
8b41ddb4b5c330a2624cc216ed6401c4b78b10f76d82713313110ef7c41bc216  tests/test_owner_notice.py
db65fc45bf488947fd10fed92ab2718974b2332a1dee24bf9cd57c7839bd9974  tests/test_owner_notice_attack_s572a.py
ae3c71275d2bfeba3d9a2805f300b0af17d6e27ee16d1487b832e0c580b5e5c6  tests/test_owner_notice_attack_s581a.py
43bc3a26f92e7c4d9d918c552a5b78f4f287982a6e9550af29835d2052a2c4b9  tests/test_owner_notice_b209.py
2158f3d3111a0a49cb3c91c736ebebafb8cd051f6d54fdbd8057f11d6a6b446e  package_s753a.diff
```

`package_s753a.diff` applies to the base with `git apply` and gives exactly the five files in `files/`. `delta_since_s740a.diff` applies on top of s740a's package and gives the same five.
The to-do text is in `todo_rows_s753a.txt`, not in the diff.
