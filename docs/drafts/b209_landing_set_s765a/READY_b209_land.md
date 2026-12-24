## Prior record

Base: `16b1e35c5f96b47183c636a2ac045a73233a0820`. This READY is the next revision of `READY_s753a.md` (fix round 1, base `684a012`; copy in `records/s753a_fix1/`). It changes no line of the package. It adds what the second attack (l062a, `records/l062a_attack2/ATTACK_b209_fix1.md`) found, and the to-do edit.

Searches, run 2026-12-24 on `16b1e35` (commands in `REPORT_s765a.md`, "Prior record"):

- S1 `git grep -lE 'B209|s753a|l062a|s746a|s765a' HEAD --` the catalog, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, the to-do, backlog, leads, `docs/exchange/`: two files, `docs/TODO_CONSOLIDATED.md` (line 26, rows B205, B206, B209 at `:497`, `:498`, `:501`) and `docs/exchange/from_beta/X-U4-SCRAPER_R1_BETA_REVIEW.md:61` (B209 lands before U4 wiring; Beta read no part of B209).
- S2 `git grep -nE 'utils\.owner_notice|utils import owner_notice|owner_notice\.py|import owner_notice' HEAD -- '*.py' '*.sh'`: the module's own three test files and two files under `docs/drafts/`. No program on main imports the module.
- S3 `docs/exchange/DEFERRED.md:66-69`: Beta's X-NOTICE-WRITER R1 Q1, Q2, Q4, Q5 as deferred. Q2 (`:67`) and Q5 (`:69`) are the holes this package closes.

| Item | Label |
|---|---|
| Memory and stack errors as the one fixed failure; "not found"; a thousand folders; `child_journal` | ALREADY RECORDED (row B209, `docs/TODO_CONSOLIDATED.md:501`) |
| s746a's B1, G1, G2, N1 to N4 and their disposition | ALREADY RECORDED (`READY_s753a.md`; recorded in the repository by this set) |
| l062a's G1, G2, N1 to N5 | NEW in the repository (recorded by this set) |
| B209 before U4 | ALREADY RECORDED (`X-U4-SCRAPER_R1_BETA_REVIEW.md:61`; RF:5641 as cited there, not read) |
| CHANGES A RULING | none |

Not searched: `logs/` (the owner's ruling file is git-ignored), VM101 outside this worktree, SER8, the Kamrui, the rig hosts, the private repository, project files outside the repository, U4's package (not on main and not in the inputs).

# READY: B209 landing set (s765a)

Base: 16b1e35c5f96b47183c636a2ac045a73233a0820
Proof and scratch folders: `/tmp/s765a.5QHw8g`, `/tmp/s765a.UHKAJu` and one more `/tmp/s765a.*` (archive trees), `/tmp/s765a_tools`, `/tmp/s765a_pkg.diff`, `/tmp/s765a_todo.diff`, on VM101 (`zeus-ubuntu-vm`); all removed at the end of s765a. Folder of this set: `docs/drafts/b209_landing_set_s765a/`.

## Base and what was run

- `package_b209_land.diff` is byte-identical to `package_s753a.diff` (sha256 `2158f3d3…c56985`). The five package paths did not change between s753a's base `684a012` and `16b1e35`, so the diff made against `16b1e35` is the same file. Its changed lines are the package's own.
- `git apply --check` passes for both diffs on a `git archive 16b1e35` tree; the five files after applying are byte-identical to s753a's `files/` (`records/s765a_checks/apply_check.txt`).
- **No test has run on a base after `6f70b93`.** s753a ran on `684a012`, l062a on `6f70b93`. s765a ran nothing. The landing proof (`PROOF_LIST_b209.md`) is the first run on `16b1e35`. No program on main calls the module, and nothing in the commits since `684a012` touches its five paths.

## What lands

The package is unchanged from `READY_s753a.md`, "The whole package against main". In short: `append_owner_notice` and `read_owner_notices` (`utils/owner_notice.py:1631`, `:1657`) turn a memory or stack error into `NOTICE_WRITE_FAILED` with no cause or context and the lock freed. A failed append leaves the notice in the file at most once (the append writes unbuffered, `:1493`). "File not found" reads as an empty file only when the open itself failed. About a thousand missing folders give the fixed failure. `child_journal` is read and not output. New test file `tests/test_owner_notice_b209.py` (11 tests); small changes in the three older test files. No setting, switch, notice kind or module is added.

Two sentences of `READY_s753a.md` are corrected here (l062a N3, N5):

- "In all five kinds of call: no file left open" is not quite true. At one refused memory request in a read and one in an append, the notice file stays open for as long as the caller keeps the error object, because the error's frame in `_read_closed_bytes` holds it (`utils/owner_notice.py:1373`); it closes when the error is dropped. s740a showed none; main leaves files open for good at 19 requests of a read and 56 of an append.
- "In four file states" is three file states in four cases. "71 pass" is 70 pass and 1 skipped on a disk that does not reuse a file number (`tests/test_owner_notice_attack_s572a.py:151`; main skips it too).

## Attack 2 (l062a, fix round 1): BREAK 0, GAP 2, NIT 5, "ready to land yes"

Lines are on `16b1e35` with the package applied (the module is the same bytes as on l062a's tree, so its line numbers hold).

| Point | What, in the attacker's sense | File and line | Disposition |
|---|---|---|---|
| **G1** | **If a caller sets its own time limit and that raises a `RuntimeError` or `TypeError` while the module looks at a path or makes a folder, the caller sees `NOTICE_WRITE_FAILED` and not its own error; nothing on main does that, and no notice is lost or doubled.** An audit hook of the caller that raises at `os.mkdir` is hidden the same way. New in this round: main and s740a hide none (`records/l062a_attack2/out/hidden_new.txt`, `hidden_base.txt`) | `except (TypeError, RuntimeError)` at `utils/owner_notice.py:1189` (`_lstat_or_none`) and `:1294` (`_ensure_parent_dir`) | Stated limit; the sentence is in row B209. Read at its lines: the order's sentence said "in the middle of a call"; the code hides it only at those two steps. At the opener, read, write and parse the caller's own error comes out raw (`:1368-1370`, `:1503-1505`, flag `in_open` set false at `:1351`, `:1359`, `:1486`, `:1494`). A handler that raises `TimeoutError` was hidden on main too, because that is an `OSError` |
| **G2** | No test sees a short write of the closer that ends a cut line. A module changed to accept it would answer `True` with the notice not in the file, at all 18 cut lengths, and every test file stays green (`records/l062a_attack2/out/effect_of_L4.txt`). The real module fails it, and one copy follows a retry | the check `:1496`; the closer `:1511-1512`, called at `:1608`; the test that never cuts a closer `tests/test_owner_notice_b209.py:407` (starts from whole lines only) | Stated limit (tests only); in row B209 |
| N1 | If the look at an existing notice file, under the lock, falsely answers "not there", the append does not read the file: it writes a second copy, or glues the line to a cut one and answers `True` with nothing stored (`records/l062a_attack2/out/look_says_missing_new.txt`). Needs a wrong answer from the system, not a failure. Main and s740a have it | `_check_regular_or_absent(p)` at `utils/owner_notice.py:1542` (through `_lstat_or_none`, `:1237`) | Stated limit; same family as Beta Q2 (`docs/exchange/DEFERRED.md:67`) |
| N2 | If the read answers "try again" (`EAGAIN`), a raw `AssertionError` leaves. Ordinary files do not answer that. Main and s740a have it | `assert fd is not None`, `utils/owner_notice.py:1340` | Stated limit |
| N3 | A notice file held open while the caller keeps the error (above) | `utils/owner_notice.py:1373` | Corrected in this READY; stated limit |
| N4 | If the new `except` at `_lstat_or_none` or `_ensure_parent_dir` also swallowed Ctrl-C, no test would go red. The module does not do this | `utils/owner_notice.py:1189`, `:1294` | Stated limit (tests only) |
| N5 | "Four file states", "71 pass" (above) | `READY_s753a.md` | Corrected in this READY |

## Attack 1 (s746a, on s740a), one line each

| Point | Now |
|---|---|
| B1, one failed call wrote the line twice | **Closed.** Unbuffered append (`utils/owner_notice.py:1493`); l062a: no two copies after "written, then an error" in 5,872 runs on real system calls |
| G1, memory failures renamed `TypeError` or `RuntimeError` | **Closed narrowly**: 27 and 13 positions down to 1 per call; the one left is limit 2 |
| G2, texts that said too much | **Closed**: READY, row and docstrings corrected in s753a; l062a read the docstrings as right |
| N1, a lost Ctrl-C | Limit 3 |
| N2, lines the sweep leaves out | Limit 4 (the `try:` is now `utils/owner_notice.py:1619`) |
| N3, wording | **Closed** in s753a's row text (Ctrl-C note, "replaced by two", `notice_for_output` in B206) |
| N4, almost no memory left | Limit 1 |

## Stated limits

As in `READY_s753a.md`, "Stated limits" 1 to 10, with line numbers on this base:

1. With about 5 stack frames or fewer left a raw `RecursionError` leaves; with almost no memory left a raw `MemoryError` can (l062a: 2 of 52 low-memory reads of a 480 KB file).
2. `os.fspath` on the caller's own path (`utils/owner_notice.py:1251`) can turn a memory failure into a `TypeError`.
3. A Ctrl-C followed by a memory error in the unlock or close is lost; the caller gets `NOTICE_WRITE_FAILED` (38 of 47 planted pairs).
4. An error planted on a few lines between an open and its close can leave a file open, and on the `try:` at `:1619` the lock held. Never seen in a real low-memory or low-stack run.
5. After a failed append, whether the line was written is unknown, but it is there at most once; the next call that succeeds settles it.
6. A short write fails at once (`:1496`); the next call repairs it.
7. `build_notice` (`:1082`), `owner_notice_for_grade` (`:1102`) and `notice_for_output` (`:1723`) can still raise raw.
8. `KeyboardInterrupt` leaves raw as before; A4 unchanged.
9. Removing the reader's own memory check alone turns no test red.
10. One machine for each run so far. Nothing here measures hit rate.

Added by l062a: G1, G2, N1, N2, N3, N4 above.

## The three expected test failures

They are pinned with `@unittest.expectedFailure`, on main and with the package, and are stated limits, not reds:

| Name | File and line | What it pins |
|---|---|---|
| F9 | `tests/test_owner_notice_attack_s572a.py:228` | `NOT_A_VERSION_NAME` keeps the label error as context (caller rule: print the code, never locals) |
| A2 | `tests/test_owner_notice_attack_s581a.py:115` | A folder above the parent swapped after the check still gets the write |
| A4 | `tests/test_owner_notice_attack_s581a.py:158` | A path object whose `__fspath__` returns neither a string nor bytes raises a raw `TypeError` |

The script form reports `OK (expected failures=1)` and `OK (expected failures=2)` (`records/l062a_attack2/out/suites_summary.txt`). The proof list names them so the counts are read right, not as allowed reds: if one of them passes, that is a change to report.

## FOR THE OWNER

Nothing new to decide. G1 is a sentence in the row; it matters only if a later caller sets a time limit whose handler raises `RuntimeError` or `TypeError` around a notice call. U4, which lands next and calls the module, is the first such caller to check.

## READY

LANDING SET (documents only): package lines unchanged; BREAK 0; stated limits: s753a's 1 to 10, l062a G1, G2 and N1 to N4; N3 and N5 corrected here.

Base: 16b1e35c5f96b47183c636a2ac045a73233a0820
Proof and scratch folders: `/tmp/s765a.*`, `/tmp/s765a_tools`, `/tmp/s765a_pkg.diff`, `/tmp/s765a_todo.diff` on VM101 (removed at the end of s765a). The landing proof's folders are the finisher's.

Nothing here measures hit rate.
