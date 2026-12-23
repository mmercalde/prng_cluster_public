# X-NOTICE-WRITER R1: Alpha review request. CODE review before commit (the owner-notice writer, `utils/owner_notice.py`, after fix round 2)

Base commit: eb11b1b902b2fcd89317cd3c74960e6df0755d99, on which the package was built and checked. Main is now 160fec9e259331798efe9aeeeabff88665d4bc79, one documents-only exchange commit later; the review clone is at that commit. Drafted by s599a and s602a, checked by s621a (its verdict was NOT CLEAR, with seventeen edits), edited by s623a, read and sent by the lead, 2026-12-23. Nothing in this request measures hit rate.

## Prior record

**Thread.** New. `/bin/grep -rniE "NOTICE-WRITER" docs/exchange/` gives nothing. The related closed threads are X-B133-SEAL-DAMAGE and
X-B193-LOST-RECEIPT (the v1 notices on main) and X-U0-LABEL (the label this module calls).

**The rulings.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, on VM101). s599a did not have that file.
The texts are from the three briefs and from the lead's copy of tonight's rulings.

| Ruling (2026-12-22) | What it says |
|---|---|
| 11:15 AM block, item 4 (RF:4357): five points, a to e | One record form: "code, identity, UTC time, fixed fields and fixed text, never a draw value or digest. B133's existing notices stay readable." The writer returns "written" or "already there" and raises when it cannot write. A new draw goes in even when its record cannot be saved. U2 has three notices. The waits are decided elsewhere |
| 3:24 PM | "Notice writer: 1 A, 2 A+, 4 A, 5 yes, 6 A, 7 yes." Then on question 3: "Notice writer: 3 yes, with the advisor's corrections" |
| 3:36 PM block, point 5 (RF:4712, 4722) | "the grader does not catch `ValueError`, so a `NOTICE_BAD_RECORD` from a grade would end the grade run; and the grader and the release move to the new writer together (B133's reader sees only v1 lines)." For the later wiring item |
| 3:58 PM and 4:20 PM blocks | The last open fields of the contract. The `grading_version_id` of a B193 evidence item is stored and is dropped from every output. The two edge results of `RECORD_WRITTEN` |
| 5:58 PM block, point 2a | The numpy fallback is removed |
| 7:31 PM | Yes to the seven points below |
| 9:06 PM | Quoted below |
| 9:42 PM | Quoted below |

**The seven points of 7:31 PM.** The owner said yes to all. The wording is the round-1 brief's (`nw_g916a_prompt.txt`, "The seven ruled points"); points 2, 3, 4 and 6 are shortened here:

1. "Folder sync (F2, F3). Sync the folder on every call that returns True or False, under the lock, after the file sync; drop the per-process
   record of earlier syncs." This changes contract section 5 item 7.
2. "F4. The public write error carries no cause and no context: raise it after leaving the handler". The same wherever else a public error is raised.
3. "F5. On output, drop or mask version-id keys at any depth of a line that was read, not built, the same way digest keys are dropped".
4. "F7." Open the notice file and the lock file without following links and without blocking, then check that the open file is regular; else `NOTICE_BAD_PATH`.
5. "F8. The identity check on append compares with exact types: 1, 1.0 and True are different values."
6. A symlink anywhere above the parent folder is refused, whether or not the parent exists. `..` and hard links are the caller's responsibility.
   The reader applies the writer's name and symlink rules.
7. "The v1 reader on main has the same deep-line hole as F1. Do not touch it."

F9 stays a stated limit and a caller rule: print the code, never locals.

**9:06 PM:** "Notice writer: yes, one more Gemini round after g917a for A1 and A3 as you recommend; A2 a stated limit. Ship the attacker's ten
test_KEEP tests. Gemini keeps the numpy fallback in its working source so it can run both suites; strip it at landing prep. This is the second
and last fix round."

**9:42 PM:** "Notice writer reader: (a), report the fixed write failure, with a test on that line."

**Searches run** at `9f3db39`, repeated at `eb11b1b` with the same hits, `/bin/grep -rniE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` includes the requests):

| Term | Files | What the hits are |
|---|---|---|
| `notice.writer` | 1 | Row B176 of the to-do, which names it |
| `owner_notice\.py`, `owner_notices\.jsonl`, `read_owner_notice`, `notice_for_output`, `NOTICE_BAD_RECORD`, `NOTICE_WRITE_FAILED` | 0 | |

Read for the subject: rows B133, B193, B195 and B201 of `docs/TODO_CONSOLIDATED.md`, and `pool_contract.py:523-592`. On main at eb11b1b the
to-do has no row for the v1 reader's deep-line hole and none for moving the callers to this module. The landing adds them as rows B206 (moving the callers) and B207 (the v1 reader's hole), with row B205 for the writer itself. The to-do edit is made at landing; it is not in the package and not in the review clone.

**Not searched:** the ruling file, the host, the SER8 archives, the private repository, REV9 and the contract's own source files (`TABLE_final3.md`, `WIRING_NOTES.md`).

| Item | Label |
|---|---|
| The contract, the seven points, A1 and A3, the reader's failure | ALREADY RECORDED: the rulings above |
| Folder sync on every call | ALREADY RECORDED: point 1, which changed contract section 5 item 7 |
| A2, A4, F9, G2, the uncovered key spellings, the near-empty stack | ALREADY RECORDED in the attack reports; NEW to Beta |
| The v1 reader's hole on main | ALREADY RECORDED: s572a F1, point 7. NEW to Beta |
| CHANGES A RULING | none |

## Where to read it

- **Review class:** BEFORE COMMIT. It will write the record that tells the owner of a damaged or lost seal.
- **Review clone:** `~/tfm_worktrees/nw-beta-r1-20261223` on VM101. HEAD `160fec9e259331798efe9aeeeabff88665d4bc79` (main), no remote; the package is applied and not committed. `READY_owner_notice_land.md` in the records speaks of the v2 draft's open marks and of its narrower wording of G1; this request has been corrected since (s621a's check, s623a's edits).
- **Records in that clone:** `docs/drafts/notice_writer_landing_prep_20261223/`, holding the records in the second table.
- **Boundary:** write nothing except your review file. Run anything under `/tmp`. Synthetic data only.

N = `utils/owner_notice.py`, Main = `tests/test_owner_notice.py`, S572 and S581 = the two `_attack_` files.

| File | Lines as landed | sha256, round 2 as delivered (g918a) | sha256 as landed (s602a: strip, part B, N3 test) |
|---|---|---|---|
| `utils/owner_notice.py` | 1720 (1733 as delivered) | `f871cbde70081889f5cdd8a552d2b4c4006a9446a2b5441acc7e8c8fab2a4d1f` | `368aff6c87d3cb435d9d29e7344d3254b100a3e30c8d40a8a985af8ff158f4b3` |
| `tests/test_owner_notice.py` | 2405 (2417 as delivered) | `0bc62f3cb0b5181e7317435e1e73b119d4cdbaf59ee4159ef58ee5028002f994` | `b7733c3f5ebdef700fcb1696a1a5a8e01621ed02b9ff0831b3a9955488bcb84a` |
| `tests/test_owner_notice_attack_s572a.py` | 353 (364 as delivered) | `c5ceba3064b433722d69f08f5842263759ed25727094adf05748835aeaab15d3` | `8dbaf6471662de50b76a4a8a9208caf0c7f130775572d0ee58677c1d825e9b3a` |
| `tests/test_owner_notice_attack_s581a.py` | 446 (372 as delivered) | `184cffebe459a768a037b2725b60411542589c1ee1a938eb67f30d781b66c7ad` | `d23a5024892823f098580459174b3b601cff063ea4df74606800b29f5d29a9dc` |

**These are the final hashes** (s602a, `READY_owner_notice_land.md`). With part B and the blocks in, s599a had: module `1a1dc4842e533c38fbde43eab7702e4259359b02eb2223125c205c46ccdcd75e`,
S581 413 lines `cb8e18ce7d7f43d2e15402481807a3eba99c3fc4a3aa21b1a85bc65995b76334`. Its `fallback_removal.diff` result for the module and the main suite equals the final hashes above.

| Record | sha256 |
|---|---|
| brief of the build, `nw_g914a_prompt.txt` | `4fc2c7a617a2116a515208d1bdf49ff24533629947df7af58e5672e0bb2190c5` |
| brief of round 1, `nw_g916a_prompt.txt` (holds the contract) | `bea5096d7d113d136c1ab586f84e68b88b1358e666ee8da7d5c4e040b4a699eb` |
| brief of round 2, `nw_g918a_prompt.txt` | `d3cc552f3fde75789b9bf2003958a60d45f0c7e0c31c56ffcac5583f6da4c4b3` |
| `READY_owner_notice.md` of round 1 (g916a) | `5ee5e6c5256a40e3573e8b915563d3f5959ddf655c1a3cdd3528e740bec0aadd` |
| `READY_owner_notice_r2.md`, before the lead's correction | `3b4250b64b614a4a9df25f6a54657c7453249a2dec241387b8957ebbfe79c3f6` |
| `fix1_tracked.diff` | `c04784c502833f84348225d5de11cf782da755f12d0d38877b97ba307c319062` |
| `fix2_tracked.diff` (does not hold the new S581 file) | `823c025f587dccdc767e9e93c973de4d003b4890872cbd58e4388873f6a11549` |
| `ATTACK_s572a.md` | `b569078ea0c2a8cf31d02016fada1e56490260ee5a0421a8fd6eccdfa6a800c1` |
| `ATTACK_s581a.md` | `90d3e28a984a99ceab82943f36901bbe8bf44276cac5322becae907936e5a979` |
| `ATTACK_s590a.md` | `20225e47a20b9df5d2ee53455117996216a145175d82b3dd6b8da62e23c42f7e` |
| `tests_s590a.py` | `5fe5e01cb1a7657783c342085b3cdca999e3cc2ea056aba89bc59f7fb117e9d7` |
| `partB_reader.diff` | `7d7e8eda6148f4484eddd9af94102e00e7a28d1eae660942a5e4e3da26324fc8` |
| `READY_s591a.md` | `1205411f79f8694252221b827ac6c94e92d52bfb95e826e5f57d5bd2cb8d31fa` |
| `CHECK_s597a.md` | `2e1c1f07f214efebf5dc6a811e1873159db382ab93ef9488e7f86f9152fd4582` |
| `CHECK_s592a.md` | `68ffe409cb2d44ada0177363745c06a8ffabd0d1adde758d99b089718359868d` |

s599a computed every hash. Every package sum file agrees, with one exception outside these tables: the build round's `gate.log` (g914a) does not match its sum line,
which is the hash of an empty file. The part B hashes come from applying the diff.

## What was built

The module appends one JSON line per notice to `predictions/owner_notices.jsonl`, reads the file back, and makes a safe copy for output.
**Nothing on main imports or calls it.** The v1 writer of B133 and B193 stays in use (`pool_contract.py:523-592`) and is not touched.
Built by Gemini (g914a), with two fix rounds (g916a, g918a). Attacked by Claude agents that wrote none of it: s572a, s581a, s590a. The reader edit is by s591a.

### The contract in short (round-1 brief, "The contract", sections 1 to 6)

| Section | What it fixes | In the code |
|---|---|---|
| Public API | `build_notice`, `owner_notice_for_grade`, `append_owner_notice`, `read_owner_notices`, `notice_for_output` | N:1082, :1102, :1494, :1606, :1666 |
| 1, 1a | The grammar of each value. No digest in any new line. A list over 1,000 items is cut, never refused | N:467-472, N:520-687 |
| 2 | The envelope. "The same notice" means equal canonical JSON of `identity`. Writing is strict, reading is lenient | N:1044-1079, N:1363-1420 |
| 3 | 17 codes, one row each: 13 from `build_notice`, three seal codes from a grade, and `ERROR_FIRST_SEAL_UNKNOWN`, refused for now. A v1 line counts as "already there" through B133's key, computed in memory only | N:715-1079, N:1102-1169 |
| 4 | Four codes: `NOTICE_BAD_RECORD`, `NOTICE_BAD_PATH`, `NOT_A_VERSION_NAME` (all `ValueError`) and `NOTICE_WRITE_FAILED` (`OSError`). No other text | N:254-268, N:334-343 |
| 5 | Name, folder, lock, one line per write, torn tail, syncs. `False` only after a sync in the same call | N:1194-1492, N:1494-1603 |
| 6 | Output: kept fields only; digests and nested ids dropped; a version id shown only when `released is True`, or with `practice=True` | N:1616-1719 |

Two places where the brief's text is older than a ruling:

- Section 5 items 7 and 8 still read "when this call created the file" and "if the file has no earlier sync on record". Point 1 replaced both: the folder is synced on every call.
- Public API item 4 lists no error for the reader. Section 4 names "the read" under `NOTICE_WRITE_FAILED`. The 9:42 PM ruling decides it: the reader reports the fixed write failure.

### The findings, one by one

**s572a, on the build**

| Finding | Now | Where | Test |
|---|---|---|---|
| F1 BREAK: one deeply nested line stopped reader and writer for good | Fixed. A line past 128 levels is skipped | N:249, N:441-464, N:1381 | S572:126; Main:2143; S581:242, :287 |
| F2, F3 GAP: `True` or `False` without a folder sync | Fixed (point 1) | N:1576-1577, N:1592 | S572:134, :141; Main:1473; S581:172 |
| F4 GAP: the hidden inner error held the path | Fixed (point 2) | N:334-343 and the callers, which raise after the handler | S572:156; Main:2045; S581:269 |
| F5 GAP: nested ids and digests of a read line were output | Fixed (point 3), widened by A3 | N:467-480, N:1616-1653 | S572:161; Main:2143, :2368 |
| F6 BREAK: raw exceptions for five kinds of input | Fixed | N:422-438, N:520-532, N:1053, N:1246-1268 | S572:177; Main:509, :2045, :2143 |
| F7 GAP: a pipe put in place after the check blocked for ever | Fixed (point 4) | N:1302-1335 | S572:199; S581:193 |
| F8 NIT: `1`, `1.0` and `True` equal in the identity check | Fixed (point 5) | N:400-419, N:1078 | S572:222 |
| F9 NIT: the label error keeps the id in its frames | **Stated limit** | N:1656-1663 | S572:229, a strict expected failure |

**s581a, on round 1**

| Finding | Now | Where | Test |
|---|---|---|---|
| A1 GAP: a memory or stack error on a good line skipped it, and the notice was written twice | Fixed for append. The line's own nesting is scanned first; any such error after that is `NOTICE_WRITE_FAILED` | N:441-464, N:1363-1420, N:1528-1571 | S581:71, :85, :287; Main:2325 |
| A2 GAP: a folder above the parent swapped during the call | **Stated limit** (9:06 PM) | N:1194-1231 | S581:116, a strict expected failure |
| A3 GAP: `grading_version_ids`, `Grading_Version_Id`, `version_id_2` were output | Fixed as approved: `version_id` anywhere in the key, any letter case. Other spellings are a **stated limit** | N:475-476 | S581:132, :343; Main:2368 |
| A4 NIT: a path object that returns a non-string | **Stated limit** | N:1249 | S581:159, a strict expected failure |

**s590a, on round 2.** (N1 to N3 here are s590a's names. They are not the transport's N1 to N5.)

| Finding | Now | Where | Test |
|---|---|---|---|
| G1 GAP: the reader dropped good lines with no error, in three steps | Fixed by s591a part B (9:42 PM): the reader now reports `NOTICE_WRITE_FAILED`. A raw error can still leave from four other steps (see Stated limits, G1) | N:1612, N:1363-1420; raw paths N:1608, N:1353-1357, N:1381, N:1613 | S581:369, :385, :395. Checked by s592a and s597a: HOLDS for the ruled line |
| G2 GAP, small: a raw `MemoryError` from the sync and write steps of append | **Stated limit** | N:1423-1487, N:1575-1593 | `tests_s590a.py`, `test_FAULT_G2_*`, not shipped |
| N1 NIT: four fallback blocks, a diff for two | Done at landing prep s602a | `READY_owner_notice_land.md` | |
| N2 NIT: READY's line numbers | Done at landing prep s602a, in its READY | `READY_owner_notice_land.md` | |
| N3 NIT: two mutants no shipped test kills (a split error on append answered as an empty file; a memory error while append reads the file) | Done at landing prep s602a: shipped; it kills both mutants | `READY_owner_notice_land.md` | S581:425 |

## Evidence

Who ran what: Gemini ran no test in round 1, because its Python had no numpy. s581a measured round 1. s590a measured round 2 in script and pytest form, with and
without the four blocks; no count differed. s591a measured part B in script form, with the blocks in place. s599a, who drafted this, ran no suite.

| Command | Round 2 (s590a) | With part B (s591a) |
|---|---|---|
| `python tests/test_owner_notice.py` | rc 0, 23 passed | rc 0, 23 passed |
| `python tests/test_owner_notice_attack_s572a.py` | rc 0, 19 run, 18 passed, 1 expected failure (F9) | the same |
| `python tests/test_owner_notice_attack_s581a.py` | rc 0, 17 run, 15 passed, 2 expected failures (A2, A4) | rc 0, 20 run, 18 passed, 2 expected failures |

As landed (s602a, VM101, numpy present, one file at a time, script and pytest form): `tests/test_owner_notice.py` rc 0, 23 passed; `tests/test_owner_notice_attack_s572a.py` rc 0, 19 run, 18 passed, 1 expected failure (F9); `tests/test_owner_notice_attack_s581a.py` rc 0, 21 run, 19 passed, 2 expected failures (A2, A4). The N3 test with part B and the strip: the split mutant fails it (`NoticeWriteError not raised`), the read mutant errors in it (raw `MemoryError`); the other two shipped suites stay green on both mutants.

- **Red first, part B:** the new test at S581:369 fails on the round-2 module (`NoticeWriteError not raised`). With `fail_on_resource_error=False` put back
  at N:1612, that test alone fails.
- **Mutants (s590a, round 2, blocks removed):** 49 of s581a's 52 are killed. M13, N08 and N15b survive; s581a read each as a second guard with the same
  answer. Of s590a's own mutants of the round-2 code, three survive the shipped suites. One gives the same answer; the other two are N3. With part B, only the flag
  mutant above and the two N3 mutants (s602a) were run.
- **Behaviour kept:** the stored lines and outputs of all 16 buildable notices, in six output modes, are byte-identical in round 1 and round 2.
- **v1 lines:** s572a ran the real grader and release code on synthetic roots. All 45 v1 notices were read back unchanged and all 45 keys matched. It produced 10 of the 12 damage codes.
- **Two writers:** eight processes, with main's v1 writer on the same file: 1,900 lines, 1,900 distinct, no torn line (s572a, on the build). s581a ran the
  shipped concurrency test at its full size on round 1, green.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. Append, the answer.** Can `append_owner_notice` (N:1494-1603) return `True` before this call's line, the file and the folder are synced? Can it
return `False` for a notice that is not in the file? Can one notice be written twice, outside the stated limits?

**Q2. The reader after part B.** Can `read_owner_notices` (N:1606-1613) still return fewer good notices than the file holds, with no error? Is the raw
`MemoryError` or `RecursionError` from the four other steps (limit G1) acceptable while nothing calls the reader? Must it be fixed before a caller is wired?

**Q3. The bracket scan** (N:441-464). Is there a line that it skips although the parser would find it within 128 levels, or that it passes although it is deeper?

**Q4. Output** (N:1616-1719). Can the output of a built or a read line hold a digest, or an unreleased version id with `practice=False`, outside the stated limits?

**Q5. Errors.** Does any public error of the module carry a cause, a context or any text beyond its code, except F9? Does any input that is not a stated limit give a raw exception?

**Q6. Paths.** Is A2 described correctly? Can the module hang on a special file, or write through a link in the last name of the path?

**Q7. The v1 match.** Does the key computed for the three seal codes (N:1102-1169) equal the one main writes (`pool_contract.py:523-562`) for every grade main can produce?

**Q8. G2.** Is a raw `MemoryError` from the sync or write steps acceptable as a limit while nothing calls the module? Must it be fixed before a caller is wired?

**Q9. The tests.** Does each strict expected failure (F9, A2, A4) fail for its stated reason and no other? Does the N3 test close both of its mutants?

**Q10. The stated limits.** The owner has ruled A2, F9 and main's v1 reader; for those, say only if the description is wrong. Is any other item in the list below a live objection for this landing, in which nothing calls the module?

## Stated limits (say if any is wrong)

**From the attacks**

- **A2.** The no-follow open covers only the last name of the path. If a folder above the parent is swapped for a link after the check, the line and the lock file land in the other
  folder and the call returns `True`. It takes someone with write access there, at that moment.
- **A4.** A path object whose `__fspath__` returns something other than a string gives a raw `TypeError`. Callers pass a `str` or a `Path`.
- **A3, the spellings not covered:** `versionid` and `versionId` (no underscore), `SHA256` and `Sha256` (capitals), `line_sha256_2`, and an id used as a key. In a read
  line, below the top level, these pass to output. No writer on main makes such a line.
- **G2.** A `MemoryError` in the sync or write steps of append leaves raw. The lock is freed. If the line was already written it stays, and the next call answers `False`.
- **G1, what is left (s592a B-G1, s597a B1).** The 9:42 PM ruling is met for the ruled step. In four other steps of the same read a raw `MemoryError` or `RecursionError` still comes out, not `NOTICE_WRITE_FAILED`: the path check with the open (N:1608, N:1341-1345), the byte read (N:1353-1357), the bracket scan (N:1381) and the copy into the result (N:1613). It never gives a short list, but a caller that catches only `NoticeWriteError` would miss it. Only the byte read was seen under a real memory shortage; the others were stubbed.
- **F9.** `NOT_A_VERSION_NAME` always has the label error as its context, and frames that hold the id. Python's normal traceback does not show it. Callers print the code, never locals.
- **A near-empty caller stack.** With about 14 frames or fewer left (15 or fewer for the reader, s597a), a raw `RecursionError` can leave the call. No duplicate is written.
- **Main's v1 reader** (`pool_contract.py:565-577` at this base; the older records say `:557-569`). It catches `ValueError` only, so one closed line nested deeply enough raises a raw `RecursionError`,
  also from the v1 writer (`:580-592`), on every later call. Not touched, by point 7. To-do row B207, added at landing.

**From the contract and the rulings**

- Two damages of one file whose line lists agree in the first 1,000 numbers and in the total give one notice.
- `..` in the destination, and hard links from another folder, are the caller's responsibility.
- `RECORD_WRITTEN` refused for a missing file still creates the folder and the lock file.
- `ERROR_FIRST_SEAL_UNKNOWN` is refused until the K4 brief sets `child_journal`.
- `file`, `record` and `arm_id` are output as they are, so a version id inside their text is shown.

**From the system**

- After a sync that really failed, Linux may report the next one as good.
- Two version names with the same time stamp get the same label.
- Importing the module needs numpy, through `utils/__init__.py`.
- Folders above the parent that the call creates are not synced.
- When the caller is itself inside an `except` block, Python sets the caller's error as the context.
- A very long stored number is skipped if the process lowers its digit limit.
- Power loss was not simulated, and the memory errors were put in by hand, except one real-shortage run of the reader (s597a). One machine, ext4, Python 3.10.

## Not asked

The contract's values and the rulings above. Moving the grader, the release or any other caller to this module: a later item. s572a's report lists what
would break there ("Wiring risks"). The v1 code on main. Nothing here measures hit rate. Your review is independent and not binding; the owner decides.
