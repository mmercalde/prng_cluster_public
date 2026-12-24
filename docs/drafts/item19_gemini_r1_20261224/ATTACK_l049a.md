# l049a: delta attack on M1 item 19 (row B176), set-up of the seal files, fix round 1 (cx-lf19)

## Prior record

**Searches run** (worktree HEAD `c33d31d`, which is `main` as given):

- `git grep -l -i -E '\bB176\b|item 19|seal-file setup|_is_known_empty|outcome-known-setup' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_REQUEST_*` is covered by `TB_RULING_*`).
- `grep -rnE "outcome_known_backfill|_is_known_empty|outcome_known_setup|is_setup_header|outcome-known-setup"` over all `*.py *.json *.sh *.md *.service` of the tree, for callers.
- `git grep -nE "\bU[478]\b"`, `children\.jsonl|def .*owner_notice|closing_line` over code, for the four parts not built.
- Read in full: `package_lf19.diff`, `READY_lf19.md`, `delta_since_lh19.diff`, the first attack's report and probes.

**Found:** B176 (`docs/TODO_CONSOLIDATED.md:464`), B183 (`:471`), B129 (`:417`); Beta X-B183-LEDGER-HEADER R1 Q1, Q5, Q6; the first attack l023a.

| Item here | Label |
|---|---|
| GAP-1, a file cut back to its header line reads as empty in K4 | NEW as a measurement. That a header-only file is the empty state is ALREADY RECORDED (B183 ruling (b); B176) |
| GAP-2, Package A opens K4 while three of its checks are stubs | NEW. The stubs themselves are ALREADY RECORDED (B176, "the rest of part 2") |
| GAP-3, the publisher checks no other sign of a seal | ALREADY RECORDED (l023a GAP-2; READY) |
| GAP-4, nothing checks a set-up stream afterwards | ALREADY RECORDED (l023a GAP-3; O1 in B183; READY) |
| GAP-5, planted faults the package's tests miss | NEW |
| NIT-1 | ALREADY RECORDED in part (l023a NIT-1); the remaining cases are NEW |
| NIT-2 to NIT-6 | NEW |
| Anything that changes a ruling | none |

**Not searched:** the host, SER8, the private repository, the raw ruling file, REV9, the U4/U7/U8 designs, project files outside the repository.

## Result

**BREAK 0, GAP 5, NIT 6.** The fix round did what it says. All six test files are green on main, on Package A and on the full package.

**Package A can land alone: yes**, with one condition: nobody puts a header into a stream's files by hand before the rest of B176 exists (GAP-2). No code on main writes a header, so its landing changes nothing for today's streams.

**The set-up module has no caller and does not meet the requirement by itself.** Carrying it is safe only while nothing calls it.

Inputs: `SHA256SUMS_lead` all OK, 17 files. Both diffs apply on this base with `--whitespace=error`; the five file hashes match READY.

## 1. The first attack's findings, run again

Its probe file: main 29 failed / 5 passed / 68 skipped (as before); this package **92 passed, 10 skipped, 0 failed** (9 failed before).

| Old finding | Now | Shown by |
|---|---|---|
| BREAK-1, hook lost its `path` argument | **fixed** | A01, A02; s439a, s445a, s450a green on both trees |
| GAP-1, import hides the GPUs | **fixed** | C15; `run_probe_setup.txt` A |
| GAP-2, publisher ignores other evidence | **not fixed**, now stated as a limit in the docstring and READY | `run_probe_left_out.txt`: nine kinds of evidence, all `PUBLISHED`; same output as last time |
| GAP-3, damage after set-up seen only by a validator nobody calls | **not fixed**, stated as a limit | same file: same output as last time |
| NIT-1, "may be incomplete" with nothing written | **changed**: right for a missing `predictions/`, wrong for eight other cases (NIT-1 below) | C14; `run_probe_setup.txt` D |
| NIT-2, `None` leaks `TypeError` | **fixed** | C02 |
| NIT-3, year 1 overflow | **fixed** | C04 |
| NIT-4, READY's opening line and short sha | **fixed** | reading |

Fixed 5 of 8, changed 1, open 2.

## 2. Package A alone

`probe_reader.py`: 39 shapes on ledger, receipts and floor log, dry and `--write`, 234 runs of K4. On main none is accepted. On the package:

- **No refused run changed a file. No dry run changed a file.**
- Refused on all three files: cut (with or without LF), doubled, on line 2 or 3, spaces, CRLF, BOM, NUL bytes, blank line after, torn line after (open or closed), bad date, other version, 0 bytes, missing.
- Accepted: 10 runs.
  - A file cut back to exactly its header line, on each of the three files (6 runs). This is GAP-1.
  - Two floor-log shapes with a closed torn line beside a good row (4 runs). They read as records, not as empty; K4 already tolerates a closed torn line in the floor log. NIT-6.
- Every one-byte change of the header, 23,715 per file: 88 accepted, all of them another valid digit in the time. The file is still an empty file with an approved header. Only the validator can see it, because it knows the recorded time.

### GAP-1. A ledger or receipts file cut back to its header line reads as empty
Input: headers everywhere, and a stream that has been sealed. If the receipts file loses its rows but keeps line 1, `BACKLOG_CLOSED` becomes exit 0. With `--write` K4 then appends floor lines (4 in the probe) for dates before the first sealed target. If the ledger is cut the same way, no target limits the end date either. If only the ledger is cut, the receipt still gives `BACKLOG_CLOSED`.
The bytes are identical to a real empty file, so a reader cannot tell. It follows from the ruled definition of empty and is not a coding fault. **READY does not state it**: it names only the missing completion record and the 0-byte lock.
Where: `scripts/outcome_known_backfill.py:149-151` of the package.

### GAP-2. Package A takes away K4's last stop while three checks are stubs
On main K4 refused all 691 runs I tried (234 damaged, 436 without a header, 21 mixed). With Package A, three header-only files and a lock are enough for K4 to write. `_closing_line_state`, `_first_seal_state` and `_floor_log_mark` still do nothing (`scripts/outcome_known_backfill.py:86-103`).
Run: headers plus a retained `pool_grades.jsonl`, `release_record.jsonl` or `children.jsonl`, `--write`: exit 0, 4 lines written, each time.
No code on main can make such a stream, so this needs a hand-made header. READY's "Package A is independently usable" needs that condition beside it.

## 3. The six test files

One file at a time. Failing names: none on any tree.

| File | main | Package A | full package |
|---|---|---|---|
| `tests/attack_s439a/test_attack_s439a.py` | 172 P, 6 S | same | same |
| `tests/attack_s445a/test_attack_s445a.py` | 238 P, 2 X | same | same |
| `tests/attack_s450a/test_attack_s450a.py` | 46 P, 4 X | same | same |
| `tests/test_k4_outcome_known_backfill.py` | 75 P | 98 P | 98 P |
| `tests/test_b183_reader_survey.py` | 11 P, 3 X | 16 P | 16 P |
| `tests/test_outcome_known_setup.py` | absent | absent | 88 P |

**`test_known_empty_seam_is_patched_only_by_tests` is green in a clean tree.** With the first attack's probe file copied into main's root it fails, and the assertion names that file. READY's explanation is right.

Fixed paths: none of the files holds `/home/michael/distributed_prng_analysis`. Their `daily3`, ledger and seal names sit under a temporary folder: s439a `make` `:111-124`, s445a `make` `:146-148`, s450a `stream` `:62-77` (all from `tmp_path`), K4 suite `:71-83`, survey `_sealed` `:48-51` and `tmp_path`, set-up suite `root` fixture `:32-36`, l023a `:28-32`.

Not run: `tests/test_b183_ledger_header.py`. It imports no changed module, reads an old commit through git (absent in an archive tree) and writes under the repository's `data/`.

## 4. The set-up module

- **Caller: none.** Only its own test imports it.
- **Import:** no change to environment, folder, path, umask, signals, locale, logging, threads or open files. Python's warning filters change, because `utils/__init__.py` imports numpy; every module in `utils` does that.
- **Kill** (SIGKILL before and after each open-create, fsync, link and unlink, and with half a file on disk): 63 kills. A set validated only once all six files were complete and the temporary name was gone. No repeat run changed a byte. A repeat succeeded only where nothing had been written.
- **Second run beside it:** at all 21 points where I started one, exactly one run won and the set was valid. 60 rounds of four threads: one winner each, no leaked exception.
- **After a kill, K4 accepts the half-finished set** from the moment the first three files exist, even with no completion record. K4 as a whole still stops while the lock is missing; once the lock exists it does not. Part of GAP-4.

### GAP-3. The publisher checks only its own seven names (open, recorded)
### GAP-4. After set-up, a lost or damaged set still binds fresh (open, recorded)
`agents/watcher_loop.py:494-514` and K4 `_run` (`:307-344`) never call the validator.

## 5. READY's table of parts not built

| Part | File and line on this base | "Waits on" | Unsafe if only this package lands and somebody sets up by hand |
|---|---|---|---|
| Set-up command and preflight | `stage_release.py:113-135`, `watcher_loop.py:677,1129`, `outcome_known_backfill.py:86-107`: right | Right for U7 and U8, which are absent here. Incomplete for U4: the shared owner notice writer is already on main (NIT-3) | The publisher runs beside grades, a release record, a binding, an open cycle, even in a tree with the real-tree alias |
| Set-up-required check | `watcher_loop.py:494-514`, `outcome_known_backfill.py:307-325,375-378`: right | Plausible; the U4/U8 interfaces were not available to check | 0-byte ledger beside header-only receipts binds fresh; total loss binds fresh; K4 writes on a half-finished set |
| Command acceptance | `:280` is right for main. `:308` is the package's line, though the column says "today's base" | Right | Nothing extra; there is no command |
| Activation handoff | `docs/TODO_CONSOLIDATED.md:411,458` are **wrong** here: rows B123 and B167. B129 is `:417`, B176 is `:464` | Right | No written order of steps, so K4 or intake could run between the files |

A set-up by hand should therefore not be done on any stream until the first two parts exist. That is READY's own position.

## 6. Off is off

436 K4 runs on streams with no header (all combinations of 0-byte, missing, good, closed torn, open torn and junk for the three files, dry and `--write`, plus help and wrong options): **exit code, output, message and files are identical on main and on the package.** No new option or switch exists. The only differences are for files that hold the approved header, as ordered.

## 7. The withdrawn test

`grep -niE "counted|commitment|independent schedule|governing"` over both diffs and READY: **no line.** Nothing rests on it.

## 8. Planted faults

39 faults in changed lines; the package's own tests caught **24**. Full list: `run_plant_k4.txt`, `run_plant_setup.txt`.

| Fault | Package's tests | First attack's probes |
|---|---|---|
| K1-K7, K9-K11 (reader) | caught, 10 | |
| K8 header with a CR accepted when rows follow | **not caught** | caught, B02 |
| S1-S4, S6, S8, S17, S18, S23-S28 (module) | caught, 14 | |
| S7 validator ignores the root | **not caught** | caught, C10 |
| S13 FIFO blocks | **not caught** | caught, hangs |
| S14 relative root | **not caught** | caught, C13 |
| S15 no read-back | **not caught** | caught, C08 |
| S19-S22 time without offset, blank owner, short revision, wide stream id | **not caught** | caught, C01 |
| S9 lock may hold more than the header | **not caught** | not caught |
| S10 hard links accepted; S12 links followed on reading | **not caught** | not caught |
| S5 pending record ignored; S11 links followed on creating; S16 no final validation | **not caught** | not caught; likely harmless, another check covers each |

### GAP-5. 15 faults pass the package's own tests
For Package A only K8 matters: `test_refuses_damaged_header_or_remainder` tests a CRLF header alone, never one with a good row after it. The code itself is right (the probe's `crlf` runs and B02). The rest concern the set-up module; nine of the 15 are covered by probes the package did not take over.

## 9. READY, sentence by sentence

**True by my runs:** the counts for main and the fixed package; `a-red` 6 F / 10 P and `red` 8 F / 80 P with the same names; `attack-red` 9/83/10; `attack-green` 92/10; the lh19 table (s439a 120 F, s445a 150 F; s450a 36 F here and 37 F there, the extra one being the probe file in the clone); both patches apply alone; 30 paths in its search; all hashes; "a zero-byte ledger beside header-only receipts can bind fresh"; "existing streams continue".

**Not true or not complete as worded:**

| Sentence | What is wrong |
|---|---|
| "Package A is independently usable." | True to land. For use, it leaves out GAP-2 |
| "The K4 readers can also accept intact headers alongside a missing completion record or a zero-byte lock." | True, and leaves out GAP-1 |
| Cites of `docs/TODO_CONSOLIDATED.md:411,458,465` | Right at `b7c5e93`, wrong at `c33d31d` |
| "Location on today's base" | The base is `b7c5e93`. No changed or cited code file differs between the two; the to-do list does |

**What is left:**

- Set-up command and preflight: new `scripts/outcome_known_setup.py`; stubs at `scripts/outcome_known_backfill.py:86-103`.
- Check that set-up is required: `agents/watcher_loop.py:494`, `scripts/outcome_known_backfill.py:307`.
- Command tests: beside `tests/test_k4_outcome_known_backfill.py:280`.
- Activation step: B129 row, `docs/TODO_CONSOLIDATED.md:417`.
- Creating `predictions/`: listed in READY now; `utils/outcome_known_setup_state.py:45-48` of the package refuses without it.

## 10. The smallest part that does the job

| Hunk | Needed for the requirement? | Why |
|---|---|---|
| `outcome_known_backfill.py`, `_is_known_empty` | **yes** | A header-only file reads as empty |
| `outcome_known_backfill.py`, skip on line 1 | **yes** | Without it K4 refuses the file after the first record |
| `test_b183_reader_survey.py` | **yes** | Three strict expected failures would turn red once the readers work; row B176 orders the change |
| `test_k4_outcome_known_backfill.py`, damage cases and command-line test | **yes** | They cover the two code hunks |
| `test_k4_...`, fixture moved from 0-byte files to headers | no, but useful | The old fixture still works; s439a, s445a and s450a keep that form |
| Set-up module, publisher | **not yet** | "Set up on purpose" needs the command; alone it does nothing |
| Set-up module, validator | **not yet** | Its two callers are not built |
| Set-up module, pending name plus link and unlink | no | By reading: the validator compares the completion record byte for byte, so a half-written one is refused without this step |
| `test_outcome_known_setup.py` | with the module only | |

**Package A is the smallest part that does a job now.** The module can wait for its command.

## NITs

1. **"May be incomplete" with nothing written** still appears for: root `None`, root missing, root is a file, `predictions` is a file, `predictions` is a link, `predictions` not writable, root not searchable, no account entry for the user (also a NUL in the root). `utils/outcome_known_setup_state.py:205-206`.
2. **READY's to-do line numbers are out of date** on this base (section 5).
3. **READY does not say that the shared owner notice writer is on main** (`utils/owner_notice.py`, `b11ce2f`), nor that `child_states` already reads `children.jsonl` in `agents/watcher_loop.py`.
4. **If `predictions/` is replaced while the publisher runs, it returns success** with a path where there is no file; the six files are in the moved folder. Needs somebody to move the folder at that moment.
5. **`tests/attack_s450a/test_attack_s450a.py:305-306` becomes out of date:** "no seal-file state lets a write run proceed today" is no longer true with headers.
6. **A floor log whose header was torn and then closed, with a good row after it, is accepted.** It is not read as empty. The tolerance is older than this package; READY does not say it also covers the header.

## How it was run

- One process at a time, except once: a replay of the older package's s445a was moved to the background by the tool at its time limit, and s439a started beside it in the same tree. I threw that s439a result away and ran it again alone (the result in section 3). The overlapped replay itself gave READY's numbers. My first reader probe was also moved to the background; I stopped it and ran it again.
- Peak memory of the whole job about 0.5 GB. No memory kill.
- After the first runs, made-up files were put in `/dev/shm` instead of `/tmp`, because disk syncs were slow. Syncs were therefore not tested against a real disk there; the kills test the order of the steps, not a power cut.
- Two trees (`/tmp/l049a.uPRj9o`) and one scratch folder (`/dev/shm/l049a_tmp`); both were removed at the end, and I checked that they are gone.
- No package file was changed outside my trees. No fix is written here. Nothing here measures hit rate.

Files: `probe_reader.py`, `probe_setup.py`, `plant.py`, `run_one_suite.sh`, and their output `run_*.txt`.
