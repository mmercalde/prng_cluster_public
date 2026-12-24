# ATTACK s589a on B161 fix round 1 (Claude build s588a)

**Result: no BREAK and no GAP. F1, F2 and F3 are fixed, and what the first attack (s582a) found to hold still holds.**
**Ready for Beta: yes.** B161 stays default-off. Five nits, none of which needs a change before Beta.
**Not covered:** `tests/test_hash_fields_b7_b9_b10_b11.py` was not run, as told. It has no result on this package and needs the VM101 proof.

Base: 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f (`git rev-parse HEAD` first: equal). Package: `package_b161_r1.diff`, sha256 `dca209b7649d...`.
Attacker: a Claude agent that wrote none of it, on the Kamrui, CPU only, 2026-12-22. Nothing here measures hit rate.
Proof and scratch folder: `~/s589a_scratch/`. Highest measured peak of one test command: 3156 MB (`test_grading_link.py`, five parts). My own session: 585 MB. No command was killed at the memory limit.

## Prior record

**Searches run** (worktree at BASE). Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/` (`docs/TB_RULING_*` covers `TB_RULING_REQUEST_*`).
Command: `/bin/grep -rl -- "<term>" S`, my own folder left out.

| Term | Files |
|---|---|
| `B161` | 4: the to-do list (rows B160, B161, B180 name it) and `READY_cx_b160_r3/r4/r5.md` |
| `study_name_mismatch`, `membership_hit is null`, `step1_sealed_grade`, `same_run_and_trial_listed_twice`, `prng_analysis.db in the working folder` | 0 |
| `'<' not supported` (in the to-do list, backlog, exchange and drafts only) | 1: `docs/drafts/item6_v1/ATTACK_s90cx-attack_20261204.md` |

**Documents read:** the fix brief, `RULING_2113.txt`, `READY_b161_fix1.md`, `ATTACK_s582a.md`, both diffs, the opening of rows B160, B161 and B180.

| Item | Label |
|---|---|
| F1, F2, F3 | ALREADY RECORDED (`ATTACK_s582a.md`; owner 9:13 PM) |
| N1 to N5 below | NEW |
| `--result-json` crash on a damaged ledger line | NEW, an older fault ("For the lead") |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling file, VM101, SER8, the private repository, the lead's board, the Codex and Gemini inboxes.

## Findings

| # | Kind | What | Where |
|---|---|---|---|
| N1 | NIT | The `study_name_mismatch` log line prints run, trial and rows, but neither study name. An entry with no name at all gets the same word | `database_system.py:602-606`, `:615` |
| N2 | NIT | `membership_hit` as text or a fraction is stored by truth value: `"0"`, `"false"` and `0.5` become 1. The fix did not change this line. Not reachable today: `pool_contract.py:1307` always sets true or false | `database_system.py:587` |
| N3 | NIT | READY's list of consumers leaves out three places the reason list also reaches: `chapter13_cycle_history.jsonl`, the `--result-json` file, and WATCHER's digest check of that file. I ran all three; none breaks | `chapter_13_orchestrator.py:648`, `:1249`; `agents/watcher_loop.py:966` |
| N4 | NIT | Two entries with the same run, trial **and** name cannot be told apart. The first listed is written. I found no Step 1 route that makes such a pair | `database_system.py:607-608` |
| N5 | NIT | One docstring line is 130 characters long | `database_system.py:575` |

## 1. The package

| Check | Verdict |
|---|---|
| `sha256sum -c SHA256SUMS_lead` | HOLDS: 12 of 12 OK |
| `package_b161_r1.diff` on BASE, against `package_b161.diff` then `fix1_only.diff` | HOLDS: the same git tree, `c0be62454eae5a8687e24812dfff67f43427cd59`, both ways |
| My worktree after all runs | The six package files equal that tree byte for byte |

## 2. F1: HOLDS

No sealed grade was written for a trial of another study in any case I tried.

| Case | Written | Reason for what is skipped |
|---|---|---|
| Old checkpoint, other study, its own trial finds nothing (attack case 0) | nothing | `study_name_mismatch` (8 rows) |
| Old checkpoint, other study, its own trial finds 5 rows (case 5) | its own 5 rows | `study_name_mismatch` (8 rows) |
| The same, entry order reversed | the same 5 rows | the same |
| New checkpoint, other study | Step 1 refuses the resume; nothing is published | none needed |
| Same study crashed and resumed twice, new checkpoints | all 3 trials, each its own | none |
| The same, old checkpoints | the 2 trials of the last run | `no_verified_trial_history_row` for the old trial (8 rows) |
| The study file deleted and another study given its name, old checkpoint | nothing | `trial_number_unavailable`: Step 1's own record check refuses to name the trial |
| Names that differ in case, leading or trailing space, newline, a NUL character, Unicode form (both directions), `%`, `_`, SQL text | nothing | `study_name_mismatch` |
| Empty or null entry name; empty history name (5 pairs) | nothing | `study_name_mismatch` |
| Equal names, also with a trailing space or an accent | written | none |
| The history row is not verified | nothing | `no_verified_trial_history_row` |
| A name SQLite cannot store (a lone surrogate) | nothing for the whole record | `write_sealed_grade failed: UnicodeEncodeError`; it does not raise. The same before the fix |
| Two entries, same run, trial and name | the first listed | `same_run_and_trial_listed_twice` (N4) |

A null history name cannot exist: the column is `NOT NULL` (`database_system.py:128`).

**Normal runs do not lose credit.** Step 1 sets the trial number and study name together: both proven, or neither
(`window_optimizer_bayesian.py:1267-1269`, `:1534-1535`). So no entry has a trial number without a name.
In the same-study case with old checkpoints the first trial's credit is lost. The study check does not cause that: the look-up before it finds no row.

**Consumers of the reasons.**

| Consumer | With the new word |
|---|---|
| The log line and `rows_skipped` in `write_sealed_grade` | Printed; its rows are counted |
| `_b161_write_back` and `result["steps"]["s140b"]` | Copied |
| `chapter13_cycle_history.jsonl`, and `--status`, which reads it | Stored; `--status` uses only the outcome. Run |
| `--result-json` and `read_once_result` | Stored and read back; its digest is right. Run |
| `agents/watcher_loop.py` (`c13_payload_sha256`, `check_grade`) | The digest is equal. Run. `check_grade` does not look at the steps. Read |
| `observation_console/` | It shows a synthetic history file and has no use of `s140b`. Read |
| **The table `step1_sealed_grade`** | No reader outside its writer and the tests |

Nothing branches on a reason word.

## 3. F2: HOLDS

| `membership_hit` | Stored |
|---|---|
| null | nothing, no table, reason `membership_hit is null` |
| key missing | nothing, reason `write_sealed_grade failed: KeyError: 'membership_hit'` |
| 0, 0.0, empty text | 0 |
| 1, 1.0, 2, -1, 0.5, NaN, `"1"`, `"0"`, `"false"` | 1 (N2) |

A later reader of the table gets only the integer 0 or 1. The column is `NOT NULL`.
A null does not block a later true grade: I sent a null and then the real grade for the same record, and the real one was written (3 rows).

## 4. F3: HOLDS

Each case is a separate process, with a watch on every file opened for writing and every database opened.

| Started in | Database missing | Database present |
|---|---|---|
| Repo root (a clone) | nothing opened, nothing made | 3 rows |
| Temp folder | the same | 3 rows |
| Through a linked working folder | the same | 3 rows |
| Read-only folder | the same | nothing written, `attempt to write a readonly database`, no crash |
| The working folder deleted while running | the same | not tried |
| `prng_analysis.db` is a link to nowhere | the same; the target is not made | not applicable |
| `prng_analysis.db` is a link to a real one | not applicable | 3 rows |

| `prng_analysis.db` is there, but | Result |
|---|---|
| has no `step1_trial_history` table, or is a 0-byte file | the tables are made in that file, nothing is written, `no_verified_trial_history_row` (READY's stated limit) |
| is a folder, or is not a database | nothing written, one logged reason, no crash |

No case made a new file, apart from SQLite's own side files next to an existing database.
The real command with the switch on in a folder without the database: exit 0, no database made, the reason is printed.

**The fixes are what turns these green:** on the package before the fix, 31 of my tests failed: 22 on F1, 2 on F2 and 7 on F3.

## 5. Switched off: HOLDS

| Comparison with BASE | Result |
|---|---|
| The builder's g9 (in the 52) and G53 (in `test_grading_link.py`) | passed |
| The first attack's every-file test | passed, 3 of 3 alone and again in the full run |
| GA2, default files against `2eb65de` | passed |
| Mine: real command, sealed, a miss, a database present | exit 0 on both; 17 files equal; the database is byte for byte unchanged |
| Mine: real command, sealed, a damaged ledger line | exit 99 on both; 15 files equal |
| Mine: real command, legacy source, no draw history file (an error cycle) | exit 0 on both; 8 files equal |

My three compare exit code, stdout, stderr and every file. Before comparing I mask times, durations, process ids, folder names, code line
numbers in tracebacks, and `payload_sha256`, which covers the times. The line numbers do differ, because the package adds lines.

## 6. The fix diff, hunk by hunk

| File | Hunk | Belongs to |
|---|---|---|
| `chapter_13_orchestrator.py` | `:78` constant `STEP1_DATABASE` | F3 |
| | `:364` missing-file check; the constant passed to the database class | F3 |
| `database_system.py` | `:570` docstring | F1, F2 |
| | `:570` null check | F2 |
| | `:588` study check, and the duplicate check moved after it | F1 |
| `tests/test_b161_sealed_write_back.py` | `:9` "g1-g29" | F1, F2, F3 |
| | `:121` four mutants | F1, F2, F3 |
| | `:701` g16 gets a database | F3 (without it the test stops at the new reason) |
| | `:720` g27, g28, g29 | F1, F2, F3 |
| | `:938` g26 | F1 |

Nothing is "not asked for". Moving the duplicate check is what the first attack recommended.

## Counts against READY

| Suite | READY | Mine |
|---|---|---|
| `test_b161_sealed_write_back.py` | 52 passed | 52 passed |
| `--mutants` | 36 of 36 killed | 36 of 36 killed; the table of mutant and killing test is identical |
| `tests_s582a.py` | 58 passed, 3 red | 58 passed, the same 3 red |
| `test_grading_link.py` | 61 passed, red G61 | the same, the same assertion text |
| `test_grading_code_gates.py` | all pass, all mutants killed | the same |
| `test_c13_audit_result_g.py` | 10 passed | 10 passed |
| `test_b160_step1_run_identity.py` | 20 passed | 20 passed |
| `attack_s386a`, `s388a`, `s390a` | 6, 10, 6 passed | 6, 10, 6 passed |
| `test_seal_damaged_b133.py` | 56 passed | 56 passed |
| `test_lost_receipt_b193.py` | 14 passed | 14 passed |
| `test_b183_ledger_header.py` | 18 passed | 18 passed |
| `test_hash_policy_b1_b6.py` | 11 of 12, red ENC | the same, ENC again 3 calls against 4 |
| `test_step1_b123_published_trial_config.py` | 530 passed | 530 passed |
| `test_hash_fields_b7_b9_b10_b11.py` | not run | not run, as told |
| `tests_s589a.py` (mine) | | 66 passed |

**The 3 reds of `tests_s582a.py` are the fix working.** Two are expected failures that now pass. The third asserts that the empty database **is** made.
My file holds the turned-around versions.

The four new mutants, by killing test: F1a g26, F1b g27, F2a g28, F3a g29.
I did not rerun READY's claim that the older 43 cases do not kill them. G61 and ENC were not rerun on BASE; the first attack did that.

## For the owner

1. **A history row or entry with an empty study name** (READY's one question). Recommendation: keep the skip, as built. No Step 1 route I read writes such an entry, so nothing is lost.
2. **N1, the log line without the study names.** Recommendation: leave it for now, and add both names when the switch-on is built. The run id and trial number are enough to look them up.

## For the lead

- **READY's "Stopped on"** (one failure of the every-file test before the fix). The explanation fits: that test does not mask a time stamp inside files. It passed in all 4 of my runs. Going on was reasonable.
- **An older fault, not B161's.** With `--result-json` and a damaged ledger line, Chapter 13 ends with exit 99 and writes no result file:
  `TypeError: '<' not supported between instances of 'str' and 'NoneType'` in `_canonical_sha256`. BASE does the same.
  NEW: the one prior-record hit for that error text is another fault (a filter setting given as text).
- **How it was run:** each test command in its own `systemd-run` scope of 4 GB, started above 6 GB available (lowest 17550 MB), one test file at a time. Long files were split into parts inside that one limit. Short edits, git commands and file compares ran outside those scopes.
- **My own test file was corrected once.** Its first run had 12 failures, all from my harness (a database name read as bytes, and masks for traceback line numbers and `payload_sha256`). No package code was changed.
- My worktree holds the applied package, unedited, and this folder.

## Commands and output

`S=~/s589a_scratch`; the helper scripts are copies of the builder's with the folder changed; every log is in `S/logs`.

```
git rev-parse HEAD                              9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f
sha256sum -c SHA256SUMS_lead                    12 OK
git write-tree (both ways)                      c0be62454eae5a8687e24812dfff67f43427cd59, twice
all.sh: parts.sh b161 3                         18+17+17 passed
        parts.sh s582a 3                        2+0+1 failed, 19+20+19 passed
        mut.sh                                  MUTANTS 36, 36 KILLED, 0 SURVIVED
        off.sh                                  1 passed, three times
        a386 / a388 / a390                      6 / 10 / 6 passed
        parts.sh b160 3                         7+7+6 passed
        rest.sh: gl 5                           13+13+12+12+11 passed, 1 failed (G61), peak 3156 MB
                 c13 (G_BASE_ROOT = 2eb65de)    10 passed, 0 failed
                 b133 4 / b193 3 / b183 4       56 / 14 / 18 passed
                 hp / gcg                       gates: 11/12 PASS (ENC) / ALL PASS, ALL MUTANTS KILLED
        parts.sh b123 4                         133+133+132+132 passed, peak 990 MB
cap.sh mine.log   (first run of my file)        12 failed, 53 passed (harness faults, see above)
cap.sh mine2.log  (corrected)                   65 passed, peak 617 MB
cap.sh old.log    (package before the fix)      31 failed, 34 passed
cap.sh final.log parts.sh final 3 tests_s589a.py    22+22+22 passed, peak 1750 MB
```
