# l050a: delta attack on item 7 (M1; B139, B200, B201), checker and Chapter 13 preview, fix round cx-lg07 (the last)

## Prior record

Base `684a012` (first command, matches the brief). `sha256sum -c --quiet SHA256SUMS_lead`: exit 0. The package applies on this base and all seven file hashes match READY.

**Searches run**
- `grep -rlE "B139|B200|B201|release-safe|pre-release|staged.label"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`: 17 files (`docs/TB_RULING_REQUEST_*` is inside the second pattern). I read only the opening of rows B139, B140, B200, B201 and B222 in the to-do list, not the other 16 files.
- `grep -rnE 'check_released'` over `scripts utils miner agents chapter_13*.py`; `grep -rlE` for the names of the changed modules over `tests *.py scripts utils miner agents`.
- `grep -niE 'counted test|commitments|independent schedule|governing commitment|uncounted'` over the package folder: no hit.

| Item | Label |
|---|---|
| No unreleased draw value or staged name is shown | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:423` (B139), `:484` (B200), `:485` (B201) |
| The findings of l040a | ALREADY RECORDED: `ATTACK_l040a.md` |
| `check_released` is on main, with no caller | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:499` (B222) |
| B1, G1 to G4, N8 to N10 below | NEW |
| Anything that changes a ruling | none |

**Not searched:** the host, the SER8 archives, the private repository, the ruling files under `logs/`, REV9, and project files outside the repository.

## Result

Both BREAKs of l040a are fixed. In the 344 cases the preview is never healthier than the ordinary dry run, apart from the six side files that READY names. Nothing leaks, and off is off.

**One BREAK remains, outside the 344 cases.** The preview reads the state of one record only: the newest draw, one arm. The same grading call finds errors on older draws and on other arms. The preview drops them and shows the healthy label.

### BREAK

**B1. An error on an older draw or another arm gets the healthy label.** `chapter_13_diagnostics.py:1092` (package line) reads `due_grade` only. Every stream of the 344 cases has one sealed draw and one arm, so the matrix could not show this. Both runs exit 0.

| Made-up stream | Ordinary dry run | Preview |
|---|---|---|
| Two sealed draws, the older record changed or unreadable | `"ERROR_MALFORMED": 1` in the counts | label |
| The older record's pool holds a bad value | `"ERROR_SEAL_DAMAGED": 1` | label |
| The older draw's known time is missing, or is before its seal | `"ERROR_SEAL_UNPROVEN": 1`, `"ERROR_NOT_FROZEN": 1` | label |
| Two arms, `g_arm` named, the other arm's record late, bad or stale | one error in the counts | label |
| Two arms, none named, `g_arm` first in the ledger, the other arm bad or missing | one or two errors | label |
| Ledger file lost after grading, pool abstained, no arm named (7 kinds of ledger damage) | `"ERROR_SEAL_DAMAGED": 1` | label |

- Same kind as l040a's B1: the error stands in the ordinary JSON, with no warning line and exit 0.
- Any damage passes out of sight at the next draw, because the newest draw moves on.
- READY's rule ("the label requires `GRADED_HIT`, `GRADED_MISS` or `ABSTAINED` and an empty warning list") is true. It does not say that only the newest draw and one arm are read. The label's own text says `DATASET AND SEALED GRADING ONLY`.
- **The case for GAP instead:** Chapter 13 reports on the newest draw by design, and a named arm is the arm asked for. No value is shown and no program reads the preview. One true sentence in READY would then be enough.

Runs: `output/states.txt`, `output/arms.txt`, `output/matrix_abstain_noarm.txt`.

### GAP

- **G1. Several arms and no `--sealed-arm`: the label, while the grader counts nothing.** The ordinary JSON has no primary arm and `counted_due` false. With `arm_b` first in the ledger the preview shows `arm_b`'s error; with `g_arm` first it shows the label. The order of the ledger decides.
- **G2. READY says no code matches `check_released`; on this base that is false** (`utils/dataset_release.py:539`, landed in this base's commit). READY's base is `7495239`. The outcome it draws, "release status unavailable even for a version already released", is still true, because nothing calls the check.
- **G3. Three of 27 new planted faults are not caught** (section 9). The one that matters is D17: the ordinary output could gain two keys and no new test would fail.
- **G4. READY does not say that a healthy new stream is shown as a fault.** The first draw, with no sealed pool yet, gives `ERROR_MISSING`. A back-fill version with the same newest draw gives `DUE GRADE UNSETTLED`. The ordinary run says the same in both cases.

### NIT

- N1 to N4 and N7 of l040a are unchanged and stated in READY. N5 and N6 are fixed.
- **N8.** A repeated key in the manifest is reported as `[M1] FAIL pointer manifest is valid JSON`. The refusal is right; the words name another fault.
- **N9.** An unfinished last ledger line gives the label. The ordinary run has no warning either, only `ledger_open_tail` with a line number.
- **N10.** `DUE GRADE MISSING` (no grade was found) and `ERROR_MISSING` (no pool was sealed) look alike.

## 1. The findings of l040a again

| l040a | Now | Run |
|---|---|---|
| B1 other error states get the label | **fixed** for the newest draw's record; the older-draw and other-arm form is B1 above | `matrix_original.txt`, `states.txt` |
| B2 "due grade unsettled" gets the label | **fixed** | `matrix_original.txt` |
| G1 six side files | not fixed, now stated, with the exit codes; the label says what it checked | same |
| G2 only one of two faults told | fixed | `matrix2_a.txt` |
| G3 repeated key in the manifest passes | fixed for `--predecessor` | `checker_more.txt`, `good_pubs.txt` |
| G4 bad outcome-known log understated | fixed: the state is shown and READY states it | matrix |
| G5 19 planted faults missed | fixed: 30 of 30 caught | `mutants_n.txt` |
| N1 to N4, N7 | not fixed, stated | `options.txt` for N2, N3, N7; N1 not run again |
| N5 wrong case count; N6 `FAIL` printed for unavailable | fixed | read; `good_pubs.txt` |

**Probes.** `matrix.py`, `off_real.py`, `options.sh` ran unchanged. `checker_more.py` ran with a helper I rewrote (`probes/pub_helper.py`), because the first attack's `probe_verifier.py` is not in the inputs. `mutants2.py`, `mutants_old.py` and `smallest.py` were adapted to the new lines. The first attack's own `probe_c13.py`, `probe_verifier.py`, `probe_cli.sh` and `compare_off.py` are not in the inputs and **were not run**.

## 2. The 344 cases

| Question | Answer |
|---|---|
| Preview healthier, side files left out | **0** |
| Preview healthier, side files | 96 (16 for each of the six), stated in READY |
| Exit codes differ | 84: 62 are 2 against 0, 22 are 99 against 0. As READY says |
| Files written by the preview | 0 |

Beyond the 344:

| Extra run | Cases | Healthier, side files left out |
|---|---|---|
| Random pairs of two faults | 948 | 0 |
| No arm named | 344 | 0 |
| Pool abstained | 344 | 0 |
| Pool abstained, no arm named | 344 | 1, plus 6 with only an error count (B1, last row) |

READY's two "same silence" cases (wrong `last_draw`, a folder in place of the grade file) hold as stated.

## 3. The list of good states

The grader has 13 states (`pool_contract.py:129-131`). All 13 are on one of the two lists. There is no state on neither list; an unknown one gives `UNKNOWN DUE GRADE STATE`.

| State | List | Right? |
|---|---|---|
| `GRADED_HIT`, `GRADED_MISS` | good | yes; a hit and a miss must look the same |
| `ABSTAINED` | good | yes. The grader returns it before it checks the seal time (`pool_contract.py:1240-1241`), so a late abstention looks healthy in both runs |
| `PENDING` | other | right. It cannot be the newest draw's state, because that draw is in the version. A pending next draw beside it keeps the label |
| `SUPERSEDED` | other | right; it is never chosen as the due grade (`chapter_13_diagnostics.py`, `for_due`) |
| `ERROR_MISSING` | other | right, but see G4 |
| `ERROR_MALFORMED`, `ERROR_VALUE` | other | right. A sealed malformed record becomes `ERROR_SEAL_DAMAGED`, which I saw. I did not reach either word as the shown state |
| the other five | other | right; each was reached and shown |

**Is a healthy stream shown as faulty?** Yes, in two cases, each with the ordinary run's own word:

| Stream | Preview |
|---|---|
| First draw, no ledger or an empty one | `ERROR_MISSING` |
| Back-fill version, same newest draw | `DUE GRADE UNSETTLED` |
| Dataset with no draw at all | exit 2, `INVALID GRADING DATA`; the ordinary run exits 2 too |
| An abstention; a pending next draw; a second record for one draw; one arm, not named | label |

A draw released as not counted gives `DUE GRADE MISSING` and `DUE GRADE UNSETTLED`; the ordinary run also warns.

## 4. Values, names, and what the words can tell

- **Leaks: 0.** No draw value, version name, digest, date, path, arm name or traceback in any preview or opted-in checker output, and nothing on stderr. The probes print "leaks" for two known false hits: the fixed words that begin with `ERROR_`, and `2000` inside the allowed time stamp `…T220000000000Z`.
- **A hit and a miss.** In the first matrix run they were the same in all 344 cases. In repeat runs a bad release-record line gave different words in 1 of 344 and 4 of 464 cases. That is the clock: the grader compares the file's time with the grade's time to the second. With both times fixed, 60 pairs gave 0 differences (`clock.txt`). READY explains it the same way.
- **No word, or pair of words, tells the outcome of the draw.** Some can tell that a pool was sealed and did not abstain (`COUNTED LEDGER LINE UNREADABLE`). That is about the pool, not the draw.

## 5. The checker

- **No good publication became refused.** 19 good forms, among them nested notes, non-English text, indented files, equal stamps and a long history: the same answer as today, or the stated "unavailable" for a root version and a practice lineage.
- Notes given as text instead of an object: today 0, with `--predecessor` 1. The publication contract asks for an object, so this is right. It was so before this round.
- Nine kinds of repeated key are refused with `--predecessor`, also inside `notes` and when written with an escape. Without that option they pass, as today, and with `--release-safe` alone they end in 2.
- **Publication and staging suites:** the same on both trees (section 9).

## 6. Who reads it

No program outside the tests uses the new options or words. The loop starts the orchestrator without them (`agents/watcher_loop.py:912-918`).

## 7. Off is off

**Yes.** 2,064 of 2,064 runs over 344 streams give the same exit code, stdout, stderr and files on both trees (times and paths masked). All 36 command lines without the full new option are the same too, `--help` included.

## 8. The withdrawn test

No line of the package or READY rests on it.

## 9. Planted faults and suites

| List | Planted | Caught |
|---|---|---|
| New, in this round's lines | 27 | **24** |
| l040a's list, adapted | 30 | 30 |
| The first attack's list (one adapted) | 35 | 35 |

Every one of the 27, with the test that caught it, is in `output/mutants_new.txt`. Caught: each good state dropped, `ERROR_STALE` or `PENDING` or an unknown or absent state counted as good, each of the warnings dropped, a raw finding printed, only the first or last fault told, the scope text left out, a changed exit code, the manifest check removed, the `UNAVAILABLE` mark removed.

| Not caught | Weight |
|---|---|
| D17 the ordinary run gains two new keys | off would not be off |
| D23 `--release-safe` alone refuses a repeated manifest key | a change of behaviour nobody would see |
| D27 a repeated key is refused only when the two values differ | small |

These were run against the three new test files only.

| Suite | Package | Base |
|---|---|---|
| `test_u5_grading_output`, `_verifier_chain`, `_verifier_release_output` | 31, 30, 6 passed | not present |
| `test_u5a_verifier_fixed_output`, `test_u5a_attack_s520a` | 13; 18 (3 skipped) | same |
| `test_u1_dataset_publication`, `test_u1_attack_s483a`, `_s489a` | 52, 29, 71 | same |
| `test_staged_label_u0`, `_attack_s526a` | 9; 17 (3 expected failures) | same |
| `test_dataset_release` | 40 | same |
| `test_stage_release_k3` | 13 of 13, one control failed | same |
| `test_b179_no_final_before_target`, `test_lost_receipt_b193` | 13 of 13; 14 | same |
| `test_c13_audit_result_g`, `test_outcome_known_k125` | 1 red each | same red |
| `test_b161_sealed_write_back`, `test_seal_damaged_b133` | 3 red; 54 of 56 | same counts |
| `test_grading_link` G13, G14, G41, G42, G44, G45, G57 | 7 passed | not run |

The reds named in the logs come from my setup: they need Git history or a second old tree, and an archive has neither. For B133 and the K3 control I compared counts, not names. Highest use 0.75 GB; no process was stopped for memory.

**Fixed paths.** None of these files contains `/home/michael/distributed_prng_analysis`. Pointer and ledger names in them sit under temporary folders. Set by me through the environment: `test_c13_audit_result_g.py:59`, `test_grading_link.py:77`, `test_b161_sealed_write_back.py:42`, `test_seal_damaged_b133.py:104-105`, `test_outcome_known_k125.py:57`, `test_stage_release_k3.py:71`, `test_b179_no_final_before_target.py:44` (`test_lost_receipt_b193.py:9` uses the same settings). Made by the test: `test_u5a_verifier_fixed_output.py:47`, `test_u5a_attack_s520a.py:97`, `test_u1_dataset_publication.py:141`, `test_u1_attack_s483a.py:67`, `test_u1_attack_s489a.py:87`, `test_dataset_release.py:104`, and `tmp_path` in the three new files. For the staged-label suites I rely on l040a's reading.

**Not run:** `test_loop_wiring`, `test_watcher_loop_lane_a`, `test_loop_entry_replay`, `test_practice_streams`, `test_s172_phase4_coordinator`, `test_chapter1_p0_corrections`, the other `test_grading_link` gates, and the other files that name a changed module.

## 10. READY, and what is left

| READY sentence | True as worded? |
|---|---|
| "The label requires `GRADED_HIT`, `GRADED_MISS` or `ABSTAINED` and an empty warning list" | true, incomplete (B1, G1) |
| "Warnings are projected from grader findings" | only seven of them; the error counts and `ledger_open_tail` are not (B1, N9) |
| 344 cases, 96 healthier rows, 62 and 22 exit differences, 260 equal | yes, reproduced |
| The hit/miss difference comes from the file time | yes, reproduced |
| "2,064 of 2,064 results equal" | yes, reproduced |
| 31, 30 and 6 tests; 30 of 30 faults | yes, reproduced |
| Repeated keys rejected in all three inputs | yes, with `--predecessor` |
| `check_released`: "no matches" | **false on this base** (G2) |
| Base `7495239` | the package was built on it; this base is one landing later |
| B139 to B201 at `TODO_CONSOLIDATED.md:421,482,483`; B140 at `:422` | moved by two lines on this base |

Not checked: the builder's red counts on the package before this round, and its `cmp` runs.

What is left, one line each. Unless marked "package line", the file is unchanged by the package.
- Only the newest draw's state is read: `chapter_13_diagnostics.py:1092` (package line).
- The ordinary run prints the newest draw: `chapter_13_diagnostics.py:1173` (package line).
- It prints the draw's date, session and grade state: `chapter_13_diagnostics.py:1162-1163` (package line).
- Its error text can carry a staged path: `chapter_13_diagnostics.py:1572-1586` (package line).
- The torn-line warning prints a path: `pool_contract.py:1626`.
- WATCHER starts the orchestrator in ordinary mode: `agents/watcher_loop.py:912-918`.
- WATCHER's own two messages: row B140, `docs/TODO_CONSOLIDATED.md:424`.
- `check_released` exists and has no caller: `utils/dataset_release.py:539`.

## 11. The smallest part that does the job

| Hunk | Needed? | Why |
|---|---|---|
| Checker: label, R0, public banner, withheld details, fixed parser text, `--release-safe` | yes | It is the requirement for the checker |
| Checker: reading the bytes once (`_read_snapshot`) | no for hiding | Ties the label to the checked bytes |
| Checker: alias check moved into a function | no for hiding | Lets P6 come after it |
| Checker: `--predecessor`, P6, `_unique_object`, the `UNAVAILABLE` mark | no | A check of history, not of display |
| Diagnostics: `--pre-release`, its parser, fixed words and exit codes | yes | It is the requirement for Chapter 13 |
| Diagnostics: quiet grading, state lists, warning words | no for hiding; yes if the preview reports faults | Without the grading, 168 of 580 streams that end without an exception would lose their fault text (`smallest.txt`) |
| Pool contract: `warn_torn` | as the row above | Only the quiet grading uses it |
| Orchestrator: fixed refusal | yes, small | Nothing starts |
| Three test files | yes | They hold the above |

## 12. For the advisor: what is left now that the rounds are used up

"State" is one sentence in READY, "cut" is removing the part, "rule" is the owner's decision.

| Left | Accident or on purpose | State / cut / rule |
|---|---|---|
| **B1** errors on older draws and other arms get the label | accident: READY and the tests know one draw and one arm | **rule**: accept it with a sentence, or not |
| **G1** several arms, none named | accident | state |
| **G2** `check_released` sentence and row numbers out of date | accident: main moved | state |
| **G3** three faults without a test | accident | state |
| **G4** a new stream or a back-fill shows a fault word | on purpose: the ordinary run says the same | state |
| Six side files not read | on purpose, named in READY and in the label | already stated |
| Wrong `last_draw`, grades folder, known folder | the ordinary run is silent too | already stated |
| N1 to N4, N7 | known | already stated |
| N8, N9, N10 | accident | state, or leave |
| `--predecessor` and P6 | on purpose, not needed for hiding | state: l040a records that the brief asked for it |

## How it was run

- Nothing here measures hit rate. No real dataset, pointer, ledger, seal, grade or prediction file was read. No package file was changed for good: every planted fault was put back and the seven hashes were checked at the end.
- Test files ran one process at a time. Probe scripts that are not test files ran up to five side by side, in the foreground, through `xargs -P`.
- One probe run was stopped by its own 100 s limit because of slow disk flushes. Its output was replaced by a full run in a memory-backed temporary folder.
- `matrix2_a`, `_b`, `_c` were made before `matrix2.py` gained its two settings (`NOARM`, `ABSTAIN`); without them it does the same.
- Two trees under `/tmp` and one scratch folder under `/dev/shm` were used. Both are removed.
