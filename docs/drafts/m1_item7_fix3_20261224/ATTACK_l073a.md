# l073a: last read of item 7 (M1; B139, B200, B201), package cx-lh07

## Prior record

Base `36c0a3b` (first command, matches the brief). `sha256sum -c --quiet SHA256SUMS_lead`: exit 0. The package applies on this base, and all seven file hashes match READY.

**Searches run**
- `grep -rlE 'B139|B200|B201|release-safe|pre-release'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`: 16 files (`docs/TB_RULING_REQUEST_*` is inside the second pattern). I read only the opening of the to-do rows B139, B200, B201 and B222, not the other 15 files.
- `grep -nE "older draw|primary arm|never.*label|ERROR_MISSING.*(stay|permanent|for good)" docs/TODO_CONSOLIDATED.md`: no row about the preview.
- `grep -rnE` for the changed programs, the new option and its words over the repository's `.py`, `.sh`, `.json` and `.service` files.
- `grep -rniE 'counted test|commitments|independent schedule|governing commitment'` over the package folder: no hit.

| Item | Label |
|---|---|
| No unreleased draw or staged name is shown | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:436,497,498` |
| The findings of l050a and Gemini | ALREADY RECORDED: `ATTACK_l050a.md`, `X-M1-ITEM7_R1_GEMINI_REVIEW.md` |
| `check_released` has no caller | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:513` (B222) |
| D17, D23 and D27 have no test | ALREADY RECORDED: l050a G3, Gemini Q4 |
| G1, G2, N1, N2 below; the other untested faults in G3 | NEW |
| Anything that changes a ruling | none |

**Not searched:** the host, the SER8 archives, the private repository, the ruling files under `logs/`, REV9, project files outside the repository.

## Result

**The fault is fixed, and the package can land.** In 4,200 random mixed streams and 62 named ones, the label never stood beside an `ERROR_` grade or without a primary arm. Four of the named streams hold a hand-edited grade line with a state the grader does not have, and those do get the label (G2). No unreleased value was shown, and off is off.

| | Count |
|---|---|
| BREAK | 0 |
| GAP | 3 |
| NIT | 6 |

No finding means that the package should not land.

### GAP

**G1. One old error can keep the label away for good, and READY does not say so.** READY says that an error in a distinct slot stays. It does not say that this can be permanent, or that the ordinary dry run can be clean at that time.

| Made-up stream, then healthy draws only | Ordinary dry run | Preview |
|---|---|---|
| One draw had no pool and was graded; five healthy draws follow | `ERROR_MISSING: 1` in the counts | `ERROR_MISSING`, still there after five |
| One pool was sealed late; five healthy draws follow | `ERROR_NOT_FROZEN: 1` | `ERROR_NOT_FROZEN`, same |
| Ledger line changed, graded, then its bytes restored | `ERROR_MALFORMED: 1` | `ERROR_MALFORMED` and `ERROR_SEAL_DAMAGED`, same |
| **Ledger lost, graded, then restored and graded again** | **clean: no error, no warning** | `ERROR_SEAL_DAMAGED`, same |

- Nothing replaces these slots. `ERROR_NOT_FROZEN` and `ERROR_MALFORMED` are final (`pool_contract.py:142-143`). A draw without a pool is graded only while it is the newest draw.
- So a stream that once missed one pool never shows the label again.
- It is the safe side: the preview says too little, never too much.

**G2. A state that is not one of the grader's words, and does not begin with `ERROR_`, gets the label.** A target-level grade line of another arm holding `"SECRET731"`, `"error_missing"`, empty (null) or `5` shows in the ordinary counts; the preview shows the label. The grader never writes such a state, so this needs a hand-edited grade file. For the newest draw the same state is caught (`UNKNOWN DUE GRADE STATE`). Line: `chapter_13_diagnostics.py:423-426` (package).

**G3. Eleven planted faults are not caught by any new test** (section 13). The code is right in each case; only the test is missing. Two matter:
- **F06:** errors counted only when stamped with the current grading version. An old final error would then disappear at the next draw, which is the fault this round repairs. The test for a saved error uses one version only.
- **F10:** file-level seal damage never carried from the grader. The test sets the flag by hand and does not run a damaged stream.

### NIT

- **N1. I could not reproduce READY's "2,100 of 2,100 equal" to the letter.** When a run ends in an unexpected error, the traceback quotes the source line. That line now reads `_read_grades_ex(grades_path, warn=warn_torn)`. Exit code, stdout and files are the same.
- **N2. A fault of the newest draw hides errors of other draws and arms.** With both, only the newest draw's word is shown. READY says so in its point 2.
- **N3. An unfinished last ledger line still gets the label.** Known (l050a N9). READY's Limits do not name it one by one.
- **N4. Several arms and none named gives `DUE GRADE UNSETTLED`,** the same words as for a real unsettled grade. READY says so.
- **N5. Lost receipts after grading:** the ordinary run is clean, the preview says `SEAL OR LEDGER DAMAGED`. It is right and stricter; READY's Limits cover it in general words.
- **N6. READY's base is `496fa25`, one landing behind.** That landing changed only `scripts/stage_release.py`, a new test and documents. None is a package path. The to-do rows READY cites have moved by two lines.

## 1. The earlier findings again

| Finding | Now | Run |
|---|---|---|
| l050a B1, all six kinds of stream | **fixed** | `states.txt`, `arms.txt`, `matrix_both.txt`, `cases.txt` |
| l050a G1, several arms, none named | **fixed** in both ledger orders | `arms.txt`, `cases.txt` |
| l050a G2, `check_released` sentence | fixed in READY | read |
| l050a G3, D17, D23, D27 | not fixed, D-names stated in READY | `mutants_l050a_list.txt` (24 of 27, the same three) |
| l050a G4, first draw or back-fill shows a fault | not changed, "documented genesis/backfill behavior" in READY | `states.txt` |
| l050a N8, N9, N10 | not changed | `good_pubs.txt`, `states.txt`, `cases.txt` |
| Gemini Q2 (finding 3), direct Python callers can get raw errors | not fixed, stated | read |
| Gemini Q3 (finding 2) | **fixed** | as B1 and G1 |
| Gemini finding 1, schema file missing in Prior record | fixed: READY cites it | read |
| Gemini finding 4, unguarded `print` of an owner-notice failure | not changed; the preview cannot reach it, because it never writes | read |
| Gemini finding 5, the draw is read though not used | not changed; nothing is printed | read |
| Gemini Q4, Q6 (finding 6), missing assertions | D23, D27 and the others stated; several draws and arms are now tested | read |

**Probes.** `states.py`, `arms.py`, `matrix2.py`, `good_pubs.py`, `clock.py`, `smallest.py` and `mutants3.py` ran unchanged. `off_real.py`, `options.sh`, `checker_more.py`, `mutants2.py` and `mutants_old.py` are not in the inputs. I wrote replacements for the first two. **The last three were not run,** so l040a's list of 30 faults and the first attack's 35 were not planted again.

## 2. Findings for the record

| Finding | Class | One sentence for the record |
|---|---|---|
| G1 | GAP | One graded error that nothing replaces, such as a draw with no pool, keeps the preview without its label for good, even where the ordinary dry run is clean again. |
| G2 | GAP | A hand-edited grade line of an older draw or another arm, whose state is not a grader word, does not remove the label. |
| G3 | GAP | Eleven planted faults have no test; the two that matter are errors of an earlier grading version and seal damage passed on from the grader. |
| N1 | NIT | With the option off, only a source line quoted in an error traceback differs. |
| N2 | NIT | A fault of the newest draw is shown alone, without errors of other draws or arms. |
| N3 | NIT | An unfinished last ledger line does not remove the label. |
| N4 | NIT | Several arms with none named is shown as `DUE GRADE UNSETTLED`. |
| N5 | NIT | Lost receipts are shown by the preview although the ordinary run is silent. |
| N6 | NIT | READY was written one landing earlier; no package path has changed since. |

## 3. The fault itself

| Run | Streams | Label with a grader error | Label without a primary arm | Label where the ordinary run shows a grading fault |
|---|---|---|---|---|
| Random mixed: 1 to 3 arms, 1 to 5 draws, late, stale, malformed or missing pools, lost and repaired files, grading in between | 4,200 | 0 | 0 | 0 |
| Named cases | 62 | 0 | 0 | 4 (all G2) |

- The probe reads what the grading call itself returned, not only what is printed.
- **Control:** with the round's checks switched off, the same probe reports 153 breaks in 300 streams.
- Each case the owner named was run: both orders of the ledger, the abstained line 1 with the ledger lost, an older error, an error of another arm.

**The 344 cases, four settings** (as they are; no arm named; abstained; both): healthier than the dry run 96 each time, all from the six side files that READY names. Files written 0. Exit codes differ in 84 (62 are 2 against 0, 22 are 99 against 0), as READY says. Another 1,392 random fault pairs: 0 healthier, 0 writes.

## 4. Too strict now?

**Not for healthy streams.** All 1,489 random streams built healthy, with a primary arm, show the label. So do the named shapes: one arm unnamed or named, two arms with one named, an older error graded again, a backlog of five, a next draw already sealed.

Where the ordinary run is clean and the label is missing:

| Case | Does READY say why? |
|---|---|
| Lost receipts after grading (5 of the 4,200) | in general words |
| Unreadable outcome log after grading | yes, a warning word |
| Ledger lost, graded, restored | **no** (G1) |
| Several arms, none named | yes |

A first draw with no pool shows `ERROR_MISSING`, as the ordinary run does. If that draw was graded, the word stays for good (G1).

## 5. The distinct slot

**It is the safe side, but the reason READY gives is not the whole story.** READY says replacement across slots is uncertain. For a ledger line whose bytes changed and were restored, that is fair. For a draw graded `ERROR_SEAL_DAMAGED` and later graded healthy under its line, the ordinary summary already treats it as settled, and the preview does not.

A second record for the same draw does not replace an error of the first: the grader marks it `SUPERSEDED`, and the error is the draw's own state in both runs.

## 6. Fixed words only

**Yes, on every stream.** I used a closed list without any mask: after the one allowed label object, each line must be a whole fixed word. In 688 runs of the 344 cases, 4,200 mixed streams and 62 named ones, nothing was outside the list and stderr was empty. An unknown error state prints `INVALID GRADING DATA`.

A hit and a miss gave the same output in all 344 cases. They differed in 2 of the 1,392 pairs, both with a bad release line. That is the clock effect l050a explained; with fixed times, 60 pairs gave 0 differences.

## 7. Exit codes

**No program reads the preview's exit code or its text.** Outside the tests the new option and its words occur only in the three changed programs. The loop starts the orchestrator without them (`agents/watcher_loop.py:914-927`). A later reader must read the text, because a fault and the label both exit 0.

## 8 and 11. Off is off

**Yes**, apart from the quoted source line (N1).

| Compared on both trees | Runs | Different |
|---|---|---|
| Ordinary dry run, saving run, both status commands, checker with and without `--quiet` | 1,944 on each tree | 8 on stderr |
| Command lines without the full new option | 36 | 0 |
| `--help` of the three programs | 3 | 0 |

The eight: four quote the changed source line; four are the torn-line warning, whose digest covers the time of the grade. Times and paths were masked. The orchestrator's `--once` was not in this comparison; its own suites cover it (section 13). Item 20's suite: 89 passed.

## 9. The import hunk

It keeps `previous_diagnostics_lock` and `PreviousDiagnosticsError` and adds four names. The orchestrator differs from main in this import and the two `--pre-release` places in `main()`, and nowhere else. Removing either of item 20's names is caught by its suite.

## 10. The mask

**It hides no leak.** The two flags came from the year `2000` inside the allowed time stamp (`staged-20000111T220000000000Z`). My closed list uses no mask and finds nothing in that case.

## 12. The withdrawn test

No line of the package or READY rests on it.

## 13. Planted faults and suites

| List | Planted | Caught |
|---|---|---|
| Mine, in this round's lines | 26 | **17** |
| l050a's list | 27 | 24 |

| Fault | Result |
|---|---|
| F01 only this run's new grades | caught by `checks_all_current_grades[older-error-persisted]` |
| F02 the whole history | caught by `[regraded-older-error]` |
| F03 only `ERROR_SEAL` states | caught by `[older-error]` |
| F04 only the primary arm | caught by `[other-arm-error]` |
| F05 target-level errors skipped | caught by `[abstained-ledger-lost]` |
| **F06 only errors of this grading version** | **not caught** |
| F07 only errors of the newest draw's session | caught by `[older-error]` |
| F08 recorded-only errors skipped | not caught |
| F09 text check on the state dropped | not caught |
| **F10 file damage never carried** | **not caught** |
| F11 file damage word dropped | caught by `fixed_words_for_other_findings[findings0]` |
| F12 no primary arm passes | caught by `[unnamed-first]` |
| F13 a named arm required | caught by `governed_dry_run_projection` |
| F14 unknown error printed raw | caught by `fixed_words_for_other_findings[findings1]` |
| F15 unknown error passed over | caught by the same |
| F16, F17 only the first, only the last error told | not caught, both |
| F18 the same word twice | not caught |
| F19 errors added beside a due fault | not caught |
| F20 file damage told beside an error | caught by `[abstained-ledger-lost]` |
| F21 the number of arms printed | caught by `[unnamed-first]` |
| F22 another word for no primary arm | caught by `[unnamed-first]` |
| F23 the ordinary run gains the four preview keys (as D17) | not caught |
| F24 the label kept beside a fault | caught by `b161_identity_in_normal_output...[False]` |
| F25, F26 item 20's imports lost | caught by `test_chapter13_previous_result`, both |

Eleven in all without a test: nine of mine, plus D23 and D27.

| Suite | Package | Base |
|---|---|---|
| `test_u5_grading_output`, `_verifier_chain`, `_verifier_release_output` | 42, 30, 6 passed | not present |
| `test_chapter13_previous_result` | 89 passed | not run |
| `test_u5a_verifier_fixed_output`, `test_u5a_attack_s520a` | 13; 18 (3 skipped) | not run |
| `test_u1_dataset_publication`, `_attack_s483a`, `_s489a` | 52, 29, 71 | not run |
| `test_staged_label_u0`, `_attack_s526a`, `test_dataset_release` | 9; 17 (3 expected failures); 40 | not run |
| `test_lost_receipt_b193`, `test_b179_no_final_before_target` | 14; 13 of 13 | not run |
| `test_stage_release_k3` | 13 of 13, control failed | same |
| `test_outcome_known_k125`, `test_c13_audit_result_g` | 1 red each | same red |
| `test_b161_sealed_write_back`, `test_seal_damaged_b133` | 3 red; 54 of 56 | same reds |
| `test_grading_link` G13, G14, G41, G42, G44, G45, G57 | 7 passed | not run |

The named reds come from my setup: they need Git history or a second old tree, which an archive does not have. I did not look into the K3 control beyond its count. Highest memory use 0.75 GB; nothing was stopped for memory.

**Fixed paths.** None of these files contains `/home/michael/distributed_prng_analysis`. Their pointer, ledger and seal files sit under temporary folders.
- Set by me through the environment: `test_c13_audit_result_g.py:59`, `test_grading_link.py:77`, `test_b161_sealed_write_back.py:42`, `test_seal_damaged_b133.py:104-105`, `test_outcome_known_k125.py:57`, `test_stage_release_k3.py:71`, `test_b179_no_final_before_target.py:44`; `test_lost_receipt_b193.py:9` names the same settings.
- Made by the test: `test_u5a_verifier_fixed_output.py:47`, `test_u5a_attack_s520a.py:97`, `test_u1_dataset_publication.py:169`, `test_dataset_release.py:104`, `test_staged_label_attack_s526a.py:374`, `test_chapter13_previous_result.py:132`, and `tmp_path` in the three new files.
- For `test_u1_attack_s483a`, `test_u1_attack_s489a` and `test_staged_label_u0` my search found no such line; I rely on l050a's reading.

**Not run:** `test_loop_wiring`, `test_watcher_loop_lane_a`, `test_loop_entry_replay`, `test_practice_streams`, `test_stage_release_u3`, the other gates of `test_grading_link`, and other files that name a changed module.

## 14. READY, and what is left

| READY sentence | True as worded? |
|---|---|
| "The label means the preview found a primary arm with a healthy newest-draw grade, no error in the grader's current view across all draws and arms, and no reported seal damage or projected grading warning" | yes, for the grader's own states (G2) |
| "A successful regrade in that same slot replaces its error" | yes |
| "A still-current error in a distinct slot remains a reason to withhold the label" | yes, but not that it can be for good (G1) |
| "The new outcomes exit 0" | yes |
| 344 cases, 0 leaks, 0 writes, 96 side-file rows, 84 exit differences | yes, reproduced |
| "2,100 of 2,100 equal" | not reproduced exactly (N1); my own set gives the same answer |
| 42, 89, 30 and 6 tests | yes, reproduced |
| Ten planted faults caught | M1 to M7, M9 and M10: yes, by the same kind of fault. M8 is caught where the word is chosen, not where the flag is set (F10) |
| `check_released` exists at `utils/dataset_release.py:539` | yes |
| Row numbers in `TODO_CONSOLIDATED.md` | moved by two lines (N6) |

Not checked: the builder's red counts on the package before this round, and its apply and byte-comparison runs.

What is left, on this base. "Package line" means the line in the package's version of the file.
- An error that nothing replaces keeps the label away: `chapter_13_diagnostics.py:1251-1255` (package line).
- A state outside the grader's words is passed over: `chapter_13_diagnostics.py:423-426` (package line).
- The ordinary run prints the newest draw: `chapter_13_diagnostics.py:1333` (package line).
- The torn-line warning prints a path: `pool_contract.py:1626`.
- WATCHER starts the orchestrator in ordinary mode: `agents/watcher_loop.py:914-927`.
- `check_released` has no caller outside its tests: `utils/dataset_release.py:539`.

## 15. The smallest part that does the job

| Hunk | Needed? | Why |
|---|---|---|
| Diagnostics: `--pre-release`, its parser, fixed words, exit codes | yes | Shows no unreleased draw |
| Diagnostics: quiet grading, state list, seven warning words | yes | Never healthier than the dry run |
| Diagnostics, this round: errors of all current grades | yes | l050a B1 |
| Diagnostics, this round: no primary arm | yes | l050a G1 |
| Diagnostics, this round: file damage flag | yes, small | Without it, lost receipts after grading would show the label |
| Pool contract: `warn_torn` | yes, small | Keeps a path off stderr in the quiet run |
| Orchestrator: fixed refusal and import | yes, small | Nothing starts |
| Checker: `--release-safe`, label, withheld details | yes, for the checker's own output | Not part of the Chapter 13 preview |
| Checker: `--predecessor` and P6 | no | A check of history, not of display |
| Checker: bytes read once, alias check moved | no for hiding | Tie the label to the checked bytes; let P6 come last |
| Three test files | yes | They hold the above |

## How it was run

- Nothing here measures hit rate. No real dataset, pointer, ledger, seal, grade or prediction file was read. Every planted fault was put back, and the seven hashes were checked at the end.
- Test files ran one at a time, never two at once. Probe scripts that are not test files ran up to five side by side in the foreground, some beside the one test file.
- Two trees under `/tmp` and one scratch folder under `/dev/shm` were used. All are removed, with one empty folder left by a suite. Four other empty `/tmp/b179_*` folders appeared during the run; I could not tie them to my runs and left them.
- To run the probes again: `off.py` and `vocab.py` need `MATRIX2` set to the path of l050a's `matrix2.py`; `mut.py` needs l050a's `mutants3.py`.
