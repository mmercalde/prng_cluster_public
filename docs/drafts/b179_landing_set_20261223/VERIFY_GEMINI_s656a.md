GEMINI FINDINGS: 3 confirmed, 0 not, 0 partly; CODE FAULT FOUND: no

# Gemini's three suggestions on B179, checked (s656a, 2026-12-23)

Base: b11ce2f. The review: `X-B179-FINAL-GRADE-TARGET_R1_GEMINI_REVIEW.md` (Q6, Q7, Q9 are SUGGESTION; the other six are NO OBJECTION).
Its reviews are not binding and hold nothing. I wrote none of B179. Synthetic draws only.
Line numbers are those of the reviewed package. In the landing package, `tests/test_grading_code_gates.py` is one line longer from line 61 on.

| Question | Verdict | What was done |
|---|---|---|
| Q6, `load_mutant` drops elements | **CONFIRMED** by a run | Fixed: one assert (test file only) |
| Q7, what the new tests do not drive | **CONFIRMED** by runs. Every listed path that I could run is right today | Nothing added to the package. Stated limits |
| Q9, two wordings | **CONFIRMED** by a run (docstring) and by reading (Limit 5) | `pool_contract.py` not touched. The limits are reworded in the READY |

## Q6. `load_mutant` (`tests/test_grading_code_gates.py:59-64`, the `zip` at `:61`)

Gemini: with two lists of different length, `zip` drops the rest without a word. No mutant in the file is affected today.

Run (`test_output/q6_pkg.txt`, `q6_land.txt`), on a two-line module `a='alpha'`, `b='beta'`:

| Call | As Gemini read it | With the assert |
|---|---|---|
| 2 old, 2 new | both replaced | both replaced |
| 2 old, 1 new | loads; the second edit is dropped | `AssertionError: mutant m: 2 old texts, 1 new` |
| 1 old, 2 new | loads; the second new text is dropped | `AssertionError: mutant m: 1 old texts, 2 new` |
| 1 old, the string `"xyz"` as new | loads, with `x` put in | `AssertionError: mutant m: 1 old texts, 3 new` |
| 2 old, a 2-letter string as new | loads, with one letter each | **still loads** |
| string and string (12 of the 13 mutants) | replaced | replaced |

- The assert: `assert isinstance(old, str) or len(old) == len(new), f"mutant {name}: {len(old)} old texts, {len(new)} new"`.
- `main()` calls `load_mutant` outside any `try`, so the assert stops the whole run. It cannot be counted as a killed mutant.
- The fifth row is Gemini's second half (a string given as `new`), left open when the lengths happen to be equal. The ruling is one assert on lengths, so I did not add a type check. No call in the file does this.
- The file's own run is the same before and after: 13 of 13 gates, 13 of 13 mutants killed.

## Q7. What the new tests do not drive

Each listed path, with a scratch test (`test_output/q7.py.txt`). **All 16 are green today** (`test_output/q7_land.txt`). So each is a stated limit, not a fault.

| Path Gemini names | Scratch test | Today |
|---|---|---|
| Bytes changed at a pinned line before the target arrives (`pool_contract.py:1506-1513`), then the candidate and the release | 4 tests: abstention or hit; with or without a receipt for the new bytes | GREEN. Early: the old bytes stay `PENDING` with the first slot; the new bytes are `PENDING` without it. Candidate: `SUPERSEDED` and a target-level `ERROR_SEAL_DAMAGED`. Release exit 0, listed as not counted, 0 graded |
| P04 with an abstention on line 1, a hit on line 2, and a release | 1 | GREEN. `ABSTAINED`, `SUPERSEDED`, exit 0, not counted |
| P09 through the real `Chapter13Orchestrator.run_cycle()` | 1, both versions, then the loop's real `check_grade` and a release | GREEN. `no_counted_grade`; `check_grade` accepts; exit 0 |
| Target row present with an unusable draw (none, text, 1000, -1, True) | 1 | GREEN. Not held; a hit gives `ERROR_STALE` |
| A bad row in the version, target absent; and target present | 2 | GREEN. Absent: final states are held. Present: they are not |
| The target's own row without a draw | 1 | GREEN. Held, then final on a repaired version |
| A draw listed twice (another draw, and the target) | 1 | GREEN |
| P02 with an empty pool not marked abstain | 1, to the release | GREEN |
| P03 with the target-level grade and the release | 1 | GREEN. `ERROR_SEAL_DAMAGED`, exit 0 |
| P05 on the candidate and the release | 1 | GREEN. exit 0 |
| P11 with no target, and through `grade_record` | 1, seven bad targets, live and replay | GREEN. `ERROR_MALFORMED`, as before |
| P12 with a hit and a miss through `grade_record` | 1 | GREEN |

**Not run:** a whole `WatcherLoop` cycle with an abstention graded before staging. The loop suites stop on this machine at a host-name check. By search, neither loop suite nor its harness contains the word "abstain", so the lead's VM101 run of them does not cover it either.

**Would the shipped tests notice a mistake there?** Four deliberate mistakes, in memory only:

| Mistake | Shipped B179 tests (13) | My scratch tests |
|---|---|---|
| MX1: no hold on changed bytes at a pinned line | **13 green, not noticed** | the 4 changed-bytes tests fail |
| MX4: the changed bytes take the first slot | **13 green, not noticed** | the same 4 fail |
| MX2: `valid_target` dropped from the hold | P11 is red, but by a crash, not at its own check | the bad-target test fails |
| MX3: the hold moved before B133's conversion | P05 fails | none notice |

So Gemini's "most important missing case" is a real gap in the tests, and the code there is right. MX2 and MX3 are caught, as Gemini said.

**Temporary folders** (`:44`, `:470`): confirmed. One `--mutants` run leaves nine `b179_*` folders in the temporary folder: one per mutant, and one from the parent. A plain run of the file leaves one too.

## Q9. Two wordings

1. **The docstring of `_hold_until_target` (`pool_contract.py:1320-1322`)** says any final line made early leaves the release waiting for ever. That is too wide. Run with the code of `b11ce2f` (`test_output/q9_base.txt`):

| Early final line | Release on the candidate |
|---|---|
| `ABSTAINED` or `ERROR_VALUE`, first record | exit 3, waits |
| `ERROR_MALFORMED`, first record, receipted, written before B133 (I edited a grade file by hand to get one) | exit 3, waits, **also with B179** |
| `SUPERSEDED`, second record | exit 0 |
| `ERROR_MALFORMED`, no receipt | exit 0 |

   Only a final line that holds the first slot blocks the release. The code holds all of them, which is what option (a) asks. Text only: not edited, because only the Q6 change is ruled and an edit changes the hash of `pool_contract.py`. The third state that blocks is missing from the request's Limit 1; it is in the READY's limits now.
2. **Limit 5 of the request (`:154`)** names only the two loop suites as not rerun after fix round 1. The same request's evidence table and `READY_B179_r1.md` section 3 say only the B179 file and `tests/test_grading_code_gates.py` were rerun. Confirmed by reading; reworded in the READY.

Nothing here measures hit rate.
