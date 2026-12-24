## Prior record

**Searches run**, at `7495239`: `grep -rlE` for `previous_diagnostics` (10 files), `new_draw\.flag` (9), `ITEM20|item 20` (5), `B213` (3), `prediction_pool.json` (17), over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Also `git grep -nE "triggers? (are |is )?(never|not) evaluated|counted_due_new"` over the to-do list, `docs/exchange`, `docs/drafts/b161_landing_set_20261223` and `docs/drafts/grading_v1`. I opened the lines cited below, not every file found.

**What already records the subject:** `docs/TODO_CONSOLIDATED.md:184` (the open row) and `:495` (B213); Beta X-M1-ITEM20 R1; `CHANGES_s743a.md` and `READY_i20_s743a.md` (inputs); Beta X-M1-ITEM21 R1 line 51 (a sealed second pass skips the triggers).

| Item here | Label |
|---|---|
| B1: a failed look at the draw flag makes the daemon count one draw twice | the `exists()` pattern is ALREADY RECORDED (`CHANGES_s743a.md` part 3, by reading); the double count is NEW |
| B2: a failed look at the prediction pool turns a hit into a miss | ALREADY RECORDED there, by reading; the run that shows it is NEW |
| G1: on the sealed route the retry skips the triggers, write-back off too | the skip rule is ALREADY RECORDED (ITEM21 R1); this new way into it, and the wrong sentence in L18, are NEW |
| G2: more places after the save where a rerun counts twice | L13 records two; the rest are NEW |
| G3 and the NITs | NEW |
| Changes a ruling | none |

**Not searched:** VM101, SER8, private archives, `logs/`, owner rulings, live state.

# Attack on item 20 after fix round 2

**The fix does what it says. No single storage error resets the saved streak any more.** I recommend landing it after the text corrections below. The two BREAKs are also on main and lie outside the changed lines.

**A miss can still go uncounted.** If the storage error comes inside a daemon cycle, that draw is not counted unless someone reruns it by hand. The cycle logs the error, and L1 states this.

Nothing here measures hit rate.

## Findings

| # | Class | On main too? | Finding |
|---|---|---|---|
| B1 | BREAK | yes, the same | After a good daemon cycle, `_clear_new_draw_flag` (`chapter_13_orchestrator.py:345`) asks `exists()`. One storage error there reads as "no flag", so the flag stays and the next poll processes the same draw again. **One draw moved the streak from 4 to 6, both cycles reported success, and the log showed no error.** |
| B2 | BREAK | yes, the same | One storage error on the look at `prediction_pool.json` gives an empty pool. **A run that was a hit saved 5 in place of 0, exit 0, with no error.** A retry gives 0. Cause: `load_json_safe`, `chapter_13_diagnostics.py:100` |
| G1 | GAP | partly | Sealed route: a look that fails under the lock comes after the grade is written. The retry then finds an old grade and **skips the triggers for that draw, with `--sealed-write-back` off as well as on**. L18 says all of its points need the switch on; that is wrong for the triggers. Main went through when the reader's own look failed and evaluated them, but main has the same loss when the loader's second look fails |
| G2 | GAP | yes for the archive (run); the rest by reading | L13 names the folder sync and the archive copy. A rerun also counts twice after a failed close of the lock file, a failed `pending_approval.json` and a failed `chapter13_cycle_history.jsonl`. In the daemon, a failed cycle-history write or flag removal repeats the draw **by itself** (4 to 6). The log says "Daemon error" but nothing about counting |
| G3 | GAP | not applicable | The tests try only `EIO` and `EACCES`. With `ESTALE` (a stale network handle) planted as "absent", all 89 tests stay green. The code itself is right |
| N1 | NIT | yes | A file found before the lock and gone at the read starts over at 0 with exit 0. I found no program that removes it |
| N2 | NIT | not applicable | After a cycle error the daemon logs "Cycle complete: error". It does not say the flag was cleared, and "then run again" does not say it must be by hand, before the next draw |
| N3 | NIT | not applicable | Three more planted faults stay green: an output hard-linked to the lock, a dangling lock name, and the output compared by `lstat` |
| N4 | NIT | not applicable | Two added lines hold only spaces (`package_i20_s743a.diff:352`, `:404`). Beta reported them; still there |

**Suggested text changes, no code:**
- **L18:** say that the lost triggers do not need the switch.
- **L13:** add the places in G2.
- **New limit:** B1 and B2.

B1 and B2 need a to-do row of their own. The fix rounds for this item are used up, so whether to fix them now is the owner's choice.

## 1. The eight points of `DELTA_FOR_ATTACK.md`

| Point | Result |
|---|---|
| 1. Found, then gone | N1. If it goes between the look and the read, the run stops with exit 99 |
| 2. Is "not found" true absence? | Not run for a deleted folder or a remount. By reading, in a deleted folder the lock cannot be created either, so the run stops |
| 3. The rewritten output check | 604 shapes, old and new verdicts identical |
| 4. The message after a hidden error | It still names the file and says to keep it. Only the cause reads "not found". Not misleading enough to matter |
| 5. Sealed route | run, see below: G1 |
| 6. The daemon | L1 is fair; N2 |
| 7. The tests' hook covers only `os.stat` and `os.lstat` | I failed the kernel calls themselves: section 2 |
| 8. M7 | Not repeated. My A4, which also accepts links, is caught by the dangling-link test |

**Sealed route** (`outputs/sealed_route.txt`; made-up seals, one due draw, a miss):

| Failed look, this package | First run | Retry | Triggers | Credit rows, switch on |
|---|---|---|---|---|
| none | grade written, success | not needed | evaluated | 3 |
| before the lock | error, no grade written | grades normally | evaluated on the retry | 3 |
| first look under the lock, or the one inside the loader | error, grade already written | `no_counted_grade` | **never** | **0** |
| main, the reader's own look fails | success | not needed | evaluated | 3 |
| main, the loader's second look fails | error, grade already written | `no_counted_grade` | never | 0 |

`outputs/sealed_who.txt` shows which code makes each look. In `sealed_route.txt`, looks 5 and 6 of the package are the two under the lock; looks 3 and 4 of the main tree are the reader's and the loader's. The others are path clean-up and the grader listing the folder; failing those changed nothing.

The sealed streak itself stays right after the retry, because it comes from the grade file. By reading, the next draw's triggers see that streak. `check_grade` turns the first run into `c13_error`, so the loop stops there.

Looks made later, at the save, were not run on this route.

## 2. Every storage call fails once, then an ordinary retry

`strace` returned `EIO` for one kernel call at a time. Start 4, right count 5.

| Program | Calls failed | Right | Counted, then failed; retry gives 6 | Silent wrong count |
|---|---|---|---|---|
| Standalone | 170 | 158 | 12 (3 warn about it, 9 do not) | 0 |
| `--once` | 132 | 111 | 21 (3 warn, 18 do not) | 0 |
| Main, standalone: only calls naming the file or the archive | 10 | 6 | 3 | **1: the streak goes to 0** |

- "Right" means the run failed with the count kept and the retry gave 5, or it succeeded with 5.
- For `--once` I skipped 131 looks that Python's import system makes at the folder.
- All of these runs were misses. For a hit I failed only the two calls on the pool file (B2).

**Vanishing or appearing file:** gone before the read gives 0 (N1); gone after it gives 5. A file that appears before the read is used. One that appears after the read is overwritten with 0; only a program that ignores the lock could cause that.

**Paths:** a working folder reached through a link shares the lock and the count. A run from another folder keeps its own count there, by design.

## 3. The daemon (`outputs/daemon.txt`)

| One storage error | Main | This package |
|---|---|---|
| on the look inside the cycle | processed, **streak 4 to 0, nothing logged** | cycle error, streak stays 4, flag cleared, log names the file and the repair |
| flag look before removal (B1) | 4 to 6, nothing logged | the same |
| flag removal | 4 to 6, "Daemon error" | the same |
| cycle history write | 4 to 6, "Daemon error" | the same |

Main loses the whole streak. The package loses one draw's miss. A run by hand while that draw was still the latest gave the right 5.

## 4. Good runs

Before and after this change, with a fixed clock: first run, normal run, dry run, first dry run, refused run, private permission bits and bad JSON. Exit code, output text, every file and the permission bits were the same in all 12 comparisons. A held lock refused both versions.

## 5. The changed check of the output paths

- 604 shapes of file, lock and output (hard links, links, loops, folders, a missing lock, the output being the lock): no difference.
- An output that is another name of the file, with one failed look at that output: the file was untouched every time. The second check, before the save, catches what the first one missed.

## 6. The tests

- Package tests: **89 of 89**, and `tests/test_c13_audit_result_g.py` **10 of 10**.
- The 17 new cases on the code before this change: 12 failed, 5 passed, as the READY says. The lookup cases check that their fault was reached.
- Nine planted faults: 5 caught (A3 to A7). **Four stay green on the whole file:** A1 (G3), A2, A8 and A9 (N3).

## 7. READY, limits, hashes, to-do row

- All five landing hashes match on `7495239`, and the package applies cleanly. Since its base only three `docs/exchange` files changed.
- Beta's corrections to L3, L11, L14, L16, L18(c), L19 and L20 are in. L13 has Beta's archive point but is still incomplete (G2). L18 needs the change in G1.
- The to-do row has the right four cells and replaces line 184, which is unchanged. It still needs its number.

## Not run

- The three test files you excluded.
- Other test files that import a changed file; they belong to the landing proof. I used fixtures from `test_b161_sealed_write_back.py` and ran none of its tests.
- The daemon on the sealed route, real power loss, a network folder.

**Before running:** the two test files I ran hold no path into the real tree; their data paths stay in temporary folders. No command was blocked and nothing was stopped for memory. Inputs: `SHA256SUMS_lead` checked clean.
**Scratch:** `/tmp/s748a` and `/tmp/s748a_b`, both removed. Its copy of the author's `run1.py` ran the test files.
