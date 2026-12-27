## Prior record

- **Searches** (worktree at `b749211`): `grep -lE -- TERM` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (with `TB_RULING_REQUEST_*`), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `DAILY3_CONSUMER_CONTRACT_v1.md`, and `grep -rlE` over `docs/exchange`. Terms: `time_order_key`, `combined.index`, `evening before midday`, `evening then midday`, `upstream_unseen`, `data-cutoff-index`, `pool_contract.py`, `s899a`, `pinned copy`; also `B203|B235` in `TODO_CONSOLIDATED.md`, and `G30` over `docs/*.md`. Code: `git grep` for both program names, `grep -rn combined_index` in all `*.py`.
- **ALREADY RECORDED:** the fault and the way to correct it (`s894a/PAGE_s894a.md`; `s896a/ATTACK_s896a.md` claims 23, 24, 29); item 26's own correction (row B235); the Step 1 screen's join by row, switched off (`PAGE_s894a.md`, Table 2); the grader's sum no longer covers the order rule (`READY_s899a.md`, Limit).
- **NEW:** findings 1 to 4 below.
- **CHANGES A RULING:** none.
- **Not searched:** the hosts, SER8, the private repository, `logs/`, git history, and every real dataset, pointer, draw and ledger file.

# s903a: attack on correction 1

**The correction is right. One existing test goes red with it, and one line in that test cures it.** With the change, 0 of 991 votes were counted against a wrong draw; on main it was 756 of 991. This measures no hit rate.

HEAD `b749211`, input sums OK. Nothing was blocked, refused or killed. Highest peak measured: 0.5 GB.

**My oracle.** A draw is a (date, session) with a number. Each vote is made by Step 6's own object from exactly the draws before it in time. About half the draws are planted in their own pool at a random slot. Every graded row is compared on name, number, hit and pool. I did not use the builder's helper.

## Findings

| # | Kind | Finding | Smallest change |
|---|---|---|---|
| 1 | **BREAK** | `tests/test_grading_link.py:1108` (G30) goes red. It stores 600 draws evening first, names record t by file row, and expects the grader to accept them (`:1164`). The new grader stops with "stale target". I may not run that file, so I rebuilt its content in `attack3_s903a.py`: green on main (66 hits on both sides), red with the change (exit 2). The READY lists the file as owed, but does not say it will fail. It is the test's old naming that is wrong, not the grader. | `proposed.diff`, one line: sort the made-up rows by time. The rebuilt test is then green, 66 and 66. The real test must still be run. |
| 2 | NIT | `e2e_grader.py:217`. If no `pool_contract.py` stands above the file, an empty path is added, which means the current folder. Another program's `pool_contract` in that folder, or on `PYTHONPATH`, is then used without a word. The gate strips `PYTHONPATH`; the driver does not. I found no place in TFM where this happens. | If the grader is touched again: stop when nothing is found, and put the folder first. Not worth moving the sums for. |
| 3 | NIT | `e2e_grader.py:533` still says "differs from dataset row 40 (midday)", while row 40 of the file is the evening. `e2e_vote_harness.py:261` still says the row index is the combined index. | Two words, with the next change. |
| 4 | NIT | An arm's `upstream_unseen_from_index` inside an evening-first date is not checked. An evening already seen can then be counted, but only if vote 40's line is removed from the pool file by hand. As written, the file is refused. Driver and gate always use a date edge. | None needed. |

## What I tried

| Part | Result |
|---|---|
| 1. Pairs | Evening first, midday first, mixed, evening-only years, last date midday only, missing dates and sessions; each sealed, unsealed and with a pending vote: 0 wrong of 991. Hits by session and the frequency control are right. |
| 1. Pending vote on a longer file | The old pool file is refused, because the file's sum has changed (same as on main). With that check switched off, the vote meets the right draw, although the evening was stored before the midday. |
| 2. Edges | 40 block starts in a mixed file: refused exactly when a date is split wrongly. |
| 2. `--data-cutoff-index` | A cutoff inside a date (41) with block start 42 is accepted unsealed, and that is harmless: the block start is a clean edge, so everything before the cutoff lies before the block. True for all 11,660 pairs tried. Sealed, it is refused. |
| 2. Control block | Missing or empty: refused in both modes by the older check (`:371`, `:287`), before the new line. A start inside an evening-first date is now refused; driver and gate always start at 0. |
| 3. Sealed history | One more, one fewer, all, or swapped files: refused before the re-ordering. Two files, or a seal in the middle of the block: Step 6 gets the earliest draws in time, then nothing. No draw got another's name. |
| 4. Driver | Its own `vote_and_grade` with the real harness and grader, two origins, two file orders, no model (arm A0): 0 wrong lines of 224 for name, number and rank; hits right in all three views. By reading only: `choose`, the retrain rows and the gate's pairing use the grader's numbers or whole-date edges. |
| 5. Item 26 | `_orderings` with the real harness and a stand-in for the model; 6 file orders, 10 and 11 draws held back: the same votes for the same draws on main and with the change (12 of 12), nothing refused. |
| 6. Import | Right file from a pinned copy under `data/`, with `-I`, and in a repository inside another. Outside any repository, or in a `data/` that links outside: stops with "No module named 'pool_contract'". Without site-packages it stops at `numpy`. |
| 7. Old records | Old pools with the new grader, new pools with the old grader, and `compare_settings.py` on one of each: all refused, exit 2. Console import, by reading: it compares the names and keeps the harness's sum. |
| 8. Changed tests | No expectation is weaker; the three stand-ins changed only in naming. Harness or grader set back: 4 of the 5 cases go red each time (case 2 was always right). **`retrain_check.py` set back: the five cases do not see it**, because they never call it; `tests/test_retrain_histories.py` does (3 red, stopped there). |
| 9. Item 16 | Both orders give the same tree. The five cases are green and my first script gives the same output. |

**Still joined by row:** only `utils/step1_screen.py`, recorded and switched off. `e2e_build_run_copy.py:525` numbers its list by row with the matching names; I found no reader.

**Test files run:** `tests/test_e2e_grader.py` (the five cases only) and `tests/test_retrain_histories.py` (only with the plant). Neither names a real path; the second makes up its `daily3-...` names in a temporary folder.

**Not done:** the forbidden files, everything that trains, the 73 tests that need a git checkout, `mutate_e2e_grader.py`, and a walk through the driver's `main`, which trains.

**Before landing:** add `proposed.diff`, then run `tests/test_grading_link.py` on a git checkout with the other owed files.

CORRECTION 1, ATTACK: BREAK 1, GAP 0, NIT 3; wrong pairs 0 of 991; a place left that joins by row: utils/step1_screen.py (switched off, recorded); a draw behind the seal can reach a vote no; item 26 same votes yes; the five cases catch each file set back no (harness yes, grader yes, retrain_check.py no: test_retrain_histories.py catches it); can land no as it stands, yes with the one test line in proposed.diff
