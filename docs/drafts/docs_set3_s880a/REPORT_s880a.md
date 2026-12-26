## Prior record

Searches, worktree at `c6ed5ce`: `grep -rln -i "practice run" docs --include=*.md`; `grep -rln -iE "l189a|item ?21|ITEM21" docs`; `grep -n -iE` for "item 26", "parked", "CHAPTER_4_AUDIT", "burn-in", "file order", "early stop" in `docs/TODO_CONSOLIDATED.md`, and for some of these in `BACKLOG.md`, `LEADS.md`, `DEFERRED.md` and the audits of Chapters 4, 13 and 14. Read: documents set 2, the console's set, the first run's `CONVERSATIONS_20261225.md`, and in the inputs the ruling tail, item 26's set and the console's practice view.

| Item | Label |
|---|---|
| The second run's record page | NEW |
| The exchanged sessions, the correction in `_orderings` | NEW to main; recorded in item 26's set (l223a), not landed |
| The owner's yes of 8:55 PM (B111) and 9:46 PM (B128 (c)), his sentence of 9:46 PM | NEW to main |
| Item 21 closed, no gap | ALREADY RECORDED (its row, l189a, `7ebac33`) |
| Chapter 4 audit S1 | ALREADY RECORDED (`docs/CHAPTER_4_AUDIT.md:136`, `docs/BACKLOG.md` §8.1) |
| Parked (a) file order, (b) final fit and per-survivor error | NEW |

CHANGES A RULING: none. Not searched: `docs/PROJECT_FILE_CATALOG.md`, the TB rulings and requests, the proposals, `logs/` (the owner's ruling files), the hosts, SER8, the private repository, the run itself.

## Report

First command: `c6ed5ce`. Input sums: no fault. Base: `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1`.

**Rows noted, by their first words:**
- **Item 26** has no row of its own before it lands. The note goes into "B235 / WATCHER checks a retrain it approved on held-back draws" if that row is there, otherwise into "B225 / who approves a Chapter 13 retrain, M1 item 25", whose points item 26 takes over.
- "B111 / Observation Console, phase O2"; "B128 / Chapter 14 + Console O2 (NN training history)".
- **Item 21:** "— / not placed [track A; lane WATCHER] | Audit-only triggers still reach the approval call". The read's words were in that row already.

**Parked notes:** both in section 3(b), row "Chapter 14 diagnostic-guided learning". Main keeps parked findings as dated notes in existing rows (B129), and this row is already counted PARKED and is about how Step 5 learns.

**Tried with a made-up end of the run:** `fill_run_end.py` filled 10 of 10 marks. It stopped, writing nothing, on the unfinished run, a missing end line, a changed figure and a missing retrain 5. The to-do edit ran alone, behind the console's set and item 26 in both orders, and before them. `scripts/todo_landing_check.py` passed alone, behind both (both orders), and with the console's set behind this one. No test file was run; nobody has attacked the scripts.

**Open marks (14):**
- Page, 10, filled by `fill_run_end.py`: `END`, `RETRAIN5_ROW`, `RETRAIN5_EXCHANGED`, `TRAINING5_ROW`, `PART5_ROW`, `PART6_ROW`, `ALL_ROW`, `LOG_SHA`, `PROGRESS_SHA`, `RETRAIN5_FILE_ROW`.
- To-do, 4 options: `--date`, `--prev`, `--console` (hash or `waiting`), `--curves` (state at Beta).

**For the lead:**
1. The script needs the console's import made **after** the run's end (300 graded draws, five retrains). How the log words its end is my guess from the lines before: "10 of 10, ...: done". If it differs, `--end-line N` names the line.
2. The number for retrain 5 is worked out: 300 less the draws played before it. The same count gives 249, 198, 147 and 96 for retrains 1 to 4, which fits the given "about 250, 200, 150 and 96".
3. Taken from the brief, not checked: that the full curves are built, and the "19 of 89 inputs". The lines on the final fit were opened and are right.
4. The run's JSON files and log are not in this set, only their sums. The first run's were landed, by force.
5. If this set lands before item 26, that set's `todo_edit.diff` no longer applies; its `ref/make_todo_i26.py` does.
6. One command was refused by a safety check: it removed old trial files by a path made of variables. That removal was not made; the trials went on under new names.

Nothing here measures hit rate.

DOCUMENTS SET 3: ready but for the marks yes; marks 14; rows noted 4 of 4 and the Build order line yes; parked lines 2 yes; todo_landing_check passes yes; runs behind the console and 26 yes; for the lead: import the console's records once more after the run's end, then `fill_run_end.py`, then the to-do edit.
