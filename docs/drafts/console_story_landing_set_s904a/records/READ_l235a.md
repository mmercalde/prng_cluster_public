BREAK 3, GAP 3, NIT 5 (the package); BREAK 0, GAP 1, NIT 2 (the second diff)

# READ l235a: "the run's story" on the console (l234a)

Base: b749211e55621721d12fa5fff93f4a68a6fbefbb. All diffs apply: the two of `beneath/` in order, the package, the second diff. `SHA256SUMS_lead`: no mismatch.
**Verdict: as it stands, no; with `proposed.diff`, yes.** The real run's story is true. The three breaks need cases that this run did not have, but that the loop's own code can produce.

## Prior record
- Searches: `grep -rlE "story\.json|run's story"` over `docs/PROJECT_FILE_CATALOG.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `exchange/`, `TB_RULING_*` (with the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`: hits only in `exchange/` and `TODO_CONSOLIDATED.md`. I listed the first ten file names and did not open them. `grep B111 docs/TODO_CONSOLIDATED.md`. `READY_l234a.md` whole.
- Row B111 and the package: ALREADY RECORDED. The findings below: NEW. CHANGES A RULING: none.
- Not searched: `logs/`, VM101, SER8, the private repository.

## BREAK
1. **A request that WATCHER only held stays "pending" for ever.** `import_practice.py:919`. WATCHER writes "pending" while a run is busy and decides later (`agents/watcher_trigger_approval.py:40`, `:849`). The import takes the pending entry as whole, so it is never read again. To see it: import with `outcome: pending`, then approve and finish the retrain, import again. The story still says "WATCHER: pending (RUN_BUSY)"; the retrain has no link to its day, its programs, its switch, its draws or its winner. Only a terminal line ("reads differently now") tells of it.
2. **An entry with one thing missing loses everything when its source goes.** `import_practice.py:965`. A new reading that only says "it is not there any more" has one missing item too, so it replaces 19 recorded fields. To see it: import a retrain without the winner's file, move `state.json` away, import again. In the copy of the real run 3 of 5 requests are such entries, and every refused retrain is one. Whole entries do stay.
3. **A program that could not be started is said to have "run", at a wrong time.** `import_practice.py:852`, `app.js:4290`. The loop writes `launch_failed` (`agents/watcher_loop.py:785`); the import does not read it. The page says "Step 6 ran; its end is not recorded" at the time the cycle began. For a retrain's program it was 10 minutes early.

## GAP
1. **One damaged file can cost the whole story.** `app.js:4290`: `context.json` damaged and a program without a start line, in a cycle that ended: "story: unreadable" for all cycles.
2. **The heading of a day hides a failure.** `app.js:4304`: with exit code 9 it reads "Chapter 13: no action needed"; the words "a program did not end as usual" can hardly ever appear. A cycle that stopped has no word of it there either. With more than 20 days that stand out, only the headings are seen.
3. **Three of my five planted faults were not caught** (below).

## NIT
1. A Chapter 13 answer without a time is in the heading but not in the table, and its error text is not shown (`app.js:4293`). The orchestrator always writes the time.
2. Two retrains in one cycle: the heading names the first only (`app.js:4282`).
3. `trigger` and `by` are taken without the path filter; `/home/me` alone leaves "me". WATCHER's own values hold no path.
4. After an approval, nothing tells that the request was held before (`prior_decisions` in `state.json` is not read).
5. A history that failed to load is not asked for again until the page is loaded anew (`app.js:3949`). Acceptable; it is named.

## The seven questions
1. **True?** On the real copy, yes: for all six cycles start, end, grade, Chapter 13's answer, time and trigger, and every program's start, end and exit code; for all five requests the end and both models' draws (such as 2,092 and 2,040; 2,244 and 2,194). Refused requests, failed retrains and other exit codes are told rightly, but see BREAK 1 and 3.
2. **Left out?** Empty, damaged, foreign and unfinished folders are named, never shown as zero. A foreign run's folder with matching names inside cannot be told apart.
3. **Growth?** 2, then 6 cycles, one of them open, then again: old parts and all other files the same bytes, the open one filled in; a fourth import changes no byte of the story. Over the size limit: only the story is left out, by name.
4. **Later verdict:** 24 of 24 at the right report and family, always with its time, and labelled "not known during the training".
5. **History on opening:** fingerprint, class, kind and name are still checked. Two folds at once, each opened twice: one question each. A failed load and a changed record are named (its own test).
6. **Safe:** no HTML from a record, a link out of the run is refused, the run's files are unchanged, no `/home` in the real `story.json`.
7. **Planted faults, caught 2 of 5.** Caught: the closed fold loses the kept step; every family gets the first one's later verdict. Not caught: events not in time order; a request file with another sum; the exit code not said. The test in `proposed.diff` catches these three.

## `proposed.diff` (on the package; applies with the second diff too)
About 15 program lines and one test. It cures the three breaks and the three gaps. The real copy's `story.json` keeps its bytes (compared before the wording of the headings was added, which touches only the page).

## The second diff, by itself: it can land, after the corrected package
- **Databases:** opened read-only; sum, time and folder unchanged, also beside a journal file, which is named and not opened. Compared with Optuna 4.4.0: trials, best trial, best value and settings equal for all six real databases, and for made-up ones with failed and pruned trials, both when larger and when smaller is better.
- **CatBoost's 268 rounds:** NOT CHECKED by me on the files: the copy holds no `learn_error.tsv`. The kept model's report does say 268 rounds, and the code takes the curve only if the number and the last ten rounds equal that report.
- **GAP 1:** the "Event timeline" card shows the practice run's true records under the badge SYNTHETIC, while the page says that such cards show invented data (`app.js:4377`, `index.html`). `proposed_more.diff` (one line and its test) makes the badge "PRACTICE RUN".
- **NIT 1:** a trial with an infinite value is not the best one here, but is for Optuna (`import_practice.py:970`). **NIT 2:** two databases of one step get the same title (`app.js:4344`).

## What I ran (one test process at a time, two threads)
`test_console_run_story` 6 passed; `_o2_practice` 28; `_map_practice` 14; `_attribution_view` 17; `_o2_serve` 88; `_o2_view` 65, 2 skipped; `_run_story_more` 3. Highest memory of the first six: 0.5 GB. With the corrections: `_run_story` 7, `_o2_practice` 28, `_run_story_more` 3. The other files were not run again with them.
Fixed paths: none of the six files names the real tree; the `daily3` names in `test_console_map_practice.py:119`, `:133` lie below its temporary folder (`:97`).
Not run: Firefox, a story of 300 cycles, `--rankings`, any training or pipeline step, items 45 and 47.

## What TFM can do now, limits, and "on"
A person can read on `/training` what was decided in a practice run, when and why. There is no switch: it works after the landing, with the next ordinary import on VM101 and the copy to SER8. I had 6 of 300 cycles. Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
Folders: my scratch folders in `/tmp` are removed; no tree besides this worktree; the package is taken out of it again.
