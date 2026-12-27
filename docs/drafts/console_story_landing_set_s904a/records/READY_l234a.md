# READY l234a: the run's story on the console (row B111)

Base: b749211 (full: b749211e55621721d12fa5fff93f4a68a6fbefbb), with both diffs of `beneath/` on it, in their order. Built here, not committed, not staged.
Proof and scratch folders: none left (see the end).

**State: points 1, 2, 3 and 7 are in the package. Points 4, 5 and 6 are not:** the line limit was reached after point 3. They are written and tested, in a second diff that is not part of the package (question 1).

## Prior record

- **Searches:** `grep -rlE "run's story|later verdict|story\.json"` over `docs/PROJECT_FILE_CATALOG.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `research/console/`, `exchange/` (hits are other words, such as `train_history.json`); `grep -liE "observation console|practice import"` over `docs/TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md` (nothing); `grep B111` in `TODO_CONSOLIDATED.md`; `PAGE_l230a.md` whole; the contract's part "Practice records".
- **Found:** row B111; `PAGE_l230a.md` tables 1 and 3 and part 5 (the proposal this follows); the contract and the runbook l191a.
- **Labels:** import, page and training history: ALREADY RECORDED (B111, B128). What was missing: ALREADY RECORDED (`PAGE_l230a.md`). The record `story.json`: NEW. That the later verdict is never shown as known during the training: ALREADY RECORDED (O2 addendum 5.2, taken from the order; I did not open the addendum). CHANGES A RULING: none.
- **Not searched:** `logs/` (owner rulings), VM101, SER8, the private repository.

## What a person can see now that could not be seen before

All on `/training`, in the part of the practice run.

| Point | What | Where in the code | Test (`tests/test_console_run_story.py`) |
|---|---|---|---|
| 1 | "The run's story": counts of Chapter 13's answers; each cycle that stands out, open, with its events at their own time (start, Chapter 13, request, WATCHER, programs, switch, end); the ordinary days in one closed list | `import_practice.py:852`, `:864`, `:900`, `:951`; `app.js:4277`-`4340` | `:117`, `:147`, `:167`, `:190` |
| 2 | "Chapter 14's later verdict, not known during the training", with reasons and its own time, in the row below the training's own | `import_practice.py:940`; `app.js:3923` | `:221` |
| 3 | A second table under "WATCHER's retrains": trigger, approval, end, judged draws, how many draws each model was made with, winner, its R squared and settings | `import_practice.py:900`; `app.js:3993` | `:117`, `:147` |
| 7 | A training's history comes when its fold is opened: "Loading", asked once, a failure named | `serve.py:649`, `:963`, `:1016`; `app.js:3888` | `:243` |

- The new parts stand in one new file per run, `story.json`. No other record changes. An entry with nothing missing stays as first imported; one with something missing is read again.
- A run imported earlier shows "not recorded at this import" there until the next ordinary import.
- The switch journal holds no times. The page says so and gives its steps in order.
- The winner's own record in the cycle's folder has another sum than the one WATCHER noted, because the loop wrote the new folder into it. It is therefore tied by the model file's sum that it names.

## Left out, and why

- **Points 4, 5, 6** (searches, CatBoost's full curve, front page): `left_out_points_4_5_6_l234a.diff`, to apply on top of the package. About 117 more program lines, with three tests of its own. Without it the front page is as before.
- CatBoost's files do belong to the kept model's fit: 268 rounds, and the last ten equal the report's. So point 5 can be shown.
- The settings of the four models of the first training: `PAGE_l230a.md` names them, the order does not.

## Program lines (blank lines, comments and tests not counted)

| | Point 1 | Point 2 | Point 3 | Points 1 to 3 | Point 7 | Package |
|---|---|---|---|---|---|---|
| lines | about 168 | about 16 | about 28 | 212 | 27 | 239 |

The total is counted; the split between points 1 to 3 is an estimate, since they share functions. Both limits are passed a little: 212 for "about 200", 27 for "about 20".

## Sizes

- Six cycles of the real run: 580 bytes each for the story and 979 for the sums of their sources. **300 cycles: about 0.47 MB, the whole story about 0.5 MB of the 2 MiB a record may have.** The limit is reached at about 1,300 cycles. Then the story is left out by name, an earlier one stays, and the rest of the import goes on.
- The list of sources grows by about 1,500 lines (0.25 MB). One more file per run.

## What I ran (one test process at a time, two threads)

| File | Result |
|---|---|
| `test_console_run_story` (new) | 6 passed |
| `test_console_o2_practice` | 28 passed |
| `test_console_map_practice` | 14 passed |
| `test_console_attribution_view` | 17 passed |
| `test_console_random_control` | 10 passed |
| `test_console_o2_view` | 65 passed, 2 skipped (in two parts) |
| `test_console_o2_serve` | 88 passed |
| `test_console_o2_trust` | 56 passed, 1 skipped |
| `test_console_o2_ingest` | 75 passed |
| `test_observation_console_o1` | 51 passed, 6 skipped |
| `test_console_o2_split_seed`, `test_s263a_console_o2_attack`, `test_s271a_console_o2_attack` | 5, 6, 3 passed |
| `test_console_run_story_more` (second diff only) | 3 passed |

- **Planted faults:** 13 of 13 turn their test red: 9 in the package, 4 in the second diff. One was not caught at first, because my made-up run did not hold the case; I changed the made-up run.
- **Two test helpers changed:** `test_console_o2_practice.py` now also answers the fold's question, and the page harness in `test_console_o2_view.py` waits after a fold is opened.
- **Point 7, drawn as before:** the four opened folds are the same, character for character, on the page beneath and on the new one.
- **The real copy:** imported on top of this morning's cache. All 312 earlier records kept their bytes; only `progress.json` is new, as at every import. The inputs still fit their sums.
- **Ten values compared with their files, all equal:** Chapter 13's answer (cycle 1), end (2), start (53), Chapter 13's reason (300), trigger (52); end of Step 5 and the winner's R squared (retrain 1); approval and the new model's 2,092 draws (retrain 2); the later verdict on CatBoost (retrain 2).
- **Firefox without a screen:** one look at `/training`; the retrain tables and the story are drawn. For the picture I put the practice part first. The front page was not looked at in Firefox.
- **Fixed paths:** no file I ran names the real tree; the `daily3` names in `test_console_map_practice.py:119`, `:133` are made-up files below its temporary folder (`self.root`).
- **Not finished:** `test_console_o2_cache_swap`. It names none of the changed files. Of its parts, 14 passed; `LiveFolder` did not end within 100 seconds.
- **Not run:** the three metric receiver files (they name no changed file), `--rankings`, any training, any pipeline step, anything of items 45 or 47.

## Limits

- I had 6 of the 300 cycles and 2 of the 5 winners' records. The look therefore names three cycles and three winners as not recorded, and shows no pool grades, because the copy holds none. How 300 cycles look and load was not tried.
- The import of the copy says "kept as first imported; its source reads differently now" for six trainings. The code beneath, without my change, says the same six lines there. I did not find out whether the whole run on VM101 says it too.
- More than 20 cycles that stand out: only the retrains are open, the others are closed but each is named.
- Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## What forbids "on", and which run turns it on

There is no switch. It works after the landing of both diffs beneath and this package, with the next ordinary import on VM101 and the copy to SER8 (runbook l191a). SER8 needs the new code too: the older page names `story.json` as left out.

## Questions

1. Should points 4 to 6 land as well, with their 117 lines? If yes: apply the second diff; the contract page then needs a sentence on them.
2. A history that failed to load is not asked for again until the page is loaded anew ("asks once"). Is that what is wanted?

## A look in a browser

After applying the package, from the repository's folder (`look_cache/` is 3.3 MB and not part of the package; the older 44 records are not in it):

```
python3 -B observation_console/serve.py --port 7690 --cache docs/drafts/console_story_l234a/look_cache
```

Then open `http://127.0.0.1:7690/training#practice-root`.

## Folders

Removed, all made by this job: `/tmp/l234a_*`, the browser's folder, and six test leftovers in `/tmp` of the two cut runs of `test_console_o2_cache_swap`. No tree besides this worktree.
