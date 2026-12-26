# M2, the first piece (one play by itself): landing set (s836a, 2026-12-25)

Base: 53f2404354a358b7b78569401072b2d4d0920838 (main) with items 26, the join, 27, 19, 4, 43 + 35 and 8 part A beneath; the finisher writes main's sha at the landing.
Replaced (s863a): `package_m2_names.diff` (made anew on item 27's list of names) for `proposed_practice_streams_names.diff`; `todo_edit_m2.py` for `todo_edit.diff` and `ledger_line_m2.txt` for `ledger_edit.diff` (both from s862a). The old diffs are refused on main now. Nobody has attacked the script.
Proof and scratch folders: none left (text trees under `/var/tmp`, removed at the end of the job).

## Prior record

**Searches run**, on `e08f9ba`:
- `grep -rnE 'play_once|PLAYONCE|m2_play|one selfplay episode'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` covers the requests): one line, `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:2636`, on another subject.
- `grep -nE '\bB(40|41)\b' docs/TODO_CONSOLIDATED.md`: rows `:372` and `:373`.
- `git ls-tree -r --name-only HEAD -- docs/drafts docs/exchange scripts/practice tests | grep -ciE 'play_?once|m2_play'`: 0, so no path of this set is taken.
- `grep -niE 'idle|not built' docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`: `:51`, `:112`, `:114`, `:303-305`.

| Item | Label |
|---|---|
| Selfplay runs by itself when TFM is idle | ALREADY RECORDED: B41; the design, `:51`, `:303-305` |
| The runner, its limits, Gemini's findings | ALREADY RECORDED in `records/`, `records_gemini/` and `exchange/`; new to main |
| Two gates of `tests/test_practice_streams.py` go red with this package | NEW (below) |
| Anything that changes a ruling | none |

**Not searched:** the host, the Kamrui, SER8, the private repository, `logs/` (the owner's rulings), and the test tree as a whole (that search was refused, `REPORT_s836a.md`).

## The names in `tests/test_practice_streams.py` (taken by the lead, 2026-12-25)

`tests/test_practice_streams.py` holds two exact lists, and the two new files are on neither:
- `test_opt_in_no_importer` (`:825-836`): only WATCHER and `run_practice_loop.py` may name the practice generator. Both new files name it (`scripts/practice/play_once.py:365`, `tests/test_play_once.py:153`).
- `test_default_path_unchanged` (`:918-925`): no other file may be in `scripts/practice/`.

Both therefore go red. `package_m2_names.diff` adds the names (three places, test file only). The lead took it: it lands as the 26th path, as a diff of its own beside the package. With it the file gives 33 of 33 on the last tree (s863a, the Kamrui). The file is needed first in the proof.

## What TFM can do with it that it could not do before

With one command TFM can play one selfplay round by itself. It makes its own draws in a folder of its own, searches a window with RANGE-MINER on this machine's card, scores the survivors (Steps 2 and 3) and trains on them in one selfplay episode. For each step it writes down the command, the times, the exit code and the hashes of the files. It refuses to start beside another TFM program that it recognises, and a stop also ends the programs on the card.

**What it is not yet:** WATCHER does not start a play while TFM is idle and does not take it back before the next draw. That is the next piece, and B41 stays open for it.

**Which run turns it on:** one play, with the owner's yes. There is no switch; until somebody types the command, nothing on main behaves differently.

## The owner's five lines

1. After the landing, from the VM101 checkout: `nohup /home/michael/venvs/torch/bin/python scripts/practice/play_once.py /home/michael/m2_play_once_001 --commit HEAD </dev/null >/home/michael/m2_play_once_001.nohup.log 2>&1 &`
2. It needs your yes for that run, an idle TFM (a waiting WATCHER counts as running), a free local card, a free port 5700 and a folder that does not exist yet.
3. Allow about 350 MB of disk plus the results, whose size is not measured. How long a play takes is not measured either, and nothing stops it for the next draw: `kill <its process number>` does.
4. When you have kept what you need, remove the play folder and the log beside it. The next play replaces its RAM-disk copies.
5. Next piece of M2: WATCHER starts a play while TFM is idle and takes it back before the next draw.

## Limits, one sentence each (lines of `scripts/practice/play_once.py`)

- No real play has run: in the tests the steps are stand-ins, so time, result size and the release of a real card are not measured.
- **A process stuck in the card's driver holds the runner without limit:** the family kill gives up after 10 seconds (`:187`), but the waits after it have no limit (`:303`, `:314`, `:318`).
- A process in its own session whose parent had already ended before the stop is not found (`:150`).
- If the runner itself is ended with SIGKILL, its step and worker stay; in the short moment of a stop, processes can stay behind halted (`:179-182`).
- The look for another run goes by file name only, so another project's `coordinator.py` also stops a play (`:35`, `:90`).
- That look does not see `ramdisk_preload.sh`, the ZMQ pair, the text of a `bash -c` and some rarer shell options (`:35-47`, `:117`).
- It is one look before the start and reserves nothing (`:125`, `:210`).
- If a parent process ends at the wrong moment during the look, the play refuses to start; start it again (`:132`, `:213`).
- The 180 seconds that Step 1 has to open its port are not measured on VM101 (`:19`).
- If the worker dies after its start, the runner does not notice, and Step 1's own limit has to end the step (`:303`).
- Only one trial per play is possible (`:207`).
- Every play has the same draws and the same window (`:51`, `:360-363`), and nothing feeds one play's result to the next.
- Step 1 does not compare the window with the search record; the runner gives both the same one (`:51`).
- With fewer seeds than the default, Step 1 can keep fewer than the 450 survivors Step 2 needs, and the play then stops (`:388`).
- After that stop, `report.jsonl` ends with a good Step 1 row; the reason is only in the runner's own output (`:389`).
- A required output is checked for being there, not for its content (`:322-326`).
- `prng_analysis.db-wal` and `-shm` are not ignored by git, so if another program opens the play's search database during Step 1, the finalizer can refuse the unclean checkout.
- `schemas/field_mappings.json` is copied only if the source checkout has it (`:357`); without it, B40 records a traceback and a run that still finished.
- The publisher prints a warning in `draws.log` that the sealed grader cannot grade these draws; a play has no grading.
- `--commit` must name a commit that has item 54 (`e08f9ba` or later).
- `--study-name` has no effect (`:380`; Gemini).
- A piece of a search result above 48 MiB has no way to be handed over; Gemini reads that this seed count stays below it (`miner/range_miner_worker.py:1474`).

## Gemini X-M2-PLAYONCE R1 (in Beta's place, not binding): what became of each finding

| Finding | What became of it |
|---|---|
| Q1, Steps 2-3 refused on one machine | Closed: item 54 is on main (`e08f9ba`). |
| Q1, LIVE: the episode ends with `HORIZON_UNKNOWN` | Closed in s833a: the search is recorded before Step 1, which gets its id (`:58`, `:370`, `:382`). |
| Q1, LIVE under a condition: too few survivors | Closed in s833a and s835a: a fixed window, and a clear stop below 450 (`:51`, `:388`). |
| Q1, `--study-name` has no effect | Left, harmless; a limit above. |
| Q1, no transfer for large pieces | Left; a limit above. |
| Q2, no objection | The shared RAM disk stays shared; the pipeline's own preload clears and checks it. |
| Q3, LIVE: Step 2-3 workers survive a stop | Closed in s833a: the whole family is ended (`:150`). |
| Q4, LIVE: the look misses programs and options | Closed for the twelve programs, `clear_ramdisk.sh` and `bash -l` (`:35-47`, `:117`); the rest is a limit above. |
| Q4, a parent that ends during the look | Left: it refuses, it does not go on wrongly; a limit above. |
| The request's prior record missed three documents | True; the request is history and is not changed. |

## The landing

- **Order:** `package_m2play_land.diff`, then `package_m2_names.diff`: no offset behind the seven others. `package_m2_names.diff` needs item 27 beneath; without it, the names diff must be made again. Then the one line of `ledger_line_m2.txt` goes last in `docs/exchange/GEMINI_LEDGER.md`, once.
- **For the finisher, the to-do:** `python3 -I todo_edit_m2.py docs/TODO_CONSOLIDATED.md <new file> --date <day> --prev <hash of the landing before> --final`, then put the new file in its place. The next landing fills in this one's sha.
- **By hand:** none, so there is no hand-landing file. `scripts/owner_land.py:86-87`, with `scripts/gate12_parity_gate.py:174-185`, refuses no path of `landing_list.txt`: `scripts/practice/`, the Gemini folders and the ledger are on none of its lists. The older READYs say "hand-landed"; the script does not require it. Its `--exchange` mode is for Beta's files only, so all paths go with `--worktree`.
- **Records:** the four files the request names in `docs/drafts/m2_play_once3_20261224/` are in `records_gemini/`. The review also names `package_lr54.diff` there; it was not given, and item 54 is on main.
- **Sums after the landing:** `sha256sum -c --quiet --ignore-missing SHA256SUMS` in this folder, because the files of `exchange/` and `records_gemini/` land elsewhere.

Tests so far: `tests/test_play_once.py` 59 of 59 (s835a). READY TO LAND: after the proof of `PROOF_LIST_m2play.md`. Nothing here measures hit rate.
