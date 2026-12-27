**What the page shows now:** on `/training` a person reads a practice run's story: what Chapter 13 answered and why, what WATCHER decided, what each retrain led to, and what the searches found, each at its own time.

# READY: the run's story on the console (rows B111, B128)

Base: `b60eb43` (items 16 and 18 are on it), with the random control pools (`36df99c8b90f`), the training history on the page (`8af6eaf8648b`) and correction 1 (`1632169e5fcf`) beneath. Correction 1 is not needed for it.
Proof and scratch folders: none left (s904a's are removed).
**Landing:** the ordinary way. No path is on the hand list (`scripts/owner_land.py:86-87`) or in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`).

## Prior record

- **Searches** on `b749211`: `grep -nE '^\| *(B111|B128) /' docs/TODO_CONSOLIDATED.md`; `grep -rlE` for the changed paths over all `*.py`, `*.sh`, `*.js`. The wider searches are in `records/READY_l234a.md` and `records/READ_l235a.md`.
- **ALREADY RECORDED:** the page, the import and the history (B111, B128); the story and its reading (`records/`). **NEW:** the landing form, one package out of two. **CHANGES A RULING:** none.
- **Not searched:** `logs/` (owner rulings), VM101, SER8, the private repository.

## What it shows

- **The story:** counts of Chapter 13's answers; each cycle that stands out with its events in time; the ordinary days in one closed list.
- **WATCHER's retrains:** trigger, approval, end, judged draws, how many draws each model was made with, the winner with its R squared and settings.
- **Chapter 14's later verdict,** labelled "not known during the training", with its own time.
- **The searches** of Steps 1, 2 and 5: number of trials, best value, its settings. **CatBoost's whole curve** of the first training. **Chapter 13's answers on the front page's event card,** which then carries the badge PRACTICE RUN instead of SYNTHETIC.
- A training's history is loaded when its fold is opened.

**It only reads.** No real draw is involved, nothing that trains, decides or releases reads it, and there is no switch. No Beta round, like the training history before it. It works after the landing with the next ordinary import on VM101 and the copy to SER8 (runbook l191a); SER8 needs the new code too.

## Who built and who read

- Built by l234a. Read by l235a: BREAK 3, GAP 3, NIT 5 on the first part; BREAK 0, GAP 1, NIT 2 on the second. The three breaks and the gaps in the programs are closed by its own lines, which are in this package with their tests.
- The second part (points 4 to 6: searches, CatBoost's curve, front page) was ordered by the advisor on 2026-12-26, 1:37 PM. `records/READY_l234a.md` still calls it left out.
- **The launcher put a temporary copy in front of `sqlite3` (package now `53ffea728c39`; `records/copy_delta.diff`, 15 lines in, 4 out, and tests).** `tests/test_observation_console_o1.py` forbids `sqlite3` in every console file, because of live databases; the advisor allowed it for this one importer and only on a temporary copy of a finished database (2026-12-26, 2:56 PM; O0 reconciliation, "Never read live"). The database itself is never opened by sqlite: a new test compares its folder before and after, and opening the original turns it red. The test's list names this one file and this one word. Read by the advisor (3:48 PM) and the lead; no agent of its own has read it.
- s904a made one package (`5a42072c71d1`) out of the two (`321279960e11`, `50a66e70e0b8`): same tree, same lines. Two lines that the first adds and the second replaces no longer appear.

## Limits

- The builder had 6 of the run's 300 cycles and 2 of the 5 winners' records. How 300 cycles look and load was not tried; the story is estimated at 0.5 MB of the 2 MiB a record may have, and beyond that it is left out by name.
- A run that was imported before shows "not recorded at this import" until the next import.
- The contract page describes the story, but has no sentence yet on the searches, CatBoost's curve and the front page.
- CatBoost's 268 rounds were compared by the builder, not by the reader.
- Not closed from the reading: two retrains in one cycle, and the heading names the first only; nothing tells that an approved request was held before; a history that failed to load is asked for again only when the page is loaded anew; a trial with an infinite value is not the best one here, but is for Optuna; two databases of one step get the same title.
- `tests/test_console_o2_cache_swap.py` did not finish at the builder's (its part `LiveFolder`, 100 seconds) and was not run by s904a; it is on the proof list.

## Landing

- The package applies without a shift behind the training history on the page, before or behind correction 1, and without it. It does not apply on bare `b749211`: it needs the training history on the page.
- The to-do edit puts a dated note in B111 and B128 and stops when the note of the training history on the page is not beneath.
- Results and what is owed: `PROOF_LIST_console_story.md`.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
