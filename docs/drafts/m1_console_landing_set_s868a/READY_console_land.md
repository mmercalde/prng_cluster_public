## Prior record

- **Searches** on `53f2404`: `grep -rlE` for `practice_experiments|o2\.practice|import_practice`, `m1_console_landing_set|s868a`, `\bB(111|112|118)\b`, `RUNBOOK_SER8_CACHE` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (requests included), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`. The first two: nothing. The rows: the to-do list and five exchange files, not opened. The runbook: the to-do list.
- **Labels.** The console for practice runs, pool figures from real grades: ALREADY RECORDED (rows B111, B112, B118 (b)). The package, its attack and its limits: ALREADY RECORDED (`records/`). The owner's yes to land during the run (2026-12-25, 5:29 PM): from the brief; the ruling file was not read. The landing form, the to-do edit: NEW. CHANGES A RULING: none.
- **Not searched:** VM101, SER8, the hosts, the private repository, the ruling files, files outside the repository.

# READY: the Observation Console shows a practice run while it runs

Base: 53f2404354a358b7b78569401072b2d4d0920838
Proof and scratch folders: none left (`/tmp/s868a`, removed).

**What TFM can show now**, on the console's page `/training`:
- the first training: four model families side by side, errors, the last saved steps of the curves, the ten largest inputs, Chapter 14's verdict;
- each finished retrain of WATCHER: new against live model, accepted or refused, and why;
- the pools of 20, 100 and 300: graded draws, hits, chance, lift with its interval, the odds; draws without a grade, by name.

**From which moment:** not from the landing alone. From the first import on VM101 and the copy to SER8 (`COPY_TO_SER8.md`). There is no switch. The first training of today's run is finished, so the first import shows it (l198a). Each later import adds the retrains that ended since.

**What it does not show:** a training or retrain that is still going on (named, not shown); anything new without a new import and copy; a calibrated chance ("Not yet calibrated", row B118 (c)); the attribution report; the full curves (row B128 (c)); historical or live pools ("no records imported"); comparison and replay (row B111).

**It never touches the run.** The import reads finished records and writes only to its own build folder; no lock, no card, lowest priority. l195a and l198a found names, sizes, change times (l195a also modes) the same before and after. The package changes nothing outside `observation_console/`, `docs/` and one test file, and no program outside the console imports it. The 44 older records stay as they are.

## Limits left by l195a and l198a

Lines are those of the files after this landing.

| Limit | Line |
|---|---|
| A retrain killed inside its Step 6 stays "still open" at every import, although its model is live (GAP 3) | `import_practice.py:33`, `:243` |
| A fifo in the place of a record hangs the import; the run is not harmed (NIT 6) | `import_practice.py:70` |
| If one retrain's record is damaged, the table counts the rest anew (NIT 7) | `static/app.js:3837` |
| A retrain killed in the middle of a step reads "being trained or checked now" until the approver closes it | `import_practice.py:206` |
| The neural net's errors are those of its last step, on a standardized target; the page says so | `static/app.js:3779`, `:3798`, `:3801` |
| Chapter 14's verdict is the one the training wrote itself | `static/app.js:3790` |
| A finished record keeps its first bytes; a later change of its source is reported, not taken over | `import_practice.py:385` |
| The practice list is made at the import, not fixed in the code; the page says so | `static/app.js:3918` |
| The part for finished retrains was tried with made-up numbers and one real retrain without a comparison; today's run had none finished | `records/READY_l198a.md`, Limits |

## Reviews

Built l191a; attacked l195a (BREAK 1, GAP 4, NIT 4); corrected l198a (the BREAK, three GAPs, two NITs). Nobody has attacked l198a's 73 changed program lines; it planted 11 faults and its tests caught all. **Beta reads the package after the commit, as with `f1fb8ca`.** The launcher looked at the page in a real browser on 2026-12-25, 7:02 PM (from the brief). No program line was changed here.

## Landing

26 paths (`landing_paths.txt`). By the owner's hand: none (`scripts/owner_land.py:86-87`, `scripts/gate12_parity_gate.py:174-185`).
1. `git apply --check -v --whitespace=error-all package_console_land.diff`, then `git apply`: no shift, on `53f2404` and behind the documents set.
2. `python3 -I todo_edit_console.py docs/TODO_CONSOLIDATED.md <new file> --prev <landing before> --date <YYYY-MM-DD> --final`; put the new file in place.
3. Stage by `landing_paths.txt`. **`git add -f observation_console/ingest/practice_experiments.json`**: `.gitignore:41` ignores it, and without it the import stops.

**If the documents set lands after this one:** its to-do edit runs as it is, but it would write "being built, not landed" about the console. Apply `docs_behind/todo_edit_docs2_behind.diff` to its `todo_edit_docs2.py` after its sums are checked and before `add_late.py`, and give it this landing's hash as `--prev`.

Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
