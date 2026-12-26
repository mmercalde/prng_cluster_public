# l217a: one read of the 000-999 map and the layer inspector for practice records (row B111)

**Verdict: BREAK 1, GAP 2, NIT 2. Do not land yet; one line needs changing first.** The figures on the page are true for the copied run. But if a draw ever holds a second seal, the page shows the refused pool as the sealed one, and a hit can read as a miss. The one-line correction was tried here and works. A run is not disturbed.

Base: `c6ed5ce`, with the four packages of `stack/`, then `package_l207a`, then `package_l209a`. All six apply cleanly. `sha256sum -c --quiet SHA256SUMS_lead`: no difference.

## Prior record

- **Searches** (this worktree, made after the probes, before this page was finished): `grep -n -i "landscape|heat map|heatmap|value.ordering|full_vote|layer inspector"` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`; rows B110, B111, B112 in the to-do list (first words only); `grep -rlis` for the same subject and for a second seal over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange` (file names only, 12 hits, not opened); `READY_l209a.md`, `READY_l207a.md`.
- **Labels.** Map, inspector and ranking program: ALREADY RECORDED (B110, B111; `e2e_vote_harness.py`, TODO-E2E-V12). "The earliest sealed record counts, a later one is SUPERSEDED": ALREADY RECORDED (`pool_contract.py:45`). Places after the sealed pool have nothing to be compared with: ALREADY RECORDED (`READY_l209a.md`, Limits). BREAK 1, GAP 1, GAP 2, NIT 1: NEW. CHANGES A RULING: none.
- **Not searched:** ruling files (`logs/`), the hosts, VM101, SER8, the private repository.

## What TFM can do now

On `/training` you choose a finished practice draw and see all 1,000 numbers by rank, the sealed pool of 20, 100 or 300 outlined, and for a tapped number its rank, votes, score, pools and whether it was drawn (`app.js` `practiceMap`; `test_the_page`). Below it you look inside the neural net of each training (`practiceNets`; `test_the_net_of_a_training_and_what_is_not_saved`). It works on the copied run.

I = `observation_console/ingest/import_practice.py`, J = `observation_console/static/app.js`, T = `tests/test_console_map_practice.py`.

## Findings

### BREAK 1. A second seal, refused by the grader, takes the place of the graded pool (I:538)
- **Run:** `second_seal_real_grader.py`, with the repository's own `append_sealed` and `grade_sealed_ledger` on a scratch copy. A different pool of 100 was sealed again for 2024-07-28 midday (graded line 50, a hit). The real grader wrote SUPERSEDED for line 460. **The console then shows line 460 as the sealed pool, and "miss" instead of "hit".** No warning.
- **Cause:** the line skips a later seal only if it has no grade line at all. The real grader does give it one.
- **Also:** if the draw was imported before the second seal, the import should keep the old record (`give`/`draw`, from the code; not run). The hit counts elsewhere on the page are not made from this.
- **How likely:** very rare. None of the 153 copied draws has two seals, and the loop stops with `partial_seal` when it finds two (`agents/watcher_loop.py:1005`, `:1870`). It needs a seal made outside the loop's own order.
- **Smallest correction:** in I:538, skip a later line unless its own grade is a hit or a miss. Tried and taken out again: line 50 and "hit" are shown, and T still passes 9 of 9. One test with a SUPERSEDED line belongs to it.

### GAP 1. A changed ledger line is called "still open ... not yet graded" (I:550)
- **Run:** `open_or_wrong.txt`, "ledger line changed", also "signed anew". The draw is rightly not shown. But it is graded and released, and its line no longer fits its grade. The page's reason hides that. After an earlier import the draw also leaves the choice list with this same reason, while its good record stays in the cache.
- **How likely:** very rare (damage or a hand edit), but this is the case where the reason matters.
- **Smallest correction:** where the draw is released, or a grade names that ledger line number with another sum, say "its ledger line does not match its grade".

### GAP 2. No test holds the raw scores to their own pool (I:695)
- **Run:** planted fault 4. With the check removed, all 9 tests pass.
- The code is right today: the scores were right for all five draws.
- **Smallest correction:** one test where the saved prediction holds another pool and the page must say "not recorded".

### NIT 1. A pool missing from the ledger is not named
With the line of the pool of 300 gone, the draw is shown with 20 and 100 and no word about 300 (`open_or_wrong.txt`). Very rare. Correction: name the missing size where a grade for it exists.

### NIT 2. The page does not say that places after the sealed pool are unchecked (J:3983)
It says "Its first votes equal the sealed pools, vote for vote". A ranking changed just after the pool of 300 is accepted, and so is a vote count of 0 for the best number (made-up faults; the votes are not compared). The READY states the limit; the page does not. Correction: add "later places have no sealed record to compare with".
Size of the effect: 9 to 15 neighbours after place 300 have scores closer than 1.5e-8 without being equal, and 6 to 15 are equal. On another processor such neighbours could change places. Against my own ranking none did.

## 1. Is what the page says true? Yes

`own_ranking.py` works from the model file, the survivor file and the generator's arithmetic, without the package's or Step 6's code. Five draws, all three models:

| Draw | Model | Named numbers | Result |
|---|---|---|---|
| 2024-07-28 midday | first neural net | 674 | all equal |
| 2024-08-13 evening | first neural net | 658 | all equal |
| 2024-08-22 evening | CatBoost | 669 | all equal |
| 2024-09-08 midday | CatBoost | 681 | all equal |
| 2024-09-17 midday | second neural net | 671 | all equal |

"All equal" means: rank and votes of all 1,000 numbers as the page words them for each tapped cell; the first 20 raw scores (largest difference 1.5e-8); the members of the three outlines; hit or miss; the drawn number; the ledger; the grades.

My first version disagreed in 4 of the 5 draws. That was my program: it used 64-bit arithmetic and another order for equal scores. With the net's 32-bit arithmetic and Step 6's order for equal scores, nothing differs.

The importer's own run repeats the builder's figure: 148 of 153 draws ranked and equal; the other 5 have no list of draws in the copy.

Nets (`nets.txt`): sizes 89-256-231-213-1, 89-186-80-1 and 89-194-136-82-1 are right, and 132 weight and bias figures agree with the model files. The bars of the histograms were not compared.
The copy holds no compare summaries, so "which family had the best score" was made up by me (`setup.py`) and is not checked.

## 2. Can something open or wrong appear? Open: no. Wrong: yes, BREAK 1

| Case | Result |
|---|---|
| Not released; release only begun; a grade missing | not shown, named |
| Model file or survivor file exchanged | no ranking, reason given; sealed pool shown |
| Ranking differs in place 20 | refused |
| Ranking differs right after the pool of 300 (259 different numbers in the made-up pool) | **accepted**, see NIT 2 |
| Ledger line changed | not shown, wrong reason (GAP 1) |
| Second seal without a grade line | the graded one is shown |
| Second seal that the grader refused | **the wrong one is shown** (BREAK 1) |
| Damaged line in the release record | no draw is taken, reason given |
| Half a line at the end of the ledger | left out, the rest is right |

## 3. Does it disturb a run? No

`trace_summary.txt`: a trace of the system calls of an import with `--rankings` (three rankings, one for each model). 334 opens below the run, all read-only; no lock, no card device, no network, no signal. Written: the build folder and its own temporary folders. All names, sizes, times and modes in the run were the same before and after; for the full import the file sums too.

Started while the run still goes: the copy is of an unfinished run (two open cycles, one retrain in training). It ranks what is released, and a later call adds the rest. The cost is one core at the lowest priority and 0.6 GB, about 0.7 s for each draw. It was not tried beside a process that is writing, nor on a machine with a card.

## 4. Words: in order

"probability" appears nowhere in the practice part. In the two new parts "chance" and "odds" do not appear either; "likely" appears once, in "It does not say how likely a number is". "Reconstructed" and "Not yet calibrated" are where they belong. The invented map is drawn on the first page only and says "invented numbers"; the practice records are on `/training` only (`words.txt`).

## 5. 300 draws and four retrains: fits (`three_hundred.txt`)

| What | Measured |
|---|---|
| 300 draw records | 2.4 MB, largest 8.2 KB |
| 5 nets | 72 KB |
| Files | 313 |
| Import without making rankings | 10.6 s, 455 MB |
| First answer of the page | 0.7 MB, 0.01 s |
| One chosen draw, on the server | 1.3 ms |
| Page in node | 0.5 s; 300 entries in the list, the oldest can be chosen |

The rankings there were copied, not made: 148 took 100 s here (607 MB), so 300 would take about 3.5 minutes (computed). 300 entries is one long plain list, newest first; usable, with no month groups.

## Planted faults: 3 of 4 caught by T (`planted.txt`)

| Fault | Caught |
|---|---|
| A ranking that differs from the sealed pool is kept | yes |
| A draw that is not released is shown | yes |
| Every rank on the page is one too small | yes |
| Raw scores of another pool are shown | **no** (GAP 2) |

## Tests run

| File | Result |
|---|---|
| `tests/test_console_map_practice.py` | 9 passed |
| `tests/test_console_o2_practice.py` | 17 passed |

One test file at a time, two threads. The trace import ran beside these two test files; it is not a test. Highest memory measured 0.6 GB; no process was killed. Neither file names `/home/michael/distributed_prng_analysis`. Their `daily3`, ledger and grade names lie under a temporary folder: `tests/test_console_o2_practice.py:45` and `tests/test_console_map_practice.py:37` (`mkdtemp`).

**Not run:** the other console suites, items 45 and 47, any training, card or real Step 6; no browser (the page ran in node only); nothing on VM101 or SER8.

## Clean-up

Scratch folder `/tmp/l217a_CWNL` removed. The six packages were taken out of this worktree again; only this folder is left. The probes name the scratch folder as an argument.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

MAP AND LAYER INSPECTOR, THE READ: BREAK 1, GAP 2, NIT 2; figures true yes; open or wrong can appear yes; a run is disturbed no; can land no; planted faults caught 3 of 4
