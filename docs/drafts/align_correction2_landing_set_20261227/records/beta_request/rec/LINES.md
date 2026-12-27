# The lines of correction 2, step by step (for Beta)

Counted with `count2.py` (`s909a/logs/`) against `72128a7`: code lines that are new or changed, no blanks, comments, docstrings or tests. The console patch is not in these numbers (6 lines in `import_practice.py` since s915a).

"Beta 48" and so on: the numbers in `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`. The first two steps are estimates; no package of them is in my inputs, so they cannot be counted by file.

| Step | Lines | Asked for by |
|---|---|---|
| First estimate | 89 | Beta 48, 12:15 PM: "consistent data semantics throughout the experimental pipeline". The 89 itself is named in Beta 54, 3:50 PM; which files: [filled in by the lead] s898a, `MAP_s898a.md`, section 1, table below |
| Second estimate | 160 | Beta 49, 2:24 PM: "The reported 160-line scope appears justified" |
| Third estimate | 257, limit 260 | Beta 52, 3:10 PM: 257 lines in 17 files; "autonomous retraining must preserve the same alignment semantics as initial training" |
| Fourth estimate | 369, limit 400 | Beta 54, 3:50 PM: "every affected consumer of the corrected data is accounted for" |
| `s909a`, first package | **388**, 18 files | Beta 54 |
| `s912a`, first fix round | **521**, 19 files | Beta 56, 5:24 PM: "Under no circumstances should missing, damaged or incompatible alignment information silently cause a return to the original counting method"; "Do not omit required corrections merely to remain below 400 lines" |
| `s915a`, second fix round | **515**, 19 files | the order of that round (BREAK 4: real retrains were refused). [Filled in by the lead:] the advisor's order of 2026-12-26, 7:06 PM: real retrains must work as before the package (BREAK 4), a comparison with that kind of folder, the 17 test lines, one damaged marker costs the console one line and not the import. No words of the owner or of Beta ask for this round by itself; it restores the condition that real draws stay unchanged |
| `s917a`, this round | **529**, 19 files | Beta and the owner, 2026-12-26, 9:06 and 9:28 PM, as the order quotes them: "Identifiable aligned practice artifacts must never silently revert to legacy processing"; "Accept a maximum of 541 program lines" |
| `s919a`, the last delta | **535**, 19 files | Beta 63, 2026-12-27, 7:28 AM: "Require valid, finite measurements and sufficient observations." All of it in `full_scoring_worker.py` (39, now 45); every other row of the table below is unchanged. Lost without it: a missing part of the training target counts 0.0 without a word |

## By file

| File | s909a | s912a | s915a | s917a | Requirement | Lost without it |
|---|---|---|---|---|---|---|
| `utils/sequence_alignment.py` | 182 | 284 | 281 | 295 | Beta 48, 49, 56; 9:06 PM | the rule itself, the check of every place, the reader of the setting |
| `prediction_generator.py` (Step 6) | 20 | 40 | 40 | 39 | Beta 52 "prediction generation", 56 | the vote and the seal count the old way; rows, folder and model are not compared |
| `full_scoring_worker.py` (Step 3) | 36 | 39 | 39 | 39 | Beta 48 (inputs and target), 56 (no false zero) | inputs and training target count the old way; a failed target is 0.0 |
| `agents/watcher_loop.py` | 27 | 27 | 24 | 24 | Beta 48 "separate-session", 52 "Controlled practice runs only" | the next draw is a session that never comes; the setting is not tied to practice |
| `generate_step3_scoring_jobs.py` | 24 | 21 | 21 | 19 | Beta 48, 56 | no survivor gets its place |
| `scripts/practice/run_practice_loop.py` | 20 | 20 | 20 | 20 | Beta 48 "controlled practice" | the practice cannot be set up with it |
| `meta_prediction_optimizer_anti_overfit.py` (Step 5) | 15 | 17 | 17 | 20 | Beta 52 "initial training", 56; 9:06 PM | a model from mixed rows; its record does not name the rule |
| `scripts/practice/play_once.py` | 15 | 15 | 15 | 15 | Beta 52 "initial training" | the first model is made the old way |
| `scripts/diagnostics/e2e_vote_harness.py` | 9 | 14 | 14 | 14 | Beta 54 "The retrain evaluation voting path" | the retrain's check votes the old way |
| `survivor_scorer.py` | 10 | 10 | 10 | 10 | Beta 48 "Preserve all 89 ML inputs" | the 89 inputs cannot be made from a survivor's own outputs |
| `scripts/diagnostics/loop_attribution.py` | 5 | 8 | 8 | 8 | Beta 54 "The survivor attribution voting path" | the attribution explains other votes than the sealed ones |
| `agents/retrain_check.py` | 6 | 6 | 6 | 6 | Beta 52, retraining | an aligned and an unaligned model are refused without the reason |
| `agents/retrain_swap.py` | 6 | 6 | 6 | 6 | Beta 52, retraining | both count as the same recipe |
| `pool_contract.py` | 3 | 3 | 3 | 3 | Beta 48 "separate-session" | the next draw of a one-session stream is wrong |
| `e2e_miss_report.py`, `e2e_step5_ranker.py`, `utils/step1_screen.py` | 3 each | 3 each | 3 each | 3 each | Beta 54 "every affected consumer" | they count placed rows the old way without a word |
| `scripts/diagnostics/attribution_cycle.py` | 0 | 1 | 1 | 1 | Beta 54, attribution | its fixed sum of the miss report is wrong; no attribution is written |
| `scripts/practice/random_control.py` | 1 | 1 | 1 | 1 | Beta 48 "separate-session" | control pools are sealed for a draw that never comes |
| **Total** | **388** | **521** | **515** | **529** | | |

## The 14 lines of this round
- `setting_of` and its two helpers: 14 more. They ask the model's record, the source by its marker or by the clone's name, and know a renamed clone.
- Step 5: 3 more. The shortcut and its line are gone; the refusal of placed rows in a folder without the setting is new.
- Step 3: 2 fewer, Step 6: 1 fewer. The shortcuts "no marker, do not ask" are gone.

## Added by the lead
- **After the last delta: 541 = 535 and the 6 of the console patch; limit 541.** Before it: 535 = 529 and the 6 Python lines of the console patch; the reader s918a counted both together. The page's few JavaScript lines are in neither number.
- **The first estimate, 89 lines in 10 files (s898a, by reading):** `survivor_scorer.py` 25, `full_scoring_worker.py` 35, `prediction_generator.py` 11, `pool_contract.py` 5, `scripts/practice/run_practice_loop.py` 3, `scripts/practice/play_once.py` 1, `agents/watcher_loop.py` 1, the switch 8 (`full_scoring.json`, `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py`). It covered survivors with ONE skip only, in Steps 3 and 6.
- **The second, 160 lines in 11 files (the lead, `SKIP_PAGE_20261226.md`, section 4, by estimate):** those 89, about 45 for walking the variable skips again in one new helper, about 25 for the place where a survivor goes on. It still left out the retrain check, the harness, the attribution, Step 5, the other programs that count draws, and every check of a missing or damaged place.
