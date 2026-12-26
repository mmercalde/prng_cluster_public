# READY l198a: the Observation Console takes a practice experiment while it runs, with the corrections of attack l195a

Base: 53f2404354a358b7b78569401072b2d4d0920838
Proof and scratch folders: `/tmp/l198a_scratch` (removed at the end of this job). Nothing else outside the worktree.
Files here: `package_l198a.diff` (the whole, against the base; replaces `package_l191b.diff`), `delta_since_l191b.diff` (what this job changed), the runbook, `probes/`, `page_now.txt`, `SHA256SUMS`.
Changed since l191b: 73 program lines (64 new, 9 removed), 81 test lines, 2 lines in the older runbook. This file replaces `READY_l191a.md`.

## Prior record

Searches: `grep -rlE` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, for: `practice_experiments|o2\.practice|import_practice|luck k/1000` (nothing); `used_rounds` (nothing); `ERROR_MISSING` (the to-do list and exchange files on rows B133 and B193; I did not open them, the meaning is taken from `pool_contract.py:26`); `RUNBOOK_SER8_CACHE` (`docs/TODO_CONSOLIDATED.md`). Read whole: `ATTACK_l195a.md`, `READY_l191a.md`.

| Item | Label |
|---|---|
| Console extended to practice records | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:452-453`, rows B111, B112) |
| Pool figures from real grades | ALREADY RECORDED (same file, `:459`, row B118 b) |
| Points 1 to 6 below | ALREADY RECORDED (`ATTACK_l195a.md`, findings 1, 2, 4, 5, 8, 9) |
| The neural net's errors are those of its last step, not of the kept model | NEW (found while doing point 2) |
| CHANGES A RULING | none |

Not searched: VM101, SER8, the hosts, the private repository, files outside the repository.

## What TFM can now do

It can show a practice experiment on `/training` while it runs, without touching it: the first training with its four families, WATCHER's retrains and their hits against the live model, and the pools of 20, 100 and 300 with their chance. What is not there is named with its reason. Main has none of this.

- Import: `observation_console/ingest/import_practice.py`, described by `practice_experiments.json`. It takes finished records only, reads only, takes no lock and no card.
- Page: `static/app.js` (`practiceTraining`, `practiceRetrains`, `practicePools`, `initPractice`), `serve.py` (`practice_view`, address `/api/o2/practice`).
- Copy to SER8: `cache_swap.sh`, `copy_to_ser8.sh`, `RUNBOOK_SER8_CACHE_l191a.md` (unchanged by this job).

## The six points

Tests are in `tests/test_console_o2_practice.py`.

| # | Now | Where | Test |
|---|---|---|---|
| 1 | The chart's dashed line and its words use the chance of the row "all draws": today 2.0%, 9.5%, 26.0%. "luck k/1000" is gone from this section. One sentence, once, says that a pool can hold fewer different numbers than its name. The made-up fixtures' chart is unchanged. | `serve.py:909`; `app.js:207`, `:3862` | `test_the_chart_and_the_table_say_the_same_chance` |
| 2 | Rows "steps kept" (catboost "1 of 268"), "training error of the kept model", "validation error of the kept model". Under the curves: "These later steps (258 to 267) are not in the model". | `app.js:3779`, `:3785`, `:3812` | `test_the_errors_are_named_for_the_steps_the_model_kept` |
| 3 | A draw without a grade stands under its pool with draw and reason. Before the run's first sealed pool: "so nothing was lost". Later: "A pool is missing here". | `import_practice.py:313`, `:347`; `app.js:3847` | `test_a_draw_without_a_grade_is_named_under_its_pool` |
| 4 | The first line of the older runbook says that it is replaced and that its block takes the practice records away. | `RUNBOOK_SER8_CACHE_s275a.md:1` | none (text); `test_console_o2_cache_swap.py`, which reads its blocks, passes |
| 5 | Both missed faults are caught. | the test file | tests of points 1 and 2 |
| 6 | A running retrain reads "being trained or checked now (as of this import)". | `import_practice.py:228`, `:241` | `test_a_retrain_that_is_running_is_named_as_running` |

**The neural net in point 2.** Its report does not say how many steps were kept, and its errors are those of its last step (`training_diagnostics.py:548-549`). The training keeps the weights with the lowest validation error (`train_single_trial.py:780-793`). To call 0.8881 and 1.037 "of the kept model" would be wrong. The page marks them "(its last step)" and says why in one note. The same mark appears for any family whose report lacks the kept steps.

**Point 6, exactly.** "Running" means: the approver's record says intent, and a step in the retrain's own journal has begun and not ended. A run that was killed in the middle of a step looks the same until the approver closes it. Between two steps the older words "the approver's record says intent" can still appear.

## What I ran

One file at a time, two threads. No failure.

| Test file | Result | Peak |
|---|---|---|
| `test_console_o2_practice.py` | 17 passed | 0.46 GB |
| `test_console_o2_view.py` | 65 passed, 2 skipped | 0.15 GB |
| `test_observation_console_o1.py` | 51 passed, 6 skipped | 0.05 GB |
| `test_console_o2_serve.py` | 88 passed | 0.06 GB |
| `test_console_o2_cache_swap.py` | 25 passed | 0.49 GB |

- **Planted faults:** 11 of 11 caught (`probes/planted.py`): the eight of l195a, with numbers 5 and 6 that were missed, and three new ones for points 1 to 3. The files were the same afterwards, by hash.
- **The 44 old records** (`probes/old44_unchanged.py`, on a copy of `~/l191a_old44`, which was not among my named inputs): 47 files with the same bytes after an import beside them; all replies, the older page section and all 44 record views equal to main's.
- **Today's run (`now/`):** imported again; names, sizes, change times and modes of its files are the same before and after.
- `SHA256SUMS_lead` matched at the start. `package_l198a.diff`, applied to the base, gives exactly the files of this worktree.

**Fixed paths:** none of the five files holds `/home/michael/distributed_prng_analysis`, `daily3` or a pointer name. Name hits: `ledger_line`, a field of made-up grades (`test_console_o2_practice.py:86`, `:345`, `:349`; written below `tempfile.mkdtemp`, line 45), and in `view:1135` and `o1:113` the panel name `q4_sealed_pool_grades`.

**Slips:** the first run of the new tests did not find node (4 skipped); a later one ran without the venv and stopped. Both were repeated correctly; the results above are the repeats.

**Not run:** a real browser (the page ran in node, so its look is not checked), VM101, SER8, a real copy between machines, any pipeline step or training, the console test files not listed above (they passed with l191a, before these corrections).

## Limits

- GAP 3 of l195a, not touched: a retrain killed inside its Step 6 stays "still open" at each import although its model is live.
- NITs 6 and 7, not touched: a fifo in the place of a record hangs the import (the run is not harmed); if one retrain's record is damaged, the table counts the rest anew.
- `now/` holds no finished retrain. That part was shown with stand-in numbers only (l191a).
- Chapter 14's verdict is the one the training wrote itself. The neural net's errors are on a standardized target, the trees' on the raw one; the page says so.
- A finished record keeps its first bytes. If its source changes later, the import says so and does not replace it.
- The stretches of the pool figures are cut at each finished retrain that made a comparison or went live.
- The practice list is made at the import, not fixed in the code; the page says so.

## For the landing

`.gitignore` ignores `*.json`: **`observation_console/ingest/practice_experiments.json` must be staged with `git add -f`**, or the import has no experiment. The diff holds it.

## What forbids "on", and which run turns it on

There is no switch. It needs the owner's landing, then the runbook: part 1 on VM101, parts 2 and 3 on SER8. The first import on VM101 turns it on; the first training is finished, so that import will show it. Each later import adds the retrains that ended since.

Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## The page's text for `now/`

```
server pid 3873354; older records shown 0, left out 0
The second practice run (300 made-up draws, 2026-12-25): synthetic practice draws
So far: draws graded 51 (planned 300); finished retrains 0: new model live 0, refused 0, other 0. Imported 2026-12-26T02:47:13Z.
Not shown: retrain 34092ecbc8124d96bcd00ff3ba4fe33f. being trained or checked now (as of this import)
WATCHER's retrains
No finished retrain has been imported.
Pools of 20, 100 and 300: class practice (synthetic practice draws)
A pool can hold fewer different numbers than its name says; chance is counted from the different numbers.
pool of 20
Estimated chance
Not yet calibratedno calibration exists for these poolsdraws | graded | hits | hit rate | chance | hits by chance | lift | lift, 95% interval | odds of as many by chance alone | 
all draws | 51 | 0 | 0.0% | 2.0% | 1.01 | 0.00 | 0.00 to 3.53 | 100.0% | 
Each graded draw and chance (pool of 20, synthetic practice draws)
chance = 2.0% (dashed) (grey)graded draw: filled = hit, open = miss (orange)
Without a grade: 2024-07-19 evening. Reason: no sealed record for a target that was due. This lies before the run's first sealed pool (2024-07-20 midday), so nothing was lost.
pool of 100
Estimated chance
Not yet calibratedno calibration exists for these poolsdraws | graded | hits | hit rate | chance | hits by chance | lift | lift, 95% interval | odds of as many by chance alone | 
all draws | 51 | 4 | 7.8% | 9.5% | 4.85 | 0.82 | 0.23 to 1.99 | 72.7% | 
Each graded draw and chance (pool of 100, synthetic practice draws)
chance = 9.5% (dashed) (grey)graded draw: filled = hit, open = miss (orange)
pool of 300
Estimated chance
Not yet calibratedno calibration exists for these poolsdraws | graded | hits | hit rate | chance | hits by chance | lift | lift, 95% interval | odds of as many by chance alone | 
all draws | 51 | 8 | 15.7% | 26.0% | 13.27 | 0.60 | 0.27 to 1.10 | 97.3% | 
Each graded draw and chance (pool of 300, synthetic practice draws)
chance = 26.0% (dashed) (grey)graded draw: filled = hit, open = miss (orange)
These are many looks at one run, so the odds only describe it; they prove nothing.
First training
The four families side by side
what | neural_net (best score) | catboost | lightgbm | xgboost | 
ended | yes | yes | yes | yes | 
score (Step 5) | -0.004554 | -0.01004 | -0.04312 | -0.02925 | 
steps kept | not recorded: not in its report | 1 of 268 | 196 of 196 | 102 of 102 | 
training error of the kept model | 0.8881 (its last step) | 0.00002589 | 0.00001574 | 0.000005534 | 
validation error of the kept model | 1.037 (its last step) | 0.00002611 | 0.00002696 | 0.00002661 | 
overfit gap (validation minus training) | 0.1493 (its last step) | 2.146e-7 | 0.00001123 | 0.00002107 | 
fit score (R squared) | -0.004554 | -0.01004 | -0.04312 | -0.02925 | 
Chapter 14's verdict | ok | ok | critical: Severe overfitting (gap ratio: 0.71) | critical: Severe overfitting (gap ratio: 3.81) | 
the family's own record | recorded | recorded | recorded | recorded | 
model file | recorded | recorded | recorded | recorded | 
The neural net's errors are on a standardized target, the trees' on the raw one: compare errors and gaps within a family, scores across them. The verdict is the one the training wrote itself.
"its last step": the report gives the error of the last step and does not say which steps the model kept. The neural net keeps the step with the lowest validation error, which can be an earlier one.
neural_net: curves (last 10 rounds saved of 38) and inputs
Training error, step by step (last 10 rounds saved of 38)
From step 28 to step 37; lowest 0.88752, highest 0.95454.
technical details
steps 28..37 (epoch); range 0.88752 - 0.95454 (gaps left unplotted)
Validation error, step by step (last 10 rounds saved of 38)
From step 28 to step 37; lowest 0.99993, highest 1.0373.
technical details
steps 28..37 (epoch); range 0.99993 - 1.0373 (gaps left unplotted)
Feature importance, ten largest
input | mean |input gradient| | 
tens_digit_agreement | 0.0001666 | 
hundreds_digit_agreement | 0.0001646 | 
batt_bf_hamming_std | 0.0001529 | 
batt_fft_spectral_conc | 0.0001189 | 
batt_ac_sig_lag_count | 0.0001117 | 
batt_ac_lag_10 | 0.0001075 | 
batt_ac_decay_rate | 0.0001003 | 
batt_bf_hamming_mean | 0.00008487 | 
pred_min | 0.00007918 | 
batt_ac_lag_02 | 0.00007689 | 
catboost: curves (last 10 rounds saved of 268) and inputs
Training error, step by step (last 10 rounds saved of 268)
From step 258 to step 267; lowest 1.1226e-8, highest 1.4337e-8.
technical details
steps 258..267 (round); range 1.1226e-8 - 1.4337e-8 (gaps left unplotted)
Validation error, step by step (last 10 rounds saved of 268)
From step 258 to step 267; lowest 0.000030912, highest 0.000030928.
technical details
steps 258..267 (round); range 0.000030912 - 0.000030928 (gaps left unplotted)
These later steps (258 to 267) are not in the model: it keeps the first 1 of 268, and steps are numbered from 0.
Feature importance, ten largest
input | prediction_values_change | 
tens_digit_agreement | 35.94 | 
batt_bf_hamming_std | 19.71 | 
temporal_stability_trend | 17.21 | 
batt_cs_max_excursion | 14.96 | 
hundreds_digit_agreement | 12.18 | 
actual_mean | 0 | 
actual_std | 0 | 
batt_ac_decay_rate | 0 | 
batt_ac_lag_01 | 0 | 
batt_ac_lag_02 | 0 | 
lightgbm: curves (last 10 rounds saved of 196) and inputs
Training error, step by step (last 10 rounds saved of 196)
From step 186 to step 195; lowest 0.000015737, highest 0.000016055.
technical details
steps 186..195 (round); range 0.000015737 - 0.000016055 (gaps left unplotted)
Validation error, step by step (last 10 rounds saved of 196)
From step 186 to step 195; lowest 0.000026906, highest 0.000026964.
technical details
steps 186..195 (round); range 0.000026906 - 0.000026964 (gaps left unplotted)
Feature importance, ten largest
input | gain | 
batt_bf_hamming_std | 0.02875 | 
batt_ac_lag_02 | 0.02515 | 
hundreds_digit_agreement | 0.02081 | 
batt_ac_lag_10 | 0.02073 | 
tens_digit_agreement | 0.01549 | 
batt_ac_lag_04 | 0.01387 | 
residue_5_coherence | 0.01349 | 
expected_digit_match_count | 0.01331 | 
batt_ac_decay_rate | 0.01287 | 
residue_1138_coherence | 0.01284 | 
xgboost: curves (last 10 rounds saved of 102) and inputs
Training error, step by step (last 10 rounds saved of 102)
From step 92 to step 101; lowest 0.0000055341, highest 0.0000062412.
technical details
steps 92..101 (round); range 0.0000055341 - 0.0000062412 (gaps left unplotted)
Validation error, step by step (last 10 rounds saved of 102)
From step 92 to step 101; lowest 0.000026554, highest 0.000026616.
technical details
steps 92..101 (round); range 0.000026554 - 0.000026616 (gaps left unplotted)
Feature importance, ten largest
input | gain | 
residue_115_kl_divergence | 0.00008052 | 
residue_5_kl_divergence | 0.00007445 | 
tens_digit_agreement | 0.00007406 | 
batt_bf_hamming_std | 0.00007092 | 
residue_5_coherence | 0.00006871 | 
temporal_stability_trend | 0.00006869 | 
batt_fft_spectral_conc | 0.00006840 | 
residue_1138_kl_divergence | 0.00006719 | 
hundreds_digit_agreement | 0.00006694 | 
residual_std | 0.00006547 | 
first training: each rests on the practice list, which was made at the import. It shows that nothing changed since then; it is not fixed in the code.
technical details
practice/SHA256SUMS f56fa88fc35957e5d518e7ab183072fdcfd2781b49f976b0190af2454ec62241
source files: practice/SOURCES_SHA256SUMS.txt a1d072aec6d8f694197fed2fa800b452510138030ee531711197ee07a7de9269
Pools of 20, 100 and 300: class historical
no records imported
Pools of 20, 100 and 300: class live
no records imported

server ended: -15
```
