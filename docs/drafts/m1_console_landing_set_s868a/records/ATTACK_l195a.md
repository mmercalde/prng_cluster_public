# ATTACK l195a: the Observation Console takes a practice experiment while it runs

Package `package_l191b.diff` on `53f2404`. Short attack, one round. Written 2026-12-25.

## Verdict

**BREAK 1, GAP 4, NIT 4. It should not land until one line on the page is corrected (finding 1).** Every number in the tables for today's run is right, recomputed from the files. The dashed "luck" line in the charts, and its words, are wrong for today's run. The import cannot harm the run. No unfinished record was shown as finished. One kind of finished retrain is left out for ever.

## Prior record

Searches, in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, each with `grep -rlE`:
`import_practice|practice_experiments|o2\.practice` (nothing); `CHILDREN_RECONCILED` (`docs/exchange/from_gemini/X-M1-ITEM59_R2_GEMINI_REVIEW.md:89`, which describes how the approver sets it, not this case); `used_round_number` (nothing); `luck_probability|luck line` (nothing); `RUNBOOK_SER8_CACHE` (`docs/TODO_CONSOLIDATED.md`). One file whose name holds a space, `docs/CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_2 .md`, was not searched.

| Item | Label |
|---|---|
| Console extended to practice records (rows B111, B112, B118 b) | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md`) |
| The older runbook is replaced | ALREADY RECORDED (first line of `RUNBOOK_SER8_CACHE_l191a.md`); what its block does to the new folder: NEW |
| All other findings below | NEW, as far as these searches reach |
| CHANGES A RULING | none |

Not searched: VM101, SER8, the hosts, the private repository, files outside the repository.

## What TFM can now do

It can show a running practice experiment on `/training` without touching it. For today's run (`now/`): the first training with four families, 51 graded draws in three pools, and by name the one retrain that is still going on (`import_practice.py`, `experiment()`; tests `test_the_page`, `test_a_retrain_that_is_still_open_is_left_out`).

## Findings

**1. BREAK. The chart's chance line is wrong for today's run.** `serve.py`, `_practice_pools` calls `_summarise_q4_probability` with the pool's size, and `static/app.js:196` and `:207` draw and name it (`serve.py:440`, `:907`).
- The pools hold fewer different numbers than their name. Today: 17 to 20, 91 to 98, and 247 to 275.
- The table says chance 26.0% for the pool of 300; the chart right below says "luck k/1000 = 30.0%". For the pool of 100 it is 9.5% against 10.0%. For the pool of 20 both round to 2.0%.
- Run: `out/page_now.txt`, `out/recompute_now.txt`. Happens today.
- Correction: for real grades, give the chart the same chance as the row "all draws", and say once that a pool can hold fewer different numbers than its name.

**2. GAP. Catboost's errors "at the end" are those of its first step.** `static/app.js:3781-3783`.
- Catboost kept 1 of its 268 steps (`used_rounds` 1). The table's 0.00002589 and 0.00002611 belong to that step. The curve below shows steps 258 to 267, which the kept model does not hold, and ends at 0.000000011.
- So "gap 0.0000002, verdict ok" stands above a curve whose last gap is 0.000031, with no word why. The numbers are the file's own; the label misleads. Happens today.
- Correction: say "error of the kept model" and add "steps kept: 1 of 268" (the record already holds `used_rounds`).

**3. GAP. A retrain killed during its Step 6 is left out for ever, although its model is live.** `import_practice.py:33` and `:233`.
- After such a kill the approver's record ends at interrupted / `CHILDREN_RECONCILED`. `recover()` rewrites that only while the journal has no `PROMOTED` line (`stack/package_i26_land.diff`, `recover`, the line `cut = [] if promoting or any(... "PROMOTED" ...)`).
- The page then says "still open" at each import, does not count the live model, and does not cut the pool figures at that retrain.
- Run: `out/half_states.txt`, "kill in Step 6", three looks with the real `recover` and `_reconcile`. It can happen today only if the run is killed inside a retrain's Step 6; the normal stop file lets the step end.
- Correction: `CHILDREN_RECONCILED` counts as open only while the journal holds no `PROMOTED`; with it, and with Step 6 begun, the retrain is final and live.

**4. GAP. A grade that is missing is not shown.** `import_practice.py:338` writes `other_states`; the page never reads it. Today one draw (2024-07-19 evening, pool of 20) is `ERROR_MISSING`, "no sealed record for a target that was due". The page only says 51 graded. Correction: one line under the pool with the other states and their counts.

**5. GAP. The older runbook's block takes the practice records off SER8 and says COPY DONE.** It copies without `practice/`, and its check of 47 files still holds. My made-up build has 2 old records, so I put its count (5) in the place of 47: `out/copy_ser8.txt`, last line. The practice section would then read "no records imported"; the next copy with the new block brings it back. Correction: a first line in `RUNBOOK_SER8_CACHE_s275a.md` that it is replaced.

**6. NIT. A fifo in the place of a record hangs the import** (`import_practice.py:70`; ended after 5 seconds in `out/harm.txt`). The run is not touched. No program of the run makes one. Correction: read regular files only.

**7. NIT. Retrain numbers can shift (`static/app.js:3824`; by reading, not run).** If one retrain's record is damaged, the table counts the rest 1, 2 from new, while the pool rows keep the old numbers. Correction: use the number that `progress.json` holds.

**8. NIT. Two planted faults pass the package's tests** (below: 5 and 6). Correction: in the test, one pool with fewer different numbers than its name, and different training and validation errors read from the table.

**9. NIT. "still open: the approver's record says intent"** does not tell him that this retrain is being trained now.

## The six points

1. **Today's run.** Import 0.81 s, peak 87 MB, one record plus the counts. All table numbers equal my own recomputation (`probes/recompute_now.py`, "NOT FOUND: []"): scores, R squared, errors, gaps, rounds, graded, hits, chance, lift and odds. The ten largest inputs of all four families and the three lift intervals are equal too (the intervals by my own root search; the last four lines of `out/recompute_now.txt`, from a few lines typed at the terminal). The retrain begun after draw 51 is left out by name. Wrong or misleading: findings 1, 2, 4 and 9.
2. **Harm.** No.
   - Names, sizes, change times and modes under `now/` are the same before and after. In a trace, no file of the source was opened for writing, and no lock was taken. Reading may update a file's last-read time, as any reading does.
   - No torch, cupy or model library is loaded. A 1 GB checkpoint is read whole: 2.3 s, peak 1.07 GB. Links out of the folder and to `/dev/zero` are refused by name.
   - A file is open only while it is read; an open file does not stop a rename on Linux, and a file replaced meanwhile is left out (by reading, and `test_a_file_that_changes_while_it_is_read`).
3. **Half-finished states** (`out/half_states.txt`). Cuts in Step 3, in Step 5, in the copy of the reports, after the check, after a refusal: left out while open, then shown as not live once the approver has closed them. After the cut in the copy, four families are listed although one report is missing. "Kill after PROMOTED" also stays open in my run, but I gave `recover` no WATCHER, so it could not start Step 6; that line proves nothing about the package. Half-written summaries: `test_an_unfinished_first_training_is_left_out_by_name`. Two retrains open at once: not run.
4. **List and pin** (`out/list_pin.txt`). A changed, missing or foreign record is left out by name, and the word "verified" is nowhere in the section. A file added without a list entry is ignored by the page and refused by the copy. The new list cannot vouch for an old record, and an old name is refused as practice. `o2_validate.py` and `extract_step5.py` are not in the diff. The 44 real old records were not in my inputs: shown with 2 made-up ones only.
5. **Copy to SER8** (`out/copy_ser8.txt`, stand-in ssh). `live/` stayed in every case. An import during the copy ends with COPY FAILED and the old cache stays; a cut does the same and the block then works again; undo works. Older block: finding 5.
6. **Words.** "synthetic practice draws" in the heads, "Not yet calibrated" at all three pools, no "confidence". Script and HTML in a label, a request and a reason are shown as text. Practice pools have charts of their own. No missing value was shown as 0; the zeros in catboost's input list are in its file.

## Planted faults: 6 of 8 caught (`out/planted.txt`)

| Fault | Caught |
|---|---|
| 1 unfinished summary taken | yes |
| 2 retrain with an open swap taken | yes |
| 3 retrain still at "intent" taken | yes |
| 4 new and live hits exchanged | yes |
| 5 chance from the pool's name, not its different numbers | **no** |
| 6 validation error shown as training error | **no** |
| 7 missing value shown as 0 | yes |
| 8 a stretch counts the retrain's own draw twice | yes |

## What I ran

One file at a time, two threads. `SHA256SUMS_lead` passed before and after.

| Test file | Result | Peak |
|---|---|---|
| `test_console_o2_practice.py` | 13 passed | 0.46 GB |
| `test_console_o2_view.py` | 65 passed, 2 skipped | 0.15 GB |
| `test_observation_console_o1.py` | 51 passed, 6 skipped | 0.05 GB |
| `test_console_o2_serve.py` | 88 passed | 0.06 GB |
| `test_console_o2_cache_swap.py` | 25 passed | 0.49 GB |
| `test_console_o2_trust.py` | 56 passed, 1 skipped | 0.43 GB |

Fixed paths: none of the six holds `/home/michael/distributed_prng_analysis` or a `daily3` name. Name hits, read in the grep lines: `ledger_line`, a field of a made-up grade (`test_console_o2_practice.py:85`, files under `tempfile.mkdtemp`, line 45), and the panel name `q4_sealed_pool_grades` (`view:1135`, `o1:113`).

**Not run:** a real browser (the page ran in node, so its look is not checked), VM101, SER8, any pipeline step or training, the other console test files.

**Two slips of mine:** the first import ran without the venv and stopped for want of numpy; the first page run did not find node. Both were repeated correctly.

Clean-up: the package was taken out of my worktree again, and `/tmp/l195a` (one tree, scratch) removed.

Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## The page's text for `now/`

```
server pid 3760251; older records shown 0, left out 0
The second practice run (300 made-up draws, 2026-12-25): synthetic practice draws
So far: draws graded 51 (planned 300); finished retrains 0: new model live 0, refused 0, other 0. Imported 2026-12-26T02:18:08Z.
Not shown: retrain 34092ecbc8124d96bcd00ff3ba4fe33f. still open: the approver's record says intent
WATCHER's retrains
No finished retrain has been imported.
Pools of 20, 100 and 300: class practice (synthetic practice draws)
pool of 20
Estimated chance
Not yet calibratedno calibration exists for these poolsdraws | graded | hits | hit rate | chance | hits by chance | lift | lift, 95% interval | odds of as many by chance alone | 
all draws | 51 | 0 | 0.0% | 2.0% | 1.01 | 0.00 | 0.00 to 3.53 | 100.0% | 
Each graded draw and chance (pool of 20, synthetic practice draws)
luck k/1000 = 2.0% (dashed) (grey)graded draw: filled = hit, open = miss (orange)
pool of 100
Estimated chance
Not yet calibratedno calibration exists for these poolsdraws | graded | hits | hit rate | chance | hits by chance | lift | lift, 95% interval | odds of as many by chance alone | 
all draws | 51 | 4 | 7.8% | 9.5% | 4.85 | 0.82 | 0.23 to 1.99 | 72.7% | 
Each graded draw and chance (pool of 100, synthetic practice draws)
luck k/1000 = 10.0% (dashed) (grey)graded draw: filled = hit, open = miss (orange)
pool of 300
Estimated chance
Not yet calibratedno calibration exists for these poolsdraws | graded | hits | hit rate | chance | hits by chance | lift | lift, 95% interval | odds of as many by chance alone | 
all draws | 51 | 8 | 15.7% | 26.0% | 13.27 | 0.60 | 0.27 to 1.10 | 97.3% | 
Each graded draw and chance (pool of 300, synthetic practice draws)
luck k/1000 = 30.0% (dashed) (grey)graded draw: filled = hit, open = miss (orange)
These are many looks at one run, so the odds only describe it; they prove nothing.
First training
The four families side by side
what | neural_net (best score) | catboost | lightgbm | xgboost | 
ended | yes | yes | yes | yes | 
score (Step 5) | -0.004554 | -0.01004 | -0.04312 | -0.02925 | 
training error at the end | 0.8881 | 0.00002589 | 0.00001574 | 0.000005534 | 
validation error at the end | 1.037 | 0.00002611 | 0.00002696 | 0.00002661 | 
overfit gap (validation minus training) | 0.1493 | 2.146e-7 | 0.00001123 | 0.00002107 | 
fit score (R squared) | -0.004554 | -0.01004 | -0.04312 | -0.02925 | 
Chapter 14's verdict | ok | ok | critical: Severe overfitting (gap ratio: 0.71) | critical: Severe overfitting (gap ratio: 3.81) | 
the family's own record | recorded | recorded | recorded | recorded | 
model file | recorded | recorded | recorded | recorded | 
The neural net's errors are on a standardized target, the trees' on the raw one: compare errors and gaps within a family, scores across them. The verdict is the one the training wrote itself.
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
practice/SHA256SUMS dbcbdb82e504755cf079c6dacf103dc1294c32516db950b0b589071e5034ae4f
source files: practice/SOURCES_SHA256SUMS.txt a1d072aec6d8f694197fed2fa800b452510138030ee531711197ee07a7de9269
Pools of 20, 100 and 300: class historical
no records imported
Pools of 20, 100 and 300: class live
no records imported

server ended: -15
```
