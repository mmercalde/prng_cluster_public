BREAK 0, GAP 2, NIT 5

# READ l233a: the console's full training history (l232a)

Base: 1238a39d5db6c6ab8c2480044326f48b0e9bce9f. Both diffs apply in order; the input sums are right. Proof and scratch folders: none left.
Lines are in `observation_console/static/app.js` with both packages on it. I did not write this package and changed nothing in it.

## Prior record

1. **Searches:** `grep -rln "full training history\|training_history" docs --include=*.md`; `grep -n` for B111 and B128 (c) in `docs/TODO_CONSOLIDATED.md`;
   `grep -rn "training_history\|used_rounds\|restored_best\|best_iteration" --include=*.py .`.
2. **Found:** `docs/TODO_CONSOLIDATED.md:496` (B111) and `:513` (B128 c); `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md`; `docs/drafts/b128c_landing_set_s889a/`;
   `docs/exchange/from_beta/X-B128C-CURVES_R1_BETA_REVIEW.md`; `READY_l232a.md`. These were found by name; I did not read them in full, apart from the READY.
3. **Items:** GAP 1, GAP 2 and the nits: NEW. The size of the one reply: ALREADY RECORDED (READY, question 1). Nothing CHANGES A RULING.
4. **Not searched:** `logs/`, the hosts, the SER8 archives, the private repository. The other places on the owner's search list had only the first search above.

## Findings

- **GAP 1, :3156. A false sentence on a thinned chart.** With more than 500 held points that are not neighbours the page says "There are many points, so only
  the line is drawn", but it draws the points and almost no line. The picture itself is right. See it: a tree of 12,001 rounds held one in 3, or a net of
  5,000 epochs (layer figures one in 6). Today's search ranges do not reach it (trees at most 500 rounds, net at most 200 epochs). Corrected in `proposed.diff`.
- **GAP 2, tests. Four of my five planted faults stay green** (point 8). `proposed.diff` adds the test that catches them.
- **NIT 1, :3809. A dashed line can be missing without a word**, although the text above names the step: when one series ends before the kept step
  (LightGBM, thinned, stopped early). Corrected in `proposed.diff`.
- **NIT 2, :3815 and :3004. The reason is loose for LightGBM after early stopping.** The training error of the later steps is "no finite value" and "broken or never
  saved"; in truth the model has no trees there, so it was not measured. Final tree fits made inside Step 5 have no early stopping, so they do not show it.
- **NIT 3, :3903. "Training error of the kept model ... (its last step)"** stands under "the weights of step 5". The note below the table explains it. The label is older than this package.
- **NIT 4, :3863. Six digits.** If the smallest and largest weight differ only after the sixth digit, the picture is widened by one half each way, though the
  counts were made on the narrow range. By reading only.
- **NIT 5, :3798, :3812.** "1 rounds ran"; the technical line of a net's chart says "round" where the older charts say "epoch".

## The eight points

1. **Picture equals the record: yes.** I computed every point, line and dashed line again from the imported record and compared them with the page: one round; constant; no finite
   value; gaps at both ends and at the kept step; 1e-300 and 1e300; 5,000 whole; 12,001 thinned; a net of 5,000. No wrong place, no line over a missing step, no
   invented zero. Missing values are named (the list stops after 20, with the count and the last).
2. **Kept step: right in all four families.** By reading the trainer, the recorder and the installed libraries; no model was trained here.
   Neural net: the recorder and the trainer use the same rule (`val_loss < best`), and the trainer loads those weights back. XGBoost: the saved model keeps and uses every tree, also after early
   stopping, so the last step is right. LightGBM: trimmed to its best step when stopped early, else all. CatBoost: trimmed to its best step. The words are true in each case.
   Thinned: the line stands at the true step, also between two held ones. Without `used_rounds`: "Which step the model kept: not recorded", and no line.
3. **Histograms: right.** Counts belong to the chosen step, layer and part (steps 0, 2501 and 4999, four layers, both parts); the range is of the same step; `edges` and the sentence agree.
4. **No two sentences that cannot both be true**, apart from GAP 1 and the label of NIT 3. Read: history beside none, one family invalid, one failed, the net that is live. The net that is not
   live was checked in the code only.
5. **Old records unchanged: yes.** The four sample records give the same page, byte for byte, with the old and the new page code; also with `proposed.diff`.
6. **Quick and safe: yes.** No chart of a history exists before a fold is opened. Opening twice draws once. Text of a record is never put in as HTML (tried with an image tag).
   Four trainings, each with a net of 500 epochs and five layers but no tree histories: 4.9 MB, made in 0.21 s. I used no browser; the builder's browser times are not checked.
7. **Its question, by reading.** About 20 program lines. `serve.py`, about 8: `practice_view` keeps of each history only what the closed page needs (status, reason, round counts,
   stride, states), and `practice_record` (:954) also accepts the kinds `first` and `retrain`, which `PRACTICE_CHOSEN` (:648) does not hold today. Page, about 12: the fold asks the
   route when opened, says "Loading", asks only once and names a failure. This makes the reply small; the server would still read every file, and the limit of 100 MB for all
   records stays. It need not hold this landing.
8. **Planted faults: 1 of 5 caught.** Caught: values shifted after a gap. Not caught: the bias drawn on the weights' range; a fold drawn again when opened again; equal smallest
   and largest value not widened; the list opening at the last step in place of the kept one. The new test turns red for each of these four.

## What TFM can do now

Nothing new by this read. With the package a person can see every held round of a practice training; nothing found here speaks against that.

## Run

One file at a time, two threads, at most 510 MB, no training, no GPU. All paths of the tests are in temporary folders they make (`tempfile.mkdtemp`:
`tests/test_console_o2_practice.py:45`, also used by the random control file; `tests/test_console_map_practice.py:97`). `daily3-made-up-n` there is only a made-up name. `tests/test_console_o2_view.py` reads only repository files.

| File | Package | With `proposed.diff` |
|---|---|---|
| `test_console_o2_practice.py` | 26 passed | 28 passed |
| `test_console_map_practice.py` | 14 passed | 14 passed |
| `test_console_o2_view.py` | 65 passed, 2 skipped | 65 passed, 2 skipped |
| `test_console_random_control.py` | 6 passed | 6 passed |

**Not run:** the other console test files, `tests/test_training_curves.py` (it holds trainings; I used only its made-up records), a browser, items 45 and 47.

`proposed.diff`: 5 lines added and 1 removed in `app.js`, 31 test lines. It goes on top of the package.

**What forbids "on":** no switch. The control package lands first, then this one, then SER8 gets the new page code. The first practice retrain made with the recording shows it.
Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
