# READ s885a: the training history's correction, the one short read

## Prior record

**Searches:** `grep -rlF` for `training_history`, `live_reports`, `set_aside`, `layer_figures_left_out`, `before-<approval>`, `X-B128C` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`: two hits, both on other subjects. `B128` is row 483 of the to-do list. Also read: `READY_s884a.md`, `delta_s884a.diff`, Beta's review.

| Item | Label |
|---|---|
| Q1, Q3 | ALREADY RECORDED (`X-B128C-CURVES_R1_BETA_REVIEW.md`) |
| Cache room; an incomplete `live_reports_set_aside` | ALREADY RECORDED (`READY_s884a.md`, Limits). NEW: a kill gives the same incomplete record; the page's numbers below |
| GAP 1, NIT 1, 2 (overwriting), 3, 4 | NEW |
| CHANGES A RULING | none |

**Not searched:** `logs/`, the rest of `docs/drafts`, hosts, SER8, the private repository.

HEAD `c6ed5ce`. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint. The tree was built as the brief says; the delta equals the difference between s882a's and s884a's trees. `NEW` below is s884a's tree.

## Findings

**BREAK: none.**

**GAP 1. An old report still stands beside the new model when the copy succeeds but the training left no report of that name** (`agents/retrain_check.py:277-280`: `_set_aside` runs only behind a failed copy or a missing folder). The delta did not cause this; s882a's package does the same. Runs 8, 8b, 8c in `probes/out_aside_new.txt`:

| The training left | Command line | Prompt quotes the old run |
|---|---|---|
| All reports except that of a family whose fit failed (possible with today's settings) | new run, correct | **yes**, for that family |
| The pointer, but not the winner's report | `stale`, correct | **yes** |
| Only a compare summary (diagnostics off) | **`critical, fresh` of the old run** | **yes** |

It concerns readers only: model, vote and Step 6 are not touched. **Smallest correction:** `gap1_tried_not_put_in.diff` runs `_set_aside` behind every copy. With it no case above quotes or grades the old run as fresh, and the 25 report and kill tests pass. It also holds NIT 3's line.

**NIT 1. This training's own report can be set aside**, but only if it was copied whole, another report failed, and its source then cannot be read (`:197-202,210`; run 7). The bytes stay under the other name; the reader finds no report.

**NIT 2. Two looks at one promotion** (`:211`). After a kill between the renames and PROMOTED, the next look records nothing, or only the later renames (runs 2b, 3b). If somebody else's training writes reports between the two looks, the second rename overwrites the first set-aside file (run 4).

**NIT 3. The new names are not git-ignored**, while the reports are (`.gitignore:41`, `*.json`). An untracked file makes the tree unclean for the clean-tree gate. It does not stop a retrain: the clone call does not read untracked files. `swap-*.jsonl` is not ignored either, so this is not the first such file.

**NIT 4. No test covers a first training's record that is too large** (planted fault 11, `import_practice.py:799`). The program is right there: my import probe used `first.json`.

## The questions

1. **Q3.** Beta's cases are closed. In 22 made-up cases (kills, links, a folder or file in the way, no rights, no reports) every promotion finished at that look or the next, and the new model stayed live. No path stops, delays or repeats a retrain, or undoes a promotion. Other readers: Chapter 13 skips its question to the language model when the report is gone; the importer, `why_report_flags`, Step 5 and the file searches do not open the new names (by reading). `_finish` does not ask who approved: with a whole copy nothing differs in a real workspace or at approver `person`; with a failed one the renames and the new fields apply there too (by reading).
2. **Q1, the cap.** 0 faults in 83 cases (0 to 20 layers, 1 to 5,000 rounds, with and without bias, small limits). Always within the limit, losses whole, output gradients never thinned beside parameter gradients. A block that fits is byte for byte s882a's. Longest: 8.7 s for 20 layers and 5,000 rounds (before: 5.4 s).
3. **Q1, the import.** Large families, nine kinds of damaged history, another run's report and a report without a run id: the import never stopped, and the three good families kept theirs. `give()` adds 212 bytes with a name of 100 characters (64 allowed); 1,024 are reserved. Only a record too large without any history still stops the import, as before. The page's view loads records with `layer_figures_left_out` and with an `invalid` history. It does not draw the history yet (`app.js` never names it).
4. **The size.** A retrain record with 200 rounds in all four families and five layers has 943,940 bytes, so about 111 fill the 100 MiB. The import then still ends with code 0 and writes all records, but prints `OVER THE LIMIT`; the page leaves the later records out by name, new draw, net and attribution records are left out by name, and the copy to SER8 stops. Before that, the page's one answer grows by about 0.7 MB per retrain (7.8 MB for 11 records).

## Planted faults: 13 of 14 caught (`probes/out_planted.txt`)

Not caught: number 11, see NIT 4.

## Tests on NEW (one process at a time; highest peak 583 MB)

| File | Passed |
|---|---|
| `test_training_curves.py -k "not fit"` | 23 |
| `test_console_o2_ingest.py` | 75 |
| `test_console_o2_practice.py` | 16, 4 skipped |
| `test_console_map_practice.py` | 12, 1 skipped |
| `test_retrain_histories.py -k "not real_vote"`, in three parts | 249 |
| `test_retrain_swap.py -k recipe` | 4 |
| `test_console_o2_serve.py` (127.0.0.1) | 88 |

**Not run:** the two history cases of `test_practice_loop_item54.py`. They need a git checkout and the test tree has none. The fit cases, `real_vote` and the page tests that need `node` are still owed on SER8. Path check before the runs: no file names the live folder; dataset, ledger and seal names lie in made-up folders or are plain text.

## Said openly

- System messages asked for test parts side by side. The brief forbids that, so all tests ran one after another.
- I removed my first probe folders with `rm -rf /tmp/s885a_*` without listing them first. That is my probe's own prefix; I did not check whether anything else matched. I listed the later ones before removing them.
- My import probe first had two mistakes of its own (a folder that was not there, a limit too high to fill). Both were corrected and rerun. On the old tree the promotion probe runs without its case 4, which needs the new names.
- Nothing was killed for memory and no command was refused. Scratch (`/var/tmp/s885a_scratch`, `/tmp/s885a_*`) is removed.
- Nothing here measures hit rate.

TRAINING HISTORY, THE READ: BREAK 0, GAP 1, NIT 4; Q1 closed yes; Q3 closed yes (Beta's cases; GAP 1 is the older neighbour case); a retrain stopped or a promotion undone by the new lines no; this training's own report set aside yes (only behind two disk errors, NIT 1); import stopped no; planted faults caught 13 of 14; can land behind the fit tests yes; for the lead: decide whether `gap1_tried_not_put_in.diff` goes in now or is stated as a limit; run the two item 54 cases in a git checkout.
