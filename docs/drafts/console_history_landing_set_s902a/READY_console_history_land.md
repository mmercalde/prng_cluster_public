**What TFM can do now:** on `/training` a person sees every held round of a practice training for all four model families, with the step the model kept, and for the neural net what each layer did, with its weight histograms.

# READY: the console draws the full training history (rows B111, B128 part c)

Base: b749211e55621721d12fa5fff93f4a68a6fbefbb, with M1 item 16 and 18 (`516eeaa87089`) and then the random control pools (`docs/drafts/random_control_landing_set_s902a`) landed before it.
Proof and scratch folders: none left (`/tmp/s902a_vFjN`, removed).
**Landing:** the ordinary way. Nothing here is git-ignored, governed, or under `agent_manifests/` or `miner/`.

## Prior record

- **Searches** on `b749211`: `grep -n "training history\|full curves"` in `docs/TODO_CONSOLIDATED.md`; rows B111 and B128 read whole. The records beside this file hold the wider searches.
- **ALREADY RECORDED:** the page as open work (rows B111, B128 (c)), the recording (`docs/drafts/b128c_landing_set_s889a/`), the read's points. **NEW:** the landing form. **CHANGES A RULING:** none.
- **Not searched:** `logs/`, the hosts, SER8, the private repository, the other draft folders.

## On in practice, not for real draws

- No switch: the page draws what a record holds. Today only practice trainings hold a history: WATCHER's retrains in a practice workspace made from `1238a39` or later, and a first training started by hand with `--enable-diagnostics --diagnostics-level full --training-curves`.
- **A real draw does not get it:** the recording is shipped off for real draws (`agent_manifests/reinforcement.json`), and this package does not touch that. The page only reads.
- It shows once SER8 has the new page code and the records are imported and copied. The trainings of 2026-12-25 have no history; the page then says so and shows their last ten rounds.

## Who built and read it

Built by l232a; read by l233a (BREAK 0, GAP 2, NIT 5). `history_refit.diff` holds l233a's corrections (GAP 1, GAP 2, NIT 1) already. **No Beta round on this package is among my inputs.** Beta's R1 on the control pools beneath it: Q1, Q2 and Q3 LIVE, corrected by s897a, read by s901a; Q4 and Q6 no objection; Q5 not taken (advisor, 2026-12-26, 12:13 PM).
s902a changed no line of it: the added and removed lines equal `history_refit.diff`; two places in `app.js` moved by one line.

## Limits

- One reply of the server carries every history of a run: 6.6 MB for six trainings, about 1.1 MB more with each; 100 trainings, about 110 MB, is reckoned and not measured.
- About 111 retrain records with full histories fill the console's cache of 100 MiB (row B111).
- "Ran without the full recording" is also said when the recorder dropped the history because the disk was full.
- Where the recording stopped at 5,000 rounds, the kept step can lie beyond it; the page says so and draws no line.
- For LightGBM stopped early, the later steps read "no finite value", though they were not measured (l233a, NIT 2).
- "Training error of the kept model (its last step)" can stand under the weights of an earlier step; the note below explains it (NIT 3).
- Histogram ranges are held with six digits (NIT 4); "1 rounds ran" (NIT 5).
- Seen in Firefox by l232a with made-up records; the headless Chrome cases are skipped on the Kamrui.

## Landing

The package applies without a shift behind the control pools, on `b749211` with item 16 and without it. The to-do edit stops while row B239 is not there. The paths are in `landing_paths.txt`. Results on this tree, and what is owed, stand in `PROOF_LIST_console_history.md`.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
