# READY s884a: the training history, corrected behind Beta's review

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, then the console's set (l220a), item 26, the join (s881a), item 27. `package_s884a.diff` replaces s882a's; `delta_s884a.diff` is what changed since. Proof and scratch folder: `/var/tmp/s884a`, removed.

## Prior record

**Searches** (this worktree; `grep -rlF` over the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`): `training_history` 1 file, unrelated; `live_reports_missing` 0; `layer_figures_left_out` 0; `output gradient` 1; `three-way` 4; `B128` 4. Also read: Beta's review, `RULING_LINES.txt`, the reports of l219a and s882a.

| Item | Label |
|---|---|
| Points 1 to 5 | ALREADY RECORDED (`X-B128C-CURVES_R1_BETA_REVIEW.md`, Q1, Q3, Q4, Q5) |
| Output gradients first; three-way comparison | ALREADY RECORDED (owner, 2026-12-19, see below) |
| A training that left no reports also left the old ones to be read as today's | NEW as a test case; Beta names the gap in Q3 |
| CHANGES A RULING | none |

**Not searched:** `logs/`, the rest of `docs/drafts`, hosts, SER8, the private repository.

**The approval.** The owner approved the design of 2026-12-19 "with all of Beta's conditions": `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:3133-3140,3147-3151`, among them "2 MiB cap favouring Q1, the three-way parity test". Recording in practice, off for real draws: same file, `:7525-7528`. Line numbers are Beta's; I read the words in `RULING_LINES.txt`.

## Before and after

| Point | Before | After |
|---|---|---|
| 1. Practice import | Neither practice record had the history | Both `first.json` and `retrain-<id>.json` have it for all four families, behind the existing identity checks. If the whole record is too large, the largest history is left out with its reason; the import and the other families go on |
| 2. Under the 2 MiB cap (1,000 rounds, four layers) | 502 of 1,000 output observations kept | **All 1,000 kept.** Histograms thin first, then the weight and bias gradients are left out, and only then are the output gradients thinned. `layer_figures_left_out` names what is missing and why; the reader accepts it only in that form |
| 3. Old report behind a promotion | Old pointer and old report: the command line said `critical, fresh`; the prompt quoted the old run in all four cases tried | The command line, WATCHER and the prompt no longer read the old run. The error number stands first in the record. Chapter 14 is corrected |
| 4. False reasons | "only the last 10 rows were written", "no activation capture" | Every entry that a refused history takes away gives the real reason |
| 5. Three-way comparison | Only off against both | Off, output gradients alone, both: a small loop, run here (whole batch, and 4 + 2); two cases on the real program, written and not run |

**Point 1, older records:** a record imported without a history stays as it is, because the importer keeps the first bytes; tonight's run was made without the switch, so nothing is lost.

**Point 3, the way chosen:** the old files are renamed in the same folder to `.<name>.before-<approval>`, with their bytes. That is one place in `agents/retrain_check.py`; the other way means changing the health check and the prompt builder. A rename that fails, or a report that cannot be read, goes into the record and never stops the retrain.

**Red before, green after:** `probes/out_red_before.txt`, `out_readers.txt`, `out_room.txt`. Some promotion tests are red there only because the record's new field is missing; `out_readers.txt` shows the fault itself. Without the size check the whole import stops (`out_planted.txt`).

## Tests (one process at a time, no card; highest peak 589 MB)

| File | Passed |
|---|---|
| `test_training_curves.py -k "not fit"` | 23 |
| `test_console_o2_ingest.py` | 75 |
| `test_console_o2_practice.py` | 16, 4 skipped |
| `test_console_map_practice.py` | 12, 1 skipped |
| `test_retrain_histories.py -k "not real_vote"` | 249 |
| `test_retrain_swap.py -k recipe` | 4 |
| `test_practice_loop_item54.py`, the two history cases | 2 |
| `test_console_o2_serve.py` (added; listens on 127.0.0.1) | 88 |

The two item 54 cases need a git checkout. They ran in a scratch copy with its own `.git` that points at the base commit; nothing was committed. No test file names the live folder; pointer, ledger and seal names lie in made-up temporary folders. Program lines added: 98.

## Does it apply

- **On its tree:** yes, no shift, equal to the tested tree.
- **Without the console's set:** yes, with shifts in the importer (14 and 387 lines); its practice tests pass there too (16).
- **Behind the whole row** (19, 4, 43 + 35, M2, 24, attribution, 16): yes, with shifts. The one in `agents/watcher_loop.py` is 965 lines; I checked that it lands in the right place. Item 8's script is not in git, so it was not part of this. No tests were run on that tree.

## Limits

- **Cache room.** A history of 200 epochs and five layers adds about 0.75 MB to a practice record, and the console's cache holds 100 MiB. A run with well over a hundred retrains would fill it, and the page loads all these records at once.
- When no report is there, the health check says "Diagnostics not enabled for this run". The true reason is in the PROMOTED record.
- If writing the PROMOTED line itself fails, the next look writes it, and `live_reports_set_aside` can then be empty although files were renamed. The renamed files are still there.
- If a rename fails, the old name can still be read. The record says `STILL THERE`.
- **Parked:** Beta's stricter checks on altered records (Q5, point 1) are not built.
- Nothing here measures hit rate.

## Owed on SER8, before the landing

- `tests/test_training_curves.py -k fit`: the five old cases and the two new `test_fit_is_the_same_off_output_alone_and_both`. Nobody has run the new ones.
- `test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py`, `test_ch14_diag_land_defaults.py`, `test_flag_model_binding.py`; `test_three_retrains_in_the_loop`; the four `real_vote` cases; the page tests that need `node`.

## Said openly

- **My slip:** the first form of my reader probe also matched its own file name, so it ran the whole imported retrain suite, the four `real_vote` cases included, on the old programs. The same run on the new programs passed the shell's time limit and went to the background; I stopped it and narrowed the probe.
- System messages asked for test parts side by side. The brief forbids that, so tests ran one after another.
- Nothing was killed for memory and no command was refused. All input sums agreed.

TRAINING HISTORY, CORRECTED: history in both practice records yes; one large family stops the import no; output gradients first yes; old report graded fresh no (unless the rename itself fails, which the record says); a retrain stopped by a report no; false reasons gone yes; three-way test written yes; suites green 8 of 8; program lines 98; for the lead: run the seven fit cases on SER8 before the landing; watch the console's cache on long runs.
