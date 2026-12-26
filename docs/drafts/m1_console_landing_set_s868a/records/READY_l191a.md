New program lines: 819 (test file 353 lines, not counted). Above 600, because a reader that takes only finished records out of a running experiment (536), the server's own check of the new list (89), the page section (169 with the HTML) and the copy to SER8 (11) are each needed; no scoring was written anew.

# READY l191a: the Observation Console takes a practice experiment while it runs

Base: 53f2404354a358b7b78569401072b2d4d0920838
Proof and scratch folders: `/tmp/l191a_try` (removed at the end of this job). Nothing else outside the worktree.

**The most important limit first.** The first training of the run now going on (`practice_second`) was **not finished** when the inputs were copied: `now/` holds only its neural net and no compare summary. By rule 2 it is left out, by name. It will be shown by the first import on VM101 after its summary is written. What is shown here from real records is the practice run of this morning.

## Prior record

Searches (repository only):
- `grep -rlE 'observation_console|Observation Console|O2_OBSERVATION'` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: hits only in `docs/TODO_CONSOLIDATED.md` and `docs/exchange` (X-CONSOLE-O2-TRUST R2 to R6 and others).
- `grep -rlE '\bB(111|112|118)\b' docs`: `docs/TODO_CONSOLIDATED.md`, `docs/BETA_REVIEW_CONSOLE_O1_391b6c8_20261208.md`, the handoffs of December, and the contract page.
- `grep -rln 'practice_experiments|o2.practice|import_practice'` in `docs observation_console scripts agents`: only this package.

| Item | Label |
|---|---|
| Console extended to practice records (B111 O2-F, B112) | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:452-453`) |
| Pool figures from real grades (B118 b) | ALREADY RECORDED (same file, `:459`; `BETA_REVIEW_CONSOLE_O1_391b6c8_20261208.md:44`) |
| The sentence about `live/` in rule 7 | ALREADY RECORDED (row B111) |
| Import during the run, after each training | ALREADY RECORDED (the owner, 2026-12-25, 5:29 PM) |
| Record type `o2.practice.v1` with its own list | NEW |
| Runbook with two fingerprints and no fixed file count | NEW; it replaces `RUNBOOK_SER8_CACHE_s275a.md` |
| CHANGES A RULING | none |

Not searched: the host, VM101, the SER8 archives, the private repository, project files outside the repository. I did not open the exchange files that the search hit.

## What TFM can now do

1. **Import a practice run while it runs.** `observation_console/ingest/import_practice.py`; a run is described in `practice_experiments.json`, not in the code. The 44 old records, `extract_step5.py`, `o2_validate.py` and the old pin are unchanged. Missing parts read "not recorded" with the reason. Test: `test_a_missing_or_foreign_report_costs_that_family_only`.
2. **Take finished records only.** Test: `test_an_unfinished_first_training_is_left_out_by_name`, `test_a_retrain_that_is_still_open_is_left_out`, `test_a_file_that_changes_while_it_is_read`, `test_a_repeated_import_adds_the_new_retrain_and_leaves_the_earlier_bytes`. "Final" means:
   - first training: a whole compare summary without `incomplete`, with a return code for all four families (`import_practice.py:177`; writer `meta_prediction_optimizer_anti_overfit.py:735-753`);
   - retrain: the approver's outcome is completed, failed, prevented or interrupted (`agents/watcher_trigger_approval.py:557`), its reason is not one that `recover()` still rewrites (`stack/package_i26_land.diff:245-303`), and its swap journal has no open step (`_phase`, same file `:59`). If a comparison was made, `training-<id>` must be whole. `retrain.json` is not used (GAP 2 of `ATTACK_l185a.md`).
3. **Show it on `/training`.** `static/app.js` (`practiceTraining`, `practiceRetrains`, `practicePools`, `initPractice`), `static/training.html:36`, `serve.py` (`practice_view`, address `/api/o2/practice`). The page says that the new list was made at the import and is not fixed in the code. Test: `test_the_page`, `test_a_changed_record_is_left_out_by_name`, `test_a_retrain_without_a_comparison_and_the_refused_requests`.
4. **Pool figures from real grades.** `import_practice.py:304`, counted by `pool_contract.summarize_by_arm`; rates, lift, interval and odds by `e2e_grader`. Sizes are never added. Test: `test_the_pool_figures`.
5. **Leave the run alone.** Reading only, no lock, no card (`CUDA_VISIBLE_DEVICES` empty), one process, `nice 19`. Test: `test_the_source_is_untouched_writable_and_read_only`.
6. **Copy it to SER8.** `cache_swap.sh`, `copy_to_ser8.sh` and `RUNBOOK_SER8_CACHE_l191a.md` (full text beside this file). Test: `test_the_copy_takes_the_practice_records_and_refuses_an_unlisted_one`, `test_the_runbook_block`. Contract page: rule 7 and the section "Practice records".

## Tried whole: the nine things the owner named

"Morning" = `rec/`, real records of a synthetic practice run. "Trial" = `trial/`, whose numbers are **stand-ins** that only prove the way through. Each was imported into a scratch build folder, served by `serve.py` on a free port of 127.0.0.1, and read from the real page run in node.

| # | Named | Morning (real records) | Trial (stand-in numbers) |
|---|---|---|---|
| 1 | Model families | scores: neural net -0.004744, catboost 0.0001107 (best), lightgbm -0.01227, xgboost -0.02753 | neural net -0.001 (best), catboost -0.004, lightgbm -0.002, xgboost -0.003 |
| 2 | Curves | last 10 rounds saved of 20 (neural net), 311 (catboost), 148 (lightgbm), 196 (xgboost) | all 10 rounds saved |
| 3 | Feature importance | ten largest of each family, e.g. catboost `residue_14_kl_divergence` 24.50 | not recorded: the report holds none |
| 4 | Overfitting, health | gaps 0.4858 / 0.000005873 / 0.00002039 / 0.00002332; critical / ok / critical / critical | 0 / 0.3 / 0.1 / 0.2; ok, then three critical |
| 5 | WATCHER's retrain decisions | 1 retrain, after draw 7, request `lr54-r1`, approved | 3 retrains, after draws 1, 7, 12, each approved by watcher; 4 more requests refused for the pause (draws 8 to 11), in one line |
| 6 | New against live model | not recorded: this run put its new model live without comparing it | new/live hits of 300 draws: 90/85, 74/90, 88/90 (the stand-in gives the same at 20, 100 and 300) |
| 7 | Accepted or refused, why | "live without a comparison" | accepted, refused (300-number pool 74 of 300, floor 75), accepted |
| 8 | Pools of 20, 100, 300 | 20: 8 graded, 0 hits, 0.16 by chance. 100 and 300: not recorded, this run graded no such pool | 14 graded each. 20: 0 hits, 0.28 by chance. 100: 1 hit, 1.40 by chance, lift 0.71 (0.02 to 3.39), odds 77.1%. 300: 7 hits, 4.20 by chance, lift 1.67 (0.77 to 2.57), odds 9.3%. Also each of the 4 stretches |
| 9 | Unavailable, clearly said | model files, hits, pools 100 and 300, estimated chance | feature importance, model files, estimated chance |

The other two in the same import: the morning's second workspace (`ws_b`) has 6 graded draws at pool 20, 0 hits, and no retrain. Today's run (`now/`): "Not shown: first training. diagnostics_outputs holds no compare summary yet"; "draws graded not recorded (planned 300)". Historical and live pools: "no records imported".

**Three spoiled inputs** (trial copies, `probes/spoiled.sh`):

| Input | What the page says | The rest |
|---|---|---|
| Half-written summary | "Not shown: first training. ... is half written or damaged" | 3 retrains and all pools shown |
| Missing family (xgboost report) | xgboost: "not recorded: ... No such file or directory" | the other three families, 3 retrains |
| Retrain still open | "Not shown: retrain 30b228c2.... still open: the approver's record says intent" | the first training, the other 2 retrains |

**The 44 old records** (`probes/old44_unchanged.py`, a copy of `l191a_old44`): 47 files with the same bytes after an import beside them; every server reply equal between main's console and this one; the page's older section and all 44 record views equal.

**Source untouched:** names, sizes, times, folder times and modes of `rec/`, `now/`, `trial/` equal before and after; `sha256sum -c --quiet SHA256SUMS_lead` passes before and after (677 files).

## What I ran

One file at a time, two threads. No failure at the end.

| Test file | Result |
|---|---|
| `test_console_o2_practice.py` (new) | 13 passed, peak 0.46 GB |
| `test_console_o2_view.py` | 65 passed, 2 skipped, peak 0.15 GB |
| `test_observation_console_o1.py` | 51 passed, 6 skipped, peak 0.05 GB |
| `test_console_o2_serve.py` | 88 passed |
| `test_console_o2_ingest.py` | 69 passed |
| `test_console_o2_trust.py` | 56 passed, 1 skipped |
| `test_console_o2_cache_swap.py` | 25 passed |
| `test_console_o2_split_seed.py` | 5 passed |
| `test_console_o2_metric_receiver.py`, `_s161r`, `_s164r` | 24, 23, 76 passed |
| `test_s263a_console_o2_attack.py`, `test_s271a_console_o2_attack.py` | 6, 3 passed |

After the last edit (one sentence on the page, "So far: ...") I reran the first three; the others ran before it. Peak memory was measured for those three only.

**Fixed paths.** None of the 13 files holds `/home/michael/distributed_prng_analysis`. Name hits, read in the source: the new file, line 85, the field name `ledger_line` in a made-up grade (its files lie in `tempfile.mkdtemp`, line 45); `view` and `o1`, the panel name `q4_sealed_pool_grades`. `_s161r` and `_s164r` name a `/home/michael/tfm_inbox/...` path in comments only.

**Not run:** nothing on VM101 or SER8, no copy between machines (ssh is a stand-in in the tests), no pipeline step, no training, no real browser (the page ran in node, so its look was not checked), no import from the real `/home/michael/practice_second`.

One slip: a `find /` of mine took minutes and the harness moved it to the background; I ended it by its task id.

## Limits

- No real records of pools of 100 and 300, and none of a comparison between new and live model, were in the inputs. Those two parts are shown with stand-in numbers only.
- Chapter 14's verdict is the one the training wrote itself; a later regrade is not used.
- The neural net's errors are on a standardized target, the trees' on the raw one. The page says so.
- A finished record keeps its first bytes. If its source changes later, the import says so and does not replace it.
- The stretches of the pool figures are cut at each finished retrain, also at one that ended without a comparison.
- `docs/research/console/O2_OBSERVATION_CONTRACT_v1.md` also lacks the `live/` sentence. It was not on the list of files I may change.

## For the landing

`.gitignore:41` ignores `*.json`. **`observation_console/ingest/practice_experiments.json` must be staged with `git add -f`**, or the import has no experiment and stops. (`o2_ingest_config.json` beside it is tracked in the same way.) The diff holds it.

## What forbids "on", and which run turns it on

There is no switch. It needs: the usual attack and review, the owner's landing, then the runbook: part 1 on VM101, part 2 and 3 on SER8. The run that turns it on is the first import on VM101 after the first training's summary is written; each later import adds the retrains that ended since.

Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
