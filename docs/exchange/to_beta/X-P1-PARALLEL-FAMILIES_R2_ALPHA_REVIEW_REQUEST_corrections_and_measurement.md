# X-P1-PARALLEL-FAMILIES R2: Alpha review request. CODE review before commit: your two R1 objections closed; the four model families of Step 5 train side by side, as a setting; its first measurement on the card

## Prior record
**Searches by the lead** on main `e305c19`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, `grep -rlE`: `parallel_families|parallel-families` (4 files); `X-P1-PARALLEL-FAMILIES` (3); `side_by_side` (1); `compare_models` (22); `training_diagnostics.json` (7). The builder's own list stands in its page.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-P1-PARALLEL-FAMILIES_R1_BETA_REVIEW.md` | Q2 A and B LIVE; Q1, Q3, Q5 suggestions; findings 1 to 4 | ALREADY RECORDED; all worked in, 4 is a stated limit |
| The owner, 2026-12-27, 2:16 PM (your finding 1: our R1 left it out) | "Preserve training methodology, model selection, rollback, fold identity, diagnostics and all four families' scientific evidence. Resolve the shared diagnostics-file conflict within this assignment. ... No new scheduler." | the order |
| The owner, 2026-12-28, 7:59 PM | "Proceed with P1 review under our established Zeus RTX 3080 Ti training architecture. No new distributed ML architecture is required." | the frame |
| The owner, 2026-12-28, 8:15 PM | concurrent families "retain independently identifiable training telemetry"; "Reuse the existing dashboard, telemetry and training-history mechanisms. Do not commission a separate dashboard development project now." | point 3 below |
| The owner, 2026-12-29, 3:27 AM, on the result | "a 90-minute parallel run versus a 54-minute sequential run is not a successful performance result. Preserve all measurement evidence. Do not assume CPU contention is proven." | point 1 and 4 of the measurement |
| The owner, 2026-12-29, 11:46 AM | P1 and P2 "remain active priorities alongside M1 and M2 under the owner's December 27 directive." | why it comes now |
| The owner, 2026-12-29, 7:10 AM, permanent | "An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. ... Diagnostic messages must accurately describe the actual recovered state." | point 5 below |
| The owner, 2026-12-29, 12:57 PM, C | "one bounded P1 measurement ... Use the proposed CatBoost memory allocation and thread settings"; "Do not claim that it establishes the individual cause of the earlier slowdown if several resource settings change together." | the second measurement below |
| The owner, 2026-12-29, 3:20 PM | "Record LightGBM's failure to respect the thread limit as a finding and preserve the complete resource and performance evidence. No second GPU measurement is authorized yet." | point 6, and why the corrected form has no card run |
| The owner, 2026-12-28, 8:39 PM | "YES - P1 GPU measurement on VM101's RTX 3080 Ti, using synthetic data in an isolated copy, provided the corrected implementation passes its required verification. Record actual training times, overlap, memory utilization and comparison results." | the measurement |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `798c9fe` (main, 2026-12-29); built and measured on `9691f25`. Of the files of this package main has changed one since then, `agents/retrain_swap.py` (`de88006`, the model pair); the package adds two names there and applies cleanly.
- **Under review:** `package_p1c.diff`, sha256 `51a9ff6d38c1950b168e6685dd70fa3178ba0550d3a51a871e1d06fff26365e3`: `meta_prediction_optimizer_anti_overfit.py`, `training_diagnostics.py`, `train_single_trial.py`, `agents/watcher_applied_types.py`, `agents/retrain_swap.py`, two test files. The 184 program lines of the measured form, 49 of them new since R1, and behind the measurement the lines of point 6.
- **Review clone:** `/mnt/scratch/beta_copies/p1-r2e-20261229` (tree `e08ac1c906a29cac70d2a296a96603c9e3a9dc2f`); the package beside it, `.diff`; your R1 form, `/mnt/scratch/beta_copies/p1-r1-20261228`; what changed since, `/home/michael/tfm_inbox/kr/s960a/docs/drafts/m1_p1_parallel_fix2_s960a/delta_since_l243a.diff`, and behind it the two texts of point 5, `/home/michael/tfm_inbox/vm/lead_20261224/s997_p1/delta_lead_texts.diff`, and the thread lines of point 6, `/home/michael/tfm_inbox/vm/lead_20261224/s997_p1/delta_threads.diff` (the two names in `agents/retrain_swap.py` and their test stand in the package only); logs, `logs/` beside each.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Stand-ins only: no real training, no card, no rig.
- **Who did what, all Claude:** s960a built the round, `READY_s960a.md` in the folder above; the program part was read whole by the lead; points 5 and 6 are by the lead, read by nobody else. **No independent Claude read of P1 exists: its start was refused by a safety check of the platform before R1, and nobody goes around that. The SER8 file `tests/test_l239a_ser8_real_families.py` is rewritten by your finding 2 and has not run, for the same reason.** Both would be yours to weigh.

## What changed since R1
1. **Your A.** With the setting on a child no longer writes the shared `training_diagnostics.json`; the parent writes it from the last family, in list order, whose own report was written in this run, is whole and names that family. The exit code does not decide. None whole: the old file stays.
2. **Your B.** Every outcome is on disk when its child ends, before any model file moves; the moves stand inside `_b94_restoring` with the family and the folder of the good copies; no canonical sidecar on that road; an unreadable log stops nothing.
3. **Telemetry of four at once.** While they train the existing summary names each family with its log, start, end, return code and the card it was handed, marked unfinished; the console's own reader refuses it as unfinished and reads a finished one as it reads one after the other. Each family keeps its own report, study and curves. No page, service, poller or card reading was added.
4. **Handlers and first error** (your Q3), **a bounded tail** (Q5), **WATCHER's registered type** (finding 3).

5. **Two texts, behind the measurement, no behaviour:** a failed family's record on disk said "(last lines printed)" before they were, and also when a later error kept them from being printed: the words are out. A family's own report that is there but cannot be read or is cut off was passed over without a word: now one warning names the family and the error.

6. **LightGBM's threads, found by the second measurement.** LightGBM sets its number of threads itself, every physical core, and does not read `OMP_NUM_THREADS` (`lightgbm/sklearn.py:901-902`, version 4.6.0); Step 5 gives it none. New: `--lightgbm-threads N`, handed to the LightGBM child only. One after the other nothing is handed over and nothing changes. Side by side it gets half the cores if nothing is given. It and `parallel_families` stand in item 26's `RUN_ONLY`, because neither changes a model; CatBoost's share of the card stays in the recipe.

## Every text that the new lines write
| Text | Moment | What is known then |
|---|---|---|
| "Running [families] side by side; logs: ..." | right before the children start | the list and the folder; the start itself is told by the next text |
| summary, `incomplete`: "the families side by side: all started", "... <family> ended" | behind each start and each end | the process list; the console refuses it as unfinished |
| "side by side: still running [families]" | once a minute | no end seen for these |
| "rc N, output in <log>" | at the family's end, before any model file moves | its exit code and its log |
| "<family>: its own report could not be used (<error>); the shared report is not taken from it" | behind the end of all, before the shared report is written | the read or the parse of that report failed |
| "shared report not written: <error>" | behind an earlier error only | the write failed; the first error stays the one raised |
| "[family] log not readable: <error>" | when the family's last lines are printed | the read failed |
| "--lightgbm-threads must be at least 1, got N" | before any input is read | the typed number; nothing has started |
| `restore_error`, "stopped in: putting the <family> child's model files in place" | a move failed | the family, the error and the folder of the good copies |

## The measurement on the card
VM101, RTX 3080 Ti (12,288 MiB, 264 of them taken by the desktop), 22 cores; 2026-12-28, 10:14 PM, to 12-29, 1:44 AM. Made-up data of the third practice run, its state right before Step 5; each arm in a copy of its own; 20 trials of 20 folds for each family; full diagnostics and training curves on. Every arm ended with exit code 0; no memory error, no fall back to the processor, no kill. Scripts, logs, two-second samples: `/mnt/scratch/p1_measure_20261228/`, `/home/michael/tfm_inbox/vm/lead_20261224/p1_measure/` (`table.py` makes these tables).

| Arm | Whole arm | Neural net | LightGBM | XGBoost | CatBoost | Highest card memory | Highest temperature |
|---|---|---|---|---|---|---|---|
| one after the other, first | 3,254 s | 1,765 s | 100 s | 213 s | 1,144 s | 11,465 MiB | 73 C |
| one after the other, second | 3,261 s | 1,754 s | 119 s | 212 s | 1,141 s | 11,465 MiB | 74 C |
| **side by side, as shipped** | **5,400 s** | 1,764 s | **5,191 s** | 366 s | **5,388 s** | 11,918 MiB | 67 C |
| CatBoost alone, processor | 467 s | | | | 459 s | | |
| XGBoost alone, processor | 202 s | | | 196 s | | | |

Family times run from the making of the study to the end of the last trial.

1. **As shipped, side by side was slower than one after the other on this machine: 90 minutes against 54 (5,400 s against 3,254 and 3,261 s). So P1 has shown no gain in time; this is not a successful performance result.** All four overlapped for 6 minutes, three for 29, LightGBM and CatBoost for 86.
2. **The results are the same.** All 20 trial values and settings of LightGBM, XGBoost and CatBoost are equal in the three arms, digit for digit. The neural net has no seed, so its values differ between the two serial arms already; its settings are equal in 12 of 20 trials in both comparisons.
3. **The card held all four.** CatBoost takes about 11 GB by itself, the others 250 to 340 MiB each.
4. **What slowed it is not proven.** The contention for the processor is our reading of one look and of the times, and no run has shown it. LightGBM's process stood at about 2,000 percent of 22 cores; its wrapper and CatBoost's ask for all cores (`models/wrappers/lightgbm_wrapper.py:216`, `catboost_wrapper.py:154`). LightGBM went from 100 s to 5,191 s.
5. **Beside the question, measured:** the neural net uses the card for about 1 percent of the time, by the samples; its 400 folds take about 4.4 s each. CatBoost on the processor took 459 s, on the card 1,144 s, **but it gives another model there** (test score -0.0377 against -0.0168; XGBoost -0.0337 against -0.0415), so that is a change of method and nobody proposes it here.

**So the setting lands off for a measured reason and not by habit.** Before "on" one arm has to show a gain, if there is one. The first things to try, neither of them proven, are a number of threads for each family and a share of the card for CatBoost (`--catboost-gpu-ram-part` exists). That arm has run since, see next.

## The second measurement on the card (the owner's yes of 12:57 PM; 2026-12-29, 2:00 to 3:44 PM)
The same data and settings, on the form `d347a44b6a2c17ca`; two settings changed together: CatBoost's share of the card 0.2, and `OMP_NUM_THREADS=6` for every family.

| Arm | Whole arm | Neural net | LightGBM | XGBoost | CatBoost | Highest card memory | Highest temperature |
|---|---|---|---|---|---|---|---|
| **side by side, share 0.2, "6 threads"** | **6,242 s** | 1,741 s | **6,232 s** | 319 s | **6,189 s** | 3,712 MiB | 69 C |

1. **Slower again: 104 minutes against 54 one after the other. P1 has shown no gain in time so far.**
2. **It does not answer whether a limit on threads helps:** the limit never reached LightGBM. Read on the running arm, 2:23 PM: `OMP_NUM_THREADS=6` in its settings, 22 threads running, 1,900 percent.
3. **The card share works:** 3,712 MiB at the highest instead of 11,918.
4. **The results are the same again:** all 20 trial values and settings of LightGBM, XGBoost and CatBoost equal the serial arm's; the neural net's differ, as between the two serial arms.
5. Ended with exit code 0; no kill, no card memory error. No run on the card with the corrected form exists; it needs a new yes of the owner's.

## The processor check behind it (VM101, no card, 2026-12-29)
No card anywhere in it: `CUDA_VISIBLE_DEVICES` empty, `--device cpu`, LightGBM held to the processor by Step 5's own setting; card memory stood at 264 MiB throughout. The data and settings of the arms above, 20 trials of 20 folds, each part in a copy of its own. Script, logs, samples: `/home/michael/tfm_inbox/vm/lead_20261224/p1_cpucheck/`, `/mnt/scratch/p1_cpucheck_20261229/logs/`. Whole process, start to end:

| Part | LightGBM | Its busy threads, mean of the samples | CatBoost beside it, processor |
|---|---|---|---|
| (a) alone, as on main | 87 s | 20 of 22 | |
| (b) alone, `--lightgbm-threads 11` | 64 s | 11 | |
| (c) beside CatBoost, as on main | 757 s | 17 | 700 s |
| (d) beside CatBoost, 11 threads | 152 s | 9 | 488 s |

CatBoost alone on the processor took 467 s on the same measure (first table).

1. **The new setting reaches LightGBM and acts:** 11 busy threads instead of 20, and it is faster even alone.
2. **The results are the same:** all 20 trial values and settings of LightGBM equal the serial arm's in all four parts, digit for digit; CatBoost's equal its own processor arm in both.
3. **On the processor, side by side with CatBoost, shared cores alone slow both families down much, and with the new setting most of that is gone.**
4. **What it does not show:** that this is the cause, or the whole cause, of the slowdown on the card. There CatBoost trains on the card and two more families run. No arm on the card has run with the new setting, so P1 still claims no gain in time.
5. Part (d) ran in part beside a landing's own checks on the same machine (about 4:49 to 4:52 PM); the other three parts ran alone.

## Questions
- **Q1.** Are A and B closed, on both sides of the copy and at the first and a later move? Is there still a failure of one family that costs another one its result or its record?
- **Q2.** Do the two measurements and the processor check show what we say, and no more?
- **Q3.** What of the setting's way to "on" is genuine and what only habit? The table in the builder's page names nine points.
- **Q4, the owner's question.** Does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **"Off" is main's run in commands, order, files and screen, but not in the recipe:** item 26's recipe hashes this program, so the next retrain is refused until a live model is made with the new one. The safeguard stays.
2. A child that wrote its whole report and died before the shared copy: one after the other the shared file stays the earlier family's, side by side it is this family's.
3. The shim `e2e_step5_shim.py` sees `subprocess.run` only; a seeded compare through it with the setting on skips its child checks.
4. A parent that is killed outright leaves its children to end by themselves, as before; a late final fit can still rewrite its own family's file.
5. WATCHER hands the setting over only with a line in the manifest, which is the owner's to land; that line is not in the package. `RUN_ONLY` has both names now (point 6).
6. The study's name is not in the summary; it stands in the family's log.

## Tests (processor only, stand-in children)
**On exactly this package, the Kamrui, 2026-12-29, by the lead and the launcher, on the main before `798c9fe`; that landing changed the loop and `test_practice_loop_item54`, none of this package's files, and nothing was run again behind it** (`/home/michael/tfm_inbox/vm/lead_20261224/s997_p1/logs_p1c/`): `test_l239a_parallel_families` 44 passed; `test_practice_loop_item54` 79; `test_practice_loop_aligned_s911a` 15; `test_retrain_swap` 68 passed, 1 failed, the case that wants a card, as on main; `test_retrain_histories` 317 passed and 14 failed in the first run, 331 passed in the second. **The 14:** the test takes every path with `_retrain_` in it for a retrain's clone (`tests/test_retrain_histories.py:2835-2890`), and the first run's own folder was called `pt_p1c_test_retrain_histories`. The second run is the same tree in a folder without that word and nothing else changed; all 14 are green in it. **On the form without the two names in `agents/retrain_swap.py`** (`logs_p1b/`): the B94 files 26, 86, 88; B119 9, 7, 10, 9, 17, 25, 17; B136 210; B150 29, 2, 26, 24, 13, 36, 9, 1, 4; B196 26; no red.
**On the form before point 5, the Kamrui, by the builder:**
`test_l239a_parallel_families` 37 passed; the B94 files 26, 88, 86; B119 7 and four attack files 53 with one expected failure; B136 210; B150 9, 36, 9; B196 22; both Chapter 14 waves 20 and 33; the console 75 and 17; WATCHER's record 45, loop-back 219, fixes 33; item 54 74 in parts; ten more files, all in its page. Left out there with the reason: every case that trains a real model. One red: `test_step6_loads_cpu_fixture[None]` wants a card, red on the base with the same text. Red before, on your R1 form: 7 of the 9 new cases, your two probes among them. Five planted faults, each caught.

This package measures no hit rate. Faster training is not better training.
