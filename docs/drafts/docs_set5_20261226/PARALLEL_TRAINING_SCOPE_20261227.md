# Parallel training in TFM: scope, reuse, order, authorizations (advisor, 2026-12-27)

Owner, 2026-12-27, 2:05 PM: multi-GPU, multithreaded and concurrent ML training goes from PARKED to ACTIVE PRIORITY beside M1 and M2; "prioritization and preparation, not new GPU benchmarks, hardware changes, activation of disabled legacy paths or interruption of the current practice experiment." Nothing here is built. Read on main `9691f25`; `mpo` = `meta_prediction_optimizer_anti_overfit.py`.

## Prior record
Every subject is ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md` 339, 909, 956, 957, 1078; the 12 records (S72, S95, S96A, S96B, S97, Phase 3, S98, S99, the card-packing note, Beta X-NN-CARD-PACK R1, X-STEP5-VMAP-GUARD R3, item 5) and the measurements are on the GPU page, VM101 `~/tfm_inbox/vm/advisor_20261227/GPU_UTILIZATION_INVESTIGATION_20261227.md`. NEW, by reading today: the three points marked (new) below. Not searched: the rigs, SER8's archives.

## The order

| Step | What | Existing parts it uses | New code (estimate) | Second card needed |
|---|---|---|---|---|
| **P1** | The four families side by side | child programs, sidecar per family, `--output-dir` (`mpo:4862`), W3 staging per family, one study file per family | about 60 to 90 lines in one file | no |
| **P2** | Several folds of one neural net trial side by side | `train_single_trial.py` as it is, one temp folder per fold (S95), the locked fill record (B150), the card lease | about 25 lines in `mpo:3472-3495`; about 15 in selfplay's trainer | no |
| **P3** | Two cards | S95's card count and lease (`mpo:2775-2820`): neural net trials need no code; after P1 the parent names one card to each family | about 10 lines on P1 | yes |
| **P4** | Trees on many processor cores, Phase 3B | LightGBM uses all cores today; CatBoost and XGBoost on the processor have never been timed | none until it is measured | 3B: yes |

**P1 before P2:** it shortens more, and each search stays exactly as it is. **Reuse of the distributed side:** S95's lease is the only thing that hands out cards. `scripts_coordinator.py` could send folds to the rigs; it stays a recorded option and is not proposed, because P1 and P2 need no rig. No new scheduler, queue or service. The persistent workers and vmap (S96B, S98) stay refused.

## What a run would gain at best (arithmetic from the second run, 7.9 h; not measured)
P1 alone 4.6 h. P2 alone, four folds at once, 5.6 h. Both 4.0 h: then CatBoost is the longest part. How much the families slow each other on one card is not known.

## P1, what the change must do
1. Start the children together and wait for all; then the finishing code of today, family by family in today's order. The winner is chosen only when all four have ended.
2. Each child writes its model into its own family folder. The snapshot and put-back of a failed family (B94) then has nothing to undo; the rule stays that only the parent writes `models/reinforcement/`. **(new)** The sidecar must go on naming the canonical file, not the family folder: Step 6 opens the written path first (`models/inference_bundle.py:187`).
3. **(new)** `diagnostics_outputs/training_diagnostics.json` is one file that every family overwrites; the last one stays. It is read by the health check, WATCHER (`agents/watcher_agent.py:3996`) and Chapter 13 (`:1257`). Side by side, chance would decide whose it is. The parent has to put the same family's report there as today. The per-family reports and the full training histories are already apart.
4. CatBoost takes nearly the whole card. A limit exists in selfplay (`gpu_ram_part` 0.2) and has to be a setting in Step 5, with today's value as default.
5. One log for each family, a stop that ends all children, and "off" as default: off gives today's run.

## P2, what the change must do
Fold numbers come from the split already in Step 5, so Beta's numbering condition is met there; in selfplay the number is counted from finished folds (`inner_episode_trainer.py:988`) and must come from the split first. Results are collected by fold number, a failed or late fold counts as today, no old output is taken. How many at once is a setting, default 1.

## Training equivalence
- **Trees:** same rows, folds, seed 42, settings and trial order. LightGBM and CatBoost do not give the same bytes twice on many cores even today; the comparison is therefore serial against serial first, then serial against side by side.
- **(new) Step 5's neural net sets no random seed** (`train_single_trial.py` has none; selfplay's fold program does, `selfplay_fold_worker.py:155`). So two of today's own runs differ, and a byte comparison is impossible. Smallest way: an optional seed for each trial and fold, off by default, used for the comparison. Whether it stays on afterwards is the owner's.
- **Must stay:** 20 trials, 20 folds, 89 inputs, the search's order, all training histories, Chapter 14, the random controls, WATCHER's check of a retrain.

## Dependencies
- Nothing on VM101 before the third practice run has ended.
- Step 5's file is part of item 26's recipe: after the landing the next retrain is refused once, until a first model is made with the new program. So it lands between two practice runs.
- P1 and P2 change the same file: one after the other. Built by Claude, attacked by an agent that did not write it, then Beta.
- P3 waits for the second card and the power supply, the owner's separate decision.

## Authorizations, each apart
1. **GIVEN, owner 2026-12-27, 2:16 PM:** build P1, then P2, processor-only tests on made-up data on SER8 and the Kamrui; the optional seed, off by default; the shared diagnostics file solved within it.
2. Later, when both are read: one measurement on VM101's card with made-up data: a training in a row twice, side by side once, and CatBoost and XGBoost once on the processor (P4, his "measure first").
3. The landing, and then the setting "on" for a practice run.
4. The second card: his alone, not asked here.
