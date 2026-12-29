# X-P1-PARALLEL-FAMILIES R1: Alpha review request. CODE review before commit: Step 5's four model families side by side

## Prior record
**Searches,** on main, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (the lead, `3d4189e`, 2026-12-28; the builders' own lists stand in their pages): `grep -rlE "parallel_families|families side by side|families at once"` (no hit); `"still running"`; `"no output captured"`; `"second SIGTERM|second stop"`; `"--device.*compare"`.

| Where | What | Label |
|---|---|---|
| The owner, 2026-12-27, 2:05 PM | "I want multi-GPU, multithreaded and concurrent ML training elevated from PARKED to ACTIVE PRIORITY"; not authorized: "new GPU benchmarks, hardware changes, activation of disabled legacy paths" | the order; P1 is its first part |
| The owner, 2026-12-28, 6:33 PM | "Beta requires the actual implementation patches for today's development, particularly: ... P1 parallel training." | the order for this review |
| `docs/TODO_CONSOLIDATED.md`, row "5 / after" (`:339`) and Phase 3B (`:956`) | Step 5's trees in parallel, "measure first" | ALREADY RECORDED; another thing: threads inside a family |
| Row B13 (`:413`) | CatBoost reserves about 95 % of the card | ALREADY RECORDED; the reason for the share setting here |
| Rows B94 (`:495`), B136, B141, B142 | failed families, their files and words; left-over children | ALREADY RECORDED; kept as they are |

**Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review, the whole patch:** `/home/michael/tfm_inbox/kr/l243a/docs/drafts/parallel_training_p1_l243a/package_l243a.diff`, sha256 `f8b580e7ee16011fa2221cb639cc3e3de130b4b6e9447a2b2a0c536a72bd34e0`: `meta_prediction_optimizer_anti_overfit.py` (135 added lines without blanks and comments) and two new test files.
- **Review clone:** `/mnt/scratch/beta_copies/p1-r1-20261228` (`9691f25` with exactly this package laid in, tree `ca999ae2064c334c7c734ac07b38462003826222`); the package beside it, `/mnt/scratch/beta_copies/p1-r1-20261228.diff`.
- **Pages:** the fix round, `READY_l243a.md` beside the package (it says what stays true of the first build); the attack with its probes, `/home/michael/tfm_inbox/kr/l241a/docs/drafts/parallel_training_p1_attack_l241a/ATTACK_l241a.md`; the first build, `/home/michael/tfm_inbox/kr/l239a/`.
- **Boundary:** **Never start a program or a test from main's folder or with main on the path:** Step 1's export writes `results/` beside its own program file, and so main's files were changed in X-M1-STEP1-ROWS R1 (2026-12-28, 7:39 PM). For a comparison with main use the base commit in a scratch copy of your own. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`. Made-up data in a temporary directory only; no real training, no real pipeline step, no card, no rig. `tests/test_l239a_ser8_real_families.py` trains: please read it only.
- **Who did what, all Claude:** l239a built; l241a attacked (five breaks); l243a made the fix round; the lead has read the program part and wrote none of it.

**WHAT HAS NOT RUN, said first:**
1. **Nobody but the lead has read the fix round.** The independent short read (l246a) was refused at its start by the platform's safety check on 12-28 and has not been tried on any other road.
2. **The proof on SER8 of this form has NOT run,** for the same reason: ten test files, among them the one that trains the four real families once one after the other, twice, and once side by side, on the processor. The first build ran there on 12-27 and showed CatBoost's child stopping with "no CUDA-capable device", because the compare children get no `--device`; the test's own copy works around it since.
3. **Nothing was measured on a card:** neither the time won nor whether four families fit together into 12 GB.

So please read this as a review of the code. The missing read and proof stay owed before any landing.

## What it does
1. `--parallel-families on`: Step 5's compare starts the four children at once, each into its own family folder with its own log. When all have ended, today's finishing runs family by family in today's order: the same winner rule, records, archive and B94 and B136 roads. Only the parent writes `models/reinforcement/`.
2. A stop of the parent ends every child it started, a second stop does not cut that short; both old handlers come back afterwards.
3. One line a minute, so that WATCHER's time limit for Step 5, which is asked when a line comes, can act.
4. The last lines of a failed family's log go to Step 5's own output, with the family's name, so that WATCHER finds the reason.
5. `--catboost-gpu-ram-part`: CatBoost's share of the card; none given is today's run.

**It is off, and this is why, by name:** (a) the measurement on VM101's card (memory and time of the four together, CatBoost's share), which needs the owner's own yes; (b) the owed read and proof; (c) one line in `agent_manifests/reinforcement.json`, so that WATCHER hands it over; (d) `parallel_families` among the settings that change only how a training runs (`RUN_ONLY`, `agents/retrain_swap.py:37-41`), once the SER8 proof has shown the same models with it on and off. None of these is a convention; (a) is the first.

## Questions
- **Q1.** With the setting off, is the run the same as on main, in its files, records, exit codes and order?
- **Q2.** With it on, can the winner, a record, a canonical file or the shared Chapter 14 file differ from the run one after the other in any case, a failed family included? By our reading only `failure_cause` differs: it names the log.
- **Q3.** Can a stop, a failed start or a killed parent leave a child that writes later into a place that counts? We know two roads (limits 1 and 2).
- **Q4.** The sidecar of a child names the canonical file and not the one it wrote (`_l239_named_checkpoint`). Is there a reader that meets it before the parent has moved the file, or after a failure?
- **Q5.** The owner's own question: does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction? In particular: starting all four at once with no upper number, and the finishing one after the other.

## Limits
1. A stop that arrives after a child is forked and before its object is in the parent's list leaves that child running; it writes only into its own folder and the shared Chapter 14 file. WATCHER's stop of the whole group reaches it.
2. The fold programs of the neural net are grandchildren; the parent's stop does not reach them, WATCHER's does (the family of row B142).
3. A killed parent leaves its children, as today with one.
4. On main the compare children get no `--device`, so each takes `cuda:0`, with the setting on or off. Not changed here.
5. The landing changes a program that is part of item 26's recipe: the next retrain is refused once.

## Tests on exactly this package (Kamrui, processor only, stand-in children)
`test_l239a_parallel_families` 25 passed; `test_b94_compare_failure_paths` 26; `test_b94_held_sidecar` 86; `test_b94_pair_restore` 88; `test_b136_step5_all_families_failed` 210; `test_b119_compare_k_folds` 7; `test_b196_compare_test_holdout` 25, one left out because it trains. The attack's probes run again: ten cases on against off, the only difference is the text of Q2; one process that outlived a second stop before, none now; WATCHER's limit hit after 4.8 seconds where it had hung. Three planted faults that the first tests missed are caught. These results are the builder's own; its logs were removed with its scratch folder.

This package measures no hit rate, and faster training is not better training.
