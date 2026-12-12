# TFM session handoff 2026-12-10, addendum 71

Written 2026-12-11 at 09:55 PST (`date` on VM101 read 09:54:11 one step before). Follows addendum 70. Main `336063b`, clean.

## Owner 09:52 (verbatim in the ruling file, with a lead note)

- Note 1 agreed, including `loop_snapshot`. "The watcher_loop message change is its own small package; it must land before the loop's real mode, no sooner needed."
- Note 2: (1) tools check for themselves; "the file backup and the Drive copy must SKIP the staged, unreleased files and copy everything else; they do not refuse the whole run. Only the whole-machine image waits, with the check against VM101 first. Tell me if skipping is not possible for either tool." (2) Zeus image schedule: one job, `vm101-weekly` (Sunday 02:17, snapshot mode, storage crucial-bk, keep-last=1), DISABLED; images by hand only today; the rule must also hold if it is switched on: the image checks VM101 first and waits while a draw is staged. (3) "The stage waits. Notice to me if it waits longer than a setting, starting value 30 minutes."
- `daily3_evening.json` and `daily3_midday.json` listed by hash so the backup keeps them.
- "Console: carry on with the fix round."
- Lead note: item (1) replaces, for Drive copies, the timing wording of his 09:17 point 3; told to him.
- **s276a launched 09:53** (documents only): enters this in REV9 on s274a's file (sha `90c128d2...`); answers the skipping question for both tools by reading (never opening credential or tool config files); row texts for the backup row and the watcher_loop package.

## s268a finished (one-dataset attack): NOT ready for Beta R1; report read in full

Package applies cleanly on `336063b`, hashes match; six suites all pass; no realistic wrong pass outside the recorded open points. Three points, each a few lines: (1) the "what to do" sentence for a silent rig is wrong under WATCHER (preflight blocks Step 3, `run_step3_full_scoring.sh:956`); (2) the landing tests miss the default-mode rig switch: two wrong builds survive `tests/test_step3_history_guard.py`; (3) request text: add the good run that now fails (a second Step 3 start from another folder rewrites localhost's copies with the same bytes; also cp, touch, chmod), and soften "closed on localhost only" (whole ramdisk folder moved away and back still passes; theoretical). Exit 3 arrives as a failed step on all tested routes; by reading, B109's loop-back does not start a new search from it. Peak 4 processes.
- **s277a launched 09:54** (build, budget 6): the three fixes with tests, and the final request file at its `docs/exchange/to_beta/` path on base `336063b`, with the owner's 08:53 words and one marked gap for the lead (who checked the fix).

## s272a finished (B94 attack): READY for Beta R3 after three text corrections; report read in full

No stop, crash or restart of a single Step 5 run found that ends exit 0 with a wrong family's or old run's files; sweep 51,174 cases gives 0 in all five rows under the original judge too. One theoretical exit-0 break: a child left over from a dead run can get its model published under the new run's sidecar (if it writes between the new child's exit and the archive step); Step 6 refuses that pair by hash in WATCHER's runs. Corrections for the reply: (a) with `--diagnostics-level full` (WATCHER always passes it) lightgbm and xgboost record `step5_identity` too; all four families had it in five of five real runs 6 to 8 December; a hand run without the flag has no such check for the trees; (b) the left-over child timing and the overlap of two whole runs; (c) the changed judge hides 1,846 cases, all stopping before the first child. `--regrade` cannot publish. The 12 red cases: builder's reasons true. W11 unknown (switched off): run it in the landing proof. Mutants 10 of 17 killed; one survivor matters (no regular test for the Q6 fault when no family wins). Suites: 200 + 30 + 60 + 33 + 74 passed; benching 29 passed, 1 failed (red on main too). Peak 5 processes.
- **s278a launched 09:54** (documents, budget 4, no code change): final R3 reply on base `336063b` with the three corrections, the limits, the W11 gate run if it can be done within the dataset rules, row texts.

## Relay order question put to Michael (09:55)

His 08:20 order: one-dataset R1, then B94 R3, then B123 R2, then U-34. B94 will be ready first (reply text in about half an hour); one-dataset needs its fix round and a check. Lead recommends sending B94 R3 first when its reply is final, since both relays have his go and only the order changes. Not done without his word.

## The five B137 questions pasted again to Michael at 09:55 (he asked for them when the attacks report)

As in addendum 68.

## Running at 09:54 (from `ps`)

s273a (B123 attack), s275a (console fixes), s276a (REV9), s277a (one-dataset fixes), s278a (B94 reply). Budgets 8 + 3 + 2 + 6 + 4 = 23. No `scripts_coordinator.py` running.
