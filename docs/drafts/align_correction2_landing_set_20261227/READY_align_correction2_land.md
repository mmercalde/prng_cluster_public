# Correction 2 of the training alignment: landing page (finisher, 2026-12-27)

**What TFM can do now:** in a synthetic practice workspace that is set up for it, a survivor keeps its place on the draws. Step 3's inputs and training target, Step 5, Step 6's votes, the seal, the grading, the check of a retrain, the voting program, the attribution and the retrain all read the same output of a survivor for the same draw. Before, they counted from the first row of the file.

**It lands OFF. What turns it on:** a practice workspace made with `scripts/practice/play_once.py --sequence-alignment practice` (one session, midday), which writes `"sequence_alignment": "practice"` into the workspace's marker `loop_workspace.json`; and the owner's separate yes for that practice run. Real draws cannot get it.

**The rule is a hypothesis.** Behind the search window a survivor goes on from its last hit with its most frequent gap (`last_hit_most_frequent_gap.v1`). Whether the draws follow it, the practice run must show; this package measures no hit rate.

**The package, exactly the reviewed candidate:** `package_align_correction2_land.diff` (sha256 `a4d71c29ef95...`, Beta's `pkg/package_correction2.diff`) and `console_limitation.diff` (`bc16d58fb3e6...`) on `72128a7`: 33 files, tree of the code `6ff5918108a95d7621a52ef5bc6c99887d1a60a1`. 535 program lines, 541 with the console's 6; the owner's limit is 541. Not changed: the four model families, the 89 inputs, the neural network, the search of settings, the acceptance thresholds, the sieve and the formula of the training target.

**To know after the landing:**
- The first retrain check against a model made before it says that the recipe has changed and trains nothing; the live model stays. A new first model ends that.
- An aligned practice needs at least 50 target draws; with 300 draws held back that is a file of at least 1,746 draws. A target with a missing or not finite part stops Step 3 by name.
- A damaged marker stops Steps 3, 5 and 6 in every workspace, real ones too. No program writes such a marker.
- All 15 limits: section "Limits, stated" of Beta's request.
- Row B240, Step 3's false zero with the setting off, is not part of it.

**The one real fit is no complete end-to-end training verification (Beta):** a real CatBoost fit on made-up features and targets; the full retrain recipe was not recorded because the Step 2 pin was missing.

**Who:** built by Claude (s909a, s911a, s912a, s914a, s915a, s917a, s919a); attacked and read by others (s910a, s913a, s916a, s918a, s920a; last: BREAK 1, a name used twice in one test file, closed); Team Beta X-ALIGN-PLACE R1, final disposition 2026-12-27, no material objection to landing; the owner's yes 2026-12-27, 9:37 AM. Both texts: `records/BETA_DISPOSITION_AND_OWNER_YES_20261227.md`.

**Records:** `PROOF_RECORD.md`; Beta's request with its pages, `records/beta_request/`; tables of results, `records/tables/`. All 3,214 files of the evidence (`SHA256SUMS`, `3745029ce100a124...`) are in `CORRECTION2_FINAL_FOR_BETA.zip` (`06699bf68cdf8795...`) on VM101, not in git; paths `logs/` and `pkg/` in the request lead there.
