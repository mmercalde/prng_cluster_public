# X-M1-REGIME-RERUN R2: Alpha review request. CODE review before commit: your three R1 objections closed; an approved full rerun (Steps 1 to 6) after a regime day with the write-back of sealed grades, synthetic practice only; off

## Prior record
| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-REGIME-RERUN_R1_BETA_REVIEW.md` | Q1, Q2, Q3 LIVE; Q4 no objection, with the missing B213 test; Q5, Q6 suggestions | ALREADY RECORDED; all six worked in |
| `docs/TODO_CONSOLIDATED.md:562`, `:604`, `:615-616`, `:635` (B161, B203, B213, B214, B236) | the write-back's conditions and the regime rerun | ALREADY RECORDED; B213 is met whole now, B214 met, B203 stays open |
| The owner, 2026-12-27, 2:16 PM | "3. Regime-change rerun with grade write-back - YES, for controlled synthetic practice development. Reuse B236 and the existing B161 sealed-grade write-back implementation. Preserve their existing acceptance requirements and recorded dependencies. Do not rebuild functionality that already exists." The text goes on: "No new substantive search or alteration of the current practice experiment is authorized." The R1 request left that sentence out, as you found | the order |
| The owner, 2026-12-28, 7:46 AM | "Yes to the third fix round addressing Beta's three objections." | the order for this round |

The searches of the R1 request hold; the builder (s936a) and the reader (s942a) searched again, their lists stand in their pages. **Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review:** `package_regime_rerun.diff`, sha256 `7c68accb8b0964c21eae805658d702bdb5d3f5f950ea6843ce414813a42a2b9c`: `agents/watcher_loop.py` (213 lines in, 15 out), `chapter_13_orchestrator.py` (15, 4) and `scripts/practice/run_practice_loop.py` (1, 1) unchanged since R1, three test files. No policy file changes.
- **Review clone:** `/mnt/scratch/beta_copies/regime-r2-20261228` (`9691f25` with exactly this package laid in, tree `5dd2fb3c2c068304d6bc4ced8693406f666a0c0d`); the package beside it, `/mnt/scratch/beta_copies/regime-r2-20261228.diff`; what changed since R1, `/home/michael/tfm_inbox/vm/lead_20261224/s944_regime/delta_since_r1.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s944_regime/logs/`.
- **Pages:** the round, with tables of the needed files and of every new stop, `/home/michael/tfm_inbox/kr/s936a/docs/drafts/m1_regime_rerun_r3_s936a/READY_s936a.md`; the read of it with a kill at nine places, `/home/michael/tfm_inbox/kr/s942a/docs/drafts/m1_read_regime_r3_s942a/ATTACK_s942a.md`.
- **Boundary:** write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`: with them set, tests with a made-up halt path start the installed alert program. Made-up draws in a temporary directory only; no `--loop` on a real folder, no training, no real pipeline step, no card, no rig.
- **Who did what, all Claude:** s936a built this round; s942a, who wrote none of it, read it: BREAK 0, GAP 3, NIT 4. The lead laid in s942a's three corrections as they are, one more line (the manifest at the hand-over is the copy's own) and the tests for them. **That last layer has been read by nobody but the lead.**

## What changed since R1 (`agents/watcher_loop.py`)
1. **Q1, a lost decision.** The approval's steps say that it was a rerun, also when `decision.json` is gone: an unsealed interrupted swap is put back from the journal's COPIES line. The decision is then made again from the cycle's own evidence and held against `pending.json` and the yes by item 27's binding (`_regime_decision_again`); only then may the old model seal. If it cannot be made again the same: `STOPPED decision_lost`, the old files back, nothing sealed, the evidence as it is. A read error on `pending.json` or on an earlier cycle's record refuses instead, and the same start again goes on.
2. **Q1, a missing file.** The files that a rerun must have made are checked before the first rename (`_regime_back`); one is missing: the road of a failed rerun. The Step 2 pin and the Step 3 binding may be absent.
3. **Q1, a kill behind the old model's seal.** A rerun was put back, the old model sealed the draw, then a kill: the cycle ended as a failed step for good. It completes with that seal now, as after a rejection. (Found by s942a; it was in R1 too.)
4. **Q2.** In practice an `approval.json` or `cycle.json` that is there and cannot be read refuses before anything is written or removed, in the approval's preamble and in the reconciliation. An absent approval beside the cycle's journal or seal boundary refuses too ("this yes was used").
5. **Q3.** `watcher_policies.json` is read once, held against the sum that the yes was given on, and those very bytes are parsed and written into the copy. Anything else: `regime_not_started`. The held-back histories apply with WATCHER as approver and `retrain_histories.mode` `on`; a settled person/off configuration uses the full histories on purpose.
6. **Q5.** With the switch off the saved context has no `write_back` key. **Q4.** The B213 case that you ran is a test now (g32).

## Questions
- **Q1.** Is there still a failure, a stop or a kill that leaves a mixed workspace, a seal that names another model than the live one, or a draw sealed twice or lost?
- **Q2.** Can one yes still start two searches, or can an honest first yes now be refused as used?
- **Q3.** Is there still a road on which Steps 3 and 5 of a rerun learn from the held-back draws without the approved settings saying so?
- **Q4.** With the switch off, and outside practice: is anything different from `9691f25`, but that a practice refuses an approval record it cannot read?

## Limits
1. **In your words of R1 Q6.** Only Steps 3 and 5 get the shortened histories; Steps 1, 2 and 4 see the held-back draws, and the later check's overlapping draws may favour settings selected with them. Direction and size are unmeasured. The floor of 75 hits at 300 numbers applies to the later challenger; there is a relative comparison at 100 numbers too.
2. The real `_make_clone` on a practice workspace and the real Steps 1 to 5 have not run in a rerun; the tests use stand-in steps.
3. A sealed rerun whose `decision.json` is lost stops for a person, as item 27 stops every seal without a whole decision.
4. The search record's "opened by" is read from `decision.json` after the yes. A hand edit in that moment gives an untrue line there; a loss gives `regime_not_started`.
5. `bidirectional_survivors.json`, the text form of Step 1's survivors, stays old in the live folder after a rerun. By reading, no step of the loop reads it there.
6. A kill after the approval is written and before the copy's journal exists, with the approval lost as well, leaves no trace of the yes; no search was opened then.
7. The limits 3 to 6 of the R1 request hold (no comparison before the rerun's model goes live; the same seeds; no earlier rejection; an outside writer of the database). B203 stays open.

## Tests on exactly this package (VM101, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_practice_loop_item54` (whole, the rerun cases in it) | 117 passed |
| `test_loop_real_cycle` (whole), `test_loop_real_mode` | 168 passed, 83 passed |
| `test_b161_sealed_write_back`, `test_b140_loop_staged_name`, `test_b179_no_final_before_target`, `test_loop_attribution` | 60, 38, 13, 1 passed |
| `test_watcher_loop_lane_a`, `test_practice_streams` | 40 of 40, 33 of 33 |
| `test_retrain_histories`, `test_practice_random_control` | 257 passed, 34 passed |

Red before and green after: 12 cases of s936a on the R1 form, six of the last layer on s936a's form (`red.log`). Seven planted faults of s936a, each caught; two of s942a not caught, one of them (another request behind a whole `pending.json`) has its test now, the other (`cycle.json` in the preamble) is a second guard by reading.

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `attribution.log` `769717829d9520af20f26c9d0772cffdcf4668631bcd97e70ccfdbfb27b810a7`
- `b140.log` `536275248afa26170e40ec510334d1f1795d7137b94da15ea7bf2b2b35ce80a0`
- `b161.log` `857073b18a30146095c07707596bce3050b65ddba7cab56b283d660b06477282`
- `b179.log` `37c418b29876a98c9df4cec7dc6df1e8aad135501d9539c6d4a2506919727886`
- `control.log` `026b9333834c28b5a7dded3522872da09d4014a48e3ffe2a802438058c7977ce`
- `histories.log` `8c99e8567eecc43ceb2f5481b7e13397fa71494c06f881daa4d64574c4c8b3af`
- `item54.log` `d8b82a93dc8a3c96d0524e93e434a554026e51dae6fe8c6d2db8663f2a73ca2f`
- `lane_a.log` `fc351c903e5bb7f6f9fe18674a56dbb6e6b0779b93a52ec6c4657437befe8f92`
- `real_cycle.log` `50e3817fe0249a3a65ebe445cf832407afc347c11fc3042c67fa40c0694bd9ff`
- `real_mode.log` `26ce3e465e98c51bed12dc0df877db7e941466a0741e2f99917b81f1c461f8c7`
- `red.log` `1810765b722787b3afa8e39cec7abce11dc5f828d4384dab474b6451510504e9`
- `streams.log` `72fed07510890cc71dd70cde8d9ad107a91a68f99bda9a3548ef52e98e43243e`

This package measures no hit rate.
