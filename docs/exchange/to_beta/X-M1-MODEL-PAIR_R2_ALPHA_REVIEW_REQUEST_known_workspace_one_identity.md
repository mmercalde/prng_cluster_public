# X-M1-MODEL-PAIR R2: Alpha review request. CODE review before commit: your R1 objections on Q2 to Q5 closed; the judged model is kept beside a refit on all draws (M1 item 26, row B235); off

## Prior record
| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-MODEL-PAIR_R1_BETA_REVIEW.md` | Q1 no objection; Q2, Q3, Q4, Q5 LIVE; finding 1, a governing record that our searches had left out | ALREADY RECORDED; all worked in |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:87` | retrain eligibility and acceptance of a replacement are two things; reuse what exists | ALREADY RECORDED; your finding 1, the package keeps to it |
| `docs/TODO_CONSOLIDATED.md:634` (B235) and the owner's orders of 2026-12-27, 2:16 and 2:22 PM, quoted in the R1 request | the judged model as reference, the refit as the operational model, two identities; "Real-draw activation remains held." | the order |
| The owner, 2026-12-28, 8:30 AM | "Proceed with the Telegram notification and model-pair exchanges without unnecessary delay." | why it comes now |

The searches of the R1 request hold; the builder (s943a) and the reader (s946a) searched again, their lists stand in their pages. **Searches by the lead,** on main `3d4189e`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: `grep -rlE 'refit'` (53 files), `'judged_reference|judged reference'` (1), `'held-back draws|holdback_draws'` (7).

**Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review:** `package_item26_pair.diff`, sha256 `5d4743c46dc022fb5fd2ea2b3f6e9f17de1c45d8206754f5ccbab57c65b41dae`: `agents/retrain_check.py` (88 lines in, 17 out), `agents/watcher_dispatch.py` (12, 0), `agents/watcher_loop.py` (7, 4), `agents/retrain_swap.py` (2, 0) and `watcher_policies.json` (3, 1: the setting, `false`) unchanged since R1, four test files.
- **Review clone:** `/mnt/scratch/beta_copies/pair-r2-20261228` (`9691f25` with exactly this package laid in, tree `bc71eb4f6b9d0e920a5992aa82890c280c14d692`); the package beside it, `/mnt/scratch/beta_copies/pair-r2-20261228.diff`; what changed since R1, `/home/michael/tfm_inbox/vm/lead_20261224/s945_pair/delta_since_r1.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s945_pair/logs/`.
- **Pages:** the round, with the red and green of each case and eight planted faults, `/home/michael/tfm_inbox/kr/s943a/docs/drafts/m1_model_pair_r2_s943a/READY_s943a.md`; the read of it, `/home/michael/tfm_inbox/kr/s946a/docs/drafts/m1_read_pair_r2_s946a/ATTACK_s946a.md`.
- **Boundary:** **Never start a program or a test from main's folder or with main on the path:** Step 1's export writes `results/` beside its own program file, and so main's files were changed in X-M1-STEP1-ROWS R1 (2026-12-28, 7:39 PM). For a comparison with main use the base commit in a scratch copy of your own. write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`: with them set, tests with a made-up halt path start the installed alert program, as you found in R1. Made-up draws in a temporary directory only; no training, no real pipeline step, no card, no rig.
- **Who did what, all Claude:** s943a built this round; s946a, who wrote none of it, read it: BREAK 0, GAP 2, NIT 3. The lead had written `_replay_or_unknown` (item 1) and the last condition of item 4 before that read. Behind it he laid in s946a's own three-line correction (item 5), a guard of three lines for a marker that cannot be looked up (item 1), and nine test cases. **Those six lines have been read by nobody but the lead.**

## What changed since R1
1. **Q5, a read error.** A refit needs three things that are known: the setting `true`, the dispatch's answer "not practice", and an `accepted` request. `loop_trigger` never refits, and the second look at the marker inside `retrain_check` is gone. The dispatch says "not practice" to it only when `_replay_or_unknown` has seen that there is no marker, or one with the mode `real`; a replay workspace, a marker that cannot be read and a marker that cannot be looked up all give one training and no pair.
2. **Q2, a mixed checkpoint.** `_adopt_live_model` drops the judged entries, takes the operational model, and holds its digest against the one its own record names before it writes anything. Another digest, or none in the record, stops the take-over.
3. **Q3, a judged report.** The first training's reports are set aside inside the clone by one rename before the second training. If that fails the retrain is refused and the pair in use stays.
4. **Q4, a false notice.** "The live model is the old one, whole" needs an old record. A first deployment that cannot be finished says "no operational model is available"; one that was put back whole says "no model goes live".
5. **Found by s946a, on `9691f25` too.** When every new file is in place and then the last flush and the putting back fail, the notice said "Step 6 refuses the live folder"; it says now that the new model stands whole and that its Step 6 starts when going live is finished.

## Questions
- **Q1.** Can a practice, or any request whose workspace is not known to be real, still make a pair, and can an accepted request on real draws now be denied its pair without a reason?
- **Q2.** Is there still a failure or a kill that leaves the loop, the live folder or the judged reference with files of two models under one record?
- **Q3.** Is one sentence of the notices still untrue in any combination of failed going live and failed putting back?
- **Q4.** With the setting off, is anything different from `9691f25` but the three things of limit 1?
- **Q5.** The owner's own question (2026-12-28, 6:33 PM): does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **With the setting off, three things differ from `9691f25`:** the loop's digest check in `_adopt_live_model`, the truer words of items 4 and 5, and one more look at the marker file, whose answer then changes nothing.
2. The clean-up before the first training is still `rmtree(..., ignore_errors=True)`, as on `9691f25`: a report copied from the live folder that cannot be removed could reach Chapter 14 after a retrain with one training. Not touched in this round.
3. A failed marker read on a real, accepted request with a pair standing refuses the retrain with the reason "has seen", not with the read error. Nothing is lost.
4. The limits 2 to 6 of the R1 request hold: the first live model for real draws, no clean way back from a pair by the setting, a passed check says nothing about the refit's own hit rate, three refusals that call the judged reference "the live model", and no real Step 3, 5 or 6 in this form. Limit 1 of R1 is closed.

## Tests on exactly this package (VM101, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_retrain_histories` (whole, the pair's cases in it) | 303 passed |
| `test_retrain_swap` | 68 passed; `test_step6_loads_cpu_fixture[None]` red, it wants a card and the runs hide it; red on `9691f25` too |
| `test_practice_loop_item54` (whole) | 78 passed |
| `test_loop_real_cycle` (whole), `test_loop_real_mode` | 168 passed, 83 passed |
| `test_watcher_trigger_approval`, `test_b140_loop_staged_name` | 248, 38 passed |
| `test_watcher_loop_lane_a`, `test_watcher_safety_repairs` | 40 of 40, 21 of 21 |

Red before and green after: the cases of s943a on the R1 form (its page); two of the lead's (`red.log`) and five of the last nine (`red3.log`, `green3.log`; the other four are controls). Planted faults: eight of s943a, each caught; two of s946a, one not caught, its case is a test now.

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `approval.log` `053a68dfd34fa068e2bd7f9c68483595222b794fbc18610f99c8a843d642a23e`
- `b140.log` `64ac246d853893c2235bfcdff414c2c69ca547e8ff05d704107bb89479272f4a`
- `green3.log` `304d78ed2bc116e0a23e1fbc3d7d1e90799920c06e566be9a9fca9f6fdc04314`
- `histories.log` `df36a7be0ba44438bc8b5c62bda063a8a54fc2cc83e563e630cc4cea867a3ce0`
- `item54.log` `c3fb252b8f1148b3fbc1803f09e0eccc2facc44c5fca1ec023e74d2611edcb39`
- `lane_a.log` `d2d90117e0957cc88a5c173b763180d0039f98b44c048b1631bb6411644393b3`
- `real_cycle.log` `d8c0e8110af2ea9f0c8e541ba36892df27d3e39ef44ae4e66b5d04e29ae715f8`
- `real_mode.log` `9c5945ced144cc57bdfa764f8040db908514aafceb25357b9ca2332015b015d8`
- `red.log` `c130334b9a4e855b80793dc02e83b2b3ccf319d4cd679e226d7694db1f079f88`
- `red3.log` `826415ed69546011f921b8c8e7c2a356c0c0f847a43f0fa08aec67994f4d46ec`
- `repairs.log` `c67348281a2b7247a3bdaa590ada27e7319cb3462eae239ab2de348377afe5d2`
- `swap.log` `c4c617a944dc292f56ce63d4527bb58e8965d06114972995e31c6a40a077c98e`

This package measures no hit rate.
