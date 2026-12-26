# M1 item 26: landing set (s851a, with l223a, 2026-12-25)

Base: main `c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1`. Proof and scratch folders: none yet; the finisher adds them.

## Prior record

- Searches: listed in `REPORT_s851a.md`; no ruling, proposal, chapter or audit names item 26, and row B235 is free.
- ALREADY RECORDED: the package and its limits (`READY_l169a.md`, `ATTACK_l162a.md`, `ATTACK_l166a.md`, `records/READY_l177a.md`).
- CHANGES A RULING, for synthetic practice only: the owner's own words of 2026-12-25, 1:44 PM. The ruling of 2026-12-10, 10:50 AM stands for real draws.
- NEW: this set, row B235, that a part of Gemini's Q2 is still open, and l223a's correction of the draws (searches in `REPORT_l223a.md`, beside the delivered set).
- ALREADY RECORDED: the file stores a date's evening before its midday (`docs/DAILY3_CONSUMER_CONTRACT_v1.md:418`; `docs/TFM_PROJECT_FACTS_SKILL.md:604`).
- Not searched: the ruling files in `logs/` (his words come from the brief), hosts, the private repository.

## What TFM can do now

WATCHER can judge a retrain it approved against the model that is really live, on the same 300 draws that the new model never saw, refuse a worse one, and put a passing one live by itself, whole or not at all.

The owner, 1:44 PM: "Compare the candidate against the actual incumbent model using identical evaluation data and conditions. Ensure the final model entering operation satisfies the approved safeguards." (In full: `REPORT_s851a.md`.)

Nothing here measures hit rate.

## How the check works

`check` = `agents/retrain_check.py`, `swap` = `agents/retrain_swap.py`, `approval` = `agents/watcher_trigger_approval.py`, `dispatch` = `agents/watcher_dispatch.py`. Tests without a file name are in `tests/test_retrain_histories.py`.

1. In a clone beside the live folder the **live model votes itself** on the last 300 draws, before any training (`check:573-581`).
2. **One training**, Steps 3 and 5, without those draws (`check:586`). The new model votes with the same command (`check:597`).
3. **The judged files go live.** Their sums are taken before the vote and compared again before the renames (`check:596`, `:633`; tests `:1748`, `:1774`).

| Case | What happens | Test |
|---|---|---|
| (a) The live model has not seen the 300 draws | both numbers below decide | `:1506` |
| (b) No live model: neither its record nor a model file (`check:404`) | the 75 alone decides | `:1455` |
| (c) The live model has seen one of them, or cannot be compared, its record missing included (`:1480`) | it stays; reason recorded, one notice, no training | `:1411`, `:1537` |
| (d) The new model passes | exactly the judged files go live, then Step 6 runs | `:1748`, `:1559` |

| Number | Refused | Passes | Code | Setting | Test |
|---|---|---|---|---|---|
| Broken, 300-number pool | 74 hits | 75 | `swap:402` | `broken_floor` 75 | `tests/test_retrain_swap.py:293` |
| Worse, 100-number pool | 11 fewer than the live model | 10 fewer | `swap:404` | `loss_margin` 10 | the same, and `:1506` |

Settings: `watcher_policies.json:61-70`.

## Each vote is compared with its own draw (l223a)

- **Wrong until now:** the vote program gives vote number t for the draw that has t draws before it (`scripts/diagnostics/e2e_vote_harness.py:507-519`, counted from 0), but labels it with row t of the file (`:794-799`). The check used that label. Where the file stores a date's evening before its midday, the two sessions' votes were exchanged, for the live and for the new model alike.
- **Right now:** vote t belongs to draw t of all draws in time order (`check:493-503`), as in Step 6. The label is still compared with row t of the file. A missing, doubled or displaced vote is refused by name (`check:496-497`); before, a doubled one was not noticed.
- **Tests:** `:2190`, the real vote program against Step 6's own code, for both models, with the file evening first, midday first, mixed, and with a last date of midday only; `:1795`, the missing, the doubled and the wrongly labelled vote.
- Not touched: the vote program, the file, the split, the target, the inputs, the 75 and the 10.
- **Limit:** `scripts/diagnostics/e2e_walk_forward.py` (item 29) has the same subject; it is known and not covered here.

## It lands off

It lands off because the first model it can compare with must be made after this landing and without the last 300 draws, and the practice loop does not yet send its requests to this approver. **The second practice run turns it on**, in its own workspace, with the owner's separate yes: `retrain_histories.mode` `on` and `trigger_approver.retrain` `watcher` (`watcher_policies.json:19`, `:216`). That first model must stand in `models/reinforcement`, or the check takes the folder for case (b); the numbers and commands are in `records/READY_l177a.md`, point 8 and "For the lead". Its Step 5 also needs `--binding-run-id`, or every retrain is refused (l182a, GAP 1); the practice run's file sets it.

With both off one thing differs: Step 5 writes `retrain_recipe` into a model's record (`meta_prediction_optimizer_anti_overfit.py:5183-5187`). `tests/test_ch14_diag_land_defaults.py` is green with it, 117 of 117 and 36 of 36 (lead, 2026-12-25); l177a changes nothing that Step 5 runs.

## For the owner's later decision

`open, to be decided by the owner before autonomous replacement on real draws: exact-model check against last training on all draws (12-10, 10:50 AM; 12-25, 1:44 and 1:54 PM)`

- With the exact-model check the live model never learns the newest 300 draws.
- Today's live model has seen all draws, so WATCHER would keep it until 300 newer ones are there.
- A new search that ends in a model trained on all draws would block every retrain after it for as long.

The other way, the last training on all draws, is kept whole in `records/way_for_real_draws_s847a.diff`. **The switch does not know practice from real draws**, so it stays at `person` in the real workspace until he decides.

## Gemini R1 (in Beta's place, before l177a)

- Q1: no objection; a kill or disk fault while going live can be finished or closed cleanly.
- Q2: objection, true: the tested model was not the one that went live, and nothing compared it with the live one; both closed by l177a (`:1748`, `:1506`). **A third part is still open**, limit 1.
- Q3: objection, true: both sides were the same votes, so the 10 could refuse nothing; closed by l177a (`:1506`, 80 against 91 is refused).
- Q4: no objection; without a comparison the live model stays and he is told.
- Q5: no objection; a second retrain cannot spoil the first one's copies.
- Q6: no objection; switched off it behaves as main, but for the differences it lists.

## Other findings closed by l177a

| Finding | Now |
|---|---|
| Gemini 4, first half: "interrupted" after a kill that was finished | closed, `check:292-300`, `:1646` |
| l166a NIT 4: his No seen only after a second training | closed, there is one training; `check:641-644`, `:2096` |
| l166a GAP 2: words for a mixed folder | now also name the files, `check:203-207`, `:1931` |
| Row B225 (5): faults k08, m12, m13 | closed: l177a planted them, all caught; `tests/test_watcher_trigger_approval.py:2547`, `:2626` |
| Row B225 (6): answer read before the grade; slot at the hand-over | closed: `approval:824`, `:900-902`; the same file `:2669`, `:2690` |
| Row B225 (7): his answer loses its draw | closed: `chapter_13_triggers.py:1079`; the same file `:2709` |

I read these lines and tests; I ran none. All BREAKs of l162a were closed before. Its and l166a's older planted faults were not run again. **The attack on l177a (l182a, 2026-12-25): BREAK 0, GAP 3, NIT 3, "can land".** Its GAP 3 and NIT 1 are closed by l186a (`records/READY_l186a.md`, 8 program lines, 234 tests green); GAP 1 and 2 belong to the practice run's file; NIT 2 and 3 are limits 15 and 16. l186a's lines were read by the lead and by no attack. **l223a's lines were read by l225a (`records/READ_l225a.md`): BREAK 0, GAP 1, NIT 1, "can land";** the GAP is limit 18.

## Limits that hold

1. **Open from Gemini 3:** the recipe leaves out `watcher_policies.json` (skip rules), `reinforcement_engine_config.json`, `models/model_factory.py` and `models/inference_bundle.py` (`swap:41-48`), so a change there is not told as another recipe. Both models still vote with the same files.
2. A model made by hand right before the renames, or Step 3 alone by hand during a retrain, can be replaced (`check:150-159`, `:635-638`).
3. After a kill the live folder can be mixed until the next look; Step 6 refuses it then (`check:178-223`).
4. Messages: success is printed, not sent (`check:234-236`); a stop just before Step 6 does not say that the new model is live (`approval:977-978`, Gemini 4); after putting back a deleted file it still says "the newer live files stay" (`check:197-212`, Gemini 6); without a live model one refusal says "the live model stays" (`dispatch:542`).
5. Step 6 can run twice if the line `STEP6` is lost (`check:312-317`); a second retrain may start before a missing Step 6 has run (`check:77-79`, `approval:1146`, Gemini 7).
6. A kill between a child's intent line and its start, or a damaged `state.json`, waits for a person (`approval:675-686`, `:1098-1108`).
7. A full run or a retrain approved by hand is not checked (`dispatch:447-449`, `:705`).
8. A landing that changes a listed program or setting stops retrains until a matching live model is made (`swap:41-81`, `check:424`).
9. A cut-off retrain is not started again (`check:264-277`). After case (c) before any child there is no pause: he is told at each graded draw (`approval:979-994`).
10. His No without a draw is dated in UTC; his approval without a draw can lose against a later grade time (`approval:283-290`).
11. The training may leave out 301 draws, 300 are judged (`check:373-381`). What the window search saw is only partly known (`check:384-390`).
12. Step 3 by hand with other settings, or a rig with an old program copy, is not noticed (`swap:51-81`).
13. An unforeseen error after the first child is told only at the next look (`dispatch:745-749`, Gemini 5); a request file made by hand passes one guard and is refused later (`chapter_13_triggers.py:786`, Gemini 8); two decision lines of the training go with the clone (`check:82-92`).
14. From item 59: l114a GAP 1, 2, 3, 5 and NIT 2; l123a GAP 6, 7 and 9.
15. A copy that waits beside the live folder is checked when it is copied, not again right before the rename; Step 6 refuses a changed file by its sum (l182a, NIT 2, by reading).
16. The check counts the first 300 different numbers; a sealed 300-number pool can hold repeats, so its hits are not to be set beside the 75 (l182a, NIT 3).
17. While the live model's record is missing, each new request is refused and told again; Step 5 by hand makes the folder whole. A model file without a record that appears during the first model's training is not looked for (l186a).
18. `test_real_vote_harness_votes_as_step6_does` can go red by chance at `tests/test_retrain_histories.py:2273` (`live != votes`), in about 7.5% of the runs of the file: its made-up net has unseeded weights. A red at exactly that line is run again alone; a fixed seed closes it (l225a, GAP 1).

**Not run:** the real clone program, real Steps 3, 5 and 6 with this code, a neural net's vote on a GPU. The second practice run is their first run together.
