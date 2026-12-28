# X-M1-REGIME-RERUN R1: Alpha review request. CODE review before commit: an approved full rerun (Steps 1 to 6) after a regime day, and the write-back of sealed grades, synthetic practice only; off

## Prior record
Searched on `9691f25` by the mapper (s892a), the builder (s922a), the attacker (s927a) and the fix round (s929a): the project catalog, rulings and requests, proposals, chapters, audits, the to-do list, backlog, leads, `docs/exchange/`. Their search lists stand in their pages (below).

| Where | What | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md:635` (B236) and your `X-M1-ITEM27_R1_BETA_REVIEW.md` | a regime day is recorded and asked for; an approved rerun answers `REGIME_DISPATCH_UNAVAILABLE` | ALREADY RECORDED; the start of the rerun is built here |
| `docs/drafts/m1_regime_rerun_map_s892a/` | the map of what is missing, on main with documents set 4 | ALREADY RECORDED; way 1 of it is built |
| `docs/TODO_CONSOLIDATED.md:562`, `:604`, `:615-616` (B161, B203, B213, B214) | what stands before `--sealed-write-back` is turned on | ALREADY RECORDED; B214 met, B213 partly, B203 stays open |
| `docs/TODO_CONSOLIDATED.md:524` (B123) | no later step reads Step 4's output | ALREADY RECORDED |
| The owner, 2026-12-27, 2:16 PM | "3. Regime-change rerun with grade write-back - YES, for controlled synthetic practice development. Reuse B236 and the existing B161 sealed-grade write-back implementation. Preserve their existing acceptance requirements and recorded dependencies. Do not rebuild functionality that already exists." | the order |
| The owner, 2026-12-27, 8:43 PM | "Prioritize the four completed code packages for Beta review." | why it comes now |

**Not searched:** the owner's ruling files under `logs/`, the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`.
- **Under review:** `package_regime_rerun.diff`, sha256 `7e857d9178213ef8ac9d92c2f7cb27997045efb135a4fc55b14118073ad1ba08`: `agents/watcher_loop.py` (151 lines in, 12 out), `chapter_13_orchestrator.py` (15, 4), `scripts/practice/run_practice_loop.py` (1, 1), three test files. No policy file changes.
- **Review clone:** `/mnt/scratch/beta_copies/regime-r1-20261227` (`9691f25` with exactly this package laid in, tree `214e871ba27970fccaecc5a921e38ff60628ab77`); the package beside it, `/mnt/scratch/beta_copies/package_regime_rerun.diff`.
- **Pages and logs:** the fix round with a table of every new stop, `/home/michael/tfm_inbox/kr/s929a/docs/drafts/m1_regime_rerun_s929a/READY_s929a.md`; the attack, `/home/michael/tfm_inbox/kr/s927a/docs/drafts/m1_attack_regime_rerun_s927a/ATTACK_s927a.md`; the logs of the last form, `/home/michael/tfm_inbox/vm/lead_20261224/s932_final/logs/`.
- **Boundary:** write nothing but your review file. Made-up draws in a temporary directory only; no `--loop` on a real folder, no training, no real pipeline step, no card, no rig.
- **Who did what, all Claude:** s922a built it; s927a, who wrote none of it, attacked it: BREAK 1, GAP 4, NIT 8; s929a closed the break, three gaps and four nits. The lead then changed two places by hand: the words of one message, and the read of the policy file (step 2 below). **No second agent has read these two; you are their first independent reader.**

## What TFM can do with it
Today a regime day in a practice ends in a request, and a yes to it is refused. With the package the approved rerun runs: a new Step 1 search and Steps 2 to 5 in a copy beside the workspace, then the new window, settings, database, survivors and model go live together and Step 6 seals that draw with them. A rerun that fails, is stopped or is killed before its seal leaves every old file, and the old model seals. In such a practice the counted sealed grade is written back to its Step 1 trial.

**What turns it on:** `loop_regime_search.mode` = `replay` in a practice workspace's own `watcher_policies.json` (ships `off`), and one person's yes for each rerun (`--approve-loop <cycle> --request-id <id>`). WATCHER cannot give it. Outside practice the refusal and the grade command are as on `9691f25`.

## The way of a rerun (`agents/watcher_loop.py` of the clone)
1. `approve` (`:4298`) lets a regime request pass in practice only; `run_steps` (`:3510`) lets the six steps pass only with an approval and in practice.
2. `_regime_clone` (`:3614`): folds the database's `-wal` in (`fold_wal`, `:276`), makes the copy with item 26's `_make_clone`, copies settings and database but no survivors, opens one search (`opened_reason` `regime_shift`) and, when WATCHER approves the retrains, makes histories without the last `holdback_draws` draws for Steps 3 and 5. The policy file is read once and must be readable (`:3633`); in the form before, a damaged file was read as "person" and the rerun learned from all draws.
3. Steps 1 to 5 run in the copy (`_working_in`), Step 6 in the workspace.
4. `_regime_back` (`:3657`): writes the journal line, copies beside, renames by item 26's `_promote`, the model's record last, then the checkpoint.
5. `_regime_close` (`:3686`): undo puts the old files and the old checkpoint back by item 26's `_put_back`; after a seal it only cleans up. Recovery decides by the seal class (`:2414`, `:2431`).
6. The write-back flag goes into the grade command only in a practice cycle whose context has the regime switch on (`:1551`). A database that is a link or lies outside stops the cycle before the grade.

## Questions
- **Q1.** Is there a point at which a failure, a stop or a kill leaves a mixed workspace: files of the rerun beside files of the old model, a seal that names a model other than the live one, a draw sealed twice or lost?
- **Q2.** Can a rerun start without a person's yes for exactly that request, start twice for one yes, or run outside a practice workspace?
- **Q3.** Do Steps 3 and 5 of the rerun leave out exactly the draws that item 26's next check holds back? Is there still a road on which they quietly learn from all of them?
- **Q4.** The write-back: can a grade be credited to a wrong trial, twice, or in a database that is not the workspace's own? Do the checks of B213 and B214 refuse a record that today's Step 6 really writes?
- **Q5.** With the switch off, and outside practice: is any file, command or answer different from `9691f25`?
- **Q6.** Limit 1: is it stated rightly for a synthetic practice?

## Limits
1. Steps 1, 2 and 4 of a rerun see the held-back draws; only Steps 3 and 5 leave them out. So the window and the Step 2 settings were chosen with draws on which item 26 later compares, and its floor of 75 hits at 300 numbers is easier to pass there than on draws nothing has seen. A prediction, not measured. What would settle it: the same rerun with Steps 1 and 2 on histories without these draws.
2. The real `_make_clone` on a practice workspace and the real Steps 1 to 5 have not run in a rerun; the tests use stand-in steps. The first real rerun is a practice run with the owner's own yes.
3. The rerun's model goes live without a comparison with the old one, as decided for the build: a new window has no comparable live model.
4. Every rerun searches the same seeds, from the manifest's `seed_start`. Step 4's output and Step 0's context are not copied.
5. A failed or interrupted rerun counts as no earlier rejection for the next request.
6. A program outside TFM that writes the live database between the renames and the seal, and is killed there, can leave rows that mix into the old database when the rerun is undone. By reading, no TFM program writes it in that span.
7. B213: the warning is there; your R1 Q6 test (a fresh grade file adds a missing credit) is not written. B203 stays open; no program reads these grades yet.

## Tests on exactly this package (VM101, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_practice_loop_item54` (whole, the rerun cases in it) | 96 passed |
| `test_loop_real_cycle` (whole), `test_loop_real_mode` | 168 passed, 83 passed |
| `test_retrain_histories` | 257 passed |
| `test_b161_sealed_write_back`, `test_b140_loop_staged_name`, `test_b179_no_final_before_target` | 59, 38, 13 passed |
| `test_watcher_loop_lane_a` | 40 of 40 |
| `test_practice_random_control`, `test_loop_attribution`, `test_practice_streams` | 34 passed, 1 passed, 33 of 33 gates |

The new case for the policy file (`test_rerun_with_a_damaged_policy_file_does_not_start`): red before the correction (`red.log`: the approval ends with 0, the rerun goes through; that it learns from all draws then is by reading), green after. Earlier, on the form without the lead's two changes: two planted faults of s929a and three of s927a, each caught; a practice of three draws with the switch off, the same as on `9691f25` but for ids, times and sums (s929a's `off_compare.txt`).

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `attr.log` `c55b881e0d494fbd60e49af94b60968701b5f14bded03a71c865cb13542f7873`
- `b140.log` `81a0863e6b217489ff1d682752b93e156479e62b11cfbb29b2675dda29253c25`
- `b161.log` `a75b0bf4da4245aebbe66e15b4899c2b27e7a522342c41b0b4e99ea2fc75b9f4`
- `b179.log` `dca447712052ab860d370137e08ff359bf6447182c68a398f526230214a818db`
- `control.log` `dbc0b62da36cc83c479f5591cf1716ef6966a9510059f13c03c63034203136c3`
- `green.log` `d6bc6607e58e1480af3ba3df35c307897b9ae9af074cf1e9d448ce8609ac22c3`
- `histories.log` `89121637420f746cb62c934212a5172735866f0cb13707fbb5a0b384b299c700`
- `item54.log` `e3f04414fbeb047f46832b9e5c34535529d2e8e3e70e8fdb9cf0b63bff769c98`
- `lane_a.log` `b899243b647c76f6d05bad5a1baef6a57a67cb33d135101aa0778ef8944c5272`
- `real_cycle.log` `1e7b84dbd175963ab2698bbdef3a413e5a71249aff1b69ff2df02727a75c07a5`
- `real_mode.log` `ef73d8beaf4d962b9ce6cea4e406d69eaf037016ec7a6f2094e116e09678cdb2`
- `red.log` `c2b90af2b55b38c424f629f59a5326a3fae90e31b6ce9cc2bad7502f8f4cbb44`
- `streams.log` `58e7fc7f07bd4d4cd1d1de5462ec2a92f237d9a1e06f8f7b02fe1613b7e98b2e`

This package measures no hit rate.
