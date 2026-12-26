# l185a: attack on the join of loop and approver (`package_l181a.diff`)

**Verdict: no BREAK. 2 GAP, 7 NIT. The join can go to Team Beta.**

- No draw was lost, sealed twice, graded twice or sealed with the wrong model in any run.
- `loop_trigger` did not count anywhere outside the practice workspace.
- With the switch at `person`, a practice cycle leaves the same files, commands, environments and printed lines as without the join.
- **Before the practice run (GAP 1):** some wrong settings pass the check before the first draw. The run then goes on for 300 draws and learns nothing. It does say so at every draw.
- The package's tests caught 7 of my 12 planted faults.

Base `534cc49` (checked first). Input sums: no fault. The three packages applied in the given order without a shift.

## Prior record

**Searches:** `grep -rlE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. The glob `TB_RULING_*` also covers `TB_RULING_REQUEST_*`.

| Term | Files |
|---|---|
| `loop_trigger` | 0 |
| `_watcher_retrain`, `adopt_live_model` | 0 |
| `prepare_retrains`, `install_live_model` | 0 |
| `CHILD_UNKNOWN` | 3 |
| `LAUNCH_UNRESOLVED` | 4 |
| `cooldown_graded_draws` | 4 |
| `REGIME_SHIFT_POSSIBLE`, `full_pipeline` | 4 |

I did not open these hits, except the first lines of rows B225 and B234. Read in full: `READY_l181a.md`, `READY_l178a.md`, `ATTACK_l182a.md`. Read in large part: `ROUTE_loop_approver.md`. Not opened: `READY_l177a.md`, `PAGE_l176a.md`.

| Item | Label |
|---|---|
| GAP 1, GAP 2, NIT 1 to 7 | NEW |
| A cut between "intent" and "started" of a retrain waits for a person | ALREADY RECORDED (`READY_l178a.md`, Limits; `ROUTE_loop_approver.md` §6) |
| The same cut in the loop's own Step 6 stops the run (`CHILD_UNKNOWN`) | ALREADY RECORDED (`ROUTE_loop_approver.md` §6) |
| The points of `ATTACK_l182a.md` | ALREADY RECORDED, not reported again |
| Ruling changed | none |

**Not searched:** the ruling files in `logs/`, git history, other drafts, the host, other machines, the private repository.

## Findings

Lines are those of the tree with all three packages in. "Runner" is `scripts/practice/run_practice_loop.py`; "loop" is `agents/watcher_loop.py`.

### GAP 1: the check before the first draw does not name everything that refuses every retrain

- **Where:** runner `:192-209`. It looks at the config, the Step 2 pin and the first model.
- **Run** (`probe_join.out`, lines `not_named`). In each case the run started, sealed all four draws and refused every retrain:

| What was wrong | Answer at each draw |
|---|---|
| `retrain_histories.mode` is `off` | `the check needs retrain_histories.mode=on` |
| a limit of 0 in `trigger_approval_limits` | `INVALID_LIMITS` |
| `broken_floor` missing in `retrain_swap` | `missing broken hit floor` |
| a program of Step 3 or 5 differs from the committed one | `the clone holds the committed programs and settings` |

- **How likely:** none if the settings list in `READY_l178a.md` is followed exactly. These settings are typed in by hand, though, and one slip costs the learning of the whole run.
- **Why not a BREAK:** it is loud, with one notice and one `[LOOP]` line at each draw. The predictions go on with the old model.
- **Smallest correction:** let the same look also call the functions that give these answers: `_limits` of the approver, and `_needs_check`'s settings part. Or change no program, and have the page of the practice run say: after the second draw, read `retrain.json` and stop if it says "prevented" or `INVALID_LIMITS`.

### GAP 2: after a cut, the record can say "the old model seals" when the new one does

- **Where:** loop `:2153-2155`. The words depend on whether `_adopt_live_model` took the model over in this pass. If the pass before the cut already did, it returns nothing (`:2181`).
- **Run** (`probe_real.out`): the learner was ended right after the loop's checkpoint was written, then the same command was given. It printed `retrain: the old model seals (completed)`, and `retrain.json` names no model. The seal of that cycle names the new model, which is correct.
- **How likely:** rare in 300 draws. It needs a cut, or a refused write of `retrain.json`, in the short time between the checkpoint and the seal of a retrain cycle.
- **Effect:** no wrong model. Anyone who counts accepted retrains from `retrain.json` counts one too few.
- **Smallest correction:** choose the words, and the model named in the record, from the loop's checkpoint: it names the new model when its `cycle_id` is this cycle's.

### NIT

1. **Five planted faults pass the package's tests** (2, 6, 9, 10, 11 below). Fault 6 matters most: an error in the hand-over could be swallowed without a word and no test would notice. One test with a refused write would catch it; mine is `test_a_refused_write`.
2. **A notice at nearly every draw after a refused retrain.** The loop starts Chapter 13's pause only when a model goes live (`:2200`). After a refusal Chapter 13 asks again at each draw and gets `COOLDOWN`. In my run 198 notices came in 199 draws: 4 refusals and 194 `COOLDOWN`. By the code they go to the log and `state.json` only. The four that matter are hard to find among them.
3. **The check before the first draw can stop a run that would have gone well.** It looks at the file before the first played draw, but the first retrain sees at least one draw more. A first model made with one draw too many (1,207 instead of 1,206) is stopped. With the check taken away, its first retrain was compared and accepted. This does not happen with a model made as documented.
4. **A refused write of `retrain.json` ends the run** (`:2153` stands outside the `try`), against the words in the code, "no fault of a retrain stops the predictions". The same command went on and nothing was lost.
5. **A request for Steps 1 to 6 is dropped without a word** (`:2170`): no line and no `retrain.json`. Chapter 13's own record of it stays in the cycle folder. It needs a drop in hit rate of more than half and a change in the number of survivors of more than 40 percent at the same draw. The number of survivors hardly changes here, so I expect it in no run of 300.
6. **The approver reads every old request again at each draw.** See "Three hundred draws".
7. **An approval can stand as "interrupted" although its model is live**, after a cut between the end of the retrain's Step 6 and the approver's own record (cut points 84 to 89). The cause lies in the approver, beneath the join. The model, the seals and the count towards the cap were right.

## The six points

**1. Lost, doubled or wrongly sealed draws: none found.**
- Accepted, refused, failed, not comparable, stopped and cut off: after each, the same cycle sealed with the live model (package tests, which I ran, and my probes).
- The only exception is a write refused while the loop takes the new model over. That cycle seals with the old model and says so; the next cycle seals with the new one (`probe_join.out`, `refused_write`).
- With `--seal-k 20 100 300`, all three pools of a draw name the same model, also in the cycle of an accepted retrain.

**2. When retrains start** (pauses 50 and 50, cap 3, every retrain refused after its training):

| Question | Answer |
|---|---|
| At which played draws, counted from 0? | 1, 51, 101, 151. Accepted ones in the package's test: 3, 54, 105 |
| Does a refusal before any child has started begin the pause? | No. The next draw asks again, with one notice each time |
| Does a hit of the 20-number pool set the cap back? | Yes. With a pause of 2 the cap held from draw 6 to draw 21 and opened after a hit |
| Does a hit of the other two pools? | No. In 24 draws the pools of 100 and 300 hit 2 and 9 times; every grade the approver counted was the 20-number pool's |
| Does a refused request stand in the way of the next? | No. After a fault that went away, the next draw's request was accepted |

**3. Real draws: not reachable in what I tried.** Only the practice workspace itself was accepted, directly or through a link to it. Refused with `UNVERIFIED_PROPOSAL` and without a launch:
- a copied workspace, also with its evidence rewritten
- a changed stream name, and one with `..` in it
- mode `real`, no practice block, and no marker at all
- a stream folder that is a link to another place

I called the approver's own entry, `process`. By reading, the daemon's scan and `--process-requests` both end there. In a loop without a practice request the hand-over is not called (`:2051`).

**At `person`:** I ran three draws with the join and three with the same programs before it.
- 979 files each, and the commands, environments and printed lines are equal.
- Only the three changed programs differ, and the process number inside the release record.
- Times, ids, sums and process numbers are masked.
- With a policy file that cannot be read, both stop in the same way.
- I did not run a real cycle.

**4. A stop:** I ended the learner before 84 of the 121 writes, renames and program starts of one retrain cycle, then gave the same command again.

| Result | Points |
|---|---|
| Went on; each draw sealed, graded and released once | 79 |
| Of these, later retrains wait for a person (already recorded) | 5 |
| Run stops with `CHILD_UNKNOWN` until a person acts (already recorded) | 5 |

- The stop file during the vote, Step 3, Step 5 and the retrain's Step 6: the run stops; after the file is removed the same command goes on. A retrain stopped before going live is closed and not started again.
- His No during the training: nothing goes live and the old model seals.
- One refused write at each of five places: nothing lost, and the loop's model is the live one at the end.

**5. The check before the first draw:** see GAP 1 and NIT 3.
- **Lines that are not item 26's own functions:** the three arguments it passes are written again, not taken from item 26: how `first` is computed (`:197`), `{"step2_apply": "on"}` (`:198`) and the two default paths (`:200-201`). They are the same as in `retrain_check.run` today.
- The config check asks the loop for the path, not item 26. Both read it from `prediction.json`.

**6. Three hundred draws:** 199 draws in 9 minutes, with stand-ins.

| | Draw 2 | Draw 180 | 300 (estimated) |
|---|---|---|---|
| Seconds for each draw | 1.3 | 4.0 | about 7 |
| Of these, the approver | below 0.1 | 1.8 | about 4.5 |

- 300 draws would cost about 18 minutes beside the real steps, about 8 of them in the approver. That is small against trainings of about 53 minutes each (the time given in `ATTACK_l182a.md`).
- `state.json` grows by about 2.3 KB for each draw with a request and is written whole each time: about 0.7 MB at 300.
- Memory stayed at 507 to 538 MB in one process. In the real run each learner is a process of its own.
- The estimate is a curve fitted to 199 draws. With accepted retrains there are far fewer requests.

## Planted faults: 7 of 12 caught

| # | Point | Fault | Result |
|---|---|---|---|
| 1 | 1 | the seal of the same cycle keeps the old model | caught |
| 2 | 1 | the loop's copy is not compared with what went live | **not caught** |
| 3 | 1 | any earlier going live is taken for the live model | caught |
| 4 | 2 | Chapter 13's pause is not begun | caught |
| 5 | 2 | an earlier cycle's request is taken for this one's | caught |
| 6 | 2 | an error of the hand-over is swallowed | **not caught** |
| 7 | 3 | the draws' stream is not looked at | caught |
| 8 | 3 | the hand-over asks at `person` too | caught |
| 9 | 3 | the hand-over also acts in a loop that is no practice | **not caught** |
| 10 | 4 | after a cut, the same cycle writes a second request | **not caught** |
| 11 | 4 | what a cut left is finished only when there is a new request | **not caught** |
| 12 | 4 | the first model is put in again at each start | caught |

The tests that caught them are in `plant.out`. The five others were first planted alone against a few likely tests. Then they were planted together against the join's other tests, `test_b140_loop_staged_name.py` and `test_watcher_loop_lane_a.py`, and all passed. Faults 2, 6 and 9 were not run against the kill test. Each file was put back and checked by its sum.

## What TFM can do now that it could not

| Now | Where | Test |
|---|---|---|
| In a practice run, hand Chapter 13's request to WATCHER's approver and seal the same draw with the model that is then live | loop `:2121`, `:2181` | `test_three_retrains_in_the_loop` |
| Go on with the old model after a refusal, a failure or a cut | loop `:2121` | `test_refused_retrain_goes_on_with_the_old_model`, my `probe_kill.py` |
| Seal pools of 20, 100 and 300 in one practice run | runner, `--seal-k` | `test_three_pool_sizes_in_one_run`, my `test_an_accepted_retrain_with_three_pools` |

This is shown with stand-ins for Steps 3, 5, 6, the votes and the clone maker, and it is switched off as shipped. Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## What I ran

One test process at a time, two threads, in the foreground.

| File | Result | Highest memory |
|---|---|---|
| `test_practice_loop_item54.py`, the 19 join tests chosen by name | 19 passed, in two parts (12 and 7; only the output of the 7 was kept) | 597 MB |
| `test_b140_loop_staged_name.py` | 35 passed | 98 MB |
| `test_watcher_loop_lane_a.py` (script) | 30 passed | not measured |
| my probes: `probe_join.py`, `probe_real.py`, `probe_person.py`, `probe_long.py`, `probe_kill.py` | passed; `probe_kill.py` in five parts | 588 MB |

**Fixed paths:** none of the three test files uses `/home/michael/distributed_prng_analysis`. `test_watcher_loop_lane_a.py` names other folders of the owner in two comments (`:1451`, `:1666`). The `daily3`, pointer and ledger names lie in temporary folders: `test_practice_loop_item54.py` through `tmp_path`, `test_watcher_loop_lane_a.py:50` (`WL_SELFTEST_DIR` set to my scratch), `test_b140_loop_staged_name.py:69` as given in `READY_l181a.md`, with `TMPDIR` set to my scratch.

**Not run:** a real Step 3, 5 or 6; the real clone program (it calls `git clone`, which this job may not do); the real vote program; a card; the other 46 tests of `test_practice_loop_item54.py`; `test_watcher_trigger_approval.py`, `test_retrain_histories.py` and `test_why_report_flags.py` (l182a ran them on the same three packages); a run of 300 draws.

## Limits

- **The real clone program has not run in the loop in any record I read.** By reading, a practice workspace can be its source, and the files that setup replaces are not part of the recipe.
- 37 of the 121 cut points were not tried: the odd ones from 17 to 83, and 78, 80 and 82. They lie inside item 26 and the approver; l182a reports cuts at every write of item 26.
- The cuts ended the process, not the machine. A restart of the machine between request and approval gives `STALE_BOOT` by reading; the next draw asks again.
- The long run had only refused retrains. Several accepted ones in a row are shown by the package's own test, three times.

## Clean-up

The packages are out of my worktree again; only this folder is new. `/tmp/l185a`, my only scratch folder, was removed, and so was `watcher_decisions.jsonl`, which the test runs had written into my worktree. Nothing was staged or committed. The `.out` files here are ignored by git, so copy the folder and do not rely on `git status`. `run_one.sh` is the starter that the plant scripts call as `/tmp/l185a/t.sh`.
