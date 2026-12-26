# l182a: attack on item 26 as corrected (`package_l177a.diff`)

**Verdict: no BREAK. 3 GAP, 3 NIT. Item 26 can land, with its switches as shipped (`person`, `off`).**

- I could not make a wrong model go live, or make a seal name another model than the one that voted.
- Six retrains in a row were all compared where they should be, by the functions and in the real loop.
- **Before the practice run, one thing must change (GAP 1).** The documented command for the first model leaves out `--binding-run-id`. Every retrain is then refused and nothing is learned. The refusal is loud: one notice for each request.
- The join (`package_l178a.diff`) does not run on this item 26 yet. It stops before the first draw.

Base `534cc49` (checked first). Input sums: no fault. The three packages applied in the given order without a shift.

## Prior record

**Searches:** `grep -rlE` for `retrain_check|retrain_swap`, `step5_identity|binding-run-id`, `floor alone|first deployment`, `held-back`, `live_seen`, over
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md` (no hit), `docs/TODO_CONSOLIDATED.md` and `docs/exchange`.
The glob `docs/TB_RULING_*` also covers `TB_RULING_REQUEST_*`.

| Found | Read |
|---|---|
| `docs/TODO_CONSOLIDATED.md:479` (row B142, names `step5_identity`) | first part of the row |
| `docs/exchange`: 5 files for `step5_identity`, 5 for `held-back` | names only, not opened |
| `READY_l177a.md`, `READY_l178a.md`, `PAGE_l176a.md` | in full |

| Item | Label |
|---|---|
| GAP 1, 2, 3; NIT 1, 2 | NEW |
| NIT 3 (pools can hold repeats) | the repeats ALREADY RECORDED (`PAGE_l176a.md`, point 1); what it means for the floor NEW |
| A kill between "intent" and "started" waits for a person | ALREADY RECORDED (`READY_l178a.md`, Limits) |
| The switch does not know practice from real | ALREADY RECORDED (`READY_l177a.md`, Real draws) |
| Ruling changed | none |

**Not searched:** the ruling files in `logs/`, git history, other drafts, `ROUTE_loop_approver.md` (not opened), the host, other machines, the private repository.

## Findings

### GAP 1: a first model made by the documented command can never be compared

- **Where:** `agents/retrain_swap.py:154` requires `step5_identity` in the live model's record. It is reached for the live model from `agents/retrain_check.py:569`.
- **Cause:** Step 5 writes that field only when it gets `--binding-run-id` (`meta_prediction_optimizer_anti_overfit.py`, `_w3_req`; default none). The command in `READY_l178a.md` (point 2) and `PAGE_l176a.md` does not give it. WATCHER's own Step 5 does (`agents/watcher_agent.py`, `_w3_run`).
- **Run** (`probe_1.out`, Step 5's real writer with a stand-in tree): `No comparison at 100 numbers was possible: BUNDLE_INVALID: KeyError: 'step5_identity'. Nothing was trained; the live model stays.` With the option, the field is written.
- **How likely:** certain with that command. No child process has started, so no pause begins and the next graded draw asks again. No model is replaced in the 300 draws.
- **Why not a BREAK:** the live model stays and he is told each time.
- **Smallest correction:** add `--binding-run-id practice_first` to the first Step 5 command. No program line changes. The recipe ignores this option (`RUN_ONLY`, `retrain_swap.py`).

### GAP 2: with 2,290 draws, the first retrain trains on exactly the first model's draws

- **Where:** `held_back` (`retrain_check.py`) must leave out 301 rows at played draw 1, so the new model gets draws 1 to 1,990. The first model has the same 1,990, with the same split.
- **Run:** `probe_1.out`: "live 1990 new 1990", and both history files are byte for byte the same. With 1,506 draws it also gets the same 1,206 draws, but split one draw differently.
- **How likely:** certain at played draw 1. By the times in `READY_l177a.md` it costs about 53 minutes, one of the three retrains allowed without a hit, and the pause of 50. The learning it can add is at most what chance in the training gives.
- **Smallest correction:** none in item 26. Either accept it knowingly, or set the loop's existing cooldown record before the first draw so that Chapter 13 first asks later. `test_two_retrains_in_the_loop` already sets that record.

### GAP 3: a missing record beside a model counts as "no live model"

- **Where:** `has_live_model` (`retrain_check.py:397`) looks only at the record. This is the one state I found that falls between the four cases.
- **Run** (`test_record_gone_but_model_there`): model and rows in place, record removed, live votes set to 150. The new model went live on the floor alone with 75 of 300. The record says "no live model to compare with", which is not true.
- **How likely:** close to zero in the practice run, because nothing there runs Step 5 in the live folder. Outside it, a Step 5 by hand that is cut off can leave this state, because it clears the record before each family.
- **Smallest correction:** when the record is missing but a `best_model.*` file is there, treat it as case (c), "cannot be compared".

### NIT

1. **Two planted faults pass the package's tests** (4 and 12 below). Fault 4 matters: at 2,290 draws the first retrain sits exactly on that edge. Correction: one test with `end == first`, and one line that checks `--allow-gpu` in the live network's command too.
2. **`_promote` (`:158`) does not check the `.promote` copy again right before the rename.** It was checked moments earlier in `_copy_beside`. By reading only. Step 6 would refuse a changed file by its sum.
3. **The check's "300-number pool" is not the sealed one.** The check counts the first 300 different numbers. The sealed pool can hold repeats (`PAGE_l176a.md` counted 254 different of 300). At k/1000 that is about 90 of 300 draws in the check and about 76 in the seals. The comparison is equal for both models; only the words can mislead when 75 is set beside the sealed hits.

## The seven points

**1. Wrong model or wrong seal: none found.**
- In the real loop, six requests got: accepted, broken, worse, accepted, accepted, accepted. After each, the seal changed exactly when the check said "not refused", and it named the model that went live (`probe_loop.out`).
- A file changed between vote and going live is refused, for each of the four files (package test; planted fault 1).

**2. Six retrains: all compared.**

| Played draw | Start 2,290: live / new made with | Answer |
|---|---|---|
| 1 | 1,990 / 1,990 | accepted |
| 52 | 1,990 / 2,042 | broken |
| 103 | 1,990 / 2,092 | worse |
| 154 | 1,990 / 2,144 | accepted |
| 205 | live model voted, then the training failed (planned) | live model stays |
| 256 | 2,144 / 2,246 | accepted |

- Start 1,506 gave the same answers. This used the real approver, a pause of 50 and a cap of 3.
- The run in the real loop used 40 draws with a pause of 6 and a cap of 9.

**3. The four cases:** complete except GAP 3. A damaged record, one seen draw and a failed live vote each stay case (c) (faults 7 to 9 caught).

**4. The comparison:**
- Both models get the same command, draws, histories and tie rule. The edges 74/75 and 10/11 hold through the whole way (package test; `:1470`).
- A neural net and a tree can be compared, because only the order of the votes is used. This is by reading; the package tries the real vote program with a network only.

**5. Real draws:** at `person` the check does not act (`watcher_dispatch.py`, `_trigger_approval` returns first), except to finish an approval or a going live that is already kept. The person's way changed in one place: it waits while another retrain is going live. By reading, plus the package's tests.

**6. A stop:** I ended the retrain before and after every write, 260 points in all, then looked again twice.
- The live folder was always whole: the old model or the judged one. No copies were left.
- At 13 of the 260 points, around the gap between "intent" and "started", the approval waits for a person. At 10 of those the clone also stays.
- His No during a training and a refused write are covered by the package's tests, which passed.

**7. What stays behind after six retrains:**
- No clone, no copies beside the live files. The loop run left 163 KB in the approval store and one model copy for each accepted retrain.
- Real sizes will be larger. By reading, `training-<id>` also keeps each family's staged model file under `diagnostics_outputs/<run>/cmp-<family>/`. `READY_l177a.md` says the losing models go with the clone.

## Planted faults: 10 of 12 caught

| # | Point | Fault | Result |
|---|---|---|---|
| 1 | 1 | sums taken again after the vote | caught |
| 2 | 1 | another live model made during the training is overwritten | caught |
| 3 | 1 | the record goes live first | caught |
| 4 | 2 | a live model that ends exactly at the first held-back draw is refused | **not caught** |
| 5 | 2 | today's split in place of the live model's own | caught |
| 6 | 2 | 301 rows are never left out | caught |
| 7 | 3 | a damaged record counts as no live model | caught |
| 8 | 3 | one seen draw is let through | caught |
| 9 | 3 | a failed live vote counts as no live model | caught |
| 10 | 4 | the two models change places in the count | caught |
| 11 | 4 | the "worse" rule reads the 300-number pool | caught |
| 12 | 4 | a live neural net votes without the card | **not caught** |

The tests that caught them are named in `plant.out`. I ran each fault against `test_retrain_swap.py` and the item 26 part of `test_retrain_histories.py`. Each file was put back and checked by its sum.

## What TFM can do now that it could not

| Now | Where | Test |
|---|---|---|
| Compare a new model with the live one on the same 300 draws and refuse a worse one | `retrain_check.py`, `run` | `test_live_model_that_has_not_seen_them_is_compared` |
| Put live exactly the files that were judged | `retrain_check.py`, `_finish` | `test_the_judged_bytes_go_live` |
| Go on from an accepted model to the next comparison, six times | `retrain_check.py:408` | my `test_six_retrains`, `test_six_in_the_loop` |

This works in tests with stand-in trainings and is switched off as shipped. Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## What I ran

One test process at a time, two threads. All three packages were applied for every run; I did not test item 26 without the join beneath.

| File | Result | Highest memory |
|---|---|---|
| `test_retrain_histories.py` | 228 passed | 596 MB |
| `test_retrain_swap.py` (cupy kept out) | 64 passed | 523 MB |
| `test_watcher_trigger_approval.py` | 248 passed | 81 MB |
| `test_why_report_flags.py` | 32 passed | 101 MB |
| `test_watcher_safety_repairs.py` (script) | 21 of 21 | not measured |
| `test_practice_loop_item54.py`, one test | failed: the join, see below | not measured |
| my probes (`probe_l182a.py`, `probe_loop_l182a.py`) | 7 passed | not measured |

**Fixed paths:** none of the test files run names `/home/michael/distributed_prng_analysis`. Their `daily3`, pointer and ledger names lie under pytest's folder (`test_retrain_histories.py:49`, `:1239`; `test_practice_loop_item54.py` through `tmp_path`). `test_watcher_loop_lane_a.py`, which the last one imports, names other folders of the owner in two comments only (`:1451`, `:1666`).

**Not run:** a real Step 3, 5 or 6; the real clone program; a tree model or a card in the real vote program; the rest of `test_practice_loop_item54.py`; `test_attack_s467a_b143_b144.py`; `test_switch_check.py`; a run of 300 draws.

## Limits

- Votes, trainings and the clone maker were stand-ins, so whether a real training repeats itself exactly (GAP 2) is not known.
- In `test_six_in_the_loop` I completed the join's test records and supplied the missing name `_live_recipe`. It shows item 26 in the loop, not that the join is ready.
- The kill runs ended the process that makes the retrain, not the machine.

## Seen in the join (not judged here)

1. `scripts/practice/run_practice_loop.py:186` calls `retrain_check._live_recipe`, which item 26 no longer has. With the switch at `watcher`, `run` stops with an `AttributeError` before the first draw (`join_asis.out`).
2. Its look at missing inputs before the first draw does not cover `step5_identity`, so GAP 1 would show only at the first request.
3. Its test records have no `step5_identity` and no draw windows, so every retrain in its tests would be refused as "cannot be compared". `FULL_RETRAIN` still lists two trainings (known).

## Clean-up

The packages are out of my worktree again; only this folder is new. `/tmp/l182a`, my only scratch folder, was removed. Nothing was staged or committed.
