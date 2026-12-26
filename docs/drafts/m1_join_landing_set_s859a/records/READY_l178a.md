BUILT: yes

Base: 0d4f19c9fc0334f77e718e2360c445d1e68f9904 (main), then `package_s841a.diff`, `package_i59_land.diff`, `package_i26_land.diff`, then `package_l178a.diff`.
Proof folder: `docs/drafts/m1_loop_to_approver_l178a/`. Scratch folders: `/tmp/l178a`, `/tmp/l178a_base`, `/var/tmp/l178a_u3`, all removed at the end. Nothing was staged, committed or pushed.

# M1 items 25 and 31: the learning loop hands Chapter 13's retrain request to WATCHER's approver

## Prior record

Searched with `grep -rlniE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Files found per term:

| Term | Files |
|---|---|
| `loop_trigger` | 0 |
| `_trigger_approval\|trigger_approver` | 10 |
| `record-only\|audit_only` | 23 |
| `practice loop\|run_practice_loop` | 5 |
| `item 54` | 5 |
| `retrain_check\|retrain_swap` | 0 |
| `seal-k\|seal_k` | 7 |
| `cooldown_graded_draws` | 4 |

| Point | Status |
|---|---|
| WATCHER may approve a retrain; the switch ships at `person` | ALREADY RECORDED: row B225, Gemini X-M1-ITEM25 and X-M1-ITEM25B |
| The test lottery in the learning loop | ALREADY RECORDED: row B234, Gemini X-M1-ITEM54 |
| The loop hands the request to the approver | NEW; it CHANGES the record-only rule of 2026-11-30, by the owner's words of 2026-12-25, 1:21 PM |
| `loop_trigger`: no language-model check in practice | NEW, by the owner's words of 2026-12-25, 1:44 PM |
| Three pool sizes in one practice run | NEW in the practice runner; the loop had `--seal-k` already |

Not searched: the full text of `docs/drafts/`, chat history, `docs/TODO.md`. I opened no file of the 23 "record-only" hits one by one.

## What TFM can now do

In a practice run on made-up draws, with `trigger_approver.retrain` set to `watcher` in that run's own workspace, TFM retrains itself without a person. Chapter 13 asks. WATCHER's existing approver decides, trains in a clone and lets item 26 judge the result. The same cycle then seals with the new model, or with the old one if the new one was refused.

There is no second approver, queue, retrain or switch. With the switch at `person`, nothing changes.

**Nothing here measures hit rate.** The trainings in the tests are stand-ins. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

| Point | Where | Test (all in `tests/test_practice_loop_item54.py`) |
|---|---|---|
| 1. `loop_trigger` counts only in a practice workspace and for its own stream | `agents/watcher_trigger_approval.py:708`, `agents/watcher_loop.py:396` | `test_loop_trigger_counts_in_a_practice_workspace_only`, `test_three_refused_retrains_reach_the_cap` |
| 2. At `person` a cycle is what it is today | `agents/watcher_loop.py:2052`, `:2121`; runner `:174` | `test_at_person_the_cycle_is_as_before` |
| 3. Accepted: the same cycle's seal names the new model. Refused, failed or in the pause: the old model seals and the run goes on | `agents/watcher_loop.py:2121`, `:2181` | `test_two_retrains_in_the_loop`, `test_refused_retrain_goes_on_with_the_old_model` |
| 4. No step on a rig | `_watcher_retrain` fixes WATCHER's set to this machine | `test_two_retrains_in_the_loop` (set, command and environment of every step) |
| 5. First model in its place; a missing input is named before the first draw | `scripts/practice/run_practice_loop.py:160`, `:174` | `test_missing_retrain_input_is_named_before_the_first_draw` |
| 6. Pools of 20, 100 and 300 | `--seal-k` (the supplied `seal_k_lines.diff`) | `test_three_pool_sizes_in_one_run` |
| 7. The old rule's text names the amendment | `agents/watcher_loop.py:15`, `:1269` | by reading |
| 8. A kill in the middle | reuses the approver's own recovery | `test_kill_in_a_retrain_and_the_same_command` |
| 9. Three draws, a retrain, 50 draws, a second retrain, three draws | all of the above | `test_two_retrains_in_the_loop` |

### Changed against the brief: when the first model is installed

The brief says set-up installs the first model. I built that first, and it broke point 2: Chapter 13 then counted 60 survivor rows at `person`, where today it counts 0. The runner now installs the model at the start of `run`, before the first draw, and only when the switch is at `watcher`. Set-up itself only keeps one more private file: the Step 3 binding, if there is one.

So **the switch must be set before the first draw**. If it is set later, the first model is not in place and item 26 refuses every retrain; the predictions go on.

### At `person`: compared in two ways

- The test runs three draws with the hand-over and three without. Files, ledger, commands and environments are equal.
- I also ran the old source of all three program files once and compared it with mine: 979 files each, the same names, the same three commands and environments. The only files that differ are the three changed programs and the release record. The latter differs only in the process number inside its run id.

Times, ids, checksums and process numbers are masked in both comparisons.

### Four kills, by run

The same command was started again after each. No draw was graded or sealed twice, and the live model was whole.

| Killed | Next start |
|---|---|
| In the check | goes on with the old model; the retrain is closed and not started again |
| In a training | the same |
| While going live | goes on; the approver finishes it and the new model seals |
| Before the loop's checkpoint (and, a fifth case, just after it) | goes on; the new model seals |

### Planted faults

Seven were planted, each was caught, and the files were restored and checked by checksum.

| Point | Fault | Caught by |
|---|---|---|
| 1 | `loop_trigger` counts everywhere | `test_loop_trigger…` |
| 1 | `loop_trigger` refused in practice too | `test_loop_trigger…` |
| 2 | first model installed at `person` | `test_at_person…` |
| 2 | hand-over at `person` | `test_at_person…` |
| 3 | the new model goes live, the seal stays old | `test_two_retrains…` |
| 3 | a refused retrain stops the loop | `test_refused_retrain…` |
| 4 | the set is not fixed to this machine | `test_two_retrains…` |

The two-retrain faults ran with a pause of 6 draws to save time; the delivered test uses 50.

### Program lines: 132

`watcher_loop.py` 86, `run_practice_loop.py` 42, `watcher_trigger_approval.py` 4. About 7 are the supplied `--seal-k` lines, so about 125 are mine, slightly over "about 120". The largest pieces are the hand-over and its request (about 50) and taking over the live model (about 22).

**Number of trainings:** no program line depends on it. Two test lines do: `FULL_RETRAIN` lists two pairs of Steps 3 and 5 and must become one pair when the one-training version lands. The cap test counts one Step 5 for each refused retrain.

## The practice run's file

The four packages must be **committed** on the checkout that the clone is made from. The settings below are from `PAGE_l176a.md`, except those marked "this package".

1. Draws: start 2021-06-01, `--holdout 300`. `"n_days": 903` gives 1,506 draws before the first played one; `1295` gives 2,290, which that page recommends. The owner chooses.
2. First Step 5: `python3 meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json --lottery-data train_history.json --compare-models --trials 20 --k-folds 20 --model-type catboost --output-dir models/reinforcement --enable-diagnostics --diagnostics-level full --step2-apply on --step2-config optimal_scorer_config.json --enable-vmap --apply-compare-k-folds`
3. `setup` with `--holdout 300` and `--survivors`. The pin `optimal_scorer_config.pin.json` and Step 3's `survivors_with_scores.step2_binding.json` must lie beside the `--scored` file (binding: this package).
4. After `setup` and **before the first `run`**, in the workspace:
   - `reinforcement_engine_config.json`: `{"prediction": {"pool_size": 300}}`
   - `watcher_policies.json`: `acceptance_rules.cooldown_runs` 50, `trigger_approval_limits.cooldown_graded_draws` 50, `trigger_approval_limits.max_streak` 3, `retrain_histories.mode` `on`, `trigger_approver.retrain` `watcher`
5. `python3 scripts/practice/run_practice_loop.py run --workspace … --private … --primary-k 20 --seal-k 20 100 300`, **without** `--loop-replay-approval-fixture` (this package).
6. If it stops: the same command again, with the same `--seal-k`.

If the config, the recipe or the pin is missing, `run` ends before the first draw with "WATCHER approves the retrains of this practice, and they need: …" and names it. The result of each request is in `loop_runs/<cycle>/retrain.json` and in one `[LOOP] … retrain:` line.

## What was run

One file at a time, two threads. The highest memory use was 610 MB. The base commit and the input checksums were checked first.

| File | Result |
|---|---|
| `tests/test_practice_loop_item54.py` | 61 passed |
| `tests/test_b140_loop_staged_name.py` | 35 passed, after its list of message places got the new line and three caught errors |
| `tests/test_watcher_loop_lane_a.py` | 30 passed |
| `tests/test_why_report_flags.py` | 32 passed, not changed by me |
| `tests/test_watcher_trigger_approval.py` | 244 passed |
| `tests/test_retrain_histories.py` | 211 passed |
| `tests/test_watcher_dispatch_nollm_notify.py` | 35 passed |
| `tests/test_walk_forward_gate_loop_hook.py` | 17 passed with its scratch in `/var/tmp`. A first run in `/tmp` failed 10 because the gate refuses `/tmp` |

- **Paths:** no named file holds `/home/michael/distributed_prng_analysis`. Their `daily3` names lie in temporary folders. `test_watcher_loop_lane_a.py:50` writes inside the repository by default, so I set `WL_SELFTEST_DIR` to scratch.
- **Package:** it applies on the base above and gives the same bytes as this worktree. Item 16's `package_l171a.diff` and then `package_l174a.diff` still apply on `agents/watcher_loop.py` after it and compile; their tests were not run on top of it.

**Not run:** a real training, a real Step 3, 5 or 6, a card, a rig, real data, or a run of 300 draws.

## Limits

- A kill between the approver's "intent" and "started" lines: later retrains wait for a person. The seals go on. This is from the route page, not shown by a run here.
- A training that outlives a killed loop may hold the card until it ends. An extra Step 6 that outlives it holds the next start.
- Each accepted retrain runs one extra Step 6 that is not sealed (item 26's own look).
- A failure in Step 3 alone does not count towards the cap of three.
- A recipe that is there but different is not named at the start. Item 26 refuses each retrain and the predictions go on.
- With WATCHER as approver, Chapter 13 counts the first model's survivor rows, so its diagnostics text differs from a run at `person`.
- `chapter_13_triggers.py` still says "nothing acts on it (owner Q12, 2026-11-30)". That file was outside this job.
- The three-pool test uses a stand-in for Step 6. The bytes of the real Step 6 were shown by l176a.

## What forbids "on", and which run turns it on

- The switch lands at `person`, and no program file sets it to `watcher`.
- The second practice run turns it on in its own workspace only. The owner's words of 1:21 PM ask for a separate authorization of that 300-draw run; the words of 1:44 PM permit it for synthetic practice.
- For real draws `loop_trigger` is refused. That needs a separate owner authorization and item 16's additions.
