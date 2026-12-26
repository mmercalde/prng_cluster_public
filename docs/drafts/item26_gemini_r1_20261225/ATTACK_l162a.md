## Prior record

Searches, in this worktree at `63c72d7`: `git grep -lniE` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING*` (this covers the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange` for: `counted test|commitments|independent schedule|governing commitment`; `seal-from needs|needs --history`; `holdout_quality`; `retrain_recipe`. Also `item 26\b` and `step2_apply` in the to-do list, and `--seal-from` in `docs agents scripts tests`. For the hits I read file names or single lines, not the documents around them.
Read whole: the package diff, READY_l160a, READY_l158a, WAY_item26, POINTS. Of the three older attacks (l109a, l114a, l123a) I read the lines that hold their findings and fault tables.

| Item | Status |
|---|---|
| BREAK 1 to 4, GAP 1 to 5, NIT 1 to 4 | NEW: in none of the READYs, attacks or searches above |
| The harness needs `--history` with `--seal-from` | ALREADY RECORDED as the harness's own rule (`scripts/diagnostics/e2e_vote_harness.py:1058`, `:1180`; `e2e_walk_forward.py:2737` passes both). That this package breaks it is new |
| An ordinary run with `step2_apply` off has another recipe | ALREADY RECORDED (READY_l158a, limit 2) |
| Findings of l109a, l114a, l123a | ALREADY RECORDED; their state is in section 1 |
| Ruling changed | none by this report |

Not searched: `logs/` with the ruling files, other `docs/drafts/` folders beyond file names, git history, other machines, the private repository.

# l162a: attack on M1 item 26 with item 59

Base `63c72d7`, checked first. `sha256sum -c --quiet SHA256SUMS_lead`: no fault. Nothing here measures hit rate.

**BREAK 4, GAP 5, NIT 4. Not ready for Gemini.**

- **As built, no retrain can go live.** The real vote harness refuses the command this package gives it, after a full training (BREAK 1). The package's tests use a stand-in harness that does not check this.
- **The live folder can end up half new, with the old model's bytes gone,** while the owner reads "the live model stays" (BREAK 2). Step 6 refuses such a folder, so it predicts nothing.
- **An older model can replace a newer one** after a cut-off promotion (BREAK 3).
- The 300 draws are really held back, and both numbers have the right edges.

## Findings

**BREAK 1. The real vote harness refuses every check.** `agents/retrain_check.py:244` passes `--seal-from` and no `--history`. The harness stops with exit 2: "--seal-from needs --history covering exactly [0, seal)" (`scripts/diagnostics/e2e_vote_harness.py:1180`).
- Run: the package's own `_orderings` with the real harness, a made-up model, rows and draws, on the CPU (`logs/p1_harness.log`). Control: the same command with `--history train_history.json holdout_history.json` ends with 0 and gives 20 of 20 draws with 300 numbers each. So the missing argument is the only cause in that run.
- Effect: one Step 3 and Step 5 are spent, the retrain is refused, and the refusal counts toward the cap (streak 1 per refusal, `logs/p2_live.log`). By reading, three of them give `CAP_REACHED` (`agents/watcher_trigger_approval.py:755`).
- READY_l158a says the harness was never run and only its argument names were compared. That is how this passed.

**BREAK 2. A full disk or a damaged clone leaves a half-new live folder, and the message says the opposite.** `_promote` (`retrain_check.py:95-110`) checks and replaces one file at a time. The message comes from `agents/watcher_dispatch.py:542`.

| Fault while going live (`logs/p2_live.log`) | Live folder (model, binding, rows, record) | What he is told |
|---|---|---|
| Disk full at file 2, 3 or 4 | new and old mixed; Step 6 refuses | "No space left on device; the live model stays" |
| Rows or record in the clone damaged after the check | mixed, still so three looks later; **the old model's bytes are nowhere below the live folder** | "... is not the file that was checked; the live model stays" |
| Disk full at the line `PROMOTED` | all new | "the live model stays" |
| Disk full at file 1, space again later | all old, then all new | the record keeps `failed`, "the live model stays" |

A second notice, `RETRAIN_PROMOTION_UNFINISHED`, comes at the next look and is right. With space again the promotion finishes. With a damaged clone nothing in the package can repair it.

**BREAK 3. A cut-off promotion overwrites a newer live model.** `recover` (`retrain_check.py:137`) finishes any open `PROMOTING` line without looking at what is live now. Run: kill at `PROMOTING` or after the first copy, then an ordinary Step 3 and 5 make a newer whole model, then WATCHER looks. The older model goes live, with no notice (`logs/p2_live.log`, "newer model"). It needs a run by hand between the kill and WATCHER's next look.

**BREAK 4. The recipe can say "same" when the training target has changed.** `PROGRAMS` (`agents/retrain_swap.py:41`) leaves out `holdout_quality.py`, which computes the value the model is trained on (`full_scoring_worker.py:65`, `:459`). Run: that file changed, recipe equal (`logs/p3_recipe.log`). The record then says "difference 0 by construction" although it is not, so the owner's rule of 10 fewer hits is passed over. It needs a landing that changes that file and no listed one. Other files that Steps 3 and 5 load and the list leaves out: `logs/p5_recipe_closure.log`; the ones closest to the training are `subprocess_trial_coordinator.py` and `scripts_coordinator.py`.

| Class | Finding |
|---|---|
| GAP 1 | 18 of 33 planted faults are not caught (section 12). Among them: the twin trained **with** the held-back draws, the final model trained **without** them, the record going live first, the copy not compared with its sum |
| GAP 2 | A rejection of the same draw written while a training runs is not asked again; the model goes live (`agents/watcher_trigger_approval.py:786`, `retrain_check.py:410`; `logs/p4_no.log`). His switch to `person` and his stop file do hold. With the switch at `watcher`, `--reject` is refused, so he has those two ways. Not stated |
| GAP 3 | Off is not fully off: Step 5 always writes `retrain_recipe` into the model's record (`meta_prediction_optimizer_anti_overfit.py:5185-5187`), or prints a line if it cannot. Needed for the design, but no READY says that it happens with the switches off |
| GAP 4 | If a training in the clone fails, he is told only "a training in the clone failed" (`retrain_check.py:343`). By reading, the reason goes to WATCHER's own log, and the clone is removed |
| GAP 5 | His No without a draw is dated in UTC. A No on December 24, 5 PM in California also stops both draws of December 25 (`agents/watcher_trigger_approval.py:286`; `logs/p4_no.log`). The code comment says UTC runs ahead, not that the next day's draws are lost |
| NIT 1 | Wrong limits in the policy file are found only after a training: `k_worse` missing or above `k_broken`, `loss_margin` as text (`logs/p4_no.log`) |
| NIT 2 | With `k_worse` missing the reason he reads is only `'k_worse'` (`agents/watcher_dispatch.py:546` fails inside its own message) |
| NIT 3 | The Step 6 after a kill is marked as begun before it starts, so a second kill there leaves the new model live without a prediction (by reading, `_step6_after_kill`) |
| NIT 4 | By reading: while WATCHER stands in the clone, `watcher_decisions.jsonl` is a relative path (`watcher_agent.py:468`). With the LLM off, Step 3 and 5 decisions go there and are removed with the clone |

## 1. The older findings

**The probes of l109a, l114a and l123a are not in the inputs; only their reports are.** I could not run them again. The table rests on the package's tests that I ran and on my own probes.

| Finding | Now | Shown by |
|---|---|---|
| l109a BREAK 1, his No loses against a later grade time | fixed for the No; his approval can still lose (READY_l158a, limit 7) | `test_rejection_survives_regraded_draw`; `:288` by reading |
| l109a GAP 1, one old No stops every later draw | changed: stops draws up to its own date | `test_rejection_without_a_draw_does_not_stop_a_later_draw` |
| l109a GAP 2, damaged slot gives no notice | fixed | `test_damaged_person_slot_noticed_once` |
| l109a GAP 3, a No also stops draws it was not about | changed, not gone: GAP 5 here | `logs/p4_no.log` |
| l109a GAP 4, a No is lost when the stream changes | fixed | `test_rejection_survives_regraded_draw[changed-stream]` |
| l109a GAP 5, l114a GAP 6, l123a GAP 8, their planted faults | not run again | section 12 has my own |
| l109a NIT 1, NIT 2 | not checked | |
| l114a BREAK 1, a reserved version blocks | fixed: refused once | `logs/p4_no.log`, reservation |
| l114a BREAK 2, a refusal before training starts the waiting time | fixed, but the fault is not caught on the new route (f32) | `test_refusal_uses_no_cooldown` |
| l114a BREAK 3, a stop during the build uses up the request | fixed | `test_halt_during_history_build` |
| l114a GAP 1, two versions in one request | not fixed | reading |
| l114a GAP 2, release never asked | not fixed | reading |
| l114a GAP 3, approved after the switch went off | not fixed | reading, `run_pending` |
| l114a GAP 4, kill during the build | fixed | `test_recover_after_kill_at_first_step_boundary` |
| l114a GAP 5, one file started twice | not fixed | reading |
| l114a GAP 7, settings list | fixed in READY | reading |
| l114a NIT 1, l123a GAP 2, folders left | fixed | `test_repeated_preflight_refusal_does_not_build_histories` |
| l114a NIT 2, field name `retrain_grade` | not fixed | reading |
| l123a BREAK 1, a second reason is not told | gone with a live model: one reason closes the request | `test_no_comparison_possible_keeps_live` |
| l123a GAP 1, safety script red | fixed, 21 of 21 | `logs/suite_pkg_safety.log` |
| l123a GAP 3, he is not told what to do | mostly fixed: refusals before training carry an action, later ones do not | `logs/p4_no.log` |
| l123a GAP 4, unlisted error retried without a word | fixed | `test_unlisted_preflight_error_holds_without_silent_retry` |
| l123a GAP 5, a kept approval is used up | changed: a new request for that draw may run | `test_new_binding_can_run_for_same_draw_after_permanent_refusal` |
| l123a GAP 6, `--approve` does not ask for the loop-back window | not fixed | `test_bound_dispatch_leaves_loopback_to_pipeline` |
| l123a GAP 7, one message for each request | same, stated | READY, limit 2 |
| l123a GAP 9, kill between note and first journal line | not checked | |
| l123a NIT 1, NIT 2 | not checked | |

## 2. Can a wrong model go live, or half of one? Yes

BREAK 2 (half) and BREAK 3 (older over newer). What held (`logs/p2_live.log`, and the package's own kill test in 12 places, passed here):

| Case | Result |
|---|---|
| Kill with a half-written copy, second start | whole new model, no leftover file |
| Two starts at once | one retrain, two trainings, whole |
| Stop file while going live | whole new model; Step 6 waits until the stop is lifted |
| Clone's model damaged | whole old model |

Step 6 refuses a mix: `test_step6_loads_cpu_fixture[model]` and `[scored]` use its real readers and passed. I did not start Step 6 itself.

## 3. Are the 300 draws held back? Yes

- **By run** (`logs/p8_held.log`): with 1,511 made-up draws, Steps 3 and 5 of the twin got exactly the first 1,210. The last training got all 1,511.
- **Last day:** midday and evening: 300 left out. One of the two missing: 301 left out. A midday missing earlier: 301. Always 300 judged, none of them in the training part.
- **Edges:** 74 "broken", 75 passes; 11 fewer "worse", 10 fewer passes.
- **Fewer numbers than needed:** the check needs 300 with a vote, not 100; 299 gives "not decided" and the live model stays (the package's test).
- **Ranking:** from the full vote (`--emit-value-ordering full_vote`), read in the control run of BREAK 1.
- **The second number can never refuse as built.** Only an equal recipe gets that far, and then the difference is 0 by construction. The owner's "11 fewer" is live code that no real case reaches. READY says "difference 0 by construction", not this.

## 4. The owner's word of 8:07 PM: kept

I tried ten causes (`logs/p4_no.log`): reservation, damaged snapshot, survivors file gone, dataset too short, clone folder in the way, memory error, record as a dead link, and three wrong limits. The live model stayed each time, with one refusal notice per request, and the same request started nothing at a second look. "Nothing was trained" held for seven; the three wrong limits cost one training each (NIT 1). Without a live model the request goes to his slot.

| Choice in READY | Against his word? | Stops learning without a word? |
|---|---|---|
| 1. Any other reason ends the request | no | no, he is told; a passing cause costs one request |
| 2. Missing limits or histories off end the request | no | no, he is told |
| 3. A failure after a training has started | no while going live has not begun; after that the words are false (BREAK 2) | no |

## 5. The recipe

Commands built by the real `run_step`, recipe by Step 5's real `main()`, stopped before the fit, with item 54 applied (`logs/p3_recipe.log`):

| Run | Recipe |
|---|---|
| Ordinary pipeline run as shipped | differs from the retrain |
| Ordinary run with `step2_apply` on | **equal** |
| Approved retrain, twice | equal, and what WATCHER expects |
| Ordinary run, a retry changed `trials` or `model_type` | differs (READY says so for the model family) |
| Step 5 by hand with only a few options | differs |
| Another folder, other file modes and times | equal |
| One comment added in a listed program, or a stray `.py` in `models/wrappers` | differs, without need |

The one difference between an ordinary run and a retrain is `step2_apply`. It counts twice, once for Step 3 and once for Step 5. No other was found. By hand, from the pipeline and from a retrain, Step 5 writes the recipe.

## 6. Requests

The approval suite passed (244): rejection with and without a draw, regrade, cap, cooldown, shared claim. My runs found no request that ran twice. His No before the start is kept; during a training see GAP 2.

## 7 and 10. Off is off: not fully

- **Same:** 14 scenes on both trees, each with its own shipped policy file: `--approve` (good, failing, empty, other steps, damaged, already rejected), `--dispatch-learning-loop` (four forms), `--process-requests` (two), and Chapter 13's own approve and reject. Messages, files, exit codes and calls are identical after dates and sums are masked (`logs/p6_off.diff` is empty). All ran with `--no-llm` and stand-in pipelines.
- **Not the same:** Step 5's record (GAP 3), and by reading the evidence fields and `stream_id` of a Chapter 13 request that is bound to a graded draw (`agents/watcher_trigger_approval.py:90`).

## 8. The changed tests

| Change | Weaker? |
|---|---|
| Made-up draws dated 1999 instead of 2030 | A little: an old No before the draw's date is now covered by one new test only. Two cases (`old`, `other-stream`) and two more (`next-draw`, `hundred`) now expect a refusal; that follows the new rule |
| `step2_apply` off no longer refused | No; the rule changed. The file is new on this base, so I took this from READY |
| Stop checks 7 to 8 | No; the count is still exact. On this base it goes from 4 to 8 |
| `approved_at_draw` is empty after a policy change | Not weaker, another rule: a policy edit no longer starts the waiting time |

## 9 and 12. Planted faults: 33, caught 15, not caught 18

Each was planted alone and run against one test file of the package: `test_retrain_histories.py` for the check and the dispatcher, `test_retrain_swap.py` for the numbers and the recipe, `test_watcher_trigger_approval.py` for his No. A fault marked "not caught" may be caught by another file.

| Fault | Result |
|---|---|
| f01 harness gets no --seal-from | caught by `test_checked_retrain_goes_live_by_itself` |
| f02 harness votes with the wrong record sum | **not caught** |
| f03 twin trained WITH the held-back draws | **not caught** |
| f04 final model trained WITHOUT the held-back draws | **not caught** |
| f05 record goes live first | **not caught** |
| f06 staged copy not compared with its sum | **not caught** |
| f07 recipe of the live model not compared | caught by `test_no_comparison_possible_keeps_live[not-kept-the live model's recipe is not kept]` |
| f08 recipe in the clone not compared | caught by `test_uncommitted_live_program_starts_no_training` |
| f09 trained recipe in the record not compared | **not caught** |
| f10 histories in the record not compared | **not caught** |
| f11 stop before going live not asked | **not caught** |
| f12 stop before Step 6 not asked | **not caught** |
| f13 recovery removes the clone while a child runs | **not caught** |
| f14 recovery's Step 6 ignores the stop | **not caught** |
| f15 a vote for another dataset is accepted | **not caught** |
| f16 held-back cut never needs the extra row | caught by `test_checked_retrain_goes_live_by_itself` |
| f17 bundle not read by Step 6's reader | **not caught** |
| f18 Step 3's binding file is not taken along | caught by `test_checked_retrain_goes_live_by_itself` |
| f19 a damaged record counts as no live model | **not caught** |
| f20 floor edge moved to 76 | caught by `test_owner_cases[equal-pool0-0-300-300-pass-differences0]` |
| f21 margin edge moved | caught by `test_owner_cases[equal-pool0-0-300-300-pass-differences0]` |
| f22 unvoted numbers fill the pool | caught by `test_full_vote_order_excludes_values_without_a_vote[299]` |
| f23 recipe forgets the program files | caught by `test_recipe_tracks_settings_program_bytes_and_pinned_survivors` |
| f24 recipe forgets the survivors file | caught by `test_recipe_tracks_settings_program_bytes_and_pinned_survivors` |
| f25 a setting outside the manifest does not count | caught by `test_recipe_tracks_settings_program_bytes_and_pinned_survivors` |
| f26 relative stop file looked up in the clone | **not caught** |
| f27 steps not forced | **not caught** |
| f28 missing limits accepted | caught by `test_missing_replay_handoff_preserves_incumbent[None-None-missing loss margin and broken hit floor]` |
| f29 no-live-model case treated like a refusal | **not caught** |
| f30 his No stops every later draw | caught by `test_rejection_without_a_draw_does_not_stop_a_later_draw` |
| f31 his No with another stream is overlooked | caught by `test_person_draw_history_matching[other-stream]` |
| f32 a refusal before training is charged | **not caught** |
| f33 compare children carry their own recipe | caught by `test_step5_records_the_recipe_watcher_expects[extra0-True]` |

f29 changes only the words for a first deployment that is refused for another reason. f26 and f12 delay a stop; other checks still act later.

## 11. The withdrawn test

No line names "commitments", "independent schedule" or a "governing commitment". These lines still let a retrain start only from a counted grade:
- `agents/watcher_trigger_approval.py:94`: `counted_due_new` must be true. Already on main (`:68` there).
- `agents/watcher_trigger_approval.py:135`, `:137`, `:160`, `:162` (new): the governing grade, the checked seal and the counted view decide whether WATCHER may approve, and feed the cap.

Whether that is the withdrawn test or only the grade record is for the owner; I did not find the withdrawal itself.

## 13. READY_l160a, sentence by sentence where it matters

| Sentence | True? |
|---|---|
| "WATCHER refuses that retrain by itself, keeps the live model, records why and tells the owner once" | yes, before a training |
| "refused, live model kept, reason recorded" after a training has started | **no** while going live (BREAK 2) |
| "Without step 2 nothing breaks, but no retrain goes live" | the second half is true also **with** step 2 (BREAK 1) |
| "The first retrain is then the first real check. It prints one line of this form" | **no**, the harness refuses (BREAK 1) |
| "`tests/test_retrain_swap.py:337` shows this" (the recipe) | yes, and my run agrees |
| Test counts 160, 60 and 1, 244, 21 | yes, the same here |
| "That retrain ... records the matching recipe" (way B) | yes by the recipe run; the way as a whole was not run |
| "Item 54 must still land" | yes: this package goes on top of it without a rejected part, and alone on `63c72d7` |

Left on this base, one line each:
- `agents/retrain_check.py:244`: harness command without the histories.
- `agents/retrain_check.py:95`: files replaced before all are checked.
- `agents/retrain_check.py:137`: finishes a promotion without looking at the live model.
- `agents/retrain_swap.py:41`: list of programs without `holdout_quality.py`.
- `agents/watcher_dispatch.py:542`: "the live model stays" also after files were replaced.

## 14. The smallest part that does the job

| Part | Needed? | Why |
|---|---|---|
| `retrain_check.py`: clone, twin, votes, going live, finishing after a kill | yes | the requirement itself |
| `retrain_check.py`: `_search_sentence` | no | a sentence in the record; decides nothing |
| `retrain_check.py`: copy of `diagnostics_outputs` | no for the check | Chapter 14 reads it |
| `retrain_check.py`: `_ask_person` | yes | first deployment is its own case |
| `retrain_swap.py`: recipe, floor, ordering, reading the bundle | yes | the numbers, the equal recipe, no mix |
| `retrain_swap.py`: the second arm of `compare_pools`, `freeze_frame` for the incumbent | not today | both arms get the same votes; needed only if two recipes are ever compared |
| `watcher_dispatch.py`: histories of the request, the check, forced steps | yes | items 59 and 26 |
| `watcher_dispatch.py`: `--retrain-request` and its refusals | no for item 26 | a third way in, from item 59 |
| `watcher_trigger_approval.py`: grade read again, B225 order, request handed on | yes | WATCHER must approve by itself |
| `chapter_13_*.py`: binding and policy path | yes | the request carries its dataset version |
| Step 5: recipe in the record | yes | nothing to compare without it |
| `watcher_policies.json`: `watch_draws` | no | nothing in the diff reads it |

## How it was run

- Test files, one at a time, two threads, highest memory 529 MB: histories 160 passed; swap 60 passed, 1 failed (`test_step6_loads_cpu_fixture[None]`, no NVIDIA driver here, as READY says); approval 244; why-report 32; b143/b144 26; safety script 21 of 21. The last three first failed in my export for lack of git history; they passed with read access to it.
- Fixed paths: none of the six files names `/home/michael/distributed_prng_analysis`. Their pointer, ledger and seal names are made up; `test_retrain_histories.py:29` and the `rig` fixture (`test_watcher_trigger_approval.py:21`) work in pytest's temporary folder.
- Not run: the real clone program (it calls `git clone`), real Steps 3, 5 and 6. By run, the clone's file without nodes does not change the rig set Step 3 resolves (`logs/p9_setid.log`; nothing was contacted).
- One slip: my first off-switch driver ran without `--no-llm`, so WATCHER's code tried to start the local LLM server. I looked right after: no such process was running.
- One fault stayed planted in my private copy when a time limit hit. I put the package's files back and compared the sums before going on.
- Folders: `/tmp/l162a_work` and three small probe folders (`/tmp/p6_208tjj51`, `/tmp/p6_r3wuf15n`, `/tmp/p9_b0xma411`) were mine and are removed. No other folder was touched. My trees held one extra copy for a while (base, package, package on item 54: three, not two; 349 MB together).
