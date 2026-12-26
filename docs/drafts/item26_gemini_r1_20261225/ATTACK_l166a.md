## Prior record

Searches, in this worktree at `e08f9ba`:
- `git grep -lniE 'retrain_check|retrain_swap|half.new|put back|PROMOTING'` and `git grep -lniE 'last window|overwrit.*newer|newer.*(live )?model'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING*` (covers the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`. I looked at the first 10 file names only.
- `git grep -niE 'item 26\b|item 59\b'` in the to-do list, backlog and leads: rows at `docs/TODO_CONSOLIDATED.md:11` and `:561`, read as cut lines.

Read whole: `delta_since_l160a.diff`, `READY_l164a.md`, `ATTACK_l162a.md` and its probes. Of `package_l164a.diff` I read whole `agents/retrain_check.py` except its first 60 lines and a few helpers, and the changed parts of the dispatcher and the approver. **I did not read the rest of the package line by line;** the order asked for the delta.

| Item | Status |
|---|---|
| BREAK 1 to 4 of l162a | ALREADY RECORDED (`ATTACK_l162a.md`); all four fixed, by run |
| GAP 1 to 5 below, NIT 1 to 5 | NEW |
| GAP 6, faults no test catches | five NEW, seven ALREADY RECORDED (`ATTACK_l162a.md`, section 12) |
| Step 5 writes the recipe with the switches off; the UTC date of his No | ALREADY RECORDED (READY_l164a, limits 1 and 2) |
| Ruling changed | none |

Not searched: `logs/` with the ruling files, `docs/drafts/` beyond the inputs, git history, other machines, the private repository.

# l166a: short read of the correction, item 26 with item 59

Base `e08f9ba`, checked first. `sha256sum -c --quiet SHA256SUMS_lead`: no fault. Nothing here measures hit rate.

**BREAK 0, GAP 6, NIT 5. Ready for Gemini.**

- **After a kill or a disk fault the live folder was whole at the next look in every one of 221 cases.** Each was one fault at one of the 39 disk operations of going live (`logs/sweep_*.log`).
- **Not closed:** a model or scored rows made **by hand** at the wrong moment. In two such cases the live folder ends with the older model, or mixed (GAP 1, GAP 2).
- **The real vote program takes the command,** with a tree model and with a neural net, both on the CPU.
- **The package goes on top of item 54 as it is.** No hunk had to be moved.

## Findings

| Class | Finding |
|---|---|
| GAP 1 | **A newer model can still be replaced by the older retrain in the last moment.** `_finish` compares the live files once (`agents/retrain_check.py:167`). Then come the check of the copies and the renames (`:141`), and `_promote` replaces whatever stands there. Run: a whole model made by hand between that comparison and the first rename was replaced, outcome `completed`, no notice (`logs/more.log`, "last comparison"). I forced the moment; how long it lasts with real files was not measured. READY's limits do not name it |
| GAP 2 | **Kill after the fourth rename, then only Step 3 by hand, then the next look.** The folder holds this retrain's model and record beside newer rows. Step 6 would refuse it. He reads "the newer live files stay and this retrain does not go live". The second half is false, and he is not told that Step 6 refuses (`logs/more.log`, "4th rename"). A Step 3 by hand alone makes such a mix with any model; the words are the fault |
| GAP 3 | **If Step 6 cannot start after the going live, he reads nothing.** The new model is live, the record says `failed` with an empty reason, and there is no notice. WATCHER then tries again at every look: four tries in four looks, still no word (`logs/more.log`, "cannot start"; `retrain_check.py`, `_step6_after_kill`). READY's limit 4 names the repeated tries, not the silence |
| GAP 4 | **A second retrain can start while the first going live is still open.** Run with a disk that refuses the renames: the second one trained twice, was refused, and said "the live model stays" while the folder held two new and two old files. Its clean-up also deleted the first one's copies, because both use the same names (`retrain_check.py:73`, `:105`). So the old bytes were gone. With the disk good again the first one finished whole from its clone (`logs/more_fixed_probes.log`). It needs a disk that refuses renames but lets a training run |
| GAP 5 | **A kill after the last training and before `PROMOTING` loses the retrain without a message.** The old model stays. The record says only `interrupted: CHILDREN_RECONCILED` (`logs/sweep_kill.log`, operations 1 to 18) |
| GAP 6 | **12 planted faults are not caught** (section 7). The one that matters: `holdout_quality.py` taken out of the recipe again, which was BREAK 4. The new test only compares the list with the programs that Step 3's script starts, and that file is not one of them |
| NIT 1 | If the line `PROMOTED` is written but the disk still reports an error, the record keeps "failed, not finished" for good, although the model is live and Step 6 ran (`logs/sweep_err-after.log`, operation 27) |
| NIT 2 | If the line `STEP6` is lost or half written, Step 6 runs two or three times for the same model. This is the chosen side of the old NIT 3. I did not look at what a second Step 6 does to the seals |
| NIT 3 | If his answer file cannot be read right before going live, he gets the same notice twice |
| NIT 4 | His No written during the first training is only seen after the second training. Nothing goes live, but one training is wasted (`logs/old_no.log`) |
| NIT 5 | The copies are made and compared twice in an ordinary run: in `run` and again in `_finish` |

## 1. The old attack, run again

| Finding of l162a | Now | By which run |
|---|---|---|
| BREAK 1, harness refuses the command | **fixed** | `logs/old_harness.log`, `logs/harness_tree.log`: exit 0, 20 of 20 draws with 300 numbers |
| BREAK 2, half-new folder and false words | **fixed** for all its cases | `logs/old_live.log`, `logs/sweep_*.log` |
| BREAK 3, older over newer after a kill | **fixed**; a rest is GAP 1 | `logs/old_live.log`: newer model kept at both kill points |
| BREAK 4, recipe misses the training target | **fixed**, but no test holds it (GAP 6) | `logs/old_recipe.log`: changed `holdout_quality.py` gives another recipe |
| GAP 1, 18 faults not caught | **changed**: 11 of them are caught now, 7 are not | `logs/faults_old.log` |
| GAP 2, his No during a training | **fixed** | `logs/old_no.log`: old model stays in both cases |
| GAP 3, Step 5 writes the recipe with the switches off | not fixed, now stated | reading |
| GAP 4, no reason for a failed training | **fixed** | the package's `test_failed_training_names_the_last_line_of_its_log` |
| GAP 5, UTC date of his No | not fixed, now stated | `logs/old_no.log`, date rule |
| NIT 1 and 2, wrong limits found late, unclear words | **fixed**: nothing is trained | `logs/old_no.log` |
| NIT 3, Step 6 marked before its start | **fixed**; other side in NIT 2 and GAP 3 | `logs/sweep_*.log` |
| NIT 4, two decision lines go with the clone | not fixed, stated | reading |

One old probe, `test_no_before`, ends red in the probe itself, as it did for l162a: a request refused before its launch has no launch entry to print.

## 2. Going live

One fault at the n-th disk operation, from the line `COPIES` to the end of the look, then three undisturbed looks. The steps, the harness and the clone maker are the package's stand-ins.

| Fault | Cases | After the next look |
|---|---|---|
| Kill before the operation, after it, or in the middle of a write | 91 | all old or all new |
| One disk error before it, after it, or in the middle of a write | 91 | all old or all new |
| Disk refuses everything from there on, good again at the next look | 39 | all old or all new |

- **In between, before the next look,** 18 of the 221 folders were mixed. Step 6 is made to refuse such a folder, because the record names the sums of the model and the rows; I did not start Step 6 itself.
- **"The live model stays" was never said over a changed folder** in these cases. GAP 4 is the one place where it was.
- Also whole: a live model of another family with another file name (six faults), a kill while the old files are put back (three), a half-written copy, two starts at once, a stop file while going live.
- Step 3 by hand while the retrain trains, without a Step 5 yet: the retrain goes live whole over the newer rows, without a word.

## 3. The command and five arguments

The vote program was run once with a handwritten three-leaf LightGBM tree, so nothing was trained: exit 0, no `--allow-gpu` (`logs/harness_tree.log`). The neural net got `--allow-gpu` and ran on the CPU with CuPy kept out. **Not run: a neural net on a real GPU.**

Against the real parsers, stopped right after parsing (`logs/args.log`):

| Argument | Result |
|---|---|
| Clone program: `create --source --workspace --shared` | accepted; nodes default to `localhost` |
| Step 3 script: histories and `--step2-apply on` | its own option loop takes them; four manifest settings are ignored with a note, as READY says |
| Step 3 job generator: histories, config, chunk size 1000 | accepted |
| Step 5: `--lottery-data`, `--holdout-history`, `--step2-apply on` | accepted; `persistent_workers` is false |
| Item 54's input check before Steps 3 and 5 | looks at the clone's own history files, not at the default names |

## 4. The two things beyond the letter

1. **Live record changed during the training: right.** Without it an older model replaces a newer one with no kill at all. My search found no program besides Step 5 that writes this record, so it does not stop a retrain without need.
2. **Answer file cannot be read: right, but it costs.** Going live would mean passing over a possible No. The price for one passing read error: both trainings are lost, the request is closed, and it counts toward the cap (streak 1). READY says the training is lost; it does not name the cap.

## 5. Not asked for, or weaker

- **Not in the order as READY lists it, but needed:** `--allow-gpu` for a neural net, and the look for the vote's config file before any training. The first of the two `_copy_beside` calls is not needed for a whole folder (fault d13 stays green).
- **No test is weaker.** The kill test at `STEP6` now expects a full list of steps, because that line is written after the start. `_b143_b144_undo` was moved, not changed.

## 6. For the one who refits items 43 and 35

| File | Places this package changes |
|---|---|
| `agents/watcher_agent.py` | the approval method of `WatcherAgent` near `:5341` and `:5359` (`run_pending`, `retrain_approval_refused`); `main`: option `--retrain-request` (`:5600`), its check after `parse_args` (`:5645`), the `--approve` branch (`:5935`, `:5952`), the `--dispatch-learning-loop` branch (`:6045`) |
| `watcher_policies.json` | new blocks `retrain_histories` (after the injection block, `:17`) and `retrain_swap` (after `_regime_note`, `:61`); a line end at the end of the file |
| `tests/test_attack_s467a_b143_b144.py` | one line in `test_hold_c4_undo_gives_the_base_watcher_exactly` (`:242`) |
| `tests/test_watcher_safety_repairs.py` | `r3_scan` (`:619`) |
| `tests/test_watcher_trigger_approval.py` | `draw_id`, `authority`, single lines in other tests, and new tests from `:2533` |
| `tests/test_why_report_flags.py` | `LG59_HUNKS`, `_lg59_undo` and the moved `_b143_b144_undo` (from `:1863`); one line in `test_argv_builders_unchanged` (`:2157`) |

`LG59_HUNKS` holds the `watcher_agent.py` hunks as text. If 43 or 35 changes lines inside them, that list must follow.

## 7. Planted faults

**In the lines of the delta: 25, caught 20, not caught 5** (`logs/faults.log`). H1 to H3 are the three that would do most harm.

| Fault | Result |
|---|---|
| H1 newer live model not looked for after a kill | caught by `test_newer_live_model_is_not_overwritten` |
| H2 failed rename: nothing put back, yet "the live model stays" | caught by `test_failed_replacing_is_put_back_or_told_as_unfinished` |
| H3 model made during the training not looked for | caught by `test_model_made_by_hand_during_the_training_stays` |
| d04 `COPIES` line forgotten | caught by `test_newer_live_model_is_not_overwritten` |
| d05 free space not asked | caught by `test_fault_before_the_first_replacing_leaves_the_old_model_whole` |
| d06 staged copy not compared | caught by the same test |
| d07 putting back also overwrites someone else's file | caught by `test_newer_live_model_is_not_overwritten` |
| d08 old bytes put back uncompared | caught by `test_clone_damaged_after_a_kill_puts_the_old_model_back` |
| d09 record keeps "not finished" | caught by `test_failed_replacing_is_put_back_or_told_as_unfinished` |
| d10 closed promotion told as open | caught by `test_newer_live_model_is_not_overwritten` |
| d11 late Step 6 marked before its start | caught by `test_step6_that_never_started_is_started_again` |
| d12 his No not asked again | caught by `test_his_no_during_a_training_keeps_live` |
| d13 copies made only after `PROMOTING` | **not caught**; harmless, see section 5 |
| d14 wrong limits not found before training | caught by `test_wrong_limit_is_told_before_any_training` |
| d15 first log line told, not the last | caught by `test_failed_training_names_the_last_line_of_its_log` (by its log line; the runner cut the name) |
| d16 `holdout_quality.py` out of the recipe | **not caught** |
| d17 unfinished told as refused | caught by `test_failed_replacing_is_put_back_or_told_as_unfinished` |
| d18 folder not flushed after a rename | **not caught**; only a power cut would show it |
| d19 `--allow-gpu` also for a tree model | caught by the stand-in harness |
| d20 vote's config not looked for | caught by `test_wrong_limit_is_told_before_any_training` |
| d21 `REFUSED` does not close the promotion | **not caught** |
| d22 record renamed first | caught by `test_kill_in_each_part_then_second_start` |
| d23 Step 6's start not written | caught by `test_checked_retrain_goes_live_by_itself` |
| d24 `subprocess_trial_coordinator.py` out of the recipe | **not caught** |
| d25 `scripts_coordinator.py` and `step3_results.py` out | caught by `test_recipe_names_every_program_the_step3_script_starts` |

d01 to d25 of `retrain_check.py` were run against the tests that use the package's `checked` fixture and the real-harness test, not the whole file.

**The old 33: caught 26, not caught 7:** f13 clone removed while a child runs, f17 bundle not read by Step 6's reader, f19 damaged record counts as no live model, f26 relative stop file looked up in the clone, f27 steps not forced, f29 no-live-model case treated like a refusal, f32 refusal before training is charged. READY's eight are all caught, as it says.

## 8. Off is off

Fourteen scenes on both trees with the shipped settings: output, exit codes, files and calls are the same. The only difference is the clock in one start-up line (`logs/old_off.diff`). The known exception is Step 5's record (READY, limit 1).

## 9. The withdrawn test

No line names a counted test, "commitments", an "independent schedule" or a "governing commitment". Lines that read the grade record and still ask for a counted grade before a retrain may start: `agents/watcher_trigger_approval.py:95` (already on main at `:68`), `:117`, `:136`, `:161`. The delta adds none.

## 10. READY_l164a, where it matters

| Sentence | True? |
|---|---|
| "the vote harness takes the command, so a retrain can reach a verdict and go live by itself" | first half yes, by run; the whole way ran with stand-ins only, as its limit 5 says |
| "A failed going-live leaves the old model in place or is finished at the next look, and he is told which" | the first half yes in 221 cases; **told: not always.** After a kill that the next look finishes there is no message (its limit 3 says so) |
| "'The live model stays' is said only when the old files stand there" | **no**, GAP 4 |
| "the newer files stay, the promotion is closed and he is told once" | yes, except the words in GAP 2 |
| "A test compares the list with that script" | yes, but it does not guard `holdout_quality.py` |
| "All eight faults are red when planted" | yes |
| Test counts | yes, all six the same here |
| "l160a did not go onto item 54 ... and this package does" | yes |
| "The live folder can still be mixed in two cases" | **no**, GAP 2 is a third |

Left on this base, one line each:
- `agents/retrain_check.py:141`: replaces without a last look at who made the live file.
- `agents/retrain_check.py:167`: words when the record is already this retrain's.
- `agents/retrain_check.py:73` and `:105`: two open requests share the names of the copies.
- `agents/retrain_check.py`, `_step6_after_kill`: a Step 6 that cannot start is only logged.
- `agents/retrain_swap.py:41`: no test holds `holdout_quality.py` in the list.

## 11. The refit

`package_on_base.diff` is the whole package on `e08f9ba`. **Hunks moved by hand: none.** `git apply` takes the package as delivered. Nine hunks land at shifted line numbers: seven in `agents/watcher_agent.py` (21 or 42 lines), one in `tests/test_attack_s467a_b143_b144.py` (1 line) and one in `tests/test_why_report_flags.py` (159 lines); `logs/apply.log`. Added and removed lines are the same as in `package_l164a.diff`, and applying my file to the base gives the tested tree byte for byte.

| Test file, on this base with the package | Result |
|---|---|
| `test_retrain_histories.py` | 198 passed |
| `test_retrain_swap.py` | 61 passed, 1 failed: the known one, no NVIDIA driver here |
| `test_watcher_trigger_approval.py` | 244 passed |
| `test_why_report_flags.py` | 32 passed |
| `test_attack_s467a_b143_b144.py` | 26 passed |
| `test_watcher_safety_repairs.py` (script) | 21 of 21 |
| `test_practice_loop_item54.py` (item 54) | 46 passed, in two halves; 46 without the package |
| `test_item54_inputs.py` (item 54) | 67 passed; 67 without the package |

This is not the landing proof: other files that import a changed path were not run.

## 12. The smallest part that does the job

| Part | Needed? | Why |
|---|---|---|
| `retrain_check.py`: recipe, clone, twin, votes, verdict | yes | the requirement |
| `retrain_check.py`: `_copy_beside`, `_promote`, `_put_back`, `_finish` | yes | whole or not at all |
| the first `_copy_beside` call in `run` | no | `_finish` does the same again |
| `retrain_check.py`: `recover`, `_Step6Hook` | yes | a kill must end whole and with a prediction |
| `retrain_check.py`: look at the live record after the training | yes | newer model stays |
| `retrain_check.py`: `_search_sentence`, copy of `diagnostics_outputs` | no | a sentence in the record; reports for Chapter 14 |
| `retrain_swap.py`: recipe, floor, ordering, bundle, `settings_error` | yes | the numbers; wrong limits cost no training |
| `retrain_swap.py`: second arm of the comparison | not today | both arms get the same votes |
| `watcher_dispatch.py`: request histories, check, last log line | yes | items 59 and 26 |
| `watcher_dispatch.py`, `watcher_agent.py`: `--retrain-request` | no for item 26 | a third way in, from item 59 |
| `watcher_agent.py`: `run_pending` in both approval ways | yes | his approval uses the bound histories |
| `watcher_trigger_approval.py`: grade, his answer, hand-on, two kinds of notice | yes | WATCHER approves, he reads which |
| `chapter_13_*.py`: binding of the dataset version | yes | the request must carry it |
| Step 5: recipe in the record | yes | nothing to compare without it |
| `watcher_policies.json`: `watch_draws` | no | nothing in the package reads it (from l162a; not checked again) |
| the tests | yes | GAP 6 says where they are thin |

## How it was run

- One test process at a time, two threads, highest memory 563 MB. No training, no pipeline step, no GPU, no network.
- **Fixed paths:** none of the six package test files names `/home/michael/distributed_prng_analysis`. Their pointer, ledger, seal and `daily3` names lie in pytest's temporary folder (`test_retrain_histories.py:29`, `test_watcher_trigger_approval.py:22`); the safety script uses its own (`:160`). The two item 54 files also work in `tmp_path` (`test_practice_loop_item54.py:30`, `:53`); their "clone" is a file copy (`:166`).
- **Git:** two files that read history ran with `GIT_DIR` set; they make no repository. My first runs of the item 54 files also had it and failed for lack of a `.git` in the tree. I then put a pointer file `.git` into my trees for these two files, with a private index copy that names the package's new files. HEAD and index of this worktree had the same sums afterwards.
- **Time limits hit:** one sweep batch at operation 37 and one item 54 run. Both were finished in parts; the numbers above include the parts.
- **Two probes of mine were wrong at first** (a file written into the clone, a waiting time of 0 that the policy refuses). Their right results are in `logs/more_fixed_probes.log`; the wrong ones are still in `logs/more.log` ("Step 3 by hand while", "B looked at").
- After the planted faults the tree had its old sums again.
- Folder: `/tmp/l166a_work` was mine and is removed. Trees: two, plus a third for a few seconds, twice, to check the diff.
