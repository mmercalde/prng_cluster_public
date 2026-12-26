# l177a: item 26, the model that was tested goes live, judged against the model that is live

Base: `0d4f19c` (checked first). Input sums: no fault. `package_s841a.diff`, `package_i59_land.diff` and `package_i26_land.diff` applied in this order without a shift; none was on the base already.
Proof and scratch folders: `/tmp/l177a` (removed at the end), none else.

## Prior record

**Searches** on this tree, `grep -rlniE 'retrain_check|retrain_swap|item 26\b|held-back'`:

- `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md`: no hit.
- `docs/TODO_CONSOLIDATED.md`: row B225 read, the other hits not.
- `docs/exchange`: at least 10 files (the listing stopped at 10). Read: section 4 of `X-M1-ITEM25B_R2_GEMINI_REVIEW.md`.
- Also read: `READY_i26_land.md`, `ROUTE_loop_approver.md`, `PAGE_l176a.md`, sections 7 to 12 of `docs/drafts/item25b_gemini_r2_20261224/ATTACK_l109a.md`.

| Item | Label |
|---|---|
| One training; the live model votes itself; the floor alone without a live model | CHANGES A RULING for practice runs (owner 2026-12-25 1:44 PM and 1:54 PM, as quoted in the brief). The ruling of 2026-12-10 10:50 AM stands for real draws |
| The two limits, 75 and 10; the equal recipe | ALREADY RECORDED (`READY_i26_land.md`), unchanged |
| Row B225, points 5, 6 and 7 | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:563`) |
| The first training must leave out 300 draws; the number 2,290 | 2,290 ALREADY RECORDED (`PAGE_l176a.md`); the exact lines NEW |
| A test that failed at random; the path trap in the workspace set-up (see "For the lead") | NEW |

**Not searched:** the ruling files in `logs/` (the owner's words are taken from the brief), git history, the host, other machines, the private repository.

## What TFM can do now that it could not

- WATCHER can compare a new model with the model that is really live, on the same 300 draws, and refuse a worse one. Before, both sides were the same votes.
- The files that were judged are the files that go live. Before, a second model that nobody had judged went live.
- A first model can go live by itself if it passes the floor of 75. Before, it waited for a person.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## Point by point

`check` = `agents/retrain_check.py`, `swap` = `agents/retrain_swap.py`, `approval` = `agents/watcher_trigger_approval.py`. Tests are in `tests/test_retrain_histories.py` unless another file is named.

**1. One training.** `check:577` trains without the last 300 draws (301 when the file needs it). The sums are taken before the vote, and `check:624` compares them again before going live. Tests: `test_the_judged_bytes_go_live` (`:1712`), `test_a_file_changed_after_the_vote_does_not_go_live` (`:1738`, each of the four files).

**2. The live model votes itself** (`check:561-572`).
- Its model, record, rows and binding are copied into the clone and compared by sum. It votes before the training, so a vote that fails costs no training. Its copies are then removed.
- Both calls of the vote program are the same except for the two expected sums and the output folder; the test compares the two commands. A neural net also gets `--allow-gpu`, as before.
- `--seal-from` is the first held-back draw, and `--history` must hold exactly the draws before it (`scripts/diagnostics/e2e_vote_harness.py:1180-1204`, `:319`). So both models get today's files.
- The program does not refuse a model that was made with other histories: it never reads that part of the record. Shown with the real program, a made-up network and made-up draws: `test_real_vote_harness_takes_the_command` (`:2137`).

**3. Has the live model seen any of the 300?** `_live_seen` (`check:408`) reads both windows in the record. The last draw must not be later than the first held-back one, and both history sums must equal the beginning of today's file, computed again from today's draws.

**4. The four cases.**

| Case | Result | Test |
|---|---|---|
| (a) not seen | new 80, live 90: passes; 80 and 91: refused, worse; 75 passes, 74 refused | `:1470` |
| (b) no live model | 75 alone decides; a refusal ends with "no model goes live" | `:1446`, `tests/test_retrain_swap.py:127` |
| (c) seen (one draw is enough), no end in the record, other draws, rows that do not fit, vote fails, too few votes | the live model stays, no training starts, the reason is recorded, one notice | `:1501` |
| (d) judged bytes go live | see point 1 | `:1712`, `:1738` |

**5. Step 6 and the next retrain.** Step 6's own check (`prediction_generator.py`, `_w2_input_identity`) accepts the model that went live: its history ends at draw 1,210 of 1,511. 50 draws later a second retrain finds it as case (a), and the worse rule decides. Test `:1523`. Steps 3, 5 and 6 are stand-ins there; the check function is the real one.

**6. The record of each retrain.** The line `CHECK` (`check:616`), copied into WATCHER's decision, holds the hits of both models at 20, 100 and 300, the answer, the reason, and for each model its sums, its vote file's sum and how many draws it was made with. A refusal before the vote has its reason in the decision only.
- The four families' scores are in `diagnostics_outputs/compare_models_summary_<run>.json` (`score_best_effort`); Chapter 14's files lie beside it. Before, they outlived the clone only when the model went live.
- Now they are copied after every training that ends, also a refused or failed one, to `watcher_trigger_approvals/training-<approval id>` (`check:580`).
- The losing families' model files still go with the clone.

**7. Small ones.**

| Place | Before | Now | Test |
|---|---|---|---|
| `check:291-300` | a retrain finished after a kill stayed "interrupted" | "completed", and it still counts for the cap | `:1610` |
| `check:209` | did not say which files | names them, and says when Step 6 refuses the folder | `:1867` |
| `approval:824` | an old answer was read before the grade was known | read only against the grade's time | `tests/test_watcher_trigger_approval.py:2669` |
| `approval:902` | his slot was not looked at again at the hand-over | looked at until the first child starts; the kept approval then waits | `:2690` there |
| `chapter_13_triggers.py:983` | his answer could lose its draw | keeps it | `:2709` there |
| k08, m12, m13 | reported as not caught | caught by tests that the package already had | `:2547`, `:2626` there |

## 8. For the practice run's file

**Draws:** 2,290 before the first played draw is the smallest number for which none of the 300 possible retrains is refused for its history and every model, the first one too, has at least 158 label draws. That is 1,295 made-up days (2,590 draws) with 300 held out. Computed with the package's own functions for every number from 2,280 to 2,305. Without the wish for 158 label draws it is 1,506.

In the made-up draws' description: `"calendar":{"start_date":"2021-06-01","n_days":1295}`. Then `--holdout 300` for `practice_streams.py` and for the set-up.

After Step 1 and **before Step 2**, in the folder `$L`:

```bash
PYTHONPATH="$L" python3 - "$PREFIX" <<'PY'
import sys
from agents.retrain_check import held_back
from pool_contract import load_rows, sha256_file
from utils.dataset_histories import build_histories
left_out, _ = held_back(load_rows(sys.argv[1]), 300)
r = build_histories(sys.argv[1], sha256_file(sys.argv[1]), ".", leave_out_last=left_out)
print("draws", r["record_count"], "left out", left_out, "train", r["train"]["rows"], "label draws", r["holdout"]["rows"])
PY
```

Run here on made-up draws, it printed: `draws 2290 left out 300 train 1832 label draws 158`. Steps 2, 3 and 5 read these two files by their default names, so their commands do not change. Step 5 needs `--enable-vmap --apply-compare-k-folds`, as in `PAGE_l176a.md`, point 4.

- The generator's own `--holdout` alone does not do it: it holds back the draws to be played, not the 300 before them.
- Step 1 still gets the whole file. With the window of 12 at 25 it reads early draws only, but I did not check what else its search reads.

**Time of a retrain:** about 53 minutes: one training of 48.3, two votes of about 2 each, about 1 for the clone. The parts are from `PAGE_l176a.md`; I measured none of them. Before it was about 100.

## Real draws

Nothing of this check acts while `trigger_approver.retrain` is `person` (`watcher_policies.json:216`), so nothing was built for them:

- `agents/watcher_dispatch.py:928-935` returns before the approver starts, unless an older approval or an unfinished going live is kept.
- With one kept, `approval:1137` returns before any request is processed. Only a going live that had already begun is finished.
- The check runs only with the approver's hook (`agents/watcher_dispatch.py:705`), which `_launch` alone makes.

**The switch does not know practice from real.** If it is set to `watcher` in the real workspace, this new way acts there too, against the ruling of 2026-12-10. Keep it at `person` there until the owner decides.

## For the lead

1. **The first model must stand in `models/reinforcement`, or the check takes it for case (b).** Today the set-up puts it in `loop_runs/checkpoint_import`. A new model would then go live on the floor alone.
2. **Its record must name `models/reinforcement/<file>`.** The set-up rewrites that name to a full path in its copy (`scripts/make_loop_workspace.py:457`). A record with a full path makes every retrain end as case (c). Copy Step 5's own record, not the rewritten one. Both points belong to the agent in `scripts/practice/`.
3. `test_no_second_retrain_starts_while_one_is_going_live` in the package failed at random, because records were read in the order of a random id. Fixed in the test.

## What I ran

One test file at a time, two threads, no training, no GPU, highest memory 593 MB.

| File | Result |
|---|---|
| `test_retrain_histories.py` | 228 passed |
| `test_retrain_swap.py` | 64 passed with cupy kept out. Without that, `test_step6_loads_cpu_fixture[None]` fails here, with and without my change: cupy is installed and there is no NVIDIA driver |
| `test_watcher_trigger_approval.py` | 248 passed |
| `test_watcher_safety_repairs.py` | 21 of 21, as a script (pytest collects nothing) |
| `test_why_report_flags.py` | 32 passed |
| `test_practice_loop_item54.py` | 46 passed, in two halves |

**17 planted faults, all caught:** at least one for each of the four cases, plus k08, m12, m13 and the small points.

**Fixed paths:** none of the six files names the real tree. Their `daily3`, pointer, ledger and seal names lie in pytest's folder: `test_retrain_histories.py:30` and `:1218`, `test_watcher_trigger_approval.py:22`, `test_practice_loop_item54.py` through `tmp_path`. That last file needs `tests` on `PYTHONPATH`, and its helper's work folder was set to `/tmp` by `WL_SELFTEST_DIR`.

**Not run:** real Steps 3, 5 and 6 with this code, the real clone program, a neural net's vote on a GPU, the other test files the package changes (`test_attack_s467a_b143_b144.py`, `test_stage_release_k3.py`, `test_switch_check.py`), and the files that only import a changed program.

## Size

The four program files grew by 36 lines (149 added, 113 removed). One training fell away, but the look at what the live model has seen, its vote, the kept reports and the small points took more lines than that saved.

## Limits

- After a refusal in case (c) before any child starts, the pause does not begin, so WATCHER asks and tells again at each graded draw. That is how a changed recipe behaves already.
- Without a live model, a refusal worded in `agents/watcher_dispatch.py:542` still says "the live model stays". That file was not mine to change.
- `WaitsForPerson` (`check:40`) is not raised any more; it stays because `watcher_dispatch.py` imports it. The code there and in `approval` that handed a first model to a person has no caller left.
- The search and Step 2's settings may have used draws of the 300. The record says what is known of the search.
- The limits of `READY_i26_land.md` hold, except 10 (his No is now seen after the only training), 13 (a first model waited for him) and its two older ones on the twin's votes and the unjudged final model.

## What forbids "on"

- The owner's landing, with an attack by another agent first.
- The connection of the practice loop to the approver, with the two points under "For the lead".
- A first model made after the landing, with the lines of point 8 and the recipe flags.

**The run that turns it on** is the second practice run, with the owner's yes, in its own workspace: `retrain_histories.mode` on and `trigger_approver.retrain` at `watcher`.
