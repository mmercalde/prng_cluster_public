BUILT: yes

## Prior record

Searches, in this worktree at `e08f9ba`:
- `git grep -lniE 'retrain_check|retrain_swap|going live|PROMOTING|second retrain'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING*` (covers the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: five files. I read only their names.
- `git grep -niE 'item 26\b|item 59\b'` in the to-do list, backlog and leads: `docs/TODO_CONSOLIDATED.md:11` and `:561`, read as cut lines.

Read whole: `ATTACK_l166a.md`, `READY_l164a.md`. Read in part: the limits and the switching-on part of `READY_l160a.md`, the limits of `READY_l158a.md`.

| Item | Status |
|---|---|
| GAP 1 to 6, NIT 1 and 3 | ALREADY RECORDED: `ATTACK_l166a.md` |
| Step 6 that starts and then fails after a going live was just as silent | NEW, closed with GAP 3 |
| A retrain approved by hand could also start over an open going live | NEW, closed with GAP 4 |
| A kill right after a refusal was written down lost the message | NEW, closed with GAP 5 |
| Ruling changed | none |

Not searched: `logs/` with the ruling files, `docs/drafts/`, git history, other machines, the private repository.

Base: `e08f9ba644ac26539ce91c08cf7dad38e92a5394`. Input sums: no fault.
Proof and scratch folders: none kept.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## The points

| Point | Result |
|---|---|
| 1. GAP 3 | **Done.** He is told once that the new model is live and Step 6 did not start, with the reason; the same words stand in the record. WATCHER still tries at each look, and once Step 6 has run the record says so (`agents/retrain_check.py:297`, `:653`). If Step 6 starts and then fails, he is told that too, and it is not started again |
| 2. GAP 4 | **Done.** `going_live` (`agents/retrain_check.py:78`) feeds the existing look for a running retrain (`agents/watcher_trigger_approval.py:1141`). The second request stays pending under the name `RETRAIN_PROMOTION_UNFINISHED` and runs by itself later. A retrain he approves by hand is held in the same way (`agents/watcher_dispatch.py:699`) |
| 3. GAP 2 | **Done.** He reads that the folder is mixed, which files are newer, that Step 6 refuses it, and that Step 5 by hand or the next retrain that goes live makes it whole (`agents/retrain_check.py:206`) |
| 4. GAP 5 | **Done.** A retrain that was cut off before `PROMOTING` is told once as refused, with its reason in the record (`agents/retrain_check.py:262`). This also covers a cut during the trainings. It still counts toward the cap, as before |
| 5. GAP 6 | **Done.** d16, d24 and d21 were planted once each; all three are red |
| 6. GAP 1 | **Done.** One more comparison right before the first rename (`agents/retrain_check.py:151`). The rest is limit 1 |
| 7. NIT 1 | **Done** by the lines of point 1: the record no longer keeps "not finished" once Step 6 has run |
| 7. NIT 3 | **Done.** The second notice now says that this retrain is closed and did not go live. Dropping it would have hidden that |
| NIT 5 | unchanged, as ordered |

No new state file, setting, gate or notice path. The approval state has no new field; the notice about an unfinished going live now always carries what happens next.

## Tests

One process at a time, two threads, no training, no pool. Highest memory 563 MB. No `GIT_DIR` was set.

| File | Result |
|---|---|
| `test_retrain_histories.py` | 211 passed (13 new) |
| `test_retrain_swap.py` | 61 passed, 1 failed |
| `test_watcher_trigger_approval.py` | 244 passed |
| `test_why_report_flags.py` | 32 passed |
| `test_attack_s467a_b143_b144.py` | 26 passed |
| `test_watcher_safety_repairs.py` (script) | 21 of 21 |
| `test_practice_loop_item54.py` | 46 passed |
| `test_item54_inputs.py` | 67 passed |

The one failure is the known one, `test_step6_loads_cpu_fixture[None]`: no NVIDIA driver on this machine.

**Kills and disk faults**

| Sweep | Cases | After the next look |
|---|---|---|
| The read's own sweep: one fault during going live | 221 | 96 all new, 125 all old, none mixed |
| The same faults in the second look, after a first kill at `COPIES` or after the second rename | 120 | none mixed |

- In no case did he read "the live model stays" over a changed folder, and no old model stayed without a message. In the second sweep each retrain that did not go live was told exactly once.
- Step 6 ran two or three times in 19 cases of both sweeps, where the line `STEP6` was lost or half written. That is NIT 2 of the read, unchanged.
- The read's side cases ran again. A whole model made by hand right before the first rename now stays. The held second request ran by itself when the disk was good again.

The steps, the harness and the clone maker are the package's stand-ins in these runs.

**Fixed paths:** no test file here names `/home/michael/distributed_prng_analysis`. Pointer, ledger and `daily3` names lie in pytest's temporary folder (`test_retrain_histories.py:29`, `test_watcher_trigger_approval.py:22`, `test_practice_loop_item54.py:30` and `:53`; `test_item54_inputs.py` uses `tmp_path`, `:469`). The safety script works in its own `mkdtemp` folder (`:160`).

**The diffs:** `package_l169a.diff` on `e08f9ba`, and `delta_since_l166a.diff` on the package of the read, give the tested files byte for byte. This is not the landing proof: other files that import a changed path were not run.

## Limits of the whole package

These replace the lists in the older READY files.

**Going live**
1. A model or rows made by hand in the moment between the last comparison and the renames can still be replaced. That moment is as long as reading the live files once and renaming them. If only Step 3 is run by hand in it, right after a kill behind the last rename, the message does not say that the folder is mixed.
2. The live folder can be mixed after a kill, until the next look; while the disk refuses both the replacing and the putting back; and when Step 3 alone is run by hand. Step 6 refuses it then.
3. Step 3 by hand while a retrain trains, without a Step 5, is replaced by the retrain without a message.
4. A going live that succeeds is printed and stands in the decision record. It is not sent as a notice, also not when a later look finishes it after a kill.
5. If the line `STEP6` is lost, Step 6 can run two or three times for the same model. What that does to the seals was not looked at.
6. A kill between Step 6's intent line and its start leaves the approval as `LAUNCH_UNRESOLVED`. He is told, and later retrains wait until he has settled it. This is main's rule for every child.
7. If `state.json` in the approval folder is damaged while a retrain goes live, the finish waits for its repair.
8. A full run by hand (`--run-pipeline`), or a retrain approved by hand with `retrain_histories` off, is not held back by an open going live.

**When a retrain is refused**

9. Any landing that changes a listed program or setting, or an ordinary run with `step2_apply` off, changes the recipe. Each later retrain is then refused and told once, until a live model with the matching recipe is made. Such a refusal costs no training and does not count toward the cap.
10. His No during the first training is seen only after the second one. If his answer file cannot be read right before going live, both trainings are lost and the retrain counts toward the cap.
11. A cut-off retrain is not started again. The next request starts a new one.
12. His No without a draw is dated in UTC, so a No on December 24, 5 PM in California also stops both draws of December 25. His approval without a draw can still lose against a later grade time, and WATCHER could then retrain a second time.
13. "No live model" means no `best_model.meta.json`. Then the retrain waits for him.
14. A retrain he approves by hand trains in the live folder, without this check.

**The check itself**

15. The last 300 draws are judged; the twin may leave out 301, because the file stores evening before midday.
16. Step 3's settings are read from its manifest. A Step 3 by hand with other settings is not noticed. The recipe holds VM101's copy of the programs, so a rig with an old copy is not seen (by reading).
17. Also with the switches off, Step 5 writes `retrain_recipe` into the model's record, or prints a line if it cannot.
18. Two decision lines of the trainings go with the clone.

**Not run:** the real clone program, real Steps 3, 5 and 6 with this code, and a neural net vote on a real GPU. The first retrain is their first run together.

The other open findings of l109a, l114a and l123a stay as they were, as `READY_l158a.md` says.

## What is new

TFM can now replace its own model with a checked retrain, whole or not at all, one at a time, and he is told whenever such a retrain does not go live or does not end in a prediction.

The switches stay as shipped: off. The steps for switching on in `READY_l160a.md` and `READY_l164a.md` stand; `agents/watcher_agent.py` is landed by hand.

Next: Gemini, then the owner's landing.
