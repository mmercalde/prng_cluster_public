# s848a: the practice loop and WATCHER's approver, the smallest connection (reading only)

Base `e08f9ba` (checked first). Input sums: no fault. All packages applied without error. Nothing was built or run.
Lines are of the tree with items 6, card, 59 and 26 applied; "16:" marks the tree with items 6, 18 and 16.
L = `agents/watcher_loop.py`, R = `scripts/practice/run_practice_loop.py`, A = `agents/watcher_trigger_approval.py`, D = `agents/watcher_dispatch.py`, C = `agents/retrain_check.py`.
Every statement is **read** in the code unless it says *not certain*. Nothing here measures hit rate.

## Prior record

**Searches:** `grep -lniE` for `retrain_check|item 26`, `practice loop|item 54` and `record-only` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (only the to-do list hits), and over `docs/exchange` (counted, not read). `grep -rnE "HUMAN_CHECK_UNAVAILABLE|human_check_unavailable|trigger_only" docs --include=*.md`. Read in part: to-do rows `:243`, `:251`, `:462`, B225, B234; `docs/WATCHER_POLICIES_REFERENCE.md:118-170`; the inputs' READY files and `ROUTE_item26.md`.

| Item | Label |
|---|---|
| Loop requests are record-only; `--no-llm` means WATCHER cannot approve; a model without a recipe is refused | ALREADY RECORDED (to-do `:243`; policies reference; `READY_l160a.md`) |
| The practice places, the 1,510 draws, the rig risk, the cycle that is already open between draws | NEW |
| WATCHER acts on a loop trigger with no language-model check | CHANGES A RULING (section 5) |

**Not searched:** `logs/` with the ruling files (not in this worktree), git history, the host, other machines, the private repository.

## 1. Is the gap true? Yes

- `decide()` gives `[6]`; only a replay fixture or a gate rebuild gives more (L:1250-1263), and any other longer list is refused (L:456).
- The loop calls Chapter 13 with `audit_only` (L:1134). That file carries no evidence, and the approver refuses its status (A:693).
- The loop never calls `_trigger_approval` (D:920).
- **A second gap:** the loop also passes `--no-llm` (L:1125). Even an actionable request would then be marked `human_check_unavailable` (`chapter_13_orchestrator.py:689`) and wait for good (A:705, A:841).

## 2. What stops the retrain in a practice workspace, in the order met

| # | Point | Stops it? |
|---|---|---|
| 1 | The request: record only, no evidence, no "accepted" | **Yes** (section 1) |
| 2 | Workspace claim | No. The approver has its own lock (A:337) and does not look at the loop's, so it must run inside the loop's process |
| 3 | Folders | No, if called from the learner: program, current folder and policy file are all the workspace's (R:307; D:923). **Yes** from the runner's own process, whose program folder is the checkout |
| 4 | Evidence | No. The `sealed` block of `c13_result.json` holds what `grade_reference` needs (A:91), and all its files lie in the workspace (A:128) |
| 5 | Reserved ranges | No. Made-up draws dated after 2021-03-16 are admitted (`configs/walk_forward_gate.json:57`) |
| 6 | Step 2 pin | No, if setup got `--survivors` and a pin lay beside the scored file (R:218-232) |
| 7 | Place of the live model | **Yes.** Setup puts it in `loop_runs/checkpoint_import`; the check looks in `models/reinforcement` (C:390). It then asks a person through `pending_approval.json` (C:474), and that file stops every later loop start (L:2317) |
| 8 | Recipe | **Yes.** `practice_first.sh` leaves out `--enable-vmap` and `--apply-compare-k-folds`, both `true` in the manifest (`reinforcement.json:197,199`), so the recipe differs (C:510). A model made before item 26 has none |
| 9 | Clone | No. A practice workspace is a git checkout. The clone holds committed files only, so the packages must be committed first |
| 10 | Histories (item 59) | **Yes, with 800 draws.** The 300 held back must fit in the last fifth (`utils/dataset_histories.py:147`): about 1,510 draws are needed |
| 11 | Machines | **Risk.** The approver's steps do not carry `execution_set_nodes=localhost`; the loop's do (L:1899). If nothing is frozen yet, WATCHER resolves the default set (`watcher_agent.py:2545`), which can include the rigs |
| 12 | Pauses | Both count. Chapter 13: 3 runs, but only after `record_cooldown`, which the approver never calls. Approver: 3 graded draws (A:769). It also stops after 3 charged retrains without a hit (A:758) |

## 3. The smallest connection

**(a) In the loop, just before `run_steps` (L:2400-2403). Recommended.** 3 program files, about 75 lines.
- The loop writes a bound request from its own checked grade (`grade_reference`, `write_bound`) and calls `_trigger_approval` once.
- If a model went live, it copies it into the cycle folder and names the copy in the loop's checkpoint. It then seals with `[6]` as always.
- *Next seal uses the new model:* yes. `run_steps` must take the new paths when the checkpoint belongs to this cycle; the readback already compares with the checkpoint (L:2299).
- *Kill in the middle:* no `approval.json` exists, so the cycle resumes at `run` (L:1626). `recover` (C:237) finishes or closes the retrain, and the loop seals.
- *Replay and real:* unchanged; it acts only with a practice request and `trigger_approver.retrain=watcher`.
- *Left open:* one extra Step 6 without a seal (D:475) per retrain; a cut retrain is not started again.

**(b) In the runner, between two draws.** 3 files, about 100 lines. "No cycle is open" does not hold: grading the candidate already pins the next cycle with the old model (R:586, L:1961). So it needs the same loop change, plus a child process for point 3, and it serves practice only.

**(c) The loop's `approve()` with the approver's decision.** 3 files, about 130 lines. The seal uses the new model. But item 26's check, last training and going live are one function (`run`) and would have to be split. Training would run in the live folder, and a kill ends the workspace (L:1671).

**Why (a) copies the model:** after a first retrain the checkpoint would name the live files. A kill during the next going live would then change them under it, and the runner refuses before anything can repair it (R:299).

## 4. Does it serve real draws later? Yes, with additions

The three item 16 packages also apply on top of items 59 and 26. The same place exists (16: `_advance`). Three things are missing:
- The approver accepts evidence only inside the workspace (A:128); the real stream has its own root.
- Two trainings must end before the draw time, or no pool is sealed (16: `_too_late`).
- The real workspace's first model needs the same place and recipe.

## 5. Rulings it touches

- **2026-11-30**, as the to-do list records it: "No manual approvals: loop requests are record-only" (`:243`). Chapter 13 writes "nothing acts on it (owner Q12, 2026-11-30)" (`chapter_13_triggers.py:625`).
- **2026-12-10, 10:23**, his words (`:462`): "retrain moves to watcher after the per-swap check has landed, on sealed grading, with the cooldown and the cap."

The second fits way (a), once item 26 has landed. The first must be changed for practice, together with the rule that only a request accepted by the language model's check is eligible (called "ruling G3" in the item 25 files; I did not find its text).

**The one question:** "In the practice loop no language model checks a trigger. May WATCHER act there on Chapter 13's trigger alone, with the cooldown, the cap and the held-back check as the safeguards?"

## 6. A kill or power-down during a long run

| Where | Next start |
|---|---|
| Before Chapter 13 starts; or while it runs, with no grade written | goes on (L:1596-1597) |
| Between a child's "intent" and "started" lines | **ends**: `CHILD_UNKNOWN` until a person acts (L:877) |
| Grade written, result file not | **ends**: `grade_without_decision` (L:1590) |
| Result written, or decision written | goes on |
| Step 6 running, nothing in the ledger | goes on; it runs again |
| Ledger line torn, or without its receipt | **ends**: `partial_seal` |
| Sealed, cycle record missing | goes on, recovered |
| Staging, between link and unlink | goes on (R:411) |
| Other points inside staging | *not certain* |
| During the release, or before the phase file | goes on; the release record is repaired |
| A step's own process dies and the loop lives | **ends**: `step_failed` (L:2405) |
| Fixture retrain waiting for approval | goes on waiting |
| Fixture retrain running (today's route), nothing sealed | **ends**: `interrupted` (L:1671) |
| Way (a): during the check or a training | goes on with the old model; retrain closed and told |
| Way (a): while going live | goes on; `recover` finishes it |
| Way (a): between the approver's two journal lines | seals go on; later retrains wait for a person |

After a kill without a power-down, a child that still runs in the workspace holds the start until it ends. **Item 16 part 3 changes one thing for practice:** a process number given out again is no longer taken for the old child. The mark that clears `CHILD_UNKNOWN` and the second try are for real mode only.

## 7. Build brief for way (a)

> **The practice loop lets WATCHER approve its own retrain.** BASE_SHA: main with items 6, card, 59 and 26 landed. Start only after the owner's yes to the question in section 5. No commit, push, pipeline, network or GPU.
> 1. `agents/watcher_loop.py`, about 60 lines. One method, called in `_advance` before `run_steps`, only for a practice request in phase `run` with steps `[6]` and `trigger_approver.retrain=watcher`:
>    - Freeze the execution set from `ctx["params"]` first (localhost).
>    - If Chapter 13's outcome is `pending_approval` for Steps 3, 5, 6, write one bound request: `grade_reference` on the `sealed` block, `retrain_grade` from the cycle's own snapshot pointer, provenance `loop_trigger`. Note its path in the cycle folder, so a resume writes no second one.
>    - Call `_trigger_approval(self.watcher)` once per pass, also without a new request, so that `recover` runs.
>    - If the swap journal shows a `PROMOTED` model the checkpoint does not have: copy model, rows and record into the cycle folder (as `cmd_import_checkpoint` does), check the sums, write the checkpoint with this cycle's id, call `record_cooldown`.
>    - `run_steps` takes `survivors_scored` and `models_dir` from the checkpoint when its `cycle_id` is this cycle's.
>    - Any answer other than a live model: go on with `[6]`.
> 2. `agents/watcher_trigger_approval.py`, about 3 lines: `loop_trigger` is eligible only in a practice workspace.
> 3. `scripts/practice/run_practice_loop.py`, about 12 lines: setup also puts the first model, its record and its rows in `models/reinforcement` and `survivors_with_scores.json`.
>
> **Not touched:** `retrain_check.py`, `retrain_swap.py`, `watcher_dispatch.py`, `watcher_agent.py`, Chapter 13, the gate, `watcher_policies.json` (the switches are set in the practice workspace only).
> **Tests**, in `tests/test_practice_loop_item54.py`, with stand-in steps: trigger, retrain, next seal names the new model; refused retrain, old model seals; kill in a training, while going live (second retrain) and before the checkpoint is written, each goes on; no step resolves a rig; switch at `person` and replay mode byte for byte as before. Then run `test_watcher_trigger_approval.py` and `test_retrain_histories.py`, one at a time.
> **For the run, outside the repository:** at least 1,510 made-up draws before the first trigger, and the two missing flags in `practice_first.sh`.

No new gate, wait or setting. One new word, `loop_trigger`, is unavoidable: calling the request "accepted" would claim a check that did not run.
