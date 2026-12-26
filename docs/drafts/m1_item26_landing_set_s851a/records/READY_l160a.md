BUILT: yes

Base: `63c72d7dc130d791a54974583f5d7ef58e6820c1`. Job l160a, M1 item 26 with item 59, on top of `package_l158a.diff`.
Proof and scratch folders: none kept. `/tmp/l160a_base`, `/tmp/l160a_bt` and the `/tmp/l160a_*` logs were removed; the results stand below.

**What TFM does now that it did not do before:** with a live model there and no comparison at 100 possible, WATCHER refuses that retrain by itself, keeps the live model, records why and tells the owner once. Before, the request stood in his slot, or stayed open and was tried again.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

**Read this first**
- The first retrain after switching on is **refused** if the live model has no recipe, and READY_l158a says no model kept so far has one. The owner needs a live model with a recipe first (point 4). Every landing that changes a listed program or setting brings this back.
- Item 54 must still land before the switches go on.

## Prior record

Searches:
- `git ls-files | grep -iE "catalog.*\.md|TB_RULING.*|PROPOSAL_.*|CHAPTER_.*|_AUDIT\.md|TODO.*\.md|BACKLOG.*\.md|LEADS.*\.md|docs/exchange/.*\.md"` (682 files), with `grep -nEi "incumbent (stays|exists|is kept)|retain the incumbent|keep the incumbent|comparison cannot|B225|item 26\b"`. I read the first 30 hits as lines, not the documents around them.
- `git grep -nEi` on HEAD in `docs/*.md`, `CLAUDE.md`, `AGENTS.md` for `retrain_recipe`, `WITHOUT_RECIPE`, `Item 26: No`, `step2_apply.*recipe`: no hit.
- `READY_l158a.md`, whole.

| Item | Status |
|---|---|
| No comparison possible: live model stays, reason recorded | NEW in the tracked records; the owner's word of 2026-12-24 8:07 PM, as quoted in the brief. It replaces the waiting built in l158a |
| First deployment without a live model is its own case | NEW in the tracked records; the same word |
| An ordinary run or a landing changes the recipe | ALREADY RECORDED: READY_l158a, limits 2 and 4. The result is now a refusal, not waiting |
| Rows B129 and B225 (WATCHER as operator; who approves) | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:460`, `:559`. Not changed |
| Ruling changed | none found |

Not searched: `logs/` with the ruling files, the other `docs/drafts/` folders, git history, anything outside this worktree.

## The points

| Point | Result |
|---|---|
| 1. Live model there, no comparison possible | Built. Every such reason found before the first training ends as `CheckRefused` in one place, `agents/watcher_dispatch.py:540-547`. The sentence: "No comparison at 100 numbers was possible: *reason*. Nothing was trained; the live model stays." It stands in the decision's record and in the usual `RETRAIN_REFUSED` notice. The same request is not taken up again, also when the cause is gone |
| 2. No live model at all | Kept apart. No `best_model.meta.json` in the live folder: the request goes to his slot and `--approve` works with the switch at `watcher` (`agents/retrain_check.py:313`). His slot is now used for this only. A record that is there but damaged is point 1 (`:203-221`) |
| 3. Out | `WITHOUT_RECIPE`, the branch on the floor of 75 alone, its words in the printed line, and its test. The two numbers and their edges are unchanged |
| 4. A matching live model again | Answered below. No code |
| 5. Tests | Below |

Against l158a: program 45 lines in, 25 out; tests 52 in, 23 out.

**Three choices for the attack to look at**
1. "Any other reason" is taken at its word. A Step 2 pin that does not match, a reserved draw range, an unreadable input or a clone that fails used to keep the request open for a new try. With a live model there they now end it; the next trigger makes a new request. A safety stop or a busy run still only delays a request, as before.
2. A missing `loss_margin` or `broken_floor`, or `retrain_histories.mode` off, also ends the request (`agents/watcher_dispatch.py:619-621`). These keep their own words, `RETRAIN_SWAP_UNDECIDED: ...`. Before, the notice promised a recheck, but any change of the policy file closes the request anyway.
3. If something fails **after** a training has started, no comparison may exist either. That stays as in l158a: refused, live model kept, reason recorded.

## Point 4: how he gets a live model with a matching recipe

**Does `--approve` take a request after such a refusal, with the switch at `watcher`? No.** Nothing is put in his slot, so it prints "No pending approval request found" (`agents/watcher_agent.py:5866`). An older request of his own still in the slot is refused too (`agents/watcher_dispatch.py:427-429`). `--dispatch-learning-loop` does not help either: with histories on it needs a request, and `--retrain-request` is refused at `watcher` (`:1353`).

**Way A, one command, the switch stays at `watcher`:**

```
nohup python3 agents/watcher_agent.py --run-pipeline --start-step 3 --end-step 6 --params '{"step2_apply":"on"}' --force-step 3 --force-step 5 --force-step 6 > logs/recipe_run.log 2>&1 &
```

- Steps 3 and 5 both name `step2_apply` in their manifests, so both take it (`agent_manifests/full_scoring.json:128`, `reinforcement.json:205`; `agents/watcher_agent.py:2747-2756`).
- Step 5 then records the recipe WATCHER expects. `tests/test_retrain_swap.py:337` shows this with Step 5's real `main()` and the shipped manifest.
- It trains in the live folder on the history files that lie there, without the held-back check. It also runs Step 4.
- **It can miss.** If the training health check asks for a retry, WATCHER may change Step 5's settings, for instance the model family (`agents/watcher_agent.py:4819-4841`). The recipe then differs and the next retrain is refused again, by name.

**Way B, without such retries:** set `trigger_approver.retrain` to `person`, wait for the next Chapter 13 request, run `python3 agents/watcher_agent.py --approve`, then set it back to `watcher`. That retrain uses the request's own histories with `step2_apply` on, runs only Steps 3, 5 and 6, and records the matching recipe.

I ran neither way as a whole; both are read from the code, with the test named above. They hold until the next landing that changes the recipe.

## Tests

One file at a time, two threads, no GPU, no training. Highest memory 529 MB.

| File | Result |
|---|---|
| New and changed cases on the text of l158a | 7 failed, as they should |
| `tests/test_retrain_histories.py` | 160 passed |
| `tests/test_retrain_swap.py` | **60 passed, 1 failed** |
| `tests/test_watcher_trigger_approval.py` | 244 passed |
| `tests/test_watcher_safety_repairs.py` (a script) | 21 of 21 |

The one failure is the one READY_l158a names: `test_step6_loads_cpu_fixture[None]` stops with "Found no NVIDIA driver". This machine has no GPU driver. It has not been run on a machine with one.

- Point 1 has one test with five causes: recipe not kept, recipe changed, record damaged, other pin, clone failed (`tests/test_retrain_histories.py:1367`). Each cause is then repaired, and the same request still starts nothing.
- Point 2: `:1410`. The test of an uncommitted program (`:1431`) has the new wording.
- `test_owner_word_is_one_line` is gone with the constant.

**Fixed paths:** none of the four files names `/home/michael/distributed_prng_analysis`. `test_retrain_histories.py:29` and `test_watcher_trigger_approval.py:22` change into pytest's temporary folder, where their `daily3`, pointer, ledger and seal names lie. `test_retrain_swap.py` and `test_watcher_safety_repairs.py` name no such file; the latter works in its own `mkdtemp` folder (`:160`).

Both diffs were applied to clean files and gave this tree byte for byte. READY_l158a's other test results were not repeated; those files and the programs they test did not change.

## Limits

1. The real clone program, vote harness and Steps 3, 5 and 6 were not run with this code, as in l158a.
2. While the cause lasts, every new Chapter 13 request is refused and told again, once each. Such a refusal does not count toward the cap or the cooldown.
3. "No live model" means no `best_model.meta.json`. A model file without that record counts as none.
4. A program error of an unforeseen kind before training also ends the request with the live model kept, but in its own words, not in the sentence above.
5. Limits 3 and 5 to 9 of READY_l158a still hold. Limits 2 and 4 now end in a refusal; the remedy is point 4.

## Switching on 25 part b, 59 and 26 together

1. Land item 54 (`holdout_history` in `agent_manifests/reinforcement.json`), then this package.
2. **New: get a live model with a recipe** (point 4). Do it after those landings, because they change the recipe. Way A works before the switches are on. Without this step the first retrain is refused.
3. In `watcher_policies.json`, in one change:
   - `retrain_swap`: `holdback_draws` 300, `k_worse` 100, `k_broken` 300, `broken_floor` 75, `loss_margin` 10 (already so)
   - `trigger_approval_limits`: `max_streak` 3, `cooldown_graded_draws` 3 (already so)
   - `test_mode` and `auto_approve_in_test_mode` stay `false`
   - `retrain_histories.mode`: `off` to `on` (item 59)
   - `trigger_approver.retrain`: `person` to `watcher`, last (items 25 part b and 26)
4. The Step 2 pin must match the survivors file; otherwise the retrain is refused by name.
5. The first retrain is then the first real check. It prints one line of this form (numbers made up):
   `check: recipe same as live (sha 0123456789ab) | twin trained without the last 301 draws | 300-number pool: 90 of 300 (floor 75) | 100-number pool: 30 of 300, same recipe, difference 0 by construction | verdict: not refused`
   and then `promoted (4 files, record sha ...)`.
6. If it says "No comparison at 100 numbers was possible: ...", the live model stayed. Repair what it names, or make a matching live model again (point 4).

**What technically forbids shipping them on:** item 54 is not on `63c72d7`. Without step 2 nothing breaks, but no retrain goes live.

Next: a Claude attack, then Gemini, then the owner's landing. `agents/watcher_agent.py` must be landed by hand (READY_l158a, on `scripts/owner_land.py:86`).
