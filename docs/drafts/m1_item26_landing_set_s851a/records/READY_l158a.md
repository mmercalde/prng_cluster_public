BUILT: yes

Base: `376c101c1728cafae594f141fea78eb6b6101ff0`. Job l158a, M1 item 26, with item 59.
Proof logs and scratch folder: none kept. They were in `/tmp/l158a_base`, which was removed at the end. The results stand below.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw. This check only refuses. A model that gets through is "not refused", no more.

**Read this first**
- All nine points are built. Two trainings for a pass, one for a refusal. The live folder is whole after a kill in each of 12 places and a second start.
- Steps 3, 5, 6, the vote harness and the clone maker were stand-ins, as ordered. **The real clone program and the real harness were never run with this code.** Their argument names were compared with both programs' parsers, no more.
- It is larger than you asked for: 628 added lines of program since `package_lv26.diff`, not about 150. Most of it is `agents/retrain_check.py` (421 lines): the clone, going live and finishing after a kill, which lv26 did not have.
- **Item 54 must land before the switches go on.** Without it Step 5's manifest has no `holdout_history` and every such retrain is refused.
- The first retrain after the switch-on will wait for you, because no model kept so far has a recipe.

## Prior record

Searched with `git ls-files | grep -iE "catalog.*\.md|TB_RULING.*|PROPOSAL_.*|CHAPTER_.*|_AUDIT\.md|TODO.*\.md|BACKLOG.*\.md|LEADS.*\.md|docs/exchange/.*\.md"` (680 files; the second round added `CONTRACT.*\.md`), each with `grep -nEi`:
`broken_floor|75 hits`, `loss_margin|10 fewer`, `retrain_recipe|recipe of the live|same recipe`, `incumbent`, `twin`, `PROMOTING`, `holdback_draws|300 held`, `make_loop_workspace`, `step2_apply`, `B225`, `item 26\b`, `swap.{0,40}(model|sidecar)`, `(clone|staging).{0,40}(retrain|model)`, `retrain.{0,60}(300|held.back|holdback)`, `partial(ly)? (promot|swap)`, `torn`. I read the first hits of each, not every hit. Also read: the inputs of this job (l109a, l114a, l123a, WAY_item26, POINTS, READY_lv26).

| Item | Status |
|---|---|
| Floor 75 and margin 10 | NEW in these records; the owner's words of 2026-12-24 7:11 PM. lv26 already held the two settings |
| Recipe in the model's record; going live by journal; finishing after a kill; waiting for the person | NEW. `git grep` on HEAD finds no `retrain_recipe` or `retrain_check` |
| Held-back check named as item 26 | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:460` (B129), `:559` (B225) |
| An answer without a draw refuses every later draw, or is overlooked after a regrade | ALREADY RECORDED: l109a BREAK 1 and GAP 1; `docs/exchange/from_gemini/X-M1-ITEM25B_R2_GEMINI_REVIEW.md:20`, `:57-76` |
| `test_watcher_safety_repairs.py` red with item 59 | ALREADY RECORDED: l123a GAP 1. Closed here |
| Walk-forward gate has its own retrain case with 300-draw blocks | ALREADY RECORDED: `X-WF-GATE-RETRAIN_R1`. Another thing; not used and not changed |
| Ruling changed | none found |

Not searched: the other `docs/drafts/` folders, repositories outside this worktree, git history beyond a message search.

## The nine points

| Point | Result |
|---|---|
| 1. Two settings | Built. `watcher_policies.json:68-69`. 74 refuses, 75 passes, 11 fewer refuses, 10 fewer passes: `tests/test_retrain_swap.py:276`. Printed and recorded words are "not refused", "refused: broken", "refused: worse", "not decided". The old comparison's inner status is still `pass`; it is not shown |
| 2. Recipe | Built. Step 5 writes `data_context.retrain_recipe` (`meta_prediction_optimizer_anti_overfit.py:4742`, `:5067`, `:5184`), also in every child of a comparison run. It covers the survivors file, the Step 2 pin, the settings of Steps 3 and 5 and 15 program entries (`agents/retrain_swap.py`, `PROGRAMS`), not the commit. Step 5's real `main()` with the shipped manifest gives exactly the recipe WATCHER expects; `--test-holdout 0.3` gives another (`tests/test_retrain_swap.py:337`). Equal recipe: one twin, and the record says "same recipe, difference 0 by construction" |
| 3. Recipe different or not kept | Built. No step runs, the request goes to his slot, he is told once with the one sentence, and `--approve` works while the switch stays at `watcher`. His word changes one line: `agents/retrain_check.py:26`, `"person"` or `"floor"` |
| 4. Clone | Built. `scripts/make_loop_workspace.py create --shared`, beside the live folder as `<live>_retrain_<approval id>`; inputs copied and their sums compared. New: if the live folder holds a listed program or setting that is not committed, the clone differs and the retrain is refused **before** any training. The record holds one sentence on what the search read, or "not known" |
| 5. Whole or not at all | Built. `PROMOTING` with the sums, then model, Step 3's binding file, scored rows, record last, then `PROMOTED`. The binding is a fourth file, because Step 5 refuses scored rows without it. A half-copied folder is refused by Step 6 until the next start has finished it. Only this request's clone is removed, by its full name |
| 6. Ranking | Built. From the full vote; 299 numbers with a vote: "not decided", live stays. Both counts are printed and stand in the decision record |
| 7. B225 BREAK 1 | Closed for his rejection (`agents/watcher_trigger_approval.py:282-289`). lv26's fix made one rejection without a draw stop every later draw for ever. Now it stops draws up to its own date (UTC) and none of a later date |
| 8. By run | Built, through WATCHER's one entry `_scan_watcher_requests`. `tests/test_retrain_histories.py`: goes live `:1322`, refused `:1346`, waits `:1361`, uncommitted program `:1389`, one line `:1405`, stop between parts `:1419`, real kill in 12 parts and second start with live bytes compared `:1436`. **Trainings: 2 for a pass, 1 for a refusal.** One training is one Step 3 with one Step 5 |
| 9. `step2_apply` | Built. The request's own parameters carry `on` for Steps 3 and 5 (`agents/watcher_dispatch.py:472-475`); no manifest is changed |
| Item 59's one line | Done, alone in `item59_one_line.diff`; it applies on the lv26 tree |

## Tests

One file at a time, two threads, no GPU, no training. Highest memory 621 MB.

| File | Result |
|---|---|
| `tests/test_retrain_histories.py` | 157 passed |
| `tests/test_watcher_trigger_approval.py` | 244 passed |
| `tests/test_retrain_swap.py` | **60 passed, 1 failed here** (see below) |
| `tests/attack2_item7/test_gate_core.py` | 39 passed, 1 skipped, also with the dispatcher loaded first. With `utils.gate_reservation` loaded early, as the old line did, exactly five fail; so the one line was the cause. The file must run with a base folder outside `/tmp`; inside `/tmp` the same five fail for that reason alone |
| `tests/test_watcher_safety_repairs.py` (a script) | 21 of 21 |
| `tests/test_attack_s467a_b143_b144.py`, `tests/test_why_report_flags.py` | 26 passed; 32 passed |
| `tests/test_b196_compare_test_holdout.py`, `tests/test_b119_compare_k_folds.py`, `tests/test_b136_step5_all_families_failed.py` | 26, 7 and 210 passed |

**The one failure:** `test_step6_loads_cpu_fixture[None]`. This job has no GPU driver, and Step 6 asks for the GPU whenever `cupy` can be imported (`prediction_generator.py:57`, `:704`, not changed here). With `cupy` hidden the test passes (4 of 4). It has not been run on a machine with a GPU.

**Tests I changed, for the attack to look at:**
- `test_watcher_trigger_approval.py`: the made-up draws were dated 2030 and the answers to them earlier. The draws are now dated 1999, because the new rule compares the two dates.
- `test_retrain_histories.py`: seven older cases expected a refusal for `step2_apply` off; point 9 reverses that. One case for the removed refusal is gone.
- `test_watcher_safety_repairs.py`: the counted stop checks go from 7 to 8. The new one stands before the Step 6 that follows a finished promotion.

**Fixed paths:** no file run names `/home/michael/distributed_prng_analysis`. `daily3` stands in `test_retrain_histories.py` as part of made-up file names below pytest's temporary folder (`monkeypatch.chdir`). `test_why_report_flags.py:428` and `:1189` name "pointer" and "ledger" in quoted text only. Not run: `tests/test_item4_step2_reach.py` (a script that unpacks a whole tree and fits models) and the full suite.

**Packages:** `package_l158a.diff` applies on the files of `376c101` and gives the 15 files of this tree byte for byte; `delta_since_lv26.diff` does the same on lv26. `package_i54_land.diff` still applies on top. `agents/watcher_agent.py` (item 59's bytes) must be landed by hand (`scripts/owner_land.py:86`).

## Limits

1. The real clone program, harness, Steps 3, 5 and 6 were not run with this code. That Step 3's local jobs run inside the clone is known by reading only.
2. An ordinary run has `step2_apply` off, so its recipe differs from the retrain's. After such a run the next retrain waits for him. A retrain he approves by hand records the matching recipe.
3. The retrain he approves by hand trains in the live folder, as today, without this check.
4. Any landing that changes a listed program or setting makes the next retrain wait for him.
5. Step 3's settings are read from its manifest. A run of Step 3 by hand with other settings is not noticed.
6. The dataset file stores evening before midday, so the twin may leave out 301 draws. The last 300 are judged.
7. His approval without a draw can still lose against a later grade time, and WATCHER could then retrain a second time. B225 orders only the rejection.
8. If `state.json` in the approval folder is damaged during going live, the finish waits for its repair. Step 6 refuses the folder meanwhile.
9. The other open findings of l109a, l114a and l123a stay as they were, except those named above.

## Switching on 25 part b, 59 and 26 together

1. Land item 54 (`holdout_history` in `agent_manifests/reinforcement.json`), then this package.
2. In `watcher_policies.json`, in one change:
   - `retrain_swap`: `holdback_draws` 300, `k_worse` 100, `k_broken` 300, `broken_floor` 75, `loss_margin` 10 (already so)
   - `trigger_approval_limits`: `max_streak` 3, `cooldown_graded_draws` 3 (already so)
   - `test_mode` and `auto_approve_in_test_mode` stay `false`
   - `retrain_histories.mode`: `off` to `on` (item 59)
   - `trigger_approver.retrain`: `person` to `watcher`, last (items 25 part b and 26)
3. The Step 2 pin must match the survivors file; otherwise the retrain is refused by name.
4. The first retrain waits and tells him: "The live model's recipe is not kept or has changed, so the 100-number comparison cannot be made; this retrain waits for your approval by hand." He approves it with `--approve`; its model then carries the recipe.
5. The next retrain is the first real check. It prints one line of this form (numbers made up):
   `check: recipe same as live (sha 0123456789ab) | twin trained without the last 301 draws | 300-number pool: 90 of 300 (floor 75) | 100-number pool: 30 of 300, same recipe, difference 0 by construction | verdict: not refused`
   and then `promoted (4 files, record sha ...)`.

**What technically forbids shipping them on:** only that item 54 is not on `376c101`. With item 54 landed first, I know of no other technical bar. Limit 1 means the first practice run is also the first real run of the clone and the harness from this code; if either fails, the live model stays.

Folders made and removed: `/tmp/l158a_base`, the test folder `bt_tmp` in this directory, and the `__pycache__` folders in this worktree. Pytest's own temporary folders in `/tmp/pytest-of-michael` are shared with other jobs and were left.
