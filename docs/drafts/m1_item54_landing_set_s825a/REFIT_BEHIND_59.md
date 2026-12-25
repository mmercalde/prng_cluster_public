# M1 item 54: where it meets item 59, and how to lay it behind item 59 (s825a, 2026-12-24)

## Prior record

- Searches: `git ls-tree -r --name-only HEAD -- docs/exchange docs/drafts | grep -ciE 'item54|i54'` (0); `/bin/grep -rlE 'ITEM54|item 54|run_practice_loop|B234'` over the record set (only `docs/exchange/to_beta/X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md:113`, `:130`, item 47's own notes on two places item 54 also changes). Full list: `REPORT_s825a.md`, "Prior record".
- Item 59's landing set (`docs/drafts/m1_item59_landing_set_s820a/`, as given to s825a in `i54/model/` and `i54/before/i59_landing_paths.txt`) is the source for item 59's side. **Item 59's package itself was not given**; its places below come from its READY and its path list.
- Labels: the three shared files: ALREADY RECORDED from item 54's side (`READ_l148a.md`, point 6, and RUNS WANTED R3); the steps below: NEW. Changes a ruling: none.
- Not searched: item 59's package, item 47's package (only its request on main), the host beyond this worktree, the private repository.

## Order

**Lead, 2026-12-24:** the package has nineteen paths now; the three new ones (`agent_manifests/reinforcement.json`, `tests/test_b35_step2_pin_default.py`, `tests/test_item41_watcher_step2_argv.py`) are not in item 59's path list. Where a step says 16 files, take 19.

- **Item 59 ready and item 54 ready at the same time:** item 54 lands **behind** item 59, refitted by the steps below.
- **Item 59 late:** item 54 lands first, on main as it is then (`package_i54_land.diff` as it is). Item 59 is then refitted behind item 54, by the same steps with the names swapped (its own registered hunks remade, its undo line placed before `_lp54_undo`).
- Either way l148a's R3 runs on the tree with both: `tests/test_why_report_flags.py` and `tests/test_b140_loop_staged_name.py`, each alone, in a fresh clone.

## The three shared files, by function and line

Lines are `1b618e0` (HEAD) → `1b618e0` + item 54. Item 59's places are those of its READY on its own tree (`7569cf9` + part b + item 59; part b changes none of the three, so `1b618e0` = its base for them: `6b97418a…`, `bee74017…`, `2d6aec88…`, equal to item 59's list).

### `agents/watcher_agent.py` (6004 → 6046 lines; item 59: 6004 → 6024)

| Item 54 hunk | Function | HEAD lines → after | What it does |
|---|---|---|---|
| 1 | module top, the "Preflight Check Integration" `try` | `:86-92` → `:89` | imports `named_step_inputs` with `PreflightChecker` |
| 2 | `WatcherAgent._run_preflight_check` | `:2566`, `:2576-2582` → `:2566`, `:2579-2580` | takes `params` and passes them to `check_all` for Steps 2-6 |
| 3 | `WatcherAgent.run_step` | `:2692-2699` → `:2693-2737` | reads the manifest defaults before the preflight and checks named inputs (`named_step_inputs`) |
| 4 | `WatcherAgent.run_step` | `:2728-2758` → `:2766-2776` | the old manifest read after the preflight, taken out (moved up in hunk 3) |
| 5 | `WatcherAgent._hand_down_rig_profile` | `:3877-3886` → `:3895-3907` | drops an inherited `TFM_EXECUTION_SET_NODES`; a partial frozen set hands its node names down |
| 6 | `main()`, after the `WatcherConfig` is made, before "Handle halt commands" | `:5650-5655` → `:5671-5692` | the practice branch of `--approve-loop` / `--reject-loop` |

Item 59 in this file (its READY): the option `--retrain-request` (`:5579` on its tree) and its refusal with the switch off, `retrain_option_error` (`:5634` on its tree), both in **`main()`**, both above item 54's hunk 6 (`:5650` on HEAD; item 59 adds 20 lines, all in this file's argument and dispatch part as its READY names them). **The nearest meeting place is hunk 6**: if item 59's lines sit within two lines of `:5650-5655` the hunk moves or fails. Hunks 1 to 5 are 2,800 lines and more away from `main()`; item 59 names nothing there.

Also in this file, not item 59: item 47 changes the `check_all(step, ...)` line (`X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md:130`, its `:2607`), the line of hunk 2. Whichever of 47 and 54 lands second is refitted at hunk 2 the same way.

### `tests/test_why_report_flags.py` (2215 → 2373 lines; item 59: 2215 → 2322)

| Item 54 hunk | Function | HEAD lines → after | What it does |
|---|---|---|---|
| 1 | after `_b143_b144_undo` (`:1863`) | `:1870-1872` → `:1873-2028` | `LP54_HUNKS` (the WATCHER hunks above as registered text, seven `@@` blocks: hunk 2 is two, `:1875-2019`) and `_lp54_undo` (`:2021-2028`) |
| 2 | `test_argv_builders_unchanged` | `:1873-1875` → `:2030-2034` | `watcher_source = _lp54_undo(watcher_source)` as the first undo, before `_b109_round_a_undo` (`:2033`) |

`_lp54_undo` matches each registered hunk by its whole text, context lines included, and needs exactly one match (`:2023-2028`); the `@@` line numbers are not used (`_patch_hunks`, `:555-566`). Item 59 adds its own undo blocks to this file (+107 lines, its READY "Landing order" step 2).

### `tests/test_attack_s467a_b143_b144.py` (250 → 251 lines; item 59: 250 → 250)

| Item 54 hunk | Function | HEAD line → after | What it does |
|---|---|---|---|
| 1 | `test_hold_c4_undo_gives_the_base_watcher_exactly` (`:226`) | `:237` → `:238` | `live = T._lp54_undo(live)`, first in the undo chain, before `T._b109_round_a_undo(live)` |

Item 59 changes a line of this file in place (its line count stays 250); its READY names "the undo blocks" of this file and of `tests/test_why_report_flags.py` as the first place items 47 and 59 meet.

## The steps, when item 59 is on main first (main = `M`)

Done by the lead or a builder in a fresh `git archive M` tree after `git init`; the finisher checks the result. No step changes a `+` or `-` line of item 54 except the registered text in step 4.

1. **Is a refit needed?** `git apply --check -v --whitespace=error-all package_i54_land.diff`. If it prints no "offset" or "fuzz" and exits 0, and the 13 files item 54 modifies hash on `M` as on `1b618e0` except the three shared files, go to step 4 at once: `tests/test_why_report_flags.py` is still made anew (step 4), because its registered text must be the diff on `M`.
2. **A hunk that moves or fails.** For each shared file `F`: `git merge-file -p <F on M> <F on 1b618e0> <F on 1b618e0 + item 54>` (the R2 request's way for `agents/watcher_loop.py`, `X-M1-ITEM54_R2_ALPHA_REVIEW_REQUEST_practice_loop_final.md`, "How R1 was laid on this base"). With no conflict, the output is the refitted file. **On a conflict, stop**: the conflict goes to the lead with both texts; nobody resolves it by hand in the landing tree. The other 13 paths are not changed by item 59 (its path list) and are taken byte for byte from `1b618e0` + item 54.
3. **Where hunk 6 meets item 59's `main()` lines,** the merged order must keep item 54's practice branch after `WatcherConfig` is built and before "Handle halt commands", as on `1b618e0` + item 54 (`agents/watcher_agent.py:5671-5692`), whatever item 59 put above it.
4. **Make the registered hunks anew.** On the refitted tree, `git diff -U2 M -- agents/watcher_agent.py` gives item 54's seven hunks on `M`. Write them into `LP54_HUNKS` (`tests/test_why_report_flags.py:1875-2019`), one Python string per line, in the same order, the `@@` lines included. Each hunk must match exactly once in the refitted WATCHER (`_lp54_undo` asserts it, `:2025`); where it does not, widen that hunk's context by one line. The present list is this form already, checked by s825a with a text script: it equals `diff -U2` of `agents/watcher_agent.py` from `1b618e0` to `1b618e0` + item 54, line for line, except that the `_hand_down_rig_profile` hunk carries one more context line at each end (three, not two). Item 59's registered blocks stay as item 59 wrote them.
5. **The undo order.** The last landing comes out first. In `test_argv_builders_unchanged` and in `test_hold_c4_undo_gives_the_base_watcher_exactly`, `_lp54_undo` is the first call, before item 59's undo call and before `_b109_round_a_undo`. If item 59 put its own call first in either function, item 54's line goes above it.
6. **Prove that no added or removed line differs.** For each of the 16 files, list the `+` and `-` lines in order (no `@@`, no context, no `+++`/`---`) of `package_i54_land.diff` and of `git diff M <refit tree>`, and compare the two lists by sha256, as round A did (`docs/drafts/b129_round_a_refit_s798a/PLUS_MINUS_PROOF.txt`):
   - 15 files: the lists must be equal.
   - `tests/test_why_report_flags.py`: the lists may differ only in the lines of `LP54_HUNKS` (the registered text of step 4) and, if step 5 moved it, the one `_lp54_undo` call line. Every other `+` and `-` line equal. Write the differing lines out in full in the proof file.
   - Keep the proof as `PLUS_MINUS_PROOF.txt` in this folder; it becomes a path of the landing (add it to `landing_paths.txt`, `landing_list.txt` and `SHA256SUMS`).
7. **New sums.** The three shared files get new sha256 and line counts in `landing_paths.txt`; the other 13 keep theirs. `package_i54_land.diff` is replaced by `git diff M <refit tree>` for the 16 paths, and its sum changes in `SHA256SUMS`.
8. **Run first:** `tests/test_why_report_flags.py`, `tests/test_attack_s467a_b143_b144.py` (it needs git history: a clone, not an archive tree) and `tests/test_b140_loop_staged_name.py`, each alone, on the refit tree, before the rest of `PROOF_LIST_i54.md`.
9. **The to-do and the ledger** are remade on `M` by hand: `READY_i54_land.md`, "Landing order", steps 3 and 4.

## Items 50 and 6, if they land first

Neither changes a file of this package (`i54/before/i50_landing_paths.txt`, `i6_landing_paths.txt`).

- **Item 50** changes `.gitignore`, `agent_manifests/prediction.json`, `agents/watcher_applied_types.py`, `models/model_factory.py`, `prediction_generator.py`, five test files and documents, and `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`. Shared with this set: the to-do and the ledger only (redo by hand). Of its tests, `tests/test_b35_step2_pin_default.py` is on this proof list (line "needed first"): run it on the tree with both.
- **Item 6** changes `daily3_scraper.py`, **`scripts/stage_release.py`**, `utils/owner_notice.py`, `utils/scraper_guards.py`, five test files, documents and `docs/TODO_CONSOLIDATED.md`; no Gemini ledger line (Beta's are on main). Shared with this set: the to-do only. **But `scripts/practice/run_practice_loop.py` imports `scripts/stage_release.py` and calls its private helpers** (`k3._write_new_file`, `k3._replace_file`, `k3.stream_paths`, `k3.read_pointer`, `k3.STREAM_ID_RE`, `k3._vault_reader`, `k3.do_stage`; `scripts/practice/run_practice_loop.py:22`, `:124`, `:164`, `:175`, `:189`, `:211`, `:214`, `:232`, `:247`, `:480`, `:563`), and `agents/watcher_loop.py` imports `_release_lines`, `guard_root` and `read_pointer` from it (`:413`, `:1444-1459`). If item 6 lands first, `tests/test_practice_loop_item54.py`, `tests/test_practice_streams.py` and `tests/test_item54_inputs.py` run on the tree with both before this landing. Item 6's diff was not given; whether it changes those helpers was not read.

Nothing here measures hit rate.
