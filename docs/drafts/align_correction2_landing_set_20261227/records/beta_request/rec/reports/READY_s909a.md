# READY s909a: Correction 2, tested through every road, practice only

**What TFM can do now that it could not before (once landed):** in a practice workspace set up with `sequence_alignment practice`, every survivor meets each draw with the same output in Step 3's inputs, its training target, Step 6's vote and seal, the retrain's check, the attribution, the retrain and the next vote. This was shown through the real functions. Off, the outputs of a run are main's, byte for byte.
Base: b60eb432e11405498bab9aee888e4f0596e01c26 (`git rev-parse --short=7 HEAD` = `b60eb43`), then row/1, row/2, row/3, row/5, then the draft (`c0289bbdec46`), all applied clean. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. Proof and scratch folders: `~/s909a_work` on the Kamrui (two `git archive` trees, logs, probe), removed at the end. Nothing was blocked or refused. No process was stopped for memory; the highest peak was 1.8 GB (`test_e2e_vote_ordering`).

## Beta's four points

**(1) Every road, with its test** (T = `tests/test_sequence_alignment_s909a.py`; PATH_TABLE_lead numbering):

| # | Road | State | Test |
|---|---|---|---|
| 1 | Set-up, one session | yes | `test_play_once` 59/59 (flag off); one-session set-up **not run** (see 4) |
| 2, 8, 16, 17, 27 | Step 2, 14 global inputs, grading, Ch13 count, selfplay trainers | not affected | by reading (no output laid on a draw) |
| 3, 4 | Step 3 inputs, target | yes | T `test_chain…` (input and target stations); off: probe `step3_rows.json` |
| 5 | Step 3 one by one | stops | by reading (`raise` when places are set) |
| 6, 7 | Merge, worker; rows without a place | **closed here:** Step 5 makes no model from them | T `test_step5_refuses_rows_without_place` |
| 9 | Steps 4, 5; record names the rule | yes | guard tested; the record line itself **not run** (no training) |
| 10, 11 | Step 6 rows, vote | yes | T chain (vote, next vote); off: probe `step6_pool.json` |
| 12 | Bare seeds | cannot come (`_load_scored_rows` refuses non-dicts); mixed ones refused | T `test_rows_without_place_and_bare_seeds` |
| 13 | Next draw: Step 6, set-up, control pools | yes | T `test_next_draw_of_one_session`; `test_practice_random_control` (same reds as base) |
| 14 | Loop's second next-draw (`watcher_loop.py:2806`) | **closed here** | T `test_next_draw_of_one_session` (both places, by source) |
| 15 | Seal's skips | the gap | T chain (`seal_skip`) |
| 18 | Retrain, steps 3 and 5 in the clone | yes | T chain (retrain, moved split); T `test_retrain_clone_keeps_the_setting` |
| 19 | Retrain check votes | yes | T chain (`check`, `full_vote_matrix`) |
| 20 | Harness record of skips | **closed here:** names the gap | by reading (2 lines) |
| 21 | Harness arm `per_skip` | **closed here:** refused | T `test_other_vote_programs_refuse` |
| 22 | Recipe, swap | yes | probe `recipe.json` (off); `test_retrain_swap` (same red as base) |
| 23 | Attribution's votes | yes | T chain (`loop_attribution.explain` up to LL-8's matrix) |
| 24 | Console's rebuilt ranking | through 19 | **not run** (see 4) |
| 25 | Other vote programs | **closed here:** each refuses | T `test_other_vote_programs_refuse` (screen and harness run; miss report and ranker by source) |
| 26 | Walk-forward gate driver | named limit | none |
| 28 | Old programs outside the loop | not reached | none |
| 29 (NEW) | WATCHER's loopback (`watcher_agent.py:1402`, `:1425`), the gate's Step 3 rebuild (`walk_forward_gate_apply.py:1244`), Ch13's per-survivor attribution (`chapter_13_orchestrator.py:1113`) | read seeds or features only, or move files: not affected | by reading |

Missing roads that lay a survivor on draws: **none found** beyond the 28. Row 29 adds three readers of the scored file, none affected.

**(2) The chain, station by station** (`test_chain_same_draw_same_output_everywhere`): made-up one-session draws, 5 survivors in 4 trials and 3 windows. There is a constant survivor that hits every draw, a constant one that ends on 6 misses, a variable one that ends on 5 misses, a variable one that passed by chance, and a constant one in the middle of the file. A bare entry sits beside it in Step 6's input, and it is ranked last and left out of the pool. At each station the output used is compared with REF, a plain loop over java_lcg written from the rule in words: walk (last hit, its output, gap); Step 3 input matrix; target; `holdout_hits`; Step 6 vote; seal (seeds, gaps); attribution's matrix; retrain with the split moved by 4 draws (inputs, target, and every shared draw against cycle 1); the retrain's check; the next vote. **0 differences.** Protected and not lost (3:18 PM), with Step 1's own split: cycle 1 (125 draws) makes inputs only from draws before its split, and its target is its holdout. It never sees draw 125, which it is judged on. Cycle 2 (126 draws) trains with draw 125. A planted leak and a planted permanent exclusion are each caught.

**(3) Real draws unchanged, how shown.** `logs/offmain_probe.py` ran the real functions once in the tree without the draft and once with it, on made-up two-session data, with no marker and with an old practice marker. 17 of 18 files are equal byte for byte (`logs/offmain_*.sha256`, `logs/offmain_diff.txt`): Step 3's jobs file and chunks, its console output, its scored rows (timestamp removed), Step 6's pool (seal input), the harness's vote matrix and `per_skip` arm, the next draw, and the recipe's contents. The 18th is the recipe's program sums: they differ for the 4 changed Step 3/5 programs, as with every landing that touches them (item 26). **So after the landing, the first item 26 check against a live model made before it says "the recipe has changed".** That is existing behaviour, but it reaches real runs too. A real workspace that asks for the setting is refused (`test_real_or_unset_workspace_is_off_or_refused`). Also checked: retrain histories 257/257 and play_once 59/59 in both trees; vote ordering is the same in both.

**(4) Limits, assumptions, not run.**
- **Not run: the practice loop with a retrain, the control pools and the attribution on a one-session stream, and the console's rebuilt ranking.** Practice set-up git-clones its source tree (`scripts/make_loop_workspace.py:251`). A `git archive` tree is not a checkout, and this job may not commit or clone. In both trees, 62 of 74 item 54 tests and 14 of 34 random-control tests fail at that step, with the same text.
- Not run: Step 6's CLI refusal of a two-session history with places; the model record's `sequence_alignment` line (needs a training); `retrain_check._live_seen`'s comparison sentence; the JS of `console_limitation.diff` (no `node` here; the Python part compiles).
- Assumptions: the miner's `generator_phase` is 0 (not saved in the row); constant skips searched are 0 to 16 (others refused by name). Trailing misses: true gap uniform 0 to 10, 400 survivors per case, the hybrid kernel's walk; not filtered by threshold (my reconstruction of the advisor's set-up).
- Limits in words: a later window search inside an aligned practice could choose another session, and Step 3 then refuses. The gate's driver (26) has no practice marker. A vote for a draw before a survivor's last hit is refused, not laid. With `--record-training-input off` Step 6 binds rows by count only. A gap that keeps changing loses its place after a few draws. With today's search limits (place to 100, size to 50) the fewest draws behind a window, 51, is never short; a search over the whole history would reach it, and Step 3 then stops.

## Prior record
Searches, worktree at `b60eb43`: `grep -rln "sequence_alignment"` and `grep -rlniE "correction 2|behind the window|own place"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. The hits are those of s908a (TODO B118, a false match; `X-ALIGN-WF_R1…:45`, "correction 2, not built"). The code was searched as in the road table.
- Setting, walk, rule, refusals, Step 3/6/harness/attribution/recipe roads: **ALREADY RECORDED** (`draft/READY_s908a.md`, `ORDER_s905a.md`, `ORDER_s908a.md`).
- `offset = train_history_len` replaced for practice only: **CHANGES A RULING** (`TB_RULING_WINDOW_ANCHOR_SEQUENCING.md:55`). The order says Beta's texts of 12:15, 2:24 and 3:10 PM, posted by the owner, are that ruling.
- Open places 14, 20, 21, 25, 6/7 closed; road 29; the recipe after landing; the git-checkout block on the practice-loop test: **NEW**.
- Not searched: git history, the hosts, ser8, the private repository, project files outside it.

## What a test found wrong, and how it was mended
1. **Draft fault, control pools:** `random_control.seal` now reads `ws.marker`. The workspace stand-in of `test_practice_random_control.py:197` had none, so 18 seal tests went red only in the draft tree. A real `Workspace` always has a marker, so the stand-in gets `marker={}` (one test line). Since then the reds are identical to base.
2. **Off was not main:** in an old practice workspace, Step 3's job generator imported the loop module and printed one more INFO line (probe). It now reads the marker first and returns `off` when the marker does not name the setting (5 lines).
3. **Rows without a place (6/7):** in the draft, Step 5 made a model from them and Step 6 voted the old way. Now Step 5 refuses before the optimizer is made. Step 6 binds rows to the model by sha256 (`_w2_training_input_binding`).
4. **14, 20, 21, 25** were open in the draft (no test needed to find them); closed with 1, 2, 3 and 3×3 lines.
Faults in the draft found by a test: 2 (items 1 and 2).

## Lines, file by file (`logs/line_count.txt`, by Python's parser: code, not blank, comment or docstring)
`utils/sequence_alignment.py` 182, `full_scoring_worker.py` 36, `agents/watcher_loop.py` 27, `generate_step3_scoring_jobs.py` 24, `prediction_generator.py` 20, `run_practice_loop.py` 20, `meta_prediction_optimizer_anti_overfit.py` 15, `play_once.py` 15, `survivor_scorer.py` 10, `e2e_vote_harness.py` 9, `retrain_check.py` 6, `retrain_swap.py` 6, `loop_attribution.py` 5, `pool_contract.py` 3, `e2e_miss_report.py` 3, `e2e_step5_ranker.py` 3, `utils/step1_screen.py` 3, `random_control.py` 1: **388 in 18 files**. Tests are not counted: the new file and one line. `console_limitation.diff` is separate: 3 lines in the importer, 2 in the page.

## Reconstruction and hypothesis
Reconstruction, exact: the kernel's walk inside the window, made again. It equals a plain step-by-step walk in **533 of 533** comparisons (constant and variable, forward and reverse, counts, last hit, output, gap). The saved counts must match, or Step 3 stops. Hypothesis: behind the window, gap + 1 outputs per draw from the last hit (`last_hit_most_frequent_gap.v1`, `"status": "hypothesis"` in every record). Trailing misses 0 to 4: **100.0 / 94.8 / 85.5 / 80.0 / 68.8 %** right at the first draw behind the window (advisor: 99.7/94/85/77/70). Not counting the misses gives under 5 % (red). Nothing here measures hit rate.

## Tests (one file at a time, both trees; reds compared by text)
Green in the draft tree: T 28/28; `test_retrain_histories` 257; `test_play_once` 59; `test_e2e_vote_ordering` 6/6 gates, 3/3 mutants; `test_console_map_practice` OK (2 skipped).
Red in both trees with the same text, all from this environment: `test_retrain_swap` 1 (no NVIDIA driver); `test_loop_attribution` 1, `test_practice_loop_item54` 62, `test_practice_random_control` 14 (not a git checkout); `test_practice_streams` 2 (not a git repository, pinned base); `test_watcher_loop_lane_a` 1 (`git show 2eb65de`); `test_e2e_vote_harness` G19 and M25 (`cannot read prediction_generator.py at 50cd683`).
Planted faults, **10 of 10 caught**: gap for gap + 1; start at the walk's last place; tie to the first; rows counted from the file's first row; the wrong row after a skipped survivor; the setting lost on the road to a retrain; vote, target, check and attribution each sent back to the old counting. A planted leak and a planted permanent exclusion are also caught.

CORRECTION 2: program lines 388, files 18; roads in the table 29, missing ones found 0 (3 readers added, not affected); off is main byte for byte yes (recipe program sums differ for the 4 changed programs, by design); chain, same draw same output at each station yes; protected yes; not lost yes; walk equal 533 of 533; trailing misses 0 to 4: 100.0/94.8/85.5/80.0/68.8; survivors dropped 0; practice loop with a retrain green no (not run: set-up needs a git checkout, which this job may not make); planted faults caught 10 of 10; tests green 5 files, red 7 files (each the same as base, cause: no NVIDIA driver 1, not a git checkout 3, git history 3); faults found in the draft 2; owed: practice loop with a retrain on a one-session stream, console rebuilt ranking once, Step 6 CLI two-session refusal, Step 5 record line, JS check of console_limitation.diff, attack, Beta; package sum 753ca00cd6ee
