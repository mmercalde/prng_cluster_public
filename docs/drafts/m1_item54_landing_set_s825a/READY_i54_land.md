# M1 item 54: landing set (s825a, 2026-12-24)

## Prior record

**Searches run** (s825a, worktree HEAD `1b618e0`, first command `git rev-parse --short=7 HEAD` printed `1b618e0`). "The record set" = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (the `TB_RULING_*` glob also covers `docs/TB_RULING_REQUEST_*`).

- S1 `/bin/grep -rlE 'ITEM54|item 54|run_practice_loop|B234' <the record set>`: one file, `docs/exchange/to_beta/X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md` (`:113`, `:130`: item 47's notes on the `check_all(step, ...)` line of `agents/watcher_agent.py` and on `tests/test_why_report_flags.py`, which item 54 also changes). Read at those lines. No row, ruling, request or review of item 54 is on main.
- S2 `/bin/grep -nE 'B234' docs/TODO_CONSOLIDATED.md`: none. The last row on main is B232 (`docs/TODO_CONSOLIDATED.md:555`); item 59's set takes B233 (`i54/model/todo_edit.diff`). B234 is free.
- S3 `git ls-tree -r --name-only HEAD -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts | grep -ciE 'item54|i54'`: 0. None of the paths this set lands is taken.
- S4 `/bin/grep -n 'LIBRARY LANDED' docs/TODO_CONSOLIDATED.md`: the practice streams row, `:265` ("Nothing on main calls it"; K6 stream integration and the runner PRAC-3 open). Read whole.
- S5 the model: item 59's landing set (`i54/model/`), and its path list with those of items 50 and 6 (`i54/before/`); `scripts/owner_land.py:80-92`; `scripts/gate12_parity_gate.py:174-185`.
- S6 every code place cited below, opened on a `git archive 1b618e0` tree with `package_i54_land.diff` applied.

**Documents that decide or record the subject:** the owner's words of 2026-12-24 as the brief gives them (the ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` was not read): 5:17 PM, the scope of item 54: connect the existing generator of made-up draws to TFM, nothing more; 6:10 PM, word for word: "The objective remains a working connection between the existing test lottery generator, release mechanism and TFM learning loop. Do not retain unnecessary duplicate functionality simply because it has already been written and tested. Equally, do not commission another extensive development cycle solely to reduce line count. Use engineering judgment. Reuse the existing checks where practical and prioritize getting the test lottery operational." The strategy `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:95` (item 54: reuse, keep only the missing connection; as the R2 request cites it); row 8 of `docs/TODO_CONSOLIDATED.md` (practice streams).

**Labels.**
- The package, its build points, the checks that stayed and its limits: ALREADY RECORDED (`READY_lr54.md`, "Build points", "Checks that stayed", "Tests and limits").
- l148a's GAP 1 and 2 and NIT 1 to 4: ALREADY RECORDED (`READ_l148a.md`); NEW to the master list (row B234).
- l135a's NIT 1 and 4 (NIT 3 closed by cx-lr54), l115a's GAP 2 and 5 and NIT 1 to 3, l102a's GAP 2, 4, 5, 6 and 7: ALREADY RECORDED (their files; state from `ATTACK_l115a.md` section 1 and `READ_l135a.md` section 7); NEW to the master list.
- Row B234, the row 8 note and the landing set: NEW. CHANGES A RULING: none.

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner ruling file), project files outside the repository, the packages of items 59, 6, 50, 47 and 16 (only their path lists, or item 47's request on main), the R1 round's records (`package_lh54.diff`, `READY_lh54.md`, `ATTACK_l080a.md`) and the R2 request's deltas and `READY_lo54.md` (not given), Gemini's R2 review (running beside this job), the builders' and attackers' scratch and probes, and the relay's own test files (a grep naming them was refused; `REPORT_s825a.md`).

## What lands

Base: main `1b618e0bde8a5a4752203b67549a982239a3d367`. The package is `package_i54_land.diff`, byte for byte `package_lr54.diff` (sha256 `c95bbb03f6b411a286fa4fc7b7eaba261326402c0da312c998b8265b5ab3583b`), made by cx-lr54 on `7fae296`. `git diff --stat 7fae296 1b618e0` over its 16 paths: no change (B196 and item 25 part b touched none of them).

Proved (s825a, on a fresh `git archive 1b618e0` tree after `git init`): `git apply --check -v --whitespace=error-all package_i54_land.diff` exit 0, no "offset", no "fuzz", no warning; then `git apply`, exit 0; the sixteen files hash as `READY_lr54.md` ("READY") lists them, 16 of 16 (`sha256sum -c`). Sums and line counts after the commit, with each file's sum on `1b618e0`: `landing_paths.txt`.

**After this set was written, the lead added three paths and changed one more test line, 2026-12-24, 7:39 to 7:41 PM (Gemini R2, below): nineteen paths.** `agent_manifests/reinforcement.json` (one line, `"holdout_history": null`), `tests/test_item54_inputs.py` (one check of the Step 5 command), `tests/test_b35_step2_pin_default.py` (it pins this manifest byte for byte: the new line is named there), and `tests/test_item41_watcher_step2_argv.py` (its stand-in for the input check takes the second argument, as four other test files of the package do; item 41 landed after this package was begun, and 11 of its 14 tests were red without it). `package_i54_land.diff` holds them; the sentences here on sixteen paths and on `package_lr54.diff` speak of the package before it.

Sixteen paths: six programs (`agents/watcher_agent.py`, `agents/watcher_loop.py`, `preflight_check.py`, `scripts/make_loop_workspace.py`, `step23_endpoints.py`, and the new `scripts/practice/run_practice_loop.py`), two new test files (`tests/test_practice_loop_item54.py`, `tests/test_item54_inputs.py`) and eight changed test files. Additions and removals (`git apply --numstat`): programs +1,213 / −72, tests +2,329 / −12.

**Order.** It lands **behind item 59** if item 59 is ready, refitted (`REFIT_BEHIND_59.md`); **before it** if item 59 is late. Both change `agents/watcher_agent.py`, `tests/test_attack_s467a_b143_b144.py` and `tests/test_why_report_flags.py`; the places, by function and line, and the refit steps are in `REFIT_BEHIND_59.md`. Items 50 and 6 may land before: neither changes a file of this package; both change `docs/TODO_CONSOLIDATED.md`, item 50 also `docs/exchange/GEMINI_LEDGER.md`; item 6 changes `scripts/stage_release.py`, which `scripts/practice/run_practice_loop.py:22` and `agents/watcher_loop.py:413`, `:1444` import (`REFIT_BEHIND_59.md`, last section).

## What it does, in six sentences

1. `scripts/practice/run_practice_loop.py setup` makes a stream of made-up draws with main's existing generator (`scripts/practice/practice_streams.py`), keeps the unseen draws in a private folder, and builds an offline practice workspace with main's workspace builder (`scripts/make_loop_workspace.py`), importing a checkpoint and, with `--survivors`, a finished Step 1 survivors file from which it writes the two default histories and installs the Step 2 config and pin found beside the scored file (`scripts/practice/run_practice_loop.py:160` `setup`; `scripts/make_loop_workspace.py:396` `cmd_import_checkpoint`).
2. `run` then takes the held-back draws one at a time: the learner (WATCHER's loop, in its own process, in the workspace) seals its pool, main's stage tool (`scripts/stage_release.py`) brings in the next draw, Chapter 13 grades the pool on the staged candidate before release and counts it once, and the stage tool releases it (`scripts/practice/run_practice_loop.py:504` `advance`, `:489` `grade_candidate`, `:612` `run`).
3. A practice marker binds WATCHER's loop to the one request the coordinator gave it, and the loop looks at both stop files (the workspace `STOP` and item 45's flag) at every entry and between steps; a stop during an approved practice retrain is recorded as main records it (`APPROVAL_FAILED`, `rc: "halt"`; the cycle `STOPPED step_failed`), and the next start says to begin a new practice workspace (`agents/watcher_loop.py:2036-2043`, `:368-370`, `:1556-1557`).
4. In practice only, Step 5 gets Step 3's `step2_apply` and scorer config through its registered `step2_config`, so an approved practice retrain does not refuse at Step 5 what Step 3 marked (`agents/watcher_loop.py:2059-2066`).
5. `--approve-loop` and `--reject-loop` run inside a practice workspace refuse a WATCHER program from outside the workspace, turn the LLM off and check both stop files before WATCHER is built (`agents/watcher_agent.py:5671-5692`), and WATCHER hands the node names of a partial frozen set of machines down to Steps 2-3, so an approved retrain can run Step 3 on this machine alone (`agents/watcher_agent.py:3898`, `:3903-3904`; `step23_endpoints.py:142-145`).
6. Before Steps 3 and 5 the input check now checks the files a step is given by name, not only the default names (`preflight_check.py:997` `named_step_inputs`, `:969` `check_step_inputs`; `agents/watcher_agent.py:2566`, `:2731-2734`).

## It has no switch of its own

There is no setting to turn on or off. Every practice branch is reached only from a workspace that carries a practice marker, and only `run_practice_loop.py setup` writes that marker, in a workspace somebody sets up on purpose (`agents/watcher_agent.py:5673-5674`: the `--approve-loop` branch looks for `"practice"` in the marker of the working folder; READ_l135a point 1 and READ_l148a point 5: every practice branch of `agents/watcher_loop.py` is gated on the marker or the practice request). **Nobody switches anything on with this landing.** What turns it on is **the first practice run, with the owner's yes** (READY_lr54, "First practice run", with the corrections below). Nothing here starts a run.

## The two things that differ in ordinary TFM

With no practice workspace, every run that worked before behaves as before, except these two (l148a point 5; both turn a wrong check or a refusal into the run that was asked for):

1. **The input check before Steps 3 and 5 checks a named file** (l135a NIT 1). When a step is given its files by name (an ordinary `--loop --loop-histories pinned`, or a person naming a file), Steps 3 and 5 check those files and not `train_history.json` and the other default names in the working folder; before, a missing default file blocked the step even when the named file existed. Places: `agents/watcher_agent.py:2693-2737` (`run_step`: manifest defaults read before the check, `named_step_inputs` at `:2731`), `:2566`, `:2579-2580` (`_run_preflight_check`), `preflight_check.py:969-1009`. A run with the manifest defaults is unchanged (`named_step_inputs` empty, the old call at `:2734`).
2. **A partial frozen set of machines now reaches Steps 2-3** (l148a NIT 3). Before, WATCHER handed down a set id that the child, resolving the whole fleet, could not match, and Steps 2-3 refused with exit 2; now the child resolves the same subset and runs on it. Places: `agents/watcher_agent.py:3898` (an inherited `TFM_EXECUTION_SET_NODES` dropped), `:3903-3904` (node names handed down when `xs.partial`), `step23_endpoints.py:142-145` (read only when a set id was handed down). With the whole fleet nothing more is handed down and the child resolves as before.

## Who built, attacked and read it

- **Built** by Codex in five rounds: cx-lh54; cx-lx54, with the input check cx-lp54 joined in; cx-lm54; cx-lo54; cx-lr54 (the short pass after the owner's direction of 6:10 PM).
- **Attacked** by Claude agents that wrote none of it: l080a (round 1), l089a, l102a (round 2: BREAK 0, GAP 7, NIT 4), l115a (round 3, cx-lm54: BREAK 0, GAP 5, NIT 4).
- **Read** by l135a on cx-lo54 (BREAK 0, GAP 1, NIT 4) and **l148a on the final text, cx-lr54 (BREAK 0, GAP 2, NIT 4)**: "Nothing I found stops the first practice run in the code."
- **Reviewed** by Gemini in Beta's place: X-M1-ITEM54 R1 on `package_lh54.diff` (Q1 and Q3 OBJECTION (LIVE), both changed since, as the R2 request's table records; Q2, Q4, Q5 SUGGESTION; Q6 NEEDS EVIDENCE). R2 on the final package: Q1 suggestion; Q2 to Q5 no objection; Q6 an objection called LIVE with two points: Step 5 of an approved retrain did not get the cycle's holdout file (closed by the lead in this package), and a survivors setup without the Step 2 pin fails only at Step 3 (stated limit).
- **Owner:** yes to cx-lo54, 2026-12-24 5:10 PM; scope 5:17 PM; direction 6:10 PM (above). The review route: his yes of 2026-12-23 10:31 AM and workflow v1.4a `:192`, as the R2 request quotes them; the R2 request records that the advisor, not the owner, named item 54 for this route.
- Gemini's reviews are not binding; Beta did not review this item.

## Every stated limit, one sentence each

Places opened on the final tree (`1b618e0` + the package).

From READY_lr54 ("Tests and limits", "Build points"):
- Real Steps 3, 5 and 6 of an approved practice retrain have run only with stand-ins; the twelve-draw replay with four kills checks the grading and release order with stand-in scoring, training and prediction (`tests/test_practice_loop_item54.py:132` `stand_in`, `:549` the twelve-draw test); the first practice run settles it.
- Step 3's result checks need a fresh run folder and valid results also when this machine runs alone (`run_step3_full_scoring.sh:875`, `:1195`).
- The staged candidate is open to the grader before release while the learner reads the current pointer (`scripts/practice/run_practice_loop.py:489` `grade_candidate`, `:504` `advance`).
- A running workspace takes no later window search and no second set of histories; a later finished search seeds a fresh workspace (`scripts/make_loop_workspace.py:402`, `:408-409`).
- Kept on purpose, with the builder's reasons (READY_lr54, "Checks that stayed"): the generator copy and private path checks, the coordinator lock and the separate learner process, the path and link checks with stage-link recovery, the checkpoint staging and overlay, and the receivers, seal checks and pregrade (`scripts/practice/run_practice_loop.py:91`, `:112`, `:118`, `:271`, `:307`, `:394`, `:411`).

From l148a (the final text):
- GAP 1: practice trusts every local account that can write its folders; the owner and mode checks were taken out and nobody does them now, and only links and special files are still refused (`scripts/practice/run_practice_loop.py:58-70` `check_tree`; the private folder is made 0700 under umask 077, `:171`, `:660`).
- GAP 2: READY_lr54's first command block begins with `set -euo pipefail`, which closes an interactive shell at the first failing command (first at `ss -ltn | grep :5700`); **for the first practice run do not type it, and wait for the port with `until ss -ltn | grep -q ':5700 '; do sleep 2; done`, then start the worker within 180 s** (`miner/range_miner_coordinator.py:417`, as l148a gives it).
- NIT 1: READY_lr54 puts `$B` under `/tmp`, which a crash can wipe, and leaves out the venv line; **use `B=/home/michael/practice_lr54_first` and run `source ~/venvs/torch/bin/activate` first**.
- NIT 2: the candidate's rows are checked at release, after the grade, and its `notes` fields by nobody (`scripts/stage_release.py:603-611`; `scripts/practice/run_practice_loop.py:567-572`).
- NIT 3: the partial frozen set, "The two things that differ" point 2.
- NIT 4: with READY_lr54's fixture (`2021-01-31 midday`, the 7th held draw) the wait for approval comes after the 7th `[practice] released` line, not after the 6th.
- R4: the learner runs Step 6 with only `PATH` and the GPU and halt variables (`scripts/practice/run_practice_loop.py:312-316`); whether real Step 6 runs there is settled by the first run.

From the rounds before, still standing:
- l135a NIT 1: the input check, "The two things that differ" point 1.
- (l135a NIT 3 is closed, not a limit: the three practice sites are now in item 17's `COVERED` list, `tests/test_b140_loop_staged_name.py:756-758`, inside `COVERED` at `:754-775`.)
- l135a NIT 4 and l115a NIT 4: the builders' proof logs are in `/tmp` on another machine (READY_lr54 cites `/tmp/lr54`); none of them is in this record.
- l115a GAP 2: a kill inside Chapter 13 after its grade line ends the workspace, and the message says to start a new practice workspace with made-up draws (`agents/watcher_loop.py:368-370`, `:1556-1557`).
- l115a GAP 5: of l115a's 28 planted faults 17 were not caught; three (F01, F04, F13) now have tests (`READ_l135a.md` section 7), the other 14 have none, mostly second checks behind another check.
- l115a NIT 1 to 3: a damaged line of the draw journal is refused without the file's name; a line nested 100,000 deep ends in an uncaught `RecursionError` with nothing written; the last practice draw leaves a graded cycle folder with no `cycle.json` and no seal.
- l102a GAP 2 and 7 (with Gemini R1 Q2): the survivors file and the vault are not bound to the stream or the checkpoint for later replacement; a file replaced after setup is not noticed (`scripts/practice/run_practice_loop.py:251`, `private/binding.json`).
- Gemini R1 Q3: detached grade files carry no practice mark of their own.
- The learner and the vault run under one account, and the coordinator's command line names the private folder (`run --private`; `scripts/practice/run_practice_loop.py:612` `run`).
- l102a GAP 4: an ordinary (not practice) checkpoint import killed or failing at one of its writes can leave a state a person must clear (29 of 48 kills, 6 of 72 disk errors in l102a's run).
- l102a GAP 5: a person's odd settings (`true`, `null` or another file named for Steps 3, 4 and 5) can still make the input check and the command differ; everything the loop, the practice loop or Chapter 13 sends agrees.
- l102a GAP 6: two of l102a's planted faults (N29, N32) are not claimed as caught.

From Gemini R2 (X-M1-ITEM54 R2, 7:36 PM; each read by the lead at its lines)
- **Closed in this package (Q6, first point):** `agent_manifests/reinforcement.json` did not name `holdout_history`, so WATCHER dropped the loop's pinned holdout file for Step 5 (`agents/watcher_agent.py:2718-2723`), and Step 5 read the holdout file in the workspace, the one written at setup: the model's record then names a wrong holdout window. The same on main for an ordinary loop with pinned histories. Now the manifest names it with `null`: a run that gives no holdout file has the same command as before (`run_step` leaves out `None`), the loop's file reaches Step 5. `tests/test_item54_inputs.py` checks the command; without the line it is red.
- **Limit (Q6, second point):** `setup --survivors` without `optimal_scorer_config.pin.json` beside the scored file goes through, and the approved retrain stops at Step 3 with "optimal_scorer_config.pin.json is missing" (`scripts/practice/run_practice_loop.py:227-233`, `generate_step3_scoring_jobs.py:369-378`). The first practice run runs Step 2, which writes it; look that it is there before `setup`.
- An approval of Steps 5 and 6 without 3 finds no scored file in a fresh workspace and is refused before Step 5; the loop's own requests are 3, 5, 6 (`agents/watcher_loop.py:61`, `:1889`).
- A shell that holds both the node names and the set id of an earlier partial run passes them on when Step 3 is started by hand (`step23_endpoints.py:142-158`); a set that names a machine twice is not refused (`execution_set.py:604-605`, main's).
- With no halt path set, the workspace `STOP` is looked for with `os.path.exists` (`agents/safety/kill_switch.py:134-136`); `setup` does not look at the stop flag.
- It names documents the request's prior record left out and four shifted to-do line numbers; the request is history and is not changed.

## Landing order and what to check first

On the main of that moment (`M`):

1. **Code lines.** `git diff --stat 1b618e0 M -- <the sixteen paths of landing_paths.txt>` must print nothing. If item 59 is on `M`, it shows `agents/watcher_agent.py`, `tests/test_attack_s467a_b143_b144.py` and `tests/test_why_report_flags.py`: refit first (`REFIT_BEHIND_59.md`). Anything else means another landing moved a line of this package.
2. **The package.** On a fresh `git archive M` tree after `git init`: `git apply --check -v --whitespace=error-all package_i54_land.diff`; a hunk that fails or moves is handled by `REFIT_BEHIND_59.md` steps 2 to 7.
3. **The to-do.** `todo_edit.diff` is valid on `1b618e0`. Once another landing rewrites the top line, redo it by hand: the last landing's "at this commit" gets its sha, its row's "this commit" too, this set's top line goes on top, row B234 goes after the last row (B232, or B233 if item 59 is in), the row 8 note is appended to the practice streams row. Keep the number B234 unless it is taken; then the next free number, in the row and the top line.
4. **The Gemini ledger.** `ledger_edit.diff` applies while X-M1-ITEM25B R2 is the last line (`1b618e0`). Items 59 and 50 each add lines first; then the X-M1-ITEM54 R1 line and the R2 line go last. The R1 line was written by s825a from the review's own header (date, both sums, positions, denied actions 0, tokens 1581318, copy `e2219096c9e1` + 9 uncommitted, 4836 files); if the relay left a `gemini_ledger.diff` for R1, its `+` line is used byte for byte instead.
5. **Paths taken.** `git ls-tree -r --name-only M -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts/item54_gemini_r2_20261224 docs/drafts/m1_item54_landing_set_s825a | grep -ci item54` must print 0.

## Records not on main

The R1 request names `docs/drafts/item54_gemini_r1_20261224/` (`package_lh54.diff`, `READY_lh54.md`, `ATTACK_l080a.md`); the R2 request names `delta_since_r1.diff`, `delta_since_r1_tests.diff`, `r1_refit_on_head.diff`, `package_lr54.diff` and `READY_lo54.md` in `docs/drafts/item54_gemini_r2_20261224/`. Of these, s825a was given only `package_lr54.diff`, which lands as this folder's `package_i54_land.diff` (same bytes, other name). The others are not landed by this set and those cites do not resolve on main unless the lead adds them. `READY_lr54.md`, `ATTACK_l115a.md` and `READ_l135a.md` land in the folder the R2 request names, with the sums it gives; `READ_l148a.md` lands beside them.

## READY

The package is ready to land on `1b618e0` (or behind item 59 after `REFIT_BEHIND_59.md`), after the targeted proof in `PROOF_LIST_i54.md` (not run here; its "Needed first" list green), as ONE commit by the owner's hand (`HAND_LANDING_i54.md`; `agents/watcher_agent.py` is hand-landed, `scripts/owner_land.py:86`). Paths: `landing_paths.txt` (37). Real hardware and real cards have not run it: no real Step 1 to 6 run, no rig and no GPU job has been made with this package; the first practice run, with the owner's yes, is the first.

Base: `1b618e0bde8a5a4752203b67549a982239a3d367`.
Proof and scratch folders: none left (s825a's test tree `/var/tmp/s825a_t.*` and scratch `/var/tmp/s825a_scr` and `/var/tmp/s825a_*.txt` are removed at the end of the job).

Nothing here measures hit rate.
