# TFM session handoff 2026-12-10, addendum 2 (LIVE; last updated 10:17 PST)

Corrects and completes `claude/TFM_SESSION_HANDOFF_20261210.md` and `..._ADDENDUM_1.md`. Where they differ, this governs. The lead updates this file at every change of state.

## 1. State at 10:17

- **Main = `9d17f3a`** (Michael, 10:10: master to-do notes on B94, B109, B123, B129, B130), clean, on both remotes.
- **Running (launched 10:03, Opus 5.5, `--route subscription`, own worktrees under `~/.local/state/api-agents/worktrees/`):**
  - `20261210-100342-s193a` build: B109 fix round 3 (a pass only when Step 5 wrote the model file, by sha256; no silent end: breaks 1, 2, 3 of s192a).
  - `20261210-100344-s193b` build: B123 fix round 3 (match rows to a trial by survivor counts, break 4; order by row number, break 5; comment update; test_3e; tests for mutants G2, X1, X6).
- **Finished and read:** `20261210-100345-s193c` (read-only run sheet for the gate's retrain test; section 3). Board state `read`.
- **Also running:** the lead's land-defaults proof for B94, `/tmp/b94_proof_compare` (`tests/test_ch14_diag_land_defaults.py --out data/b94_proof_out --part compare`), log `~/tfm_worktrees/_briefs/20261210/b94_land_defaults_compare.log` (4 pass, 0 fail at 10:15, still running). The package report expects 36 of 36.
- **Check-in:** a scheduled message every 10 minutes in this chat (next 10:26). A new chat must set its own.
- Briefs and launch script: `~/tfm_worktrees/_briefs/20261210/BRIEF_s193a.md`, `_s193b.md`, `_s193c.md`, `launch_s193.sh`.
- Board states of s191a, s192a, s192b, s193c are `read`. Lane watcher running.
- Fact-file skill in Settings checked: "SUPERSEDED 2026-12-10" twice, section 6 "Proxmox only", equal to the repo copy except a final newline.

## 2. Owner rulings this session (verbatim in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` lines 34-52; on row B129 at `9d17f3a`)

Answers to the six questions of `PLAN_s191a.md` (worktree `20261210-092354-s191a`, `docs/drafts/autonomy_approvals_20261210/`):
1. 09:54: the 2026-11-30 line that the regime route waits for item 7 is lifted for opening a new window search. Effective when B109 lands with its limits working. Applying what a search finds still goes through the gate.
2. 09:59: **No** self-started retrain before the gate's retrain test. Build the switch and its limits, default `person`, as the plan orders. Run the gate's retrain test while that is being built. Retrain switches to `watcher` after the test has run, on sealed grading only.
3. 10:00: after N self-started retrains in a row with no counted hit, WATCHER opens a new window search by itself, once the full rerun is switched on. Until then it asks a person once and keeps grading, no halt file.
4. N = 3 and a cooldown of 3 graded draws. Both in the settings file. Review after the first 20 graded draws.
5. Request files in `watcher_requests/` obey the same switch, lock and limits.
6. After an escalation halt a person clears it, for now. Look again once B109 has run unattended.
- 10:01: "proceed- as long as you are followin gthe plan" (the three agents).
- 10:05: "dont procrastinate" on owed lead work: do owed items in the same turn, do not list them for later.
- 10:10: keep a live handoff (this file).

## 3. What the finished reports found

- **s193c (gate retrain test run sheet, read-only; `docs/drafts/gate_retrain_try_20261210/PLAN_s193c.md` in its worktree). The try cannot run today.**
  - The gate side of case R is on main. The walk-forward driver refuses it: the older-model arm (U1b) was never built (`scripts/diagnostics/e2e_walk_forward.py:1067-1069`; the lead read those lines on main). The refusal comes after the try is charged; today only the null cadence (`configs/walk_forward_gate.json:59`) prevents a wasted try. Slice A has 10 tries.
  - It measures a freshly trained model against one a single interval older (owner 2026-12-01, `OWNER_RULING_item7_q8_retrain_20261201.txt`), not against never retraining. A PASS must also beat k/1000: at least 559 hits in 5,026 draws at k = 100 (chance about 503).
  - Before it can run: build U1b; tie the cadence to the block length tested (nothing checks it today); make the calibration record (without it a PASS closes slice A and approves nothing); settle the 100-distinct-numbers rule (in run H only 9 or 10 of 1,807 pools met it); land the config with apply off.
  - Cost: Steps 3, 5 and the Step 6 vote on VM101's 3080 Ti, no rigs; at a 300-draw cadence 18 retrains, about 7 to 16 hours (arithmetic on recorded runs, not measured). Owner's go needed for a one-retrain card measurement, then for the try.
  - A PASS closes slice A; the Step 2 off-versus-on test would then need slice B. The 10:00 cooldown of 3 graded draws is not what this try measures (about 300 draws).
  - **Three owner questions (asked one at a time; Q1 put to Michael 10:17):** Q1 which cadence (agent recommends 300, confirmed after the card measurement); Q2 may it use the November thr3030 survivors instead of the Step 0-6 outputs named in ruling R4, which were sieved on 2025 draws, after slice A (recommends yes; CHANGES A RULING); Q3 may both arms fill their pools to exactly 100 distinct numbers, as a setting with today's pool as the default (recommends yes).
- **s192b (attack on B123 round 2): not ready for Beta.** Breaks 1-3 closed. Break 4 (serious): rows matched to a trial without survivor counts (`window_optimizer_bayesian.py:483-493` in the work). Break 5: order inside a generation by Optuna number. Report `ATTACK3_s192b.md` in worktree `20261210-092541-s192b`.
- **s192a (third attack on B109): not ready for Beta.** 11 breaks (2 high, 4 medium, 5 low). High: Step 5 exits 0 when every family fails and WATCHER counts a pass; WATCHER dying before judging a window on a complete search leaves every later start silent. Step 5's non-zero exit (B94 Q4) must land before or with the B109 switch. Report `ATTACK3_s192a.md` in worktree `20261210-092540-s192a`.
- **s191a (approval plan):** `requires_approval` has no reader; the wait is WATCHER's poll (`agents/watcher_agent.py:4183`); `watcher_requests/` runs with no person and no cooldown; the cooldown never starts on WATCHER's path. Plan: `trigger_approver` block in `watcher_policies.json`, default `person`, with a lock, the request moved out of its slot, a child process per run, a working cooldown, N. Order: B109, retrain, full rerun.

## 4. B94 (Step 5 lane)

- **Staged:** `~/tfm_worktrees/b94-20261210`, clone of `1d6e2f1` (main has since moved by one documents commit) with the s187a package and `proposed_land_defaults_s187a.diff` applied, uncommitted. Six package files sha256-equal to `PACKAGE_s187a.md`.
- **Beta request written, NOT sent:** `~/tfm_worktrees/_briefs/20261210/X-B94-COMPARE_R1_ALPHA_REVIEW_REQUEST_step5_failed_family_package.DRAFT.md` (eight questions; line numbers checked against the staged file). It contains the word `PROOF_LINE`: replace it with the lead's land-defaults result, copy the file to `docs/exchange/to_beta/` in the main tree without `.DRAFT`, then run `python3 scripts/beta_relay.py --request <that path>` from the main tree. Michael was told at 10:09 that the relay goes when the proof finishes; he has not objected. No other session may write to the main tree while the relay runs.
- After Beta: fresh-copy proof including `--part single`, then Michael's land. Then B94 Q4 (exit code when every family fails), B119, B121, B116.
- **Waiting on Michael:** is "rc N, no output captured" enough as a failure cause? Lead recommends no: keep the last lines of the child's error output in the summary, as its own small change with its own attack after the package lands.

## 5. Next, in order

1. At each check: for a finished agent read its Result and report, set board state `read`, tell Michael plainly. Each finished build gets an attack agent that did not write it (Opus, `--route subscription`, `--max-turns`, `--cap`); covered by the 10:01 proceed. Anything else new needs his go.
2. Send the B94 relay when the land-defaults proof is done; read Beta's file in full.
3. Gate retrain test: get Michael's answers to s193c's three questions, record them verbatim, then ask his go for a U1b build agent (driver code; verifier for a run that counts, so Beta before commit) and for the one-retrain card measurement (GPU).
4. B109: after a clean attack, Beta before commit, Michael hand-applies `agents/watcher_agent.py`. Then the B129 switch build (default `person`) per the plan; it touches the same file, so it waits for B109.
5. B123: after a clean attack, Beta, proof, land.
6. New work folders must be named on the master list before the next landing (B130 carries them through s193c, `b94-20261210`, `todo-20261210c`). The s193c findings are not on the master list yet (item 7 row `docs/TODO_CONSOLIDATED.md:123`, B129).

## 6. Method notes from this session

- Read long VM101 files by copying them to a temp folder, serving it with `python3 -m http.server 8899 --bind 127.0.0.1` (setsid nohup), opening it in a second tab and using page-text extraction. Stop the server and delete the folder after. Much faster than terminal slices.
- Write files to VM101 with base64 through `window.term.paste` and compare sha256 (page `crypto.subtle`) with `sha256sum`.
- `tests/test_ch14_diag_land_defaults.py` needs `--out` as a new folder under the worktree's `data/`.
- API credits about $4 of $215 until 12-23: every `api-agent` job passes `--route subscription`.

## 7. Rules carried forward

Nothing lands without Michael's `land`; tell him before any GPU run, rig or relay; nohup, never tmux; read the record first; agents never commit, push or launch the pipeline; do not touch Michael's personal files, `~/Downloads`, key or `.env` files, or rig-6600c.
