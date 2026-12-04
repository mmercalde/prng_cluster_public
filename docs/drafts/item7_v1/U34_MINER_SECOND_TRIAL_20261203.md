# U-34: do RANGE-MINER workers serve a second trial without a restart? (s86r, read-only, 2026-12-03)

## Prior record
- Searches: `/bin/grep -rn "U-34" docs/`; `/bin/grep -rn "one active range-miner trial per coordinator" docs/`.
  Code: `grep -n` for `serve_trial`, `shutdown`, `MinerShutdownMessage`, `serve_forever`, `run_trial_miner` in the files below.
- Hits on U-34: `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:352`, `:1086`, `:1095`, `:1201` (the runbook is in
  `docs/drafts/item7_v1/`, not `docs/`); `docs/drafts/item7_v1/CHECK_RUNBOOK06_THREE_RUNS_20261203.md:124`;
  `docs/drafts/item7_v1/READY_RUNBOOK06_SINGLE_20261203.md:82`. Runbook `:1086` already says, by reading, that the coordinator
  sends every worker a shutdown frame at the end of `serve_trial` and the launcher releases the fleet once. It leaves
  open whether anything relaunches workers for trial 2. This file settles that question: ALREADY RECORDED (half), NEW (worker side, caller).
- Certification limit: "one active range-miner trial per coordinator process", with worker reconnects during that process's
  lifetime (`docs/TFM_PROJECT_FACTS_SKILL.md:1409-1412`; `docs/TB_NOTE_AMENDMENTS_COMMITTED_GATE12_REQUEST.md:23-25`;
  `docs/CLAUDE_CODE_REPORT_FIELD6_OBSERVABILITY_REPAIR.md:320`). It limits each coordinator to one trial. It does not
  forbid running trials one after another, each with a new coordinator.
- Not searched: host, ser8 archives, private repo, project files outside the repo, docs beyond the two greps above.

## Answer: NO. Within one Step 1 run, the workers do not serve trial 2 without a relaunch.
1. Each Step 1 miner trial calls `run_trial_miner` (`window_optimizer_integration_final.py:2072-2073`, call at `:2120`).
   That builds a new coordinator for each call (`miner/range_miner_coordinator.py:12593`, `build_coordinator` at `:12379`)
   and runs `serve_trial` (`:12705`). `serve_trial` is documented as "Single-trial ... Runs one trial to a terminal
   state" (`:9443-9451`). A second trial therefore gets a new coordinator and a new listen socket. The same coordinator
   is never reused.
2. At the end of every trial, whatever its terminal state, the teardown sends `MinerShutdownMessage` to every
   registered worker (`:10706-10710`), then shuts down and closes every connection (`:10714-10722`) and the listen
   socket (`:10725-10729`).
3. The worker treats that frame as final. `_dispatch` on `"shutdown"` sets cause `explicit_shutdown` and `_stop`
   (`miner/range_miner_worker.py:2886-2891`). `serve_forever` sees an unrecoverable outcome and returns with
   "exit, NO reconnect" (`:2634-2650`), then calls `self.shutdown()` (`:2666-2667`). `main` then returns 0 and the
   process exits (`:3076-3079`). The worker reconnects only after a transport loss with `_stop` clear
   (`:1749-1754`, `:2689-2696`). An explicit shutdown is excluded by design (gate A6).
4. Nothing in the Step 1 caller launches workers. `grep` finds no `range_miner_worker` launch in
   `window_optimizer_integration_final.py`. Its only reference is the `load_residue_window` import at `:294`.
   The run-I launcher starts the WATCHER once and releases the parked fleet once, after the port binds
   (`~/skipsw_launch_i.sh:509-531`, outside the repo).
5. Consequence for trial 2: its coordinator binds and waits for `expected_workers`. When
   `worker_admission_timeout` expires (default 180 s, `range_miner_coordinator.py:417`, `:12678-12679`), it fails
   the trial with `TC_WORKER_ADMISSION_TIMEOUT` (`:10281-10293`).
- YES-WITH-CONDITION form: trial 2 can run if the fleet is relaunched and released between trials, so that it
  registers inside trial 2's admission window. Nothing in the repo or the run-I launcher does this today. Doing it
  would be new launch orchestration, and the coordinator/launch path is a before-commit review class.

## UNVERIFIED
- I did not trace how `window_trials > 1` dispatches trials in Step 1: in sequence or concurrently, and whether a
  failed trial 1 or trial 2 stops the study. I did not read the `fail_trial` propagation into Optuna.
- I did not check whether a worker launched without `--run-nonce` behaves differently. It skips the release barrier
  (`range_miner_worker.py:3062-3068`), but the shutdown path in item 3 is the same.
- The measurement that settles it: a run with `window_trials=2` on a released fleet, checking the
  `SESSION_END classification=explicit_shutdown` events and process exits after trial 1, and whether trial 2's run
  record ends `TC_WORKER_ADMISSION_TIMEOUT`. That needs Michael's launch and was not run.
