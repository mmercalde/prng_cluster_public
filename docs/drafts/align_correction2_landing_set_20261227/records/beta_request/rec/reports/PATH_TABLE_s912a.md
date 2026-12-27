# Every road that lays a survivor on draws, or reads its scored row: state after s912a (from PATH_TABLE_lead.md; places in the code are the lead's, of `b60eb43`)

The last column is brought up to date by s912a; the lead's own text stands where nothing changed.
Searched: every caller of `_generate_sequence`, `get_cpu_reference`, `get_pytorch_gpu_reference`, `compute_holdout_hits(_batch)`, `extract_ml_features(_batch)`, `next_draw_key`, `_get_survivor_skip`, `get_survivor_skip`, `pool_skips`; every program that names `survivors_with_scores` or imports the harness, the scorer or Step 6.

| # | Road | Place on `b60eb43` | State in the draft |
|---|---|---|---|
| 1 | Set-up: first search, one-session stream | `play_once.py:51`, `:361`, `run_practice_loop.py:142` | yes |
| 2 | Step 2 | `scorer_trial_worker.py:165` (reads the NPZ only, no draws) | not affected |
| 3 | Step 3 inputs, batch | `full_scoring_worker.py:410`, `survivor_scorer.py:633` | yes; **s912a:** a folder that is not aligned gets no placed row (job maker refuses); the worker checks every place and that it ends at its training draws |
| 4 | Step 3 target: hits and quality | `:399`, `:448-459` | yes; **s912a:** a target that fails, or no holdout, stops the worker, no file; never 0.0 |
| 5 | Step 3 one by one, the fallback | `:481-517` | yes, stops instead |
| 6 | NEW. Step 3's merge | `run_step3_full_scoring.sh:1380-1391` | takes rows whole; **s912a:** a row without its place is refused by Step 5 (since s909a) and now by Step 6 |
| 7 | NEW. Which worker program scores | `play_once.py:396`, `run_practice_loop.py:322`, `:333`: localhost only | rigs are not reached; an old worker's rows carry no place: refused by Steps 5 and 6. **s912a:** placed rows in a folder that is not aligned: no jobs file, no chunk |
| 8 | The 14 global inputs | `GlobalStateTracker(train_history)`, `full_scoring_worker.py:383` | made from the draws alone, not from an output: not affected |
| 9 | Step 4, Step 5 (four families) | `adaptive_meta_optimizer.py`, `meta_prediction_optimizer_anti_overfit.py:1594`, `:2563` | read inputs and target only; the record names the rule; **s912a:** places of another split refused; a damaged marker refused |
| 10 | Step 6 loads its rows | `prediction_generator.py:1566` | rows whole; **s912a:** rows and folder must agree, both ways; the session is the history's; the model's record names rule and split |
| 11 | Step 6 vote | `:1314` | yes; **s912a:** every place checked before any vote; no vote for a draw before the split |
| 12 | Step 6 inputs for bare seeds | `:1245`, `:1358` | cannot come beside placed rows (refused); **s912a:** bare seeds alone in an aligned folder are refused too |
| 13 | Next draw: loop, Step 6, set-up, control pools | `watcher_loop.py:2661`, `prediction_generator.py:2186`, `run_practice_loop.py:151`, `random_control.py` | yes |
| 14 | Next draw, second place in the loop | `watcher_loop.py:2764` (`_whole_context`; from `:2700`, `:2743`, real mode only) | yes (closed in s909a) |
| 15 | Seal and its skips | `prediction_generator.py:1916` (`pool_skips`) | yes, holds the gap |
| 16 | Grading | `pool_contract.py`, by date and session | not affected |
| 17 | Chapter 13's survivor count | `chapter_13_diagnostics.py:888-946` | reads a "value" field that Step 3's rows do not have; lays nothing on draws: not affected |
| 18 | Retrain, steps 3 and 5 in the clone | `retrain_check.py:591` ff., clone's marker | yes; **s912a:** a clone whose source marker is gone or damaged is refused, not off |
| 19 | Retrain check: both models' votes | `retrain_check.py:_orderings` through the harness's pool (`e2e_vote_harness.py:770`, Step 6's own code) and `full_vote_matrix` (`:920`) | yes, both; **s912a:** places checked against the model's record, the sessions and the clone |
| 20 | Harness's own record of skips | `e2e_vote_harness.py:1244-1249` | names the gap (closed in s909a) |
| 21 | NEW. Harness arm `per_skip` | `:523`: writes another skip on each row | refused (closed in s909a) |
| 22 | Recipe and swap | `retrain_swap.py` | yes |
| 23 | Attribution's votes | `loop_attribution.py:65-66`; `attribution_cycle.py` takes that matrix | yes; **s912a:** the same checks; the record is written again (fixed sum of the miss report) |
| 24 | Console's rebuilt ranking | `import_practice.py:607-697`, through the harness, checked against the sealed pools (`:684`) | yes, through 19; **s912a:** the harness called from another folder votes by the rule (tested; the import itself not run) |
| 25 | Other vote programs | `e2e_miss_report.py:434-448`, `e2e_vote_npz.py` (through it), `e2e_step5_ranker.py:82`, `utils/step1_screen.py:414` | refuse placed rows (closed in s909a); **s912a:** LL-8 accepts the changed miss report |
| 26 | NEW. Walk-forward gate's driver | `e2e_walk_forward.py`, `e2e_step3_harness.py`: Step 3 in its own copy, which has no practice marker | off there; the gate does not run in a practice. **Named limit** |
| 27 | NEW. Selfplay's trainers | `inner_episode_trainer.py`, `selfplay_fold_worker.py`, started by `play_once.py` | read inputs and target only: not affected |
| 28 | NEW. Old programs outside the loop | `reinforcement_engine.py:597`, `generate_ml_jobs.py`, `anti_overfit_trial_worker.py`, `meta_prediction_optimizer.py` | in no `STEP_SCRIPTS` (`watcher_agent.py:509`); not reached. Named, nothing built |
| 29 | From s909a: WATCHER's loopback, the gate's Step 3 rebuild, Chapter 13's per-survivor attribution | `watcher_agent.py:1402`, `walk_forward_gate_apply.py:1244`, `chapter_13_orchestrator.py:1113` | read seeds or features only, or move files: not affected |
