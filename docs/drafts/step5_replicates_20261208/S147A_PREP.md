# S147A — Step 5 split-seed replicates on run06r2c data (prep only, not run), 2026-12-08

## Prior record
- **Searches run** (worktree at 6b7f2c3): `/bin/grep -n -i -E 'replicate|split.seed|TODO-E2E-21'` over `docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`; `/bin/grep -l` of the same over `docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`; `/bin/grep -rl` over `docs/exchange/`; `ls logs/e2e_session/ | grep -i 'replic|split|B10'` (no hit).
- **Found:** `docs/TODO_CONSOLIDATED.md:189` B10 ("seeded split with replicates"; seeded split carried out by R-22, replicates open; measure named there: same Step 5 inputs at several split seeds, scored by walk-forward on back draws against k/1000). `docs/LEADS.md:905-934`, `:1078-1090` L-move-1: a split-seed floor already measured on walk-forward block 0 (LightGBM, seeds 42, 1-9, shim, branch `ch14-learn`, not on main). Beta `X-R22-FINALFIT_R1/R2/R3_BETA_REVIEW.md` (split seed, reruns). Owner `OWNER_RULING_r22_package_finish_20261207.txt` (option (a), seeded split). Prep this builds on: `S143A_PREP_20261208.md` (task s143a).
- **Labels:** replicates ALREADY RECORDED (B10 `:189`). Split-seed spread on walk-forward hit rate ALREADY RECORDED for LightGBM via the shim (L-move-1). Step 5 test-score spread across seeds on run06r2c's inputs, all four families, and the PRE-code repeat spread: NEW. Scripts: NEW.
- **Scope:** B10's full measure is walk-forward hit rate against k/1000. This task is the Step 5 test-score part only (training_metrics.r2 on held-out survivors). It says nothing about hit rate.
- **Not searched:** host, ser8 archives, private repo, project files outside the repo, `logs/` beyond the names above.

## How the seed reaches the children (main 6b7f2c3)
`--split-seed` parsed at `meta_prediction_optimizer_anti_overfit.py:3844`; put in `args_dict` at `:4052`; each family child gets `--split-seed N` at `:295-297`; the child draws `np.random.RandomState(seed).permutation` at `:1785` and records `step5_split` (`:1787`, sidecar `:3613`). Studies live in the clone's own `optuna_studies/` (`:2155-2157`, relative), so every fresh clone starts fresh studies. PRE code (75b4e8c) draws with the global unseeded `np.random.permutation` (`:1712` at 75b4e8c) and has no `--split-seed`.

## Files written (not run)
- `run_step5_replicates.sh` sha256 `b0f0cc097d4f90ef992da928f15468d2a1297c87125d12ebfcd02e7956faac78`. `bash -n` only.
  - Refuses if `/mnt/scratch/step5_replicates_20261208` exists, if a `watcher_agent.py` runs, if not `michael`, if either commit is missing from `~/distributed_prng_analysis`.
  - Two lanes in the background, side by side; replicates in a lane one after another:
    POST = 6b7f2c3, run06r2c's command (`gate12 log:2589`, fresh W3 id) + `--split-seed S`, S = 1..5 → `POST_1..POST_5`;
    PRE = 75b4e8c, the same command without `--split-seed`, 4 repeats → `PRE_1..PRE_4`.
  - Each replicate: fresh `git clone --no-hardlinks` in `<BASE>/<lane>_<n>/repo`, HEAD and clean tree checked; four inputs copied with sha256 checked against the source and the three data files against run06r2c's pre-R-22 sidecar (read live); a tracked input already in the clone is accepted when its sha256 equals run06r2c's; `watcher_policies.json` must equal run06r2c's (same at both commits, checked: `520be288…`). Refuses to overwrite a replicate folder. Writes `inputs.sha256`, `code.sha256`, `outputs.sha256`, one log `logs/step5.log`, and `gpu_mem.csv` (nvidia-smi every 5 s during Step 5).
  - `logs/STATUS_POST`, `logs/STATUS_PRE`: start, end, rc per replicate. A failed replicate is recorded and the lane goes on. Driver log `logs/driver.log`; at the end `summarize_replicates.py` → `logs/summary.txt`.
  - No rig, no Step 6, no WATCHER, no thread caps (as s143a). Writes nothing in `~/run06r2c_20261206` or `/mnt/scratch/step5_rerun_20261208`.
- `summarize_replicates.py` sha256 `103a6bafb8b8f0d22a46bbc488f15618c6e07d0cfcb9dd4f677955b6181030a1`. One row per replicate (lane, seed or repeat, n_test, rc, four families' test score = `training_metrics.r2`, best family = largest of the four), then per lane and family n/min/median/max. The run06r2c original (PRE) and today's seed-42 rerun (POST) are `(ref)` rows and count in their lane. n_test from `step5_split.n_test`, else from the log's `Test (HOLDOUT)` lines (PRE code). Dry run on the two ref rows, read-only: rc 0; values equal `compare_step5.txt` (e.g. catboost +0.005840 / +0.002865, n_test 2464 both).
- Launch (lead), from a tree holding both files: `nohup bash docs/drafts/step5_replicates_20261208/run_step5_replicates.sh >/dev/null 2>&1 &`

## Can two Step 5 runs share the one 12 GB card?
UNVERIFIED. Today's log has `nvidia-smi` only before Step 5 (369 MiB, `step5_rerun.log:23`); no per-run GPU memory line exists; the code was not checked for memory caps. NN trials (`train_single_trial.py`, cuda:0), XGBoost (cuda:0) and CatBoost (GPU) all use the card; LightGBM takes every CPU core. So the lanes **take turns**: the Step 5 part of each replicate holds `flock` on `<BASE>/gpu.lock`; clone and copy overlap. Lock fd is closed for Step 5's children and the sampler. `gpu_mem.csv` records the peak for next time.

## Expected wall time
Step 5 alone: 752 s in run06r2c, 1217 s today (s143a log `:1273`). Nine replicates in turn: about **1.9 to 3.1 h**, plus about 1 min of clone/copy each (mostly overlapped). Disk: about 2.5 GB per replicate (today's folder), about 23 GB in all; `/mnt/scratch` has 266 GB free.

## UNVERIFIED
- GPU memory per Step 5 run (above), so whether lanes could run truly at once.
- 75b4e8c accepting the full command: flags present by grep (`--diagnostics-level`, `--binding-run-id`, `--enable-vmap`) and run06r2c ran this command on that code; not executed here.
- PRE repeats differ from each other only by the unseeded split and any other unseeded randomness; not traced.
- That Step 5 writes nothing outside the clone (as s143a; not traced).
- Nothing executed but `bash -n` and the summary dry run.

## Owner questions
1. Lanes take turns on the GPU (lock) as written, or try them at once after a GPU-memory reading?
2. Should the ref rows (run06r2c, seed 42) count in the lane min/median/max, as written, or be shown apart?
3. Next for B10's full measure: score these replicates by walk-forward on back draws against k/1000 (Step 6 pools, needs a go)?
