# TFM handoff 2026-12-07 06:25 PST (Addendum 18, updated after land 2) — START HERE

Replaces Addendum 17 as the starting point. Facts and status only.
**Main is d97d26a** (clean; origin and public both at d97d26a). Land 2 landed this morning (§7).

## 1. Timeline
- 2026-12-06 evening: agents s111a, s111b, s113a, s113b (§3); rigs powered off (§2).
- 22:15 handoff saved; 22:16 owner: "Shut down vm101. Not vm100" (record `logs/e2e_session/OWNER_RULING_vm101_shutdown_20261206.txt`); Zeus rebooted by the owner.
- 23:13 VM101 back: host `zeus-ubuntu-vm`, main e5f380e clean, `/tmp/agent_halt` absent (clear), all agent worktrees and the land 2 stage intact, rigs still off, netconsole listener running.
- 2026-12-07 05:51 s113b report read and verified (§3); 06:03-06:11 stage finished (§6); 06:20 owner landed land 2 (§7).

## 2. Rigs: OFF
- Owner 21:20-21:21: "Right now shut down the rigs and power them off" / "Not zeus" / "Don't touch vm100 either". Record: `logs/e2e_session/OWNER_RULING_rigs_off_20261206.txt` (sha256 `78b2e9122f659aa4`).
- 21:21 all three idle (CT .122/.156 no TFM processes; rig6600c CT100 already stopped). 21:22:02-03 `poweroff` on .121/.155/.163. 21:23:12 all nine rig addresses silent. 21:23:28-39 `rigpower.py off` rig-6600, rig-6600b, rig-6600c. 21:23:54 status: three rig outlets OFF, Zeus ON. Zeus, VM100, VM101 untouched by that step.
- GPU PSUs are hand-switched at the rigs; their state is the owner's.
- Bring-up later: owner's explicit go, GPU PSUs on, `rigpower.py on`, then boot-proxmox, netconsole (`dmesg -n 7`), stop `rig-power-telemetry.service`, `pct start 100` (`docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md` rules 1, 5).

## 3. Agents (all subscription route, Opus; total $12.77 would-have-cost; API credits $4 left, DeepSeek paused)
### s111a — G01 fix — DONE, verified, LANDED in c265d3c
- `scripts/diagnostics/e2e_walk_forward_selftest.py:673` `G01_BASE_REV = "04582e3"` (was `75dc413`); `G01_START_REV = "75dc413"`; new precondition: only Land 1 `ccb1d75` touches the three driver files between START and BASE. Lead checks: git log range = ccb1d75 only; driver files hash `316ff42766f2e648` at ccb1d75, 1af34ab, 04582e3. Section G: old value 81/82 (G01 FAIL, Step 5 refuses without `--holdout-history`), new value 84/84. $1.25.
### s111b — R-22 build — DONE, verified (superseded by s113a's package)
- Cause: `self.best_config = dict(study.best_trial.params)` (`meta_prediction_optimizer_anti_overfit.py:2018` at e5f380e) carries Optuna names `n_layers`, `layer_i`, `patience`; final fit reads `hidden_layers` (`train_single_trial.py:605`) and `early_stopping_patience` (`:684`) → 256/128/64, patience 15. Fix: replay the best trial through `_sample_hyperparameters(FixedTrial(best_config))` for the final fit; worker returns `effective_params`; `best_model.meta.json` gets `final_fit_settings`. Test: checkpoint 247/190/127 = best trial; 3/3 mutants. Found the CatBoost sibling. R-22 plan file lost (A21 location stale; prompt survives `~/tfm_inbox/prompts_20261127/s15b_plan_r22.txt`; SER8 not searched). Batch size tuned but no effect under 200 MB (full-batch). $3.90.
### s113a — R-22 + CatBoost + ch14 baseline — DONE, verified, NOT committed (needs LightGBM, Beta, owner)
- **Current R-22 package lives here:** `~/.local/state/api-agents/worktrees/20261206-203109-s113a`. Full report beside it as `20261206-203109-s113a.report.md` (lead extracted it from the transcript; result.json holds only the last line).
- Hung 21:21-22:02 on a wait loop for a log of a run it had stopped (rc -15); lead killed only that loop (pid 3130855); it then finished.
- CatBoost: `_train_catboost` now reads `iterations`/`depth` (Optuna's names) first; `built_with` from the fitted model; R-22 record covers CatBoost. Every earlier Step 5 CatBoost result (run06r2c's win included) was trained at 200 trees / depth 8.
- Other paths: worker CatBoost and its sampler consistent; `--compare-models` sends `params={}` (worker defaults 100/6); selfplay fine; XGBoost fine. LightGBM `subsample` dead (§5).
- Tests: r22_catboost 5 passed, 4/4 mutants (tree count checked at 90-100% of trial iterations; setting compared exactly); r19/r16/old_vmap_guard/r22_nn 72 passed; ch14 wave1 37, wave2 37; flag_model_binding 60; land_defaults nn 42/43, catboost 28/29, lightgbm 29/30, xgboost 26/27 — the one red each = BOUNDARY.negative_control_has_a_sibling_file (red on main too, no `data/` in a fresh copy).
- sha256: optimizer `bd725a0df165ff48`, `train_single_trial.py` `ddf267746c408ecc`, r22_nn test `3c45c21577ce9a75`, r22_catboost test `26682c75857bff32`, land_defaults test `7f5a43d986529952`.
- Open: worker CatBoost to accept `iterations`/`depth` too?; `get_all_params()` unguarded. $3.97.
- **Base note:** the worktree is on e5f380e; main is now d97d26a. Checked 06:26: `git diff --stat e5f380e d97d26a` over its 5 files is empty, so land 2 touched none of them and the package applies to main as is.
### s113b — land 2 leftovers — DONE, verified, LANDED in c265d3c
- B108: `tests/test_why_report_auto.py` (`b38086bd96d29977`) — stub sender in test and both drivers, process-start audit hook blocks `cluster_notify`; new check `W2.no_real_sender`: 0 real calls, 19 stub messages; 24/24 gates, 21/21 mutants.
- Section W rerun 108/108.
- The two un-run tests are scripts: `test_why_report_auto.py` 24/24, 21/21; `test_discovery_boundary.py` 28/28, 83/83. **Future proofs must run them as scripts, not through pytest.**
- Beta item 7 R1-R4 reviews copied (hashes = LEDGER rows 121-124); results recorded in `docs/drafts/item7_v1/READY_ITEM7_BACKUP_RACE_20261206.md` (`25ee83aa41afa2cf`): R2 one LIVE objection (fixed by backup patch v5), one THEORETICAL deferred (DEFERRED row 35); R1, R3 needs evidence; R4 no objection; no live objection open.
- Proposed TODO rows (not yet in TODO): B117 exclude `.journal.head.json.tmp.*` from the state backup (Beta R4 suggestion, nonblocking); B118 R2 Q1 root-rule objection, deferred; B108 → FIXED (now landed). $3.65.

## 4. Owner rulings this session (files in `logs/e2e_session/`)
- 20:29 yes: CatBoost fix into R-22; update land_defaults baseline; agent for land 2 leftovers; delete stray `.pyc`.
- 21:20-21:21 rigs off (§2). 22:16 VM101 shutdown.
- 22:13 LightGBM: "Yes, Make it work (my choice): add subsample_freq: 1" (`OWNER_RULING_lgbm_subsample_freq_20261206.txt`, `b2cc2df484a80969`); build after the reboot.
- 06:03 yes: add the 4 Beta review files, the 4 matching Alpha requests and the LEDGER/DEFERRED rows to land 2; delete empty `__pycache__`.

## 5. LightGBM subsample (ruled, NOT built)
- In-process LightGBM params (`meta_prediction_optimizer_anti_overfit.py:1192-1201` at e5f380e) pass Optuna's `subsample` (`:2701`) with no `subsample_freq`; LightGBM ignores subsample when freq is 0 (default), so every trial trained on all rows (s113a measured identical predictions at 0.6 and 1.0, LightGBM 4.6.0). Worker path (`train_single_trial.py:233-234`) already sets `bagging_freq`.
- Build into s113a's package: `subsample_freq: 1`, built_with record, test with a strict mutant (predictions must change with subsample).

## 6. Land 2 staging done by the lead (06:03-06:11)
- `paths_all.txt` 164 → 174 (backup `paths_all.txt.bak_20261207_0603`): +4 `from_beta/X-ITEM7-LANE1_R{1-4}_BETA_REVIEW.md`, +4 `to_beta/` (R1 request v3, R2-R4 replies; hashes = LEDGER rows 121-124 request column), + `docs/exchange/LEDGER.md` and `DEFERRED.md` (s109w copies = main's bytes + rows 121-124 / row 35 only; prefix compared with cmp).
- 3 empty `__pycache__` folders removed.
- `~/tfm_worktrees/land2stage` → `land2/stage` (owner_land needs a plain name); `~/tfm_worktrees/_land2_paths.txt` = 173 paths (all but `agents/watcher_agent.py`).
- Backup patch v5 dry-run clean.

## 7. Land 2 — LANDED (owner, 2026-12-07 06:20)
- `c265d3c` "Land 2: item 7 walk-forward gate (s109w set on land 1), G01 baseline fix (s111a), B108 Telegram stub + W rerun + item 7 Beta R1-R4 records (s113b)" — 173 files via `owner_land.py --worktree land2stage`, pushed origin and public.
- `d97d26a` "Land 2: WATCHER owner file (hand-landed)" — `agents/watcher_agent.py` +8/-1 (sha256 `feb60b5fff5fdcc2`), pushed both.
- Backup patch v5 applied to `~/bin/tfm_state_backup.sh` (backup `tfm_state_backup.sh.bak_20261207_pre_v5`); `bash -n` ok; `tfm_gate_state` now named 3 times in the script.
- Lead verification: all 174 listed paths on main byte-identical to the stage and tracked; tree clean; origin/main = public/main = d97d26a.
- **Behaviour now on main (by default, no flag):** Step 1 (`window_optimizer.py`) and the Step 1 screen refuse a split/selection range that overlaps gate slice A (active, records 4402-9428, 2007-06-13..2014-04-29) or B (sealed, 9428-14453, 2014-04-30..2021-03-16) unless a gate try is declared (`utils/gate_reservation.py`; config `configs/walk_forward_gate.json`, missing config = refusal). Run06r2c's anchor 1434 is outside both. A run 3 window search reaching into those years will be refused by design. Selfplay refuses when the survivors' generation/dataset cannot be resolved (HORIZON_UNKNOWN). WATCHER loop gate route is off unless `--loop-gate-settings` is given.

## 8. Next, in order
1. LightGBM `subsample_freq: 1` build into s113a's package.
2. Beta review of the whole package (R-22 NN + CatBoost + LightGBM + land_defaults baseline) before commit (`scripts/beta_relay.py`, Prior record + "Searches run" table).
3. Owner's yes → land; then rerun only Step 5 on run06r2c's data (VM101, no rigs, ~12 min); compare all four families. Not a hit-rate result (walk-forward gate is).
4. Docs land: TODO rows (CatBoost, LightGBM, A21 correction, batch-size no-effect, B117, B118, B108 landed, B92 land 2 landed, R-22 status); changelog for 12-06 night / 12-07 morning; note that `test_why_report_auto.py` and `test_discovery_boundary.py` run as scripts.
5. Run 3 (owner's call; must respect the slice reservation), rig code sync (after the three Step 0-6 runs), B43 pass — as Addendum 17 §4.
