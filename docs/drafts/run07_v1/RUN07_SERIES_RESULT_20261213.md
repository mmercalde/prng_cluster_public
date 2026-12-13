# run07 series result - 2026-12-13 (PST)

Written by the Alpha lead (owner ruling 2026-12-13 14:10), from the primary records named in each section,
all re-read on VM101 between 14:18 and 15:45. Fact gathering is read-only
(`~/tfm_worktrees/_briefs/20261211/lead_facts07.sh`; its output is kept as
`~/tfm_worktrees/run07_20261213/facts_*.txt`). Ledger reads use `?mode=ro&immutable=1`. The form follows
`docs/drafts/run3_v1/RUN3_SERIES_RESULT_20261208.md`.

## Prior record
- Searches run (main at `69d3542`):
  - `/bin/grep -l -E -i '<key>'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`, and `grep -rl` over `docs/exchange/`, for the keys `run07`, `duplicate.*pool|pool.*duplicate|repeated.*pool|distinct numbers`, `compare_models_summary`, `U-38`, `step1_study_identity_mixed`, `SKIP-DELIVERY`; matching lines read in place.
  - `docs/TODO_CONSOLIDATED.md` rows read whole: item 7/6 (`:151`), B37 (`:262`), B94 (`:320`), B109 (`:335`), B122 (`:348`), B123 (`:349`), B124 (`:350`).
  - The ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (main checkout, git-ignored): the 2026-12-12 09:38 block (`:893`) and every 2026-12-13 block from 06:54 on.
  - `docs/drafts/run3_v1/RUN3_SERIES_RESULT_20261208.md` (whole), `docs/drafts/run3_v1/RUN3_RUNBOOK_20261208.md` §5.3, `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` §6.4 (P11, P12).
- Documents found that already decide, schedule or record the subject:
  - The run's settings: owner 2026-12-12 09:38 (`:893`; the lead's six defaults quoted there), 2026-12-13 11:42, 11:46 (question cards), 11:53, 12:02 (ruling file).
  - `RUN3_SERIES_RESULT_20261208.md`: the same form, the same cut and the same pinned first trial on the previous chunk; its §6 (U-38), §7 (P10 range), §8 (staging folders), §9 (trial-history counts), §10 (identity_mixed, "NEW BEST" wording, B109 not firing).
  - Rows B37, B94, B109, B122, B123, B124 and item 7/6 (above).
  - Repeated values in a Step 6 pool: `docs/CHAPTER_7_PREDICTION_GENERATOR.md` §14 (`:1438-1452`): "repeated values stay as separate entries", 4 of 19 host history files held a repeated value among their 20; `TB_RULING_S179_IMPLEMENTATION_AUTH.md` §2.5 approves, but nothing implements, a ranked unique pool with duplicate collapse.
- Labels for the items below:
  - The series result (sections 2-6): `NEW` (a result; its settings are `ALREADY RECORDED` in the ruling file).
  - Step 5 option D measured on real data (section 5): `NEW` as a measurement; the design is `ALREADY RECORDED` (row B94, landed `c832b4f`).
  - The repeated 133 in the pool (section 5): `ALREADY RECORDED` as a known property of the generator (CHAPTER_7 §14; S179 §2.5 not implemented); this pool is a new instance.
  - U-38 seen again (section 7): `ALREADY RECORDED` (row B123; Run 3 §6).
  - Trial-history counts 0 (section 7): `ALREADY RECORDED` (row B122).
  - The P10 load refusal on the series range (section 8): `NEW` as a variant of row B124 item (1).
  - Lead slips (section 10): `NEW`.
  - Nothing here `CHANGES A RULING`.
- Not searched: the Proxmox hosts, ser8 archives, the private repository, project files that are not in the repository.

## 1. What this is, and its limits
Three runs of the pipeline on real data in one run folder, one Optuna study, three seed chunks of 2^28, the
Run 3 form. Runs 1 and 2 stopped after Step 1; run 3 ran Steps 0-6. It is **one frozen pass**: one window
search (three trials) and one training. It is **not a measurement of the learning loop** and **not a hit-rate
measurement**: the pool cannot be graded, because the cut ends at the 2026-02-26 midday draw and no later draw
is in the run's dataset (section 9). No statement below says whether TFM works.

What it was meant to show against Run 3 (lead note at the owner's request, 12:12, amended 12:15 after the owner's
12:12 ruling): the same cut, the same pins and the same form as Run 3, with two differences, the code (main
`69d3542`, 40 commits after Run 3's `04e43ba`) and the seed chunk (the next gap after Run 3's range).

## 2. Settings
- **Owner 2026-12-12 09:38** (`:893`): "Run07: your six defaults ..." The lead's six defaults, as quoted there:
  fully apart / quiet window (no agent on VM101 at launch); post-B cut [14453, 18068) via `scripts/make_run_cut.py`;
  Steps 0-6; option B 3 trials x 2^28 from 3,221,225,472; P02b ssh parity by the lead; P10 refusal -> stop and ask.
- **Owner 2026-12-13 11:42**: go, gate first; netconsole by the lead from VM101; the gate's range set first.
- **Form (owner's 11:45 answer, entered in the 11:46 block, `:1071`)**: "Run 3 form (Recommended)" = one study,
  three one-trial runs back to back: Step 1 only on runs 1-2, Steps 0-6 on run 3; each run 2^28 seeds over
  3,221,225,472-4,026,531,840 and its own staging folder.
- **Pins (owner's 11:47 answer, same block)**: "Run 3's pins (Recommended)" = W12, offset 1434, midday, 0.30/0.30,
  skip 0-16 for the first trial; runs 2-3 sample.
- **Code**: run folder `/home/michael/run07_20261213`, a git worktree at `69d3542` (clean at every launch:
  GATE-12 clean-tree check `git_status_porcelain_lines=0` in each launcher log).
- **Cut and dataset**: `daily3-20261213T195017730482Z-6a4d1a9cd06c.json`, 3,615 rows [14453, 18068), sha256
  `6a4d1a9cd06ccc2b1bebcc2994465867fa386758ba609b5dc1378693b267b31b` (P07a 11:50; Step 0-6 log
  `[P0.5] run dataset FROZEN ... 3615 records`; verified on each rig CT before Step 5).
- **Step 1 search**: `s1s-1a22f957b4e0d21364f152d2d0f500342d48e65f3cdf91209a7065a0ee32f863`, range
  [3,221,225,472, 4,026,531,840), `trials_per_chunk` 1, chunk 2^28, pinned; opened 12:06:24, P11 PASS
  (`logs/stage4/search_open.log`, `search_status.log`).
- **Study**: `window_opt_1797192495`, bound by run 1's chunk_open; runs 2 and 3 pass it as `study_name`.
- **Chunks**: run 1 [3,221,225,472, 3,489,660,928), run 2 [3,489,660,928, 3,758,096,384), run 3
  [3,758,096,384, 4,026,531,840), each assigned by WATCHER as the search's first gap (log line
  `[STEP1-SEARCH] ... first gap`).
- **Launchers**: `/home/michael/run07_launch_20261213.sh` (`--end-step 1`, sha256 `997e0c71...`) for runs 1-2,
  `run07_launch_20261213_run3.sh` (`--end-step 6`, `5e71e198...`) for run 3; each is Run 3's launcher with only
  the `cd` line changed.
- **Params**: `logs/stage4/params_run1.json` (Run 3's run 1 params except `staging_dir`), `params_run2.json` and
  `params_run3.json` = run 1's plus `study_name` and their own staging folder; `params.json` equal to the run's
  file at each launch (`cmp`).
- **Staging folders**: `run07_staging_20261213`, `_run2`, `_run3`, each empty at its launch.

## 3. The gate (P10, survivor volume, 3080 Ti)
- **First P10, 11:50:52: REFUSE at load**, before any sampling: `seed_end_exclusive 4026531840 != seed_start
  3221225472 + max_seeds 268435456`. `volume_params.json` had been set to the whole series range (owner 11:42
  item 2), but the gate checks one chunk. Kept as `logs/stage4/REFUSED_LOAD_volume_gate.log`,
  `REFUSED_LOAD_volume_gate_record.json`, `REFUSED_LOAD_volume_params.json`. Owner 11:53: "Run 1's chunk
  (Recommended)".
- **Second P10, 11:56:55-11:57:27**, run 1's chunk [3,221,225,472, 3,489,660,928), pinned trial; "gate read the
  cut" (dataset `6a4d1a9cd06ccc2b...`); record `logs/stage4/volume_gate_record.json` (sha256 `2bd2202e...`),
  params sha256 `450544f6...`:

| Phase | Kernel | Hits / seeds | Projection (95% interval) |
|---|---|---|---|
| 1 | java_lcg | 0 / 67,108,864 sampled | 0.0 [0.0, 14.8] |
| 2 | java_lcg_reverse | 0 / 67,108,864 sampled | 0.0 [0.0, 14.8] |
| 3 | java_lcg_hybrid | 593,533 / 67,108,864 sampled | 2,374,132 [2,368,095.9, 2,380,179.7] |
| 4 | java_lcg_hybrid_reverse | 598,445 / 268,435,456 (full count) | 598,445 [596,929.7, 599,963.2] |

  Cap 50,000: **REFUSE (load verdict)**, two reasons (phases 3 and 4). Run 3 of 12-08, same window, previous
  chunk: phase 3 593,105 hits, projection 2,372,420; phase 4 596,437 (RUN3 §4).
- **Owner's one-off, 2026-12-13 12:02, word for word:**
  > One-off go for run07, all three runs, as on 12-08 (Run 3: owner 10:37 "#1 yes", 14:24 "yes" after the figures; RUN3_SERIES_RESULT §2, §4). I have seen the gate figures for run 1's chunk [3,221,225,472, 3,489,660,928), pinned trial W12 O1434 midday 0.30/0.30 skip 0-16: phases 1 and 2 zero; phase 3 hybrid projection 2,374,132; phase 4 hybrid reverse 598,445; cap 50,000. I accept that the hybrid phases exceed the cap; Run 3's same window gave 12,424 bidirectional survivors. The cap file stays unchanged. Enter this in the ruling file, then P11 and launch run 1 as prepared, with nohup. Three fresh NCPROOF lines before each run, as in Run 3's between-run checks.

## 4. The three runs
Sources: `logs/gate12_20261213_120627.log`, `_123505.log`, `_135044.log` in the run folder;
`step1_trial_history`, `step1_chunk_open`, `certified_coverage` in `prng_analysis.db`.

| Run | Launch | Steps | Chunk [start, end) | Trial | Settings | Forward / reverse (count only) | Bidirectional | Step 1 PASSED |
|---|---|---|---|---|---|---|---|---|
| 1 | 12:06:26 | 0-1 | [3221225472, 3489660928) | 0 (pins) | W12 O1434 midday skip 0-16 FT 0.30 RT 0.30 | 2,371,721 / 598,448 | **12,436** | 12:11:27 |
| 2 | 12:35:05 | 0-1 | [3489660928, 3758096384) | 1 (sampled, study resumed) | W9 O64 evening skip 6-237 FT 0.452 RT 0.310 | 63,350 / 2,242,319 | **1,777** | 12:41:04 |
| 3 | 13:50:43 | 0-6 | [3758096384, 4026531840) | 2 (sampled) | W24 O1 midday skip 6-43 FT 0.587 RT 0.395 | 0 / 26 | **0** | 13:54:45 |

- Each log records `[STEP1-SEARCH S7] credited: trials [n] completed every required phase` over its chunk, and
  `certified_coverage` holds three rows, all `CERTIFIED`, `repository_commit 69d3542...`, dataset `6a4d1a9c...`:
  run 1 generation `gen-20261213T201123824660Z-...` (artifact `56e19d2f...`), run 2 `gen-20261213T204102596559Z-...`
  (`4a1fca1f...`), run 3 `gen-20261213T215443973389Z-...` (`4a1fca1f...`, unchanged: run 3 added no rows). The
  range [3,221,225,472, 4,026,531,840) is swept.
- `step1_chunk_open`: `study_trials_at_open` 0, 1, 2. Runs 2 and 3 print `RESUMING study: window_opt_1797192495`
  and "holds 1 (2) COMPLETE trial(s); this run adds 1".
- Published generation: run 1 `12,436 rows now current` (L2 winners 12,436, prior 0); run 2 `14,213 rows`
  (1,777 new, prior 12,436); run 3 `14,213 rows` (0 new, prior 14,213).
- Session: trial-history `session` is empty for all three; the session shown is from each log's `Best config`
  line.
- Between-run checks before each launch (lead scripts `lead_run07_r1.sh`, `lead_run07_next.sh`; outputs
  `~/tfm_worktrees/run07_20261213/run1_1206.txt`, `run2_1234.txt`, `run3_1350.txt`): three fresh NCPROOF lines
  (re-read in `logs/netconsole_all_rigs.log`: 12:06:18-19, 12:34:59-12:35:00, 13:50:37-39 from .121, .155,
  .163), no TFM process, no agent, no halt flag (`/tmp/agent_halt`), port 5700 free, workers 0 on each CT
  (9 render devices each), run tree clean, staging folder empty. Preflight passed at every step.
- Run 3: Steps 2-6 PASSED at 13:59:46, 14:01:47, 14:01:50, 14:18:25, 14:18:35; `PIPELINE COMPLETE - all 6 steps
  finished!` at 14:18:35.

## 5. What Steps 2-6 consumed and produced (run 3)
- **Input**: the cumulative generation, **14,213** rows = run 1's 12,436 + run 2's 1,777 + run 3's 0. Step 2's
  input binding (log line 412): generation `gen-20261213T215443973389Z-step1_java_lcg_3758096384`, artifact
  sha256 `4a1fca1f...`. Step 3: `[s81b] scored rows equal the NPZ (14213 seeds)` (line 2374).
  `survivors_with_scores.json` sha256 `7d53419a...`.
- **Step 5** (`--compare-models --trials 20`, run `S88_20261213_220156`, 89 features; summary
  `diagnostics_outputs/compare_models_summary_S88_20261213_220156.json`, sha256 `67289008...`;
  `compare_models_summary_latest.json` `320c94fc...` holds the same models block plus `diagnostics_run_id` and
  `diagnostics_run_started_at`):

| Family | Score (best effort) | Child rc | Sidecar sha256 in summary = file in family folder |
|---|---:|---:|---|
| lightgbm | **+0.004945** (winner) | 0 | `a3e66813...` = yes |
| catboost | +0.003985 | 0 | `ab5f68b0...` = yes |
| neural_net | +0.002490 | 0 | `2a0f2bee...` = yes |
| xgboost | +0.002167 | 0 | `76fb3105...` = yes |

- **B94 option D: active and completed as designed.** Each child ran with `S88_COMPARE_MODELS_CHILD=1` and
  `S88_COMPARE_CHILD_SIDECAR` naming its own family folder (read from the lightgbm child's environment at 14:09);
  each child's `best_model.meta.json` is in `models/reinforcement/compare_models/S88_20261213_220156/<family>/`;
  the summary records each family's `sidecar_sha256`, equal to that file's sha256; the parent published the
  winner last (`Restored winner artifacts to models/reinforcement/: lightgbm`), and the canonical
  `models/reinforcement/best_model.meta.json` has lightgbm's sha256 `a3e66813...`; the snapshot folder
  `_b94_pre_child/` is present; no `[B94]` stop in the log and no `unexpected_canonical_sidecar.json`.
- Final-fit settings in the sidecars: catboost `optuna_best_trial` iterations 679, depth 3; lightgbm
  n_estimators 196, max_depth 5; neural_net 3 layers (253, 253, 248), dropout 0.50; xgboost's sidecar has no
  `final_fit_settings` (as in Run 3; row B121).
- **Training health** (14:18:25): `model=lightgbm severity=warning action=PROCEED_WITH_NOTE`; the note lists
  catboost "Early stop ratio 0.04 (best best_val_round=13 of 340 rounds, base 1) - severe overfitting",
  neural_net "Feature gradient spread 132x >= warning", xgboost "Early stop ratio 0.28 (best best_val_round=88 of
  317 rounds, base 1) - possible overfitting". Recorded as measured; training-diagnostic lines, not hit-rate
  results.
- **Step 6** (`predictions/next_draw_prediction.json`, sha256 `9d4641ce...`): status success, method
  `scored_rows`, model lightgbm, 89 features, pool of 20:
  731 466 853 494 492 894 254 316 382 101 729 133 506 032 874 863 560 317 133 668.
  **133 appears twice (positions 12 and 19, counting from 1): 20 entries, 19 distinct numbers.** Measured; the
  generator keeps repeated values as separate entries (CHAPTER_7 §14) and the approved duplicate collapse
  (S179 §2.5) is not implemented. Raw scores 0.213477 to 0.214044 (std 0.000165, 20 unique scores). Signal
  quality "weak", "Signal quality gate PASSED: weak", "Confidence: 0.4". Step 6 records its inputs with hashes,
  among them `optimal_window_config.json` (`ed36ee01...`, role `upstream_config`) and the sidecar
  (`a3e66813...`, role `model_sidecar`).
- **Not gradeable** (section 9). One frozen pass.

## 6. run07 run 3 beside Run 3's run 3 (2026-12-08)

| | Run 3, run 3 (12-08, `04e43ba`) | run07, run 3 (12-13, `69d3542`) |
|---|---|---|
| Chunk | [2952790016, 3221225472) | [3758096384, 4026531840) |
| Trial | 2, W39 O60 midday+evening skip 7-118 FT 0.470 RT 0.634 | 2, W24 O1 midday skip 6-43 FT 0.587 RT 0.395 |
| Step 1 bidirectional | 0 | 0 (forward 0, reverse 26) |
| Run 1 of the series (pinned trial) | 12,424 (forward 2,367,056, reverse 596,440) | 12,436 (forward 2,371,721, reverse 598,448) |
| Run 2 of the series | 0 (W48 O33) | 1,777 (W9 O64) |
| Rows into Steps 2-6 | 12,424 (all from trial 0) | 14,213 (12,436 trial 0 + 1,777 trial 1) |
| Step 1 PASSED to PIPELINE COMPLETE | 14:55:03 to 15:21:08 (26 min) | 13:54:45 to 14:18:35 (24 min) |
| Step 5 winner, score | catboost +0.002524 | lightgbm +0.004945 |
| Other scores | neural_net +0.002177, lightgbm -0.002754, xgboost -0.004960 | catboost +0.003985, neural_net +0.002490, xgboost +0.002167 |
| Step 5 health | catboost critical, RETRY; retries 0 so proceeded | lightgbm warning, PROCEED_WITH_NOTE |
| Sidecar sha256 per family | not recorded (before B94) | recorded for all four, each equal to its file |
| Step 6 pool | 20 entries, 20 distinct | 20 entries, 19 distinct (133 twice) |
| Step 6 raw-score spread | 0.000255 | 0.000567 |
| Signal quality | weak, gate PASSED, confidence 0.4 | weak, gate PASSED, confidence 0.4 |

Step 5 scores are single-split test scores; the replicate series
(`docs/drafts/step5_replicates_20261208/STEP5_REPLICATES_RESULT_20261208.md`) shows run-to-run spread of the
same order as these scores, so the two columns' Step 5 differences are not read as a change caused by the code.

## 7. Other things seen in the logs (recorded, no verdict)
- **U-38 again** (row B123): after run 3, `optimal_window_config.json` describes the latest trial (window 24,
  offset 1, skip 6-43, `bidirectional_count 0`, `optimization_score 0.0`, `last_trial_number 2`) and keeps the
  best only as fields (`best_trial_number 0`, `best_value 12436.0`). Step 6 hashes the file as an input.
- **Trial-history counts 0** (row B122): `forward_survivors`, `reverse_survivors`, `bidirectional_survivors` are
  0 in all three rows while `trial_score` is 12436.0, 1777.0 and 0.0.
- Run 2 marked the study `step1_study_identity_mixed` ("its step1_study_identity.seed_start=3221225472 != this
  run's 3489660928"); runs 2 and 3 resumed because `study_name` was passed (B107 behaviour, as in Run 3).
- Runs 2 and 3 print `NEW BEST [Trial 2]` / `[Trial 3]` and their own `Best config` for trials of value 1,777
  and 0.0; the stored best is trial 0 (12,436). Log wording, as in Run 3.
- Skip-delivery WARNINGs: run 2 "232 skip hypotheses per seed against the baseline's 17 (13.65x)", run 3 "38
  ... (2.24x)"; time and volume were measured only at [0, 16].
- **B109 / loop-back**: run 3 added 0 rows, the published generation stayed at 14,213 (cumulative), no halt flag
  was set and no loop-back happened; the loop-back switch is off (`watcher_policies.json` `"mode": "off"`, row
  B109).
- Step 4's log shows `Confidence: 0.00%` (line 2487) before Step 4 PASSED; not read further.
- The run tree after run 3 holds Step 5/6 outputs: modified `models/reinforcement/best_model.txt`,
  `optimal_scorer_config.json`; new `diagnostics_outputs/s5-20261213T220153Z-1b959fb0/`,
  `reinforcement_engine_config.json`. Nothing was committed from it.

## 8. The P10 load refusal on the series range
`volume_params.json` set to the whole series range (3,221,225,472 to 4,026,531,840) with `max_seeds` 2^28 is
refused at load, before sampling. The gate checks the pinned first trial, which runs on run 1's chunk, so
`seed_end_exclusive` must equal `seed_start + max_seeds` for that chunk. This is the run07 form of row B124
item (1); the runbook correction is "set `seed_start` and `seed_end_exclusive` to run 1's chunk", not to the
series range.

## 9. Limits
- **The walk-forward gate is landed but not exercised.** It is reached only in WATCHER loop mode
  (`agents/watcher_agent.py:5279-5280` -> `agents/watcher_loop.py:1162-1186`, `:1726-1731`, owner's reading
  2026-12-13 12:12); its config has apply off and no dataset (`configs/walk_forward_gate.json`). Both run07
  launchers contain `--run-pipeline` once and `--loop` zero times (lead grep 12:15).
- **The loop-back (B109) is not exercised**: its switch is off.
- **The pool cannot be graded on this cut**: the cut ends at the 2026-02-26 midday draw and no later draw is in
  the run's dataset (as Run 3 §1).
- One frozen pass; not a measurement of the loop; not a hit-rate measurement.
- The Observation Console was not updated: run07's Step 5 output stays in its run folder; the console stays at
  44 records (owner 15:36, option B). Adding an experiment is a change to
  `observation_console/ingest/extract_step5.py:70-80` and to the manifest pin `observation_console/o2_validate.py:43`.

## 10. Lead slips (kept)
1. **12:04, system python.** The lead's first run-1 script called the system `python3`, which has no pydantic;
   P11 crashed before writing anything (no `prng_analysis.db`), and the script stopped as designed. The same
   fault made the halt-flag check pass on an empty path, so the 11:50 P05 "no halt flag" check had tested
   nothing. Fixed: the script activates `~/venvs/torch` as the launcher does and refuses an empty halt path; the
   12:06 rerun checked `/tmp/agent_halt`. Failed output kept as `run1_1204_FAILED_novenv.txt`.
2. **12:33, SQLite side files.** The first run-2 attempt stopped on "run tree not clean":
   `prng_analysis.db-shm` and an empty `prng_analysis.db-wal`, created at 12:31:49 by the lead's own ledger read
   opened `mode=ro` without `immutable=1`. No process held them; the database is in delete journal mode and was
   unchanged (last written 12:11:26). The lead removed the two files and reran; the stop is kept as
   `run2_1233_STOP_lead_sidecars.txt`.
3. **The 69-minute gap.** Run 2 finished at 12:41:05; the lead did not check it until the owner asked at 13:50;
   run 3 launched at 13:50:43. Nothing ran in between. From then on the lead set a check-in every 6 to 10 minutes.

## 11. Who did what, on whose words (owner words verbatim, PST, from the ruling file)
- 11:42 owner: "Go for run07, starting with the survivor-volume gate on the 3080 Ti ..." (section 2).
- 11:44 lead re-armed netconsole as root from VM101 on .121/.155/.163 (already loaded), stopped
  `rig-power-telemetry.service`, CT100 running; NCPROOF 11:44:42-43.
- 11:46 block (owner's 11:45 and 11:47 answers): Run 3 form; Run 3's pins.
- 11:53 owner: "Run 1's chunk (Recommended)" (gate range).
- 12:02 owner: the one-off (section 3). The lead opened the search (P11) and launched run 1 (12:06), run 2
  (12:35) and run 3 (13:50) after the checks.
- 12:18 owner: "When run 3 reaches Step 5, tell me from the log whether B94 option D is active." (section 5)
- 12:31 owner: O2 extract, rebuild, SER8 copy after run 3; 15:36 owner: "Option B: leave the console at 44
  records for now; run07's Step 5 output stays in its run folder. ... Record the repeated 133 in the pool as
  measured."
- 14:10 owner: this document; 14:12 owner: "Walk-forward note on :151 only; no note on B92."
- Rigs: switched on 11:17 (rig-6600, rig-6600b by `rigpower.py on`); rig-6600c cycled 11:21 with the owner's
  approval and started by the owner by hand (11:34). The rigs were left on after the series.
