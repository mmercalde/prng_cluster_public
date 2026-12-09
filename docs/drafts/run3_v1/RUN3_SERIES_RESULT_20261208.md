# Run 3 series result - 2026-12-08 (PST)

Task s153a (documents only). Written from the primary records named in each section. A fact marked
**lead-reported, not re-read** comes from the lead's fact sheet
(`~/tfm_inbox/land10_inputs_20261208/LEAD_FACTS_20261208.md`) and was not checked against a primary
record here. Everything else was re-read in the record named.

## Prior record
- Searches run (worktree at `04e43ba`):
  - `/bin/grep -l -E -i '<key>'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` and `docs/exchange/` (recursive), for the keys `step1_trial_history`, `forward_survivors`, `U-38`, `seed_end_exclusive`, `not empty`, `boot-proxmox`, `root key`, `identity_mixed`.
  - `/bin/grep -rn 'U-38' docs`; `/bin/grep -n` on `docs/TODO_CONSOLIDATED.md` for `Run 3`, `B32`, `B109`, `step1_trial_history`, `boot-proxmox`; hits read in place.
  - The ruling file `logs/e2e_session/OWNER_RULING_run3_series_20261208.txt` (main checkout), read whole.
- Documents found that already decide, schedule or record the subject:
  - `docs/TODO_CONSOLIDATED.md` §0 row "Step 0-6 test pass under WATCHER on real data" (`:108`): Run 3 settings, owner 09:59.
  - `docs/TODO_CONSOLIDATED.md` §0 row "Run 3 (Step 1 progress JSON)" (`:109`).
  - `docs/TODO_CONSOLIDATED.md` B32 (multi-trial switched search, PARKED until Run 3), B109 (too few survivors, Run 3 runs with it as is), B116, B121.
  - `docs/drafts/run3_v1/RUN3_RUNBOOK_20261208.md` (the runbook; U-38 at `:315`, `:488`, `:727`), `docs/drafts/run3_ready_20261208/RUN3_READINESS.md`, `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:1531` (U-38 defined).
  - Land 8 (`70dedf8`): Run 3 option (i), `--trials` means trials to add; resume binds to dataset/PRNG/seed-range identity (row B107).
- Labels for the items below:
  - The series result itself (section 2-5): `NEW` (a result; the settings are `ALREADY RECORDED`, row `:108`, owner 09:59).
  - U-38 measured (section 6): `NEW` as a measurement; the question was `ALREADY RECORDED` as a runbook unknown (`RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:1531`), not as a to-do row.
  - P10 range trap (section 7) and one staging folder per run (section 8): `NEW` (no hit for either in the runbook or the to-do).
  - Step 1 trial-history counts of 0 (section 9): `NEW` (no row found by keyword search for `step1_trial_history` and `forward_survivors` in the to-do, `BACKLOG.md`, `LEADS.md`).
  - Study marked `step1_study_identity_mixed` in run 2 (section 10): `ALREADY RECORDED` (built in Land 8, B107; `window_optimizer_bayesian.py:95`).
  - Nothing here `CHANGES A RULING`.
- Not searched: the Proxmox hosts, ser8 archives, the private repository, project files that are not in the repository.

## 1. What this is, and its limits
Three runs of the pipeline on real data, one folder, one Optuna study, three seed chunks of 2^28.
Runs 1 and 2 stopped after Step 1; run 3 ran Steps 0-6. It is **one frozen pass**: one window search
(three trials) and one training. It is **not a measurement of the learning loop**, and it is **not a
hit-rate measurement**: the pool cannot be graded because the cut ends at the 2026-02-26 midday draw and
no later draw is in the dataset (last record of `daily3.json` in the run folder:
`{'date': '2026-02-26', 'session': 'midday', 'draw': 246}`, 3,615 records). No statement below says
whether TFM works.

## 2. Settings (owner 09:59, `OWNER_RULING_run3_series_20261208.txt`)
- Run folder `/home/michael/run06r3_20261208`, made from `04e43ba` at 14:07 with the run 2c cut
  (sha256 `6a4d1a9cd06ccc2b1bebcc2994465867fa386758ba609b5dc1378693b267b31b`, re-read: the cut file and
  `daily3.json` in the folder both hash to it).
- R-A option (a): runs 1 and 2 `--end-step 1`, run 3 `--end-step 6` (the two launch scripts differ only at
  line 510: `--end-step 1` vs `--end-step 6`).
- Pins for run 1 = run 2c's: window 12, anchor (offset) 1434, midday, thresholds 0.30/0.30, skip 0-16
  (re-read in each run's `CLI param overrides`, log line 6).
- Step 1 search `s1s-277dc938bfeb6b3d0bab6a41d6a239a68cc9adf330790acf9f7ffd50ee61f73c`, range
  [2,415,919,104, 3,221,225,472), three chunks of 2^28, `trials_per_chunk` 1, pinned; opened 14:24, P11 PASS.
- Study `window_opt_1796768975` (created by run 1; runs 2 and 3 pass it as `study_name`).
- Survivor cap: one-off in words for all three runs (owner 10:37 "#1 yes"; 14:24 "yes" after seeing the
  P10 figures). The cap file is unchanged.

## 3. The three runs
Source: `logs/gate12_20261208_142745.log`, `_143912.log`, `_144847.log` in the run folder;
`step1_trial_history` in `prng_analysis.db` (read with `?mode=ro&immutable=1`).

| Run | Launch (log name) | Steps | Chunk [start, end) | Trial | Settings | Step 1 result | Step 1 PASSED |
|---|---|---|---|---|---|---|---|
| 1 | 14:27:45 | 0-1 | [2415919104, 2684354560) | 0 (pins, warm-start) | W12 O1434 midday skip 0-16 FT 0.30 RT 0.30 | 12,424 bidirectional survivors | 14:32:51 |
| 2 | 14:39:12 | 0-1 | [2684354560, 2952790016) | 1 (sampled, study resumed) | W48 O33 midday+evening skip 4-75 FT 0.636 RT 0.390 | 0 bidirectional candidates, value 0.0 | 14:45:07 |
| 3 | 14:48:47 | 0-6 | [2952790016, 3221225472) | 2 (sampled) | W39 O60 midday+evening skip 7-118 FT 0.470 RT 0.634 | 0 bidirectional candidates, value 0.0 | 14:55:03 |

Each run's log records `[STEP1-SEARCH S7] credited` for its chunk, so the range
[2,415,919,104, 3,221,225,472) is swept. Run 3: Steps 2-6 PASSED at 15:00:09, 15:02:03, 15:02:06,
15:20:59, 15:21:08; `PIPELINE COMPLETE - all 6 steps finished!` at 15:21:08. No halt flag at the
between-run checks (lead-reported in the ruling file, 14:38 and 14:48).

In run 1, the hybrid phases dominate the survivor volume before the bidirectional intersection: the
log reports `forward_survivors.json: summary only (2,367,056)` and `reverse_survivors.json: summary only
(596,440)` (lines 353-354), then 12,424 bidirectional.

## 4. Gates
- **Volume gate (P10), 14:22**, chunk of run 1, pinned trial: **REFUSE** (`logs/stage4/volume_gate.log`
  lines 6-12). Phase 1 0 hits / 67,108,864 sampled; phase 2 1 hit, projection 4.0; phase 3 (hybrid)
  593,105 hits / 67,108,864, projection 2,372,420 (95% [2,366,386, 2,378,466]); phase 4 (hybrid reverse)
  596,437 / 268,435,456, projection 596,437. Cap 50,000. Owner confirmed the one-off with those figures
  at 14:24 ("yes").
- **Between-run checks** at 14:38 and 14:48 (ruling file): three NCPROOF lines each (re-read in
  `logs/netconsole_all_rigs.log`: 14:14:33-34, 14:38:31-32, 14:48:20-21 from .121, .155, .163), 8 cards
  and no workers per CT, no agent, no halt flag, port free, tree clean (the last five lead-reported, not
  re-read).
- **Preflight** passed in every run (3/3 and 4/4).
- **Step 5 training health (run 3)**: `Training health check (fixed): model=catboost severity=critical
  action=RETRY` with "Early stop ratio 0.08 (best best_val_round=31 of 390 rounds)"; "Max training
  retries (0) exhausted -- proceeding to Step 6" (log lines 3849-3851). Retries are 0 by design until
  R1-8 is fixed (row B79). Recorded as measured; it is a training-diagnostic line, not a hit-rate result.
- **Step 6 signal gate**: "Signal quality: weak", "Signal quality gate PASSED: weak", "Confidence: 0.4"
  (Step 6 section of the run 3 log).

## 5. What Steps 2-6 consumed, and what they produced (run 3)
- **Input**: the cumulative survivor generation. After run 3 Step 1 the log says
  `[S172 D3.5][GENERATION PUBLISHED] 12,424 rows now current`, `L2 winners: 0`, `Prior rows: 12,424`
  (lines 360-365). Step 2's input binding (line 443): generation
  `gen-20261208T225502215609Z-step1_java_lcg_2952790016`, NPZ sha256 `f8f06e96...7414`, `row_count 12424`.
  Step 3 loaded 12,424 survivors from the NPZ and logged "scored rows equal the NPZ (12424 seeds)". All 12,424 come from run 1's pinned trial (window 12); runs 2 and 3 added none.
- **Step 5** (`diagnostics_outputs/compare_models_summary_latest.json`, sha256 `acad608d...1b5`,
  run `S88_20261208_230212`, 20 trials per family, 89 features):

  | Family | Score (best effort) |
  |---|---:|
  | catboost | +0.002524 |
  | neural_net | +0.002177 |
  | lightgbm | -0.002754 |
  | xgboost | -0.004960 |

  Winner catboost. CatBoost as built in run 3 (read from the archived `best_model.cbm`): iterations 390,
  depth 6, 32 trees; its sidecar `final_fit_settings` records the Optuna choice 390/6. XGBoost's sidecar
  has no `final_fit_settings` (as on the rerun; row B121).
- **Step 6** (`predictions/next_draw_prediction.json`, sha256 `fbe34543...2905`): status success, method
  `scored_rows`, model catboost, pool of 20:
  678 147 620 838 072 156 102 704 582 722 314 994 331 296 921 532 301 173 267 906.
  Raw scores 0.213286 to 0.213032 (spread 0.000255, std 0.0000614, 20 unique). Step 6 records
  `optimal_window_config.json` as an input with its hash (`role: upstream_config`, sha256
  `e9eda081...cfffce`).
- **Not gradeable** (section 1). One frozen pass.

## 6. U-38, as measured
U-38 (runbook unknown): which trial Step 1 publishes for Steps 2-6.
- After run 3, `optimal_window_config.json` describes the **latest** trial, not the best one:
  `window_size 39, offset 60, skip 7-118, bidirectional_count 0, optimization_score 0.0,
  last_trial_number 2`. The best is kept only as fields: `best_trial_number 0, best_value 12424.0,
  best_bidirectional_count 12424`. Re-read here; the same held after run 2 for trial 1 (ruling file, 14:47).
- The published survivor generation is **cumulative**: 12,424 rows, all from run 1 (section 5).
- So the window fields of the config and the survivors Steps 2-6 trained on describe different trials.
- **Still unread**: whether Steps 2-6 read the window fields of `optimal_window_config.json` (window size,
  offset, skip range) for anything. Step 6 hashes the file as an input; what it reads from it is not read.
  Measurement that settles it: read the Step 2-6 code paths that open the file, and list the fields each
  uses. If any uses the window fields, a run whose last trial is not the best would score or predict with
  a window its survivors did not come from; how that bears on pool hit rate is then a walk-forward question.

## 7. The P10 range trap (lead error, kept)
The first P10 run sampled run 2c's range, not run 1's: `volume_params.json` was copied from run 2c and
carries `seed_start` / `seed_end_exclusive` (kept as `logs/stage4/WRONG_RANGE_run2c_volume_params.json`:
2,147,483,648 to 2,415,919,104; the corrected `volume_params.json`: 2,415,919,104 to 2,684,354,560). The
runbook's P10 does not tell the operator to set the range. Correction: P10 must say "set `seed_start` and
`seed_end_exclusive` to this run's chunk".

## 8. One empty staging folder per run of a series
The launcher refuses a staging folder that is not empty (`/home/michael/run06r3_launch_20261208.sh:123`:
`staging_dir {st} is not empty: a Stage 4 run starts a fresh miner ledger`). Each run therefore used its own
new empty folder: `run06r3_staging_20261208`, `_run2`, `_run3` (all three exist). Runbook option (a) does not
say this. Correction: option (a) must say "one new empty staging folder per run of the series".

## 9. Step 1 trial-history survivor counts are 0 on the miner path
`step1_trial_history` rows for the three trials hold `forward_survivors 0, reverse_survivors 0,
bidirectional_survivors 0`, while `trial_score` is 12424.0 for trial 0. The score is right; the three count
columns are not. Cause, read at `04e43ba`: `window_optimizer_bayesian.py:826-827` sets the trial attribute
`bidirectional_count` to `len(result.bidirectional_survivors)` whenever that is a list; on the miner path the
list is empty (the survivors go to the NPZ), so 0. `:473-474` read trial attributes `forward_count` /
`reverse_count`, which no line of that file sets. Run 2c's trial result held forward 3, reverse 4,
bidirectional 12,323 (lead-reported, not re-read). No reader of the three columns was found in the Step 1
files grepped by the lead (not exhaustive; lead-reported). Record-keeping gap; a Step 1 code fix after Run 3,
normal route. To-do row B122.

## 10. Other things seen in the logs (recorded, no verdict)
- Run 2 marked the study `step1_study_identity_mixed` ("its step1_study_identity.seed_start=2415919104 !=
  this run's 2684354560; automatic selection will refuse it from now on"). This is the Land 8 behaviour
  (B107); runs 2 and 3 resumed because the study name was passed explicitly.
- Runs 2 and 3 print `NEW BEST [Trial 2]` / `[Trial 3]` and `Best config: W48_O33...` / `W39_O60...` for trials
  of value 0.0, while the next line says `best=12424 @ trial 0`. Log wording; the stored best is trial 0.
- Run 2 and 3 used skip-delivery ranges wider than the measured baseline (run 2: `[SKIP-DELIVERY] 72 skip
  hypotheses per seed against the baseline's 17 (4.24x)`, a WARNING that time and volume were measured
  only at [0, 16]).
- B109 (too few survivors) did not fire after runs 2 and 3 although each trial produced 0 candidates: the
  published generation stayed at 12,424 (cumulative).

## 11. Deviations from the runbook
1. P10 first run on the wrong range (section 7); re-run on the right range, the wrong one kept.
2. Runs 2 and 3 each got a new empty staging folder (section 8); run 3 got its own launcher copy
   `run06r3_launch_20261208_run3.sh` (sha256 `00be160d...373f`) differing from
   `run06r3_launch_20261208.sh` (`7c2d6f6e...3df1`) only in `--end-step 6`.
3. Netconsole was armed by the lead as root from VM101 (key auth works), not by the owner at the host
   console as the netconsole runbook said (corrected in `docs/RUNBOOK_NETCONSOLE_REARM.md` in this landing).
4. No `boot-proxmox` step was needed: the rigs came up in Proxmox with CT100 running.

## 12. Who did what, on whose words (owner words verbatim, PST)
From `logs/e2e_session/OWNER_RULING_run3_series_20261208.txt`:
- 09:59 owner: "quetion for run 3- i will follow your recommendations" (settings, section 2).
- 10:37 owner: "#1 yes. #2 yes. #3 I will power the gpu psu- YOU have authorization to power the rigs on via
  their tuya app- . this chat is getting long- give the cammands to lan- THEN update the handoff and provide a
  small intro" (#1 = the cap one-off covers runs 1-3).
- 13:57 owner: "gpu psu are on". The lead switched the three rig outlets on (rigpower.py) at 13:57.
- 14:14 owner on netconsole: "you are authorized to do this". The lead armed netconsole on .121/.155/.163 at 14:14.
- 14:24 owner, shown the P10 figures: "yes". The lead opened the search (P11 PASS).
- 14:27 owner: "telegram is open- i authorize YOU to begin the step3 run". The lead launched run 1.
- 14:38 owner: "yes- the autorization covers launching runs 2 and 3 as well, each after its checks pass".
  The lead launched run 2 (14:39) and run 3 (14:48) after the checks.
- 15:29 owner: "Go ahead and shutdown rig 6600 and rig 6600b". The lead powered off both hosts as root at
  15:29 and switched their outlets off at 15:31; rig-6600c left on. GPU PSUs are the owner's, by hand.
- Drive upload (B77) paused 14:25-15:26 for the runs and resumed (lead-reported; resume at 15:26 is in the
  ruling file).
- Rig facts lead-reported, not re-read: 8 AMD cards per CT; P02b 9 of 9 files equal main on each CT.

## 13. Limits
- One frozen pass; not a measurement of the loop; not a hit-rate measurement; the pool is not gradeable
  on this cut.
- Steps 2-6 trained on one trial's survivors (run 1, window 12); runs 2 and 3 contributed none.
- Step 5 scores are single-split test scores; the replicate series (`docs/drafts/step5_replicates_20261208/
  STEP5_REPLICATES_RESULT_20261208.md`) shows run-to-run spread of the same order as these scores.
- U-38's remaining question (section 6) is unread.
- Facts marked lead-reported were not re-read.
