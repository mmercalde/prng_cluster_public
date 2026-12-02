# AUDIT · Real Daily 3 ranges touched by runs before November 2026 · item 7 lane E follow-up · 2026-12-01

Team Alpha agent, read-only, worktree at `62b3ad7`. No GPU, no ssh, no network, no commit, no push. Only reads,
`find`, `grep`, `ls`, read-only SQLite (`mode=ro&immutable=1`) and small Python reads of row counts, dates, sessions,
file names and run metadata. **No draw value was printed.** Index = combined row index of the real dataset
(main-tree `daily3.json`, sha256 `513648160d35…`, 18,068 rows, 2000-01-01 to 2026-02-26, mtime 2026-03-04).

**Yardstick.** This audit measures nothing about hit rate. It lists which back draws earlier runs looked at, so the
item 7 gate can be graded on draws no selection step has seen. No verdict on TFM.

Parent audit: `~/tfm_worktrees/sub/20261201-071718-s29a_ranges/docs/drafts/item7_v1/AUDIT_INSPECTED_RANGES_20261201.md`
(here "parent"). This file closes the gap it names in §2 "Limits" and in "Not searched" (main-tree result dirs
before November 2026, `~/miner_*`, the three `draw_5000` cycles).

---

## Prior record

### Searches run (2026-12-01; main tree = `~/distributed_prng_analysis`)

| # | Command and scope | Found |
|---|---|---|
| R1 | `ls -la` of main-tree `models/`, `results/`, `results_archive/`, `diagnostics_outputs/`, `predictions/`, `optuna_studies/` (+ `archive/`), and of `~/miner_*` | dirs in §1 |
| R2 | `find <dir> -type f` with mtime ranges over 36 other main-tree output dirs (`anti_overfit_results`, `full_scoring_results`, `scoring_chunks`, `optimization_results`, `policy_history`, `diagnostics_history`, `fingerprints*`, `backtest_temp`, `telemetry`, `watcher_requests`, `scratch_kpi_sweep`, `baselines`, `data`, `tmp`, …); count of files dated 2026-02-26 to 2026-11-01 | §1 rows 9-13 |
| R3 | Python: row count, first/last date, sha of every main-tree `daily3*.json`, `train_history.json`, `holdout_history.json`, `lottery_history.json`, `synthetic_*.json`, `pa_pick3.json` | §1 row 1 |
| R4 | Python over all 18,213 `results/configs/*_config.json`: `analysis_parameters.dataset_file` with first/last timestamp | §1 row 2 |
| R5 | Read-only SQLite over all 134 `optuna_studies/**/*.db`: trial params `offset`, `window_size`, `session_idx`; study and trial user-attribute keys | §1 row 3 |
| R6 | Read-only SQLite over the 6 miner ledgers (`~/miner_staging`, `~/miner_ledger_archive` ×2, `~/miner_ledger_backup_20261118_1834`, `~/miner_forensic_20260823/ledger`, main-tree `data/prod_shape_scoping/live_staging_copy`): `trial_context` dataset sha, window size, anchor, sessions | §1 row 4 |
| R7 | Python over every `*.json` under `models/reinforcement/compare_models/`, `models/test_*/`, `diagnostics_outputs/`: `data_context.training_window`, `.holdout_window`, survivor source | §1 rows 6-7 |
| R8 | `chapter13_cycle_history.jsonl`: the three cycles whose `draw_id` is `draw_5000`, value-like keys redacted; `chapter_13_diagnostics.py` draw-id rule; `lottery_history.json` composition | §2 |
| R9 | `/bin/grep -E "\b1[0-8],?[0-9]{3} (draws\|rows\|records\|entries)"` over `docs/*.md` (other dataset sizes); `/bin/grep daily3` over all `docs/SESSION_CHANGELOG_2026010*`–`20260225*` | sizes 17,945 (2025 scrape, never a run input found), 18,183 raw / 18,068 dedup (S112); no pre-S112 changelog names `daily3` |
| R10 | `/bin/grep -liE "backtest\|hit rate\|graded\|recall\|walk-?forward"` over `docs/SESSION_CHANGELOG_202603*`–`202610*`; read the hits in S149, S176-S179 | no real-data grade (§1 row 13) |
| R11 | `find` main tree for `*backtest*`, `*evaluate_pool*`, `*walk_forward*`, `*selfplay*`, `*episode*` dated 2026-02-26 to 2026-11-01 (excluding `.py`, tests) | none |
| R12 | main-tree `logs/` files dated 2026-02-26 to 2026-11-01, grouped by name | sieve, gate 12, AC7, S174, ZMQ and miner infrastructure logs only |
| R13 | `git log` of `distributed_config.json` `search_bounds`; `git log -S` for the uncapped-anchor flag in `window_optimizer.py` | §1 row 3 bounds |

The full prior-record sweep (`docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, TODO,
BACKLOG, LEADS, `docs/exchange/`) was done for item 7 by the plan and carried by the parent (parent "Prior record").
Not re-run here; R9 and R10 cover `docs/` for this question only.

### Documents found that already record the subject

| Doc | What it records |
|---|---|
| Parent §2 "Limits", "Not searched" | this gap, UNVERIFIED |
| `docs/SESSION_CHANGELOG_20260226_S112.md:70-90` | first real-data scrape: 18,183 raw, **18,068** after dedup; manifests switched from `synthetic_lottery.json` (~5,000) to `daily3.json`; "First Real-Data Pipeline Run" (§6) |
| `docs/SESSION_CHANGELOG_20260228_S113.md:27-31` | `train_history.json` 14,454 / `holdout_history.json` 3,614 from `daily3.json` (18,068), 80/20 chronological |
| `docs/SESSION_CHANGELOG_20260314_S143.md:195-212` | PA Pick 3 experiment (another game) reverted; CA train/holdout deleted for a clean CA Step 1 |
| `docs/SESSION_CHANGELOG_20260720_S176.md:12-45` | WATCHER KPI probes: assumed rates and closed forms, no draws read |
| `daily3_current.json` (pointer manifest) | `record_count 18068`, `predecessor_sha256: null`, published 2026-08-01 |

### Labels

| # | Item | Label |
|---|---|---|
| O1 | Every real-data run found used the 18,068-row dataset; Step 1 split at 14454 | ALREADY RECORDED (S113 `:29-31`; parent §1 row 1 for the November runs); NEW for the March-October runs as a checked fact |
| O2 | All Step 1 sieve windows and all miner windows on real data lie in combined `[0, 2239]` | NEW (parent §1 row 10 had the November ones) |
| O3 | Step 3/5 real-data runs, 2026-02-27 to 2026-03-11: labels on `[14454, 18068)`; Step 5 sidecar holdout metadata `[14454, 15454)` | NEW |
| O4 | Step 6 run 2026-03-07: next-draw prediction, nothing graded | NEW |
| O5 | Step 4 meta-optimizer (2026-03-06/07) read aggregate statistics of `train_history.json` = `[0, 14454)` | NEW; same class as parent §1 row 5a (owner question Q2 there) |
| O6 | Chapter 13 `draw_5000` cycles are synthetic | NEW (closes parent "Not searched") |
| O7 | Pre-2026-02-26 runs (Steps 3-6, selfplay, Chapter 13, compare-models 4000/1000) are synthetic | ALREADY RECORDED (S112 `:84-85`); checked here |

### What was not searched

See the closing section **Not searched**.

---

## 1. Runs found, by place

"Graded" = pools scored against drawn values. "Label / holdout" = draws whose hits made a target or held-out
score. "Read" = draw values used as input only.

| # | Place | Runs and dates | Dataset rows | Split | Range touched, combined index | Inside `[4402, 14453)`? | Anchor |
|---|---|---|---|---|---|---|---|
| 1 | Main-tree data files | — | `daily3.json` 18,068 (mtime 2026-03-04); immutable copy `daily3-20260801T…-513648160d35.json` same sha; `train_history.json` 14,454, `holdout_history.json` 3,614 (mtime 2026-11-19) | 14454 = `int(18068*0.8)` (`window_optimizer.py:717`, `:1287`) | — | — | R3; `daily3_current.json` `.record_count` |
| 2 | `results/configs/` (18,213 sieve coordinator configs) | `synthetic_lottery.json` 11,466 (2025-12-30 to 2026-02-23); `daily3.json` 6,602 (2025-12-30 to 2026-04-17); immutable real copy 52 (2026-08-21 to 2026-11-19); `pa_pick3.json` 48 (2026-03-14, another game); `daily3_oldest_500.json` 12, `test_synthetic_500.json` 10, other 22 | 18,068 from 2026-02-26 on. The 68 `daily3.json` configs dated 2025-12-30 to 2026-02-07: file size at that time **UNVERIFIED** | Step 1 | Sieve input only: see row 3 bounds | No (read only, and below 2240) | R4 |
| 3 | `optuna_studies/` (124 + 10 in `archive/`, 131 with trials) | Step 1 window searches, 2026-03-15 to 2026-11-19 | 18,068 (no dataset key stored in the studies; inferred from row 1 dates and row 2) | 14454 | Every trial: `offset + window_size` ≤ **142** on the session-filtered list. Midday entries 0-141 = combined `[1039, 1321]`; evening / both = `[0, 141]` | No (read only) | R5. Window slice = `draws[offset : offset + window_size]` after the session filter (`window_optimizer_integration_final.py:266-268`; `miner/range_miner_worker.py` `load_residue_window`) |
| 3a | Studies not kept (Step 1 runs 2026-02-26 to 2026-03-14) | — | 18,068 | 14454 | Bounds in `distributed_config.json` `search_bounds` at every commit from 2025-12-07 to 2026-08-02: offset `[0, 100]`, window ≤ 500 (≤ 50 from 2026-03-13). Worst case midday entries 0-599 = combined ≤ **2239** | No (read only) | R13. The uncapped anchor domain landed 2026-11-24 (`bd5eb56`), after this period |
| 4 | `~/miner_*` ledgers (6 DBs) | RANGE-MINER trials, 2026-08 to 2026-11-18 | 18,068 (every `trial_context.dataset_sha256` = `513648160d35…`) | Step 1 | 14 distinct windows, anchors 0-82, sizes 6-29. Combined extremes `[0, 21]` to `[1189, 1199]` (midday W12 A25 = `[1089, 1111]`, as parent row 10) | No (read only) | R6. Run I's anchor 6695 window is not in these ledgers; parent row 10 records it at `[14430, 14452]` |
| 5 | `full_scoring_results/` (14 Step 3 runs, 2026-01-25 to 2026-03-11), `scoring_chunks/`, main-tree `survivors_with_scores.json` (2026-03-11, 84 survivors) | Real-data Step 3 from 2026-02-27 | 18,068 | train `[0, 14454)`, holdout `[14454, 18068)` | `holdout_hits`, `holdout_features`, `holdout_quality` over the whole holdout history (`git show fb1bff3:full_scoring_worker.py:231-270`, `:408-429`) = `[14454, 18068)`. Train features read `[0, 14454)` | Labels: **no**. Train features: read only | R2; S113 `:29-31` |
| 6 | `models/reinforcement/` + `compare_models/S88_20260307_*`, `S88_20260308_*` (27 metas) | Real-data Step 5, 2026-03-06 to 2026-03-07 | 18,068 | Sidecar: `training_window` 1-14454, `holdout_window` 14455-15454 (1-based) = `[14454, 15454)`; this is metadata built from `len(lottery_history)` and `--holdout-draws` (`meta_prediction_optimizer_anti_overfit.py:573-606`, `:1647-1648`). The actual target is Step 3's `holdout_hits` on `[14454, 18068)`; Step 5's own holdout is a split of survivors | Labels at or after 14454 | **No** | R7; `models/reinforcement/best_model.meta.json` `.data_context` |
| 7 | `compare_models/S88_20260221_*` to `S88_20260226_042518` (47 metas), `diagnostics_outputs/` and `models/test_*` (286 files, no window) | 2025-12 to 2026-02-25 local | Synthetic: `training_window` 1-4000, holdout 4001-5000 = `int(5000*0.8)` of `synthetic_lottery.json`; `synthetic_train.json` holds 4,000 rows | — | — | No (not real data) | R7; S112 `:84-85`. Last one is 2026-02-25 21:17 local, before the real-data switch |
| 8 | `optimization_results/meta_optimization_2026030[67]*.json`, `catboost_info/` | Step 4 meta-optimizer, 2026-03-06/07 | 18,068 | reads `train_history.json` (`adaptive_meta_optimizer.py:89-90`) | Aggregate pattern statistics over `[0, 14454)`: value counts and 10 windowed slices (`adaptive_meta_optimizer.py:300-440`). Not a grade; "Intentionally does NOT inspect holdout_hits" (`:10`, `:33`) | Read, aggregate (see §3) | R2 |
| 9 | `predictions/next_draw_prediction.json`, `predictions/history/predictions_20260306_*`, `…20260307_*` | Step 6, 2026-03-06/07 | 18,068 | — | Pool for the draw after the dataset end. Inputs: `best_model.pth`, `survivors_with_scores.json` | No | `.agent_metadata.inputs` |
| 10 | `predictions/history/` Feb 8-15, `results/predictions/` Jan 11-28, `prediction.json` (2026-01-01) | Step 6 | synthetic era | — | — | No (before 2026-02-26) | R1 |
| 11 | `learned_policy_active.json` (episode `selfplay_20260129_…`), `learned_policy_candidate.json` (`selfplay_20260224_…`), `policy_history/` (2026-02-02 to 02-23), `telemetry/` (02-23) | Selfplay Phase 3A | synthetic era | k-fold 3 on survivors | — | No (before 2026-02-26) | R2 |
| 12 | `diagnostics_history/` (01-14 to 02-15), `llm_proposals/`, `watcher_requests/`, `strategy_history/`, `backtest_temp/` (2025-10), `fingerprints*` (2025-12-26; PRNG fingerprints per family, not draws), `results_archive/` | Chapter 13, WATCHER, early tools | synthetic or generator output | — | — | No | R2 |
| 13 | `scratch_kpi_sweep/` (2026-07-20), `baselines/` (03-19), `harness_npz/` (04-19), `tmp/` (07), `data/prod_shape_scoping/` (08) | KPI probes, threshold baseline, fixtures, miner copies | — | — | KPI findings use assumed rates (`.assumptions.baseline_source "explicit --baseline-hit-rate"`); baseline holds thresholds only | No | R2, R10; S176 `:12-45` |

No run found between 2026-02-26 and 2026-11-01 that grades pools, builds labels, holds out or validates on any row
below 14454. Logs in that period are sieve, gate 12, AC7, S174, ZMQ and miner runs (R12).

## 2. The three `draw_5000` cycles

| Cycle | Started (UTC) | Outcome |
|---|---|---|
| `cycle_20260115_024303` (line 0) | 2026-01-15 02:43 | `pending_approval` (regime_shift trigger) |
| `cycle_20260115_024729` (line 1) | 2026-01-15 02:47 | `proposal_rejected` (`delta_too_large`) |
| `cycle_20260118_213722` (line 2) | 2026-01-18 21:37 | `proposal_rejected` (`frozen_parameter`) |

Trace:

- Chapter 13 reads `lottery_history.json` by default (`chapter_13_diagnostics.py:52`) and takes `draws[-1]`. When the
  last draw has no `draw_id`, the id is `f"draw_{len(draws)}"` (`:174`). So `draw_5000` is the last row of a
  5,000-row `lottery_history.json`.
- Today that file holds 5,148 rows: 5,000 `draw_source: synthetic_bootstrap` then 148 `synthetic`; every row carries
  a `true_seed` (R8; metadata `total_draws 5148`, `synthetic_count 148`, last updated 2026-02-15). On 2026-01-15/18
  it held the 5,000 bootstrap rows.
- Checks, booleans only: the 5,000 bootstrap rows are not `synthetic_lottery.json` (0 of 5,000 positions equal), and
  their first 12 values match no 12-row run anywhere in the real dataset (0 matches).
- All three cycles predate the real data (2026-02-26). The jsonl's last write is 2026-02-15.

**`draw_5000` is synthetic row 4999 of the bootstrap history. It is not a real row.**

## 3. Answer

**Halves `[4402, 9428)` and `[9428, 14453)` are clean** of every grade, label, holdout and validation range found in
the places searched. Every real-data run since 2026-02-26 used 18,068 rows and split at 14454. Everything earlier
was synthetic.

What touched the slice as **input only** (same class the parent already lists as "read, not graded"):

1. Step 3 train-side features and Step 1's `train_history.json`, `[0, 14454)` (row 5).
2. The Step 4 meta-optimizer's aggregate statistics over `[0, 14454)` on 2026-03-06/07 (row 8): value-count spread
   and windowed slices of the train history; its outputs are sizing hints (survivor count, network layers, epochs). Like the parent's frequency control (parent
   §1 row 5a), it summarises the whole train range. It scores no pool and grades no draw. Whether it disqualifies
   anything is the owner's call under parent Q2; this audit does not count it as inspection.

No Step 1 sieve window or miner window from before November reaches the slice (max combined index 2239, rows 3-4).

**Ranges to add to `gate_state/inspected_ranges.jsonl`: none.** The parent's seed list stands.

**Limits.** This holds for the places searched. The pre-2026-02-26 `daily3.json` size is UNVERIFIED (68 sieve
configs only, sieve input in `[0, 2239]`, no downstream run on record: no changelog before S112 names `daily3`,
R9). The Step 1 studies from 2026-02-26 to 2026-03-14 were not kept; their bounds come from config history, not from
trial records (row 3a).

## Not searched

- The host (Proxmox), the rigs and CT100s, ser8 and its archives, the private repository, and project files outside
  the repository, including session handoffs and owner-intent files not in `docs/`.
- Worktrees under `~/tfm_worktrees/`, `~/agent_lanes_20261130`, `/mnt/scratch` (the parent covered the November
  ones it names); `~/skipsw_run_*` beyond the parent's S5.
- Main-tree `logs/` contents: grouped by file name only (R12), not read. `logs/e2e_session/` not re-read.
- `~/miner_forensic_20261118_runI` and `~/miner_forensic_20260823` beyond the ledger DB (3,555 and 12,302 other
  files, sieve shards).
- Contents of `results/csv`, `results/json`, `results/detailed`, `results/summaries` beyond the config files (same
  run ids as R4), and the `results/window_opt_*` sieve outputs.
- Main-tree root JSON files beyond R3 and the ones named in §1 (e.g. `step2_results.json`, `full_scoring.json`,
  `scoring_jobs*.json`, `ranked_predictions_s87.json`); main-tree `backups/`, `old_results/`, `MagicMock/`, `steps/`.
- `docs/archive/` (absent or empty in the main tree); the full prior-record sweep (carried from the plan via the parent).
- Git history of untracked data files: `daily3.json` is git-ignored (`.gitignore:41`), so its pre-2026-03-04
  contents cannot be recovered from git.
- No draw value was read into output; no hit count was recomputed.
