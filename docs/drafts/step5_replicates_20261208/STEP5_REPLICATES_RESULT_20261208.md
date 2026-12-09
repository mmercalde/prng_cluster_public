# Step 5 replicates result - the eleven experiments - 2026-12-08 (PST)

Task s153a (documents only). Facts re-read in the record named unless marked **lead-reported, not
re-read**.

## Prior record
- Searches run (worktree at `04e43ba`): `/bin/grep -n -i -E 'replicate|split.seed|B10 |B116|B121|tree_count|preserv|eleven'`
  on `docs/TODO_CONSOLIDATED.md`; `/bin/grep -l -E -i 'tree_count|preserv|eleven'` over
  `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md`
  and `docs/exchange/` (hits for `preserv` and `eleven` read in place: none is about these experiments);
  the ruling file `logs/e2e_session/OWNER_RULING_step5_experiments_preservation_20261208.txt`, read whole;
  the two Beta notes of 2026-12-08 (sections A, B, D of the console note; sections 2 and 6 of the
  findings note).
- Documents found that already decide, schedule or record the subject:
  - `docs/TODO_CONSOLIDATED.md` B10 (split-seed replicates; walk-forward hit-rate part open).
  - B116 (run06r2c Step 5 finding; 37 constant features).
  - B121 (XGBoost has no `final_fit_settings`).
  - §0 R-22 rows, including the CatBoost row ("every trial and the final fit used 200/8").
  - B46 cleanup list `docs/drafts/cleanup_b46_20261208/B46_CLEANUP_LIST_20261208.md`; scratch rule of 2026-12-05.
  - Plan and scripts: `docs/drafts/step5_replicates_20261208/S147A_PREP.md`, `run_step5_replicates.sh`,
    `summarize_replicates.py` (Land 9); rerun result `docs/drafts/land9_20261208/STEP5_RERUN_RESULT.md`.
- Labels:
  - Replicate results (section 2): `ALREADY RECORDED` as planned work (B10); the numbers are `NEW`.
  - CatBoost as built (section 3): `NEW` as measured; consistent with the R-22 CatBoost row (`ALREADY RECORDED`).
  - 37 constant features: `ALREADY RECORDED` (B116); re-verified here.
  - Preservation (section 6): `NEW` row B125 from the owner's 14:32 ruling.
  - Nothing here `CHANGES A RULING`. It does exempt the eleven from the B46 list and the 2026-12-05 scratch
    rule, on the owner's own 14:32 words.
- Not searched: the Proxmox hosts, ser8 archives, the private repository, project files that are not in the repository.

## 1. What was run
Nine replicates of Step 5 on run06r2c's inputs (owner 09:40 "since we are doing reruns- lets do thi
now", `OWNER_RULING_run3_series_20261208.txt`), plan S147A:
- **POST** = commit `6b7f2c3` (R-22 landed), run06r2c's command plus `--split-seed S`, S = 1..5 (POST_1..POST_5).
- **PRE** = commit `75b4e8c` (before R-22), the same command without `--split-seed`, four repeats (PRE_1..PRE_4).
- Reference rows: run06r2c itself (PRE code) and the seed-42 rerun of 09:30 (POST code).
Both lanes started 09:50:24 PST; PRE finished 11:44:17, POST 11:59:45; every replicate rc 0
(`logs/STATUS_PRE` sha256 `8affec06...d2b0`, `logs/STATUS_POST` sha256 `8d2ff2a5...8409`).
Together with run06r2c and the rerun these are **the eleven experiments**.

## 2. summary.txt (verbatim)
`/mnt/scratch/step5_replicates_20261208/logs/summary.txt`, written 11:59 PST, 38 lines, sha256
`5c8962dfe8919884702e11a47464a2ab3e6e00103f079e301bcff405edf83c5d`.

```
BASE = /mnt/scratch/step5_replicates_20261208
  run06r2c (ref)         archive = /home/michael/run06r2c_20261206/models/reinforcement/compare_models/S88_20261207_015929
  seed42_rerun (ref)     archive = /mnt/scratch/step5_rerun_20261208/repo/models/reinforcement/compare_models/S88_20261208_171031
  POST_1                 archive = /mnt/scratch/step5_replicates_20261208/POST_1/repo/models/reinforcement/compare_models/S88_20261208_175033
  POST_2                 archive = /mnt/scratch/step5_replicates_20261208/POST_2/repo/models/reinforcement/compare_models/S88_20261208_181856
  POST_3                 archive = /mnt/scratch/step5_replicates_20261208/POST_3/repo/models/reinforcement/compare_models/S88_20261208_184552
  POST_4                 archive = /mnt/scratch/step5_replicates_20261208/POST_4/repo/models/reinforcement/compare_models/S88_20261208_191613
  POST_5                 archive = /mnt/scratch/step5_replicates_20261208/POST_5/repo/models/reinforcement/compare_models/S88_20261208_194420
  PRE_1                  archive = /mnt/scratch/step5_replicates_20261208/PRE_1/repo/models/reinforcement/compare_models/S88_20261208_180659
  PRE_2                  archive = /mnt/scratch/step5_replicates_20261208/PRE_2/repo/models/reinforcement/compare_models/S88_20261208_183319
  PRE_3                  archive = /mnt/scratch/step5_replicates_20261208/PRE_3/repo/models/reinforcement/compare_models/S88_20261208_190316
  PRE_4                  archive = /mnt/scratch/step5_replicates_20261208/PRE_4/repo/models/reinforcement/compare_models/S88_20261208_193206

test score = training_metrics.r2 on the replicate's test rows
lane  row                    seed  n_test  rc  neural_net   lightgbm    xgboost   catboost  best      
------------------------------------------------------------------------------------------------------
PRE   run06r2c (ref)         -     2464    -    -0.004798  -0.002021  -0.003024  +0.005840  catboost  
POST  seed42_rerun (ref)     42    2464    -    +0.003494  +0.001016  +0.001251  +0.002865  neural_net
POST  POST_1                 1     2464    0    +0.003493  +0.007307  +0.006794  +0.006182  lightgbm  
POST  POST_2                 2     2464    0    +0.001139  -0.003758  -0.004829  +0.002032  catboost  
POST  POST_3                 3     2464    0    +0.002629  -0.000801  -0.004047  +0.002207  neural_net
POST  POST_4                 4     2464    0    +0.001277  -0.002147  -0.003860  +0.002154  catboost  
POST  POST_5                 5     2464    0    +0.002645  -0.001503  -0.005179  -0.000208  neural_net
PRE   PRE_1                  -     2464    0    +0.003856  -0.003426  +0.001515  +0.006178  catboost  
PRE   PRE_2                  -     2464    0    +0.000831  +0.003754  +0.003031  +0.007961  catboost  
PRE   PRE_3                  -     2464    0    +0.001601  -0.008860  -0.001171  +0.002710  catboost  
PRE   PRE_4                  -     2464    0    +0.003613  +0.001392  +0.003362  +0.000782  neural_net

per lane and family (ref rows included in their lane)
lane  family       n        min     median        max
POST  neural_net   6  +0.001139  +0.002637  +0.003494
POST  lightgbm     6  -0.003758  -0.001152  +0.007307
POST  xgboost      6  -0.005179  -0.003953  +0.006794
POST  catboost     6  -0.000208  +0.002180  +0.006182
PRE   neural_net   5  -0.004798  +0.001601  +0.003856
PRE   lightgbm     5  -0.008860  -0.002021  +0.003754
PRE   xgboost      5  -0.003024  +0.001515  +0.003362
PRE   catboost     5  +0.000782  +0.005840  +0.007961
```

## 3. Group medians and overlap
| Family | PRE median (n 5) | POST median (n 6) | PRE range | POST range |
|---|---:|---:|---|---|
| neural_net | +0.001601 | +0.002637 | -0.004798 .. +0.003856 | +0.001139 .. +0.003494 |
| lightgbm | -0.002021 | -0.001152 | -0.008860 .. +0.003754 | -0.003758 .. +0.007307 |
| xgboost | +0.001515 | -0.003953 | -0.003024 .. +0.003362 | -0.005179 .. +0.006794 |
| catboost | +0.005840 | +0.002180 | +0.000782 .. +0.007961 | -0.000208 .. +0.006182 |

- The PRE and POST ranges **overlap for all four families**.
- Best family per row: PRE catboost 4 of 5 (neural_net 1); POST neural_net 3, catboost 2, lightgbm 1.
- All scores lie between -0.0089 and +0.0080 (R2 on 2,464 test rows).
- Limits: PRE rows differ by an unseeded split, POST rows by a seeded one; the two lanes do not share
  split indices, so a PRE/POST difference here mixes code change and split. These are test R2 values,
  **not pool hit rates**; nothing here says whether either code gives pools that hit more often than
  k/1000. Single run06r2c window; one frozen pass per replicate.

## 4. CatBoost as built
Read from each archived `catboost/best_model.cbm` (`get_all_params()` iterations and depth, and
`tree_count_`). Measured by the lead at 14:16 and **re-read here** (all eleven agree):

| Experiment | Code | Iterations (built) | Depth (built) | Trees kept | Sidecar `hyperparameters` iterations / depth |
|---|---|---:|---:|---:|---|
| run06r2c | PRE | 200 | 8 | 195 | 362 / 8 |
| PRE_1 | PRE | 200 | 8 | 25 | 234 / 9 |
| PRE_2 | PRE | 200 | 8 | 13 | 234 / 9 |
| PRE_3 | PRE | 200 | 8 | 34 | 685 / 8 |
| PRE_4 | PRE | 200 | 8 | 33 | 371 / 8 |
| seed42_rerun | POST | 524 | 8 | 155 | 524 / 8 |
| POST_1 | POST | 619 | 3 | 50 | 619 / 3 |
| POST_2 | POST | 374 | 6 | 37 | 374 / 6 |
| POST_3 | POST | 625 | 3 | 5 | 625 / 3 |
| POST_4 | POST | 234 | 9 | 6 | 234 / 9 |
| POST_5 | POST | 350 | 7 | 21 | 350 / 7 |

Run 3 (same code as POST, different data) built 390 / 6 with 32 trees.

What this shows, with its limits:
- **Best-model trimming predates R-22**: PRE models keep 13-195 of 200 trees.
- What R-22 changed is that the chosen iterations and depth are **built**: every PRE model is 200/8; every
  POST model matches its Optuna choice. This matches the landed R-22 CatBoost row ("every trial and the
  final fit used 200/8").
- **Correction**: the PRE sidecar `hyperparameters.iterations` values (362, 234, 234, 685, 371) and depths
  (8, 9, 9, 8, 8) are the values Optuna **chose**, not the values built. Any reading of PRE sidecars as
  "what was trained" is wrong for CatBoost.
- No statement here about which is better for hit rate.

## 5. What Beta said (two notes, 2026-12-08; byte copies in `docs/research/console/`)
- `BETA_NOTE_STEP5_REPLICATE_FINDINGS_20261208.md` (sha256 `9a51ff34...3bce`) §2: retained trees are
  noteworthy; asked to recover PRE tree counts and to "Determine whether this behavior existed before
  R-22. Do not assume that best-model trimming represents a defect." §6: items 1-5 read-only from
  existing artifacts first; item 6 a controlled PRE/POST comparison with identical split indices.
- `BETA_NOTE_CONSOLE_VISION_AND_STEP5_FOLLOWUP_20261208.md` (sha256 `e3e83a99...6577`) §A: "Beta accepts
  Alpha's checkpoint-derived findings"; the lower POST median is an open question; "A controlled
  same-split comparison belongs under existing row B10." §B: the 37 constant features are already B116.
  §D: the console vision extends B110/B111 and O3-O5; "The owner has not authorized a change to the
  existing build order."
- Beta's notes are not binding; no new training is authorized (owner 14:32).

37 constant features, re-verified here: `~/run06r2c_20261206/diagnostics_outputs/neural_net_diagnostics.json`
`unused_features`: `columns 89`, `columns_excluding_constant 52` (89 - 52 = 37). Already row B116.

## 6. What is open
1. **Same-split PRE/POST comparison** under B10 (Beta §A; findings §6 item 6). Not authorized to run;
   the owner has authorized no additional training.
2. **Read-only inventory of the eleven** first (Beta findings §6 items 1-5: CatBoost validation behaviour,
   effective NN architectures, Chapter 14 records, XGBoost effective configuration and rounds). Item 1
   (PRE tree counts) is done (section 4).
3. **Preservation** (owner 14:32, `OWNER_RULING_step5_experiments_preservation_20261208.txt`), verbatim:
   "Preservation plan approved for execution after the Run 3 series. Additional requirements: 1. Preserve
   the original directory structures and all available artifacts. 2. Generate a SHA-256 manifest and
   verify it against the destination copies. 3. Retain an accessible copy on SER8 for Scientific
   Observation Console development. 4. If storage permits, maintain an additional independent backup on
   Zeus. 5. Classify these eleven experiments as permanent scientific research data, exempt from routine
   cleanup. 6. Preserve Beta's complete expanded Scientific Observation Console vision in the repository
   under the existing research track. Report archive locations, file counts, total sizes, missing
   measurements and verification results. Do not interfere with Run 3. No additional training is
   authorized by this preservation task."
   - The eleven: run06r2c (`/home/michael/run06r2c_20261206`), the seed-42 rerun
     (`/mnt/scratch/step5_rerun_20261208`), POST_1..5 and PRE_1..4 (`/mnt/scratch/step5_replicates_20261208`).
   - **Preservation is NOT DONE.** Not yet done: inventory with a sha256 manifest, verified archive, SER8
     copy, Zeus copy, the list of measurements that exist and that were never captured. Requirement 5
     (exempt from routine cleanup, including the 2026-12-05 scratch rule and the B46 list) holds from
     14:32. Requirement 6 is met by this landing's two byte copies under `docs/research/console/`.
     Row B125.
