# Second practice run, 2026-12-25: the record

300 made-up draws, played by TFM with WATCHER approving its retrains by itself. Figures only, taken from the run's log and from the Observation Console's import of the run. All times are Pacific time.

**Start:** Friday 2026-12-25, 4:48 PM, by the owner. **End:** Saturday 2026-12-26, 12:43 AM.

## What ran

| | |
|---|---|
| Code | main `7e81968` and 3 packages, commit `10ac45e`, a private test copy (the log's first line) |
| Draws | made up; 2290 before the first played draw, 300 held out and played one by one, from 2024-07-20 midday |
| Step 1 | 4:48 to 4:49 PM; 1096 survivors |
| Histories | the last 300 of the 2290 draws left out; 1832 training draws, 158 label draws |
| Steps 2 and 3 | 4:49 to 4:55 PM, on the three rigs (8 cards each) |
| Step 5, first training | 4:55 to 6:04 PM, four model families; the winner was made with 1990 draws |
| The 300 draws | from 6:04 PM; TFM predicts, seals, is graded, releases and retrains by itself |

Settings, in this practice workspace only: `pool_size` 300; `retrain_histories: mode` on; `cooldown_runs` 50; `cooldown_graded_draws` 50; `max_streak` 3; `trigger_approver: retrain` watcher; the first retrain after draw 51 at the earliest. Main's own settings were not touched.

## The retrains

Hits on the 300 held-back draws, new model against the model that was live, with pools of 20, 100 and 300 numbers.

| Retrain | After draw | Begin | End | 20: new / live | 100: new / live | 300: new / live | Decision | Reason, word for word |
|---|---|---|---|---|---|---|---|---|
| 1 | 51 (2024-08-14 midday) | Fri 6:15 PM | Fri 7:32 PM | 9 / 5 | 31 / 33 | 92 / 79 | accepted, live | "300-number pool 92 of 300, floor 75; 100-number pool 31, live model 33, at most 10 fewer allowed" |
| 2 | 102 (2024-09-08 evening) | Fri 7:44 PM | Fri 8:45 PM | 5 / 10 | 22 / 30 | 88 / 98 | accepted, live | "300-number pool 88 of 300, floor 75; 100-number pool 22, live model 30, at most 10 fewer allowed" |
| 3 | 153 (2024-10-04 midday) | Fri 8:57 PM | Fri 10:11 PM | 5 / 3 | 33 / 22 | 99 / 87 | accepted, live | "300-number pool 99 of 300, floor 75; 100-number pool 33, live model 22, at most 10 fewer allowed" |
| 4 | 204 (2024-10-29 evening) | Fri 10:24 PM | Fri 11:28 PM | 8 / 6 | 31 / 39 | 87 / 105 | accepted, live | "300-number pool 87 of 300, floor 75; 100-number pool 31, live model 39, at most 10 fewer allowed" |
| 5 | 255 (2024-11-24 midday) | Fri 11:41 PM | Sat 12:31 AM | 7 / 7 | 36 / 32 | 87 / 83 | accepted, live | "300-number pool 87 of 300, floor 75; 100-number pool 36, live model 32, at most 10 fewer allowed" |

**Retrains 1 to 4 were judged with the two sessions' pools exchanged on the dates stored evening first (about 250, 200, 150 and 96 of 300 draws); both models of a retrain alike.** Retrain 5: judged the same way, 45 of 300 draws. The vote program makes vote number t for the draw that has t draws before it in time, but labels it with row t of the file, and the check went by the label. Where the file stores a date's evening before its midday, each session's pool was therefore compared with the other session's draw. The correction is in M1 item 26's set (`docs/drafts/m1_item26_landing_set_s851a/`), file `agents/retrain_check.py`, function `_orderings`. The figures of this run stay as they are.

How the numbers are counted: the held-back draws dated before the first played draw, that is 300 less the draws played so far (249, 198, 147 and 96 for retrains 1 to 4).

## The trainings

`score_best_effort` of each family, as Step 5's comparison wrote it, rounded to five places.

| Training | Winner | neural_net | catboost | lightgbm | xgboost |
|---|---|---|---|---|---|
| first | neural_net | -0.00455 | -0.01004 | -0.04312 | -0.02925 |
| retrain 1 | catboost | -0.01650 | -0.01237 | -0.11806 | -0.10822 |
| retrain 2 | neural_net | -0.00017 | -0.00696 | -0.03024 | -0.03105 |
| retrain 3 | catboost | -0.03022 | -0.00728 | -0.02856 | -0.04314 |
| retrain 4 | neural_net | 0.01788 | -0.00221 | -0.04438 | -0.04526 |
| retrain 5 | catboost | -0.01983 | -0.00381 | -0.05296 | -0.05590 |

Two different verdicts of Chapter 14 exist for each training. The console shows the one that the training itself wrote at its end. The run's own table (`records/TABLE.txt`) shows the later regrade, which also applies WATCHER's early-stop rule. So one training can be "ok" in the one and "critical" in the other: CatBoost at the first training, whose best round was the first of 268.

## The hits of the played draws

Each draw was predicted and sealed before it came, then graded.

| Part | Draws | Hits, 20 numbers | Hits, 100 numbers | Hits, 300 numbers |
|---|---|---|---|---|
| start to retrain 1 | 51 | 0 | 4 | 8 |
| retrain 1 to retrain 2 | 51 | 1 | 3 | 16 |
| retrain 2 to retrain 3 | 51 | 0 | 3 | 15 |
| retrain 3 to retrain 4 | 51 | 1 | 9 | 17 |
| retrain 4 to retrain 5 | 51 | 1 | 5 | 12 |
| retrain 5 to the end | 45 | 0 | 0 | 12 |
| **all draws** | 300 | 3 | 24 | 80 |

For the pool of 20 the import also names 2024-07-19 evening, the draw before the first played one: "no sealed record for a target that was due". It is not one of the 300.

## What is kept, and where

- **The run itself:** `/home/michael/practice_second` on VM101: the learner's folder `learn`, the practice workspace `ws` with the sealed pools, grades, WATCHER's approvals and each retrain's training. Not in the repository.
- **The run's own copy of its records:** `/home/michael/practice_second/records`, 4,455 files with their sums, and `TABLE.txt`. Not in the repository.
- **The log:** `practice_second.out`, not in the repository.
- **The console's import** (experiment `practice_second`): the files below, with the sums of their sources in its `SOURCES_SHA256SUMS.txt`. Not in the repository.

| File | sha256 |
|---|---|
| `practice_second.out` | `56d07e4f798bbe4c74e28276457ec3ed953cc7aca2e9e26dbbc11c514aed5814` |
| `progress.json` | `9d6ff920002fdf7f5b2606ac0a7a9d629e385003a1c994585675d2631ccca303` |
| `first.json` | `08edbd542b9178b90861585a145c9c4fa2105591a4766e9b15917cf4de7c2e6d` |
| retrain 1, `retrain-34092ecbc8124d96bcd00ff3ba4fe33f.json` | `0b6819e1e190ba0792c43cf46c4b9c8057b8f09b7f7b58a7c13cc2454cd5b31b` |
| retrain 2, `retrain-90617b9d09374bba8ca873d75bc63bec.json` | `9d61d9137495519cf8a990a3cceafbd1399e8273fcd5319e6683185d91480691` |
| retrain 3, `retrain-2ef677ce09fb45e3aa98e31387bde1c5.json` | `17b06ac03b92d8ce8a8b83a5701ab4cfb305f1b101bbb9dcb943099ac5ebf2a0` |
| retrain 4, `retrain-cbde6a32eb1b46e9b949c60d786d05d4.json` | `fa464987173754c0faaea130c49d1f4176f344ec81012e01546c1f4e37e52dc6` |
| retrain 5, `retrain-888777149edf44d1ac46b8f4b4c13685.json` | `d3ce9bdcaff112467f8f9c4bf5c84f337442dcc805d2c089d8490b7138508c62` |

The first practice run of the same day is recorded beside this page (`CONVERSATIONS_20261225.md`, `record/`). Made-up draws only; no real draw was touched.
