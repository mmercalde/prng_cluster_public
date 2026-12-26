# ATTACK l154a: one play (`scripts/practice/play_once.py`), build lt41, row B41 (M2)

**M2, ONE PLAY: BREAK 4, GAP 6, NIT 3; a second play possible without handwork no; anything real touched no; ready for Gemini: no; before the first real play: make `optuna_studies/` in the checkout before Step 1, or Step 1 stops at its study database.**

Base `1b618e0` (first command, matched). I wrote none of the package. No commit, push, card, rig, pipeline step or training. No fix is written here.

## Prior record

**Searches run** (worktree at `1b618e0`):
1. `grep -rlEi 'play_once|dev/shm/prng|ramdisk'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (first 30 file names looked at, no file opened from this list).
2. `grep -n 'B41'` and `'| B40'` in `docs/TODO_CONSOLIDATED.md`; both rows read (B41's first 1,500 characters).
3. `grep -rn 'optuna_studies' docs/drafts/*/RUNBOOK* docs/drafts/item6_v1/*.md`, lines with `mkdir`.
4. `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md` lines 110-119, 140-185 and 295-310, and a `grep` for idle.

**Found.** B41 (`docs/TODO_CONSOLIDATED.md:365`): selfplay on RANGE-MINER, when TFM is idle. The design (`:303` area) lists the separate caller as approved, not built. B40 (`:364`): a fresh checkout lacks `optuna_studies/` and `schemas/field_mappings.json`; OPEN. Five runbooks make the folder by hand, for example `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:202`.

| Item | Label |
|---|---|
| BREAK 1, missing study folder | the cause is ALREADY RECORDED (B40); that this runner walks into it is NEW |
| BREAK 2, second play refused | leftovers "need owner handling" is ALREADY RECORDED in READY; its effect on repeating is NEW |
| BREAK 3, BREAK 4, GAP 1, 2, 3, 5, 6, all NIT | NEW. That nothing claims port 5700, the card or `/dev/shm` is ALREADY RECORDED (design `:119`) |
| GAP 4, more than one trial | "unverified" is ALREADY RECORDED (READY); what the code does is NEW |

Nothing changes a ruling. **Not searched:** VM101, the host, SER8, the private repository, the owner's ruling files in `logs/`, and `docs/TB_RULING_REQUEST_*` apart from search 1's pattern.

**Inputs.** `SHA256SUMS_lead`: all correct. `attack1/` holds two files only: `package_lr54.diff` and `READ_l148a.md`. The brief names probes, planted faults and logs there; they are not there. The package applies cleanly; both file hashes equal READY's.

**Fixed paths.** `tests/test_play_once.py`: its only dataset name is `daily3_practice.json` (`:17`, `:207`), under `tmp_path`; it replaces the RAM-disk base with `tmp_path/ramdisk` (driver text in `run()`). `tests/test_practice_streams.py`: `REPO` is the tree it stands in (`:46`), its work folder is `REPO/data/...` (`:58`), so in the scratch tree. Nothing was left out for this reason.

## Findings

### BREAK 1. The first real play stops in Step 1
The runner clones the repository and starts Step 1 there (`play_once.py:193`, Step 1 call after it). `optuna_studies/` is git-ignored (`.gitignore:157`) and no line of Step 1 makes it. Step 1 opens `<checkout>/optuna_studies/window_opt_<time>.db` (`window_optimizer_bayesian.py:2237`, `:2443`).
- By run, real Optuna: without the folder, `OperationalError: unable to open database file`; with it, the study opens (`logs/p6.log`).
- Step 1 itself was not run. That it stops there is from the source and from B40.
- The person reads "Step 1 ended before listening on port 5700", which points at the port. The real reason is only in `step1.log`.
- READY's list of what must be ready does not name it. The stand-in Step 1 opens no study, so the tests cannot see it.
- Smallest right way: the runner makes the folder in the checkout before Step 1.

### BREAK 2. No second play without handwork
Both folders stay after a play, and the start refuses either one (`play_once.py:56-59`, `:223-232`). By run (`logs/p2.log`), the next play was refused with exit 2 after: a good play, `--until step3`, a failed Step 2, a failed Step 3, a stopped Step 2. After the folders were removed by hand the next play ran. An ordinary Step 2 or 3, and so the practice run of item 54, leaves the same folders and blocks a play too.
- **The smallest right way:** drop the refusal (`:56-59`) and `prepare_ramdisk` (`:223-229`, `:232`), and keep the look for another run. The pipeline's own preload already handles leftovers: it removes `.ready`, empties the folder, copies, and checks each copy by sha256 (`ramdisk_preload.sh`, the localhost part of `preload_ramdisk`). By run with the real preload and its base moved: old files gone, new file in place.
- A folder of its own is larger: the path is fixed in `ramdisk_preload.sh:20`, `generate_scorer_jobs.py:35` and `generate_step3_scoring_jobs.py:240-241`.
- `clear_ramdisk.sh` is the wrong tool: it also removes the folders on every node of `distributed_config.json` over ssh.
- With the refusal gone, the look for another run is the only guard, so BREAK 4 and GAP 1 must be settled with it.

### BREAK 3. A closed terminal leaves the work running and the card held
The runner handles SIGTERM and SIGINT only (`play_once.py:191-192`), and every child has its own session. By run at five steps (`logs/p4.log`): SIGTERM left nothing running. SIGHUP, which a closed terminal or a lost ssh sends, ended the runner and left the step running. At Step 1 both Step 1 and the GPU worker went on. No row is written for that step. READY's command is typed in the foreground. Under `nohup` the signal is ignored. SIGKILL leaves the same; no program can catch that one.

### BREAK 4. The look for another run refuses its own starter
Only the runner's own process is left out (`:54`). By run with the real `pgrep` (`logs/p3.log`):

| Started by | Result |
|---|---|
| typed directly, or `nohup` | runs |
| `timeout 3600 python ... play_once.py` | refused, "Another TFM run is active" |
| `bash -c 'cd X && python ... play_once.py; ...'`, the shape of many ssh, `su -c` and cron lines | refused |

By reading: a WATCHER that is alive and waiting also matches, so WATCHER could not start a play. The requirement is that selfplay runs by itself when TFM is idle; the design counts waiting for WATCHER as idle (`docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:51`).

### GAP 1. What the look finds by mistake, and what it misses

| Found by mistake | Missed |
|---|---|
| an editor on `window_optimizer.py` | WATCHER started as `python3 -m agents.watcher_agent` (used in `docs/SOAK_TEST_HANDOFF_PROMPT.md:141`) |
| `tail -f` of a log with such a name | the practice loop of item 54, `-m` or as a file |
| pytest on `tests/test_window_optimizer.py` or `tests/test_play_once.py` | `scripts_coordinator.py` (Step 2 and 3 jobs) |
| `grep` naming such a file | Step 5, `meta_prediction_optimizer_anti_overfit.py` |
| | a left-over `range_miner_worker.py`, the program that holds the card |

A WATCHER started as a file is found, also between two steps, as long as its process lives.

### GAP 2. "Exit 0" without output reads as a good step
By run (`logs/p5.log`): each of five steps in turn exited 0 and wrote none of its files. The row had exit 0, an absent file was named nowhere, and the play returned 0. This includes an episode without a record. The real Steps 2 and 3 check their inputs, so an empty Step 1 is likely caught there. For the episode nothing comes after it.

### GAP 3. The next play can learn nothing from the report
Rows hold commands, times, exit codes, hashes and, for the episode, the last 8 KiB of text. No result number and no pointer to one: window, thresholds, survivor count and model results are in other files. The draws are the same in every play (fixed spec; by run, two builds were equal, `logs/p9.log`), no option changes a setting apart from trials and seeds, and each play's study stays in its own checkout. This is one play, as asked. It is not yet a loop.

### GAP 4. `--trials` above 1 cannot work as built (by reading)
At the end of a trial the coordinator sends every worker a shutdown (`miner/range_miner_coordinator.py:10811`), and the worker then ends (`miner/range_miner_worker.py:3255`, `:2755`). The runner starts one worker, once. Trial 2 would wait 180 s for a worker and fail. READY says only "unverified". The test for `--trials 2` has a stand-in that runs no trial.

### GAP 5. The 180 s limit measures something else
The coordinator's 180 s (`range_miner_coordinator.py:417`) is how long it waits for workers after it listens. The runner counts 180 s from Step 1's start to its listening. How long that takes on VM101 is not measured.

### GAP 6. Fourteen of 22 planted faults are not caught
See the table below. The most important: any program on port 5700 accepted as Step 1; the look losing `window_optimizer`; a remote node accepted; a step left running after a failed wait.

### NIT
1. "Another TFM run is active" does not say which process.
2. A stop at the machine set or the RAM-disk folder (`:222`, `:227`) writes no row in `report.jsonl`.
3. Every play keeps a full clone: about 231 MB of history (`git rev-list --disk-usage HEAD`) and 116 MB of files, about 350 MB before any result. Nobody removes it, and READY gives no size.

## 1. The earlier attack

`READ_l148a.md` is a reading of item 54. It ran no program, so there is no probe to run again. Its findings against this package:

| Finding | Here | By |
|---|---|---|
| GAP 1, owner and mode checks gone | not in this package | reading |
| GAP 2, worker must wait for the port | done by the runner | p7, real listener |
| NIT 1, `/tmp` and no environment line | gone: home folder and the environment's Python | READY's command |
| NIT 2, NIT 4 | not in this package | reading |
| NIT 3 / F1, only this machine in Steps 2-3 | works with item 54 | own tests, 25 passed |

## 4. Nothing real is touched

By run, stand-in programs, every write traced (`logs/p8.log`): 81 writes, none outside the play's own temporary folders. No name of a real dataset, pointer, ledger, prediction, study or coverage database was opened.

The real programs were not run. By reading, their writes stay in the play's checkout: the study (`window_optimizer_bayesian.py:23`), the coverage record `prng_analysis.db` (relative path), model and policy files (`--project-root`). The production study path is fixed only in the route for `--n-parallel` above 1, which this runner does not use. Outside the play folder, only `/dev/shm/prng/step2` and `step3` are written. The traced real run is still open.

## 5. The worker and Step 1 (`logs/p7.log`, real listener and real `ss`, private network)

| Case | Result |
|---|---|
| Step 1 listens | worker connects, exit 0, worker gone |
| port held by another program, Step 1 dies | exit 1, no worker started |
| port held, Step 1 lives on | stopped at the limit, no worker started |
| Step 1 dies after it listened | its exit code, worker gone |
| worker dies at once | the runner does not notice; Step 1's own 180 s limit must end it. `worker_exit_code` is in the row |
| runner stopped by SIGTERM | nothing left at any step |
| runner ended by SIGHUP or SIGKILL | BREAK 3 |

## 7. The first real play on VM101

`/home/michael/venvs/torch/bin/python scripts/practice/play_once.py /home/michael/m2_play_once_001 --commit HEAD`, from the landed checkout.

Must be so: item 54 and this package landed; the owner's yes; the 3080 Ti free; port 5700 free; both RAM-disk folders absent, also after the first practice run; no editor, log view or test on the named files; started directly or with `nohup`. In the way: BREAK 1 (`window_optimizer_bayesian.py:2237`), then BREAK 2 after any Step 2 or 3. `schemas/field_mappings.json` is absent too; B40 records a traceback and a run that still finished. Not known: whether one trial over 16,777,216 seeds leaves enough survivors for Step 2.

## 9. Off is off

The two trees differ only by the two new files (`logs/p11_treediff.log`). Same exit code and output on both for four commands (`logs/p11_off.log`). `tests/test_practice_streams.py`: 2 failed, 31 passed on both; not caused by this package, cause not looked into.

## 10. The withdrawn test

None of "counted test", "commitments", "independent schedule", "governing commitment" or "uncounted" is in the runner, its tests or READY.

## 11. Planted faults (`logs/p10a.log` to `p10c.log`; control without a fault: 25 passed, item 54 on)

| # | Fault | Result |
|---|---|---|
| 1 | look loses `window_optimizer` | not caught |
| 2 | look loses `selfplay_orchestrator` | not caught |
| 3 | look loses the two step scripts | not caught |
| 4 | failed look let through | caught by `test_shared_ramdisk_refusal[probe-error]` |
| 5 | own process not left out | caught by `test_success[False]` |
| 6 | occupied check: step2 only | caught by `test_shared_ramdisk_refusal[occupied]` |
| 7 | occupied check: step3 only | not caught |
| 8 | occupied check sees files only | caught by `test_shared_ramdisk_refusal[occupied]` |
| 9 | wrong RAM-disk base path | not caught |
| 10 | limit 1.8 s instead of 180 s | not caught |
| 11 | any program on 5700 accepted | not caught |
| 12 | no second look whether Step 1 lives | not caught |
| 13 | step left running after a failed wait | not caught |
| 14 | worker not killed | caught by `test_success[False]` |
| 15 | reason not in the row | caught by `test_worker_never_starts_without_listener[early-exit]` |
| 16 | reason not printed | caught by the same |
| 17 | failed wait reads exit 0 | caught by the same |
| 18 | RAM-disk folder may exist | not caught |
| 19 | step3 folder not made | not caught |
| 20 | remote node accepted | not caught |
| 21 | worker without the card setting | not caught |
| 22 | failed `ss` read as "not in time" | not caught |

A first round of this table was thrown away: its copied tree failed `test_dates` without any fault. The control was added after that.

## 12. READY's sentences

| Sentence | True? |
|---|---|
| 24 passed and 1 skipped; 25 passed with item 54 | yes, by run |
| no worker without a listener; a late listener is waited for | yes, by run |
| "The host needs Git, Bash, `pgrep`, `ss` ... and space" | not complete: `optuna_studies/` (BREAK 1) |
| "Keep TFM idle" is enough for the look | no: see BREAK 4 and GAP 1 |
| "they need owner handling before the next play" | yes, and that is BREAK 2 |
| "On success the command returns zero" | yes; the reverse does not hold (GAP 2) |
| "multiple-trial option ... only stand-in coverage" | true but too mild (GAP 4) |
| the builder's own red runs and `/tmp/lt41` logs | not checked, not in my inputs |

**Left, by line:** `play_once.py:193` on, no study folder; `:54` starter and waiting WATCHER; `:46-47` names; `:56-59`, `:223-232` leftovers; `:191-192` SIGHUP; `:170` absent outputs; `--trials` and one worker.

## 13. The smallest part that does the job

| Part | Needed? | Why |
|---|---|---|
| clone, draws, five calls, clean environment | yes | the play itself |
| wait for the port, by Step 1's process | yes | the worker connects once |
| look for another run | yes, corrected | shared card and shared folders |
| refusal of old RAM-disk folders, `prepare_ramdisk` | no | the preload does it; this stops the second play |
| handing down the machine set | yes | keeps Steps 2-3 on this machine |
| kill of step and worker, exit codes | yes | frees the card |
| `report.jsonl` with hashes | yes | file hashes are policy |
| the "item 54 must land first" message | no, once item 54 has landed | cannot appear then |
| `--until step3` | not for this requirement | serves the practice page |
| `--trials` | no, as built | GAP 4 |

Nothing here measures hit rate.

## Scratch
One folder, `/tmp/l154a.FJZq`, with two trees and item 54's files; removed at the end. Planted fault 14 left two stand-in workers asleep (process ids 1088384 and 1099586, no card, no port); I stopped both by id at the end. No process was killed for memory.
