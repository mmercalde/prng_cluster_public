BUILT: yes
## Prior record

- The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `376c101`. The second command, `git apply inputs_launcher/pkg/package_lt41.diff`, exited 0 and added the two B41 files.
- `rg -n -i 'range.miner.*(selfplay|episode)|\bB41\b|play_once|practice episode' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` exited 0 with 26 matching lines, including overlapping globs. `docs/TB_RULING_*` included the ruling requests.
- **ALREADY RECORDED** B41 calls for selfplay during TFM idle periods, B40 records the missing study directory and field-mapping schema, and B37 records the worker exit at trial end (`docs/TODO_CONSOLIDATED.md:367`, `:370`, `:371`). The idle policy and the later caller are in `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:40`, `:147`, and `:303`. The corresponding Alpha and Beta records are `docs/exchange/to_beta/X-SELFPLAY-ENGINE_R1_ALPHA_REVIEW_REQUEST_rangeminer_as_selfplay.md:50` and `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_CHAT_BETA_20261204.md:80`.
- **ALREADY RECORDED** Item 54 localhost handoff and the earlier runner's listener and RAM-disk behavior appear in `inputs_launcher/pkg/READY_lt41.md:20`–`:22`. The four breaks, four related gaps, timing limit, and original fault results are recorded in `inputs_launcher/attack/ATTACK_l154a.md:32`–`:91` and `:137`–`:162`. **NEW** This round's runner corrections and synthetic proofs are in the table below. No ruling changes.
- VM101, the host, SER8 archives, the private repository, owner ruling files outside the checkout, the referenced s103i plan, and the earlier `/tmp/lt41.*` proof files are NOT CHECKED, outside the clone.
- `(cd inputs_launcher/attack && sha256sum -c SHA256SUMS)` exited 0 with 28 verified entries. The package manifest used the original draft paths. `sha256sum -c inputs_launcher/pkg/SHA256SUMS` on the final tree exited 1 because the two sources had changed and the three draft files were supplied under `inputs_launcher/pkg/`. Hashing those three files at their supplied paths and the two sources immediately after application matched all five recorded sums.

### Refit

| Input | Old and new lines |
|---|---|
| `package_lt41.diff` | No refit. Both files were additions. The two hashes immediately after apply matched `inputs_launcher/pkg/SHA256SUMS:1`–`:2`. |
| Item 54 proof only | Copied the committed `execution_set.py` and `step23_endpoints.py` into `/tmp/lw41-item54` using `git show HEAD:<path>`. The included-file check and apply of `package_lr54.diff`, each with `--include=step23_endpoints.py`, exited 0. The loaded endpoint change is at fixture `step23_endpoints.py:142`. |
| Full package | `git read-tree HEAD` with a disposable index exited 0. From an empty worktree with that clean index, `git apply --check --index --whitespace=error package_lw41.diff` and `git apply package_lw41.diff` each exited 0. Both reconstructed files matched the build by `cmp`, exit 0. |
| Delta | `git apply --check --whitespace=error delta_since_lt41.diff` and `git apply delta_since_lt41.diff` each exited 0 in a temporary tree with the two original lt41 files. Both reconstructed files matched the build by `cmp`, exit 0. |

### Brief points

| Point | Result and evidence |
|---|---|
| 1. Study and early failure | The lt41 clone went directly from draws to Step 1 (lt41 `scripts/practice/play_once.py:194`–`:209`), whose database path uses the checkout's `optuna_studies/` (`window_optimizer_bayesian.py:23`, `:2237`). The runner now creates the directory and appends the final log line to the early-listener-exit sentence (`scripts/practice/play_once.py:254`, `:278`). The tests open a made-up SQLite study and check the early-exit sentence (`tests/test_play_once.py:349`, `:355`). |
| 2. Repeat and reuse preload | Removed the lt41 RAM-disk refusal and both creates (lt41 runner `:56`–`:59`, `:223`–`:232`). The existing localhost preload creates the target, checks copies by checksum, and replaces stale files (`ramdisk_preload.sh:96`, `:196`–`:218`). Two stand-in plays in sequence use the same relocated preload paths. The second case seeds them through a standalone Step 3 preload first. Both cases verify the new survivor bytes and the removal of an obsolete file (`tests/test_play_once.py:121`, `:362`). |
| 3. Terminal close | The lt41 handler covered SIGTERM and SIGINT only (lt41 runner `:191`–`:192`). SIGHUP now runs the same handler when the inherited disposition permits it. The runner terminates the step process group and the worker process group, waits for the worker, and writes the interrupted row (`scripts/practice/play_once.py:152`, `:228`, `:247`, `:265`). The six SIGHUP cases cover clone through episode, including a live worker at Step 1. The harness checks the recorded signal and that the stand-in PIDs are gone (`tests/test_play_once.py:97`, `:213`, `:388`). |
| 4. Other runs | The lt41 probe matched command-line substrings and excluded only its own PID (lt41 runner `:43`–`:55`). The replacement checks Linux argv boundaries, skips the runner and its ancestors, and prints the PID and matched command. Cases cover WATCHER as file and module, practice loop, Steps 1, 2, 3 and 5, both coordinators, the RANGE-MINER worker, the orchestrator and a separate play runner. Tests also cover editor, log, test, search, command-string matches, the starter, and an unavailable process list (`scripts/practice/play_once.py:32`–`:122`, `tests/test_play_once.py:396`–`:440`). A waiting WATCHER counts as active for this runner, and the caller that starts plays from WATCHER is a later piece. |
| 5. Outputs and trial count | The lt41 runner recorded any files it found and accepted child exit 0 without them (lt41 runner `:170`–`:172`); it accepted a positive trial count and started one worker (lt41 runner `:37`–`:40`, `:136`–`:143`). A zero-exit child with a missing required file now gives a failed row naming the path. An episode can legitimately record no winner, so the episode record is required and a policy candidate is hashed if emitted (`selfplay_orchestrator.py:759`–`:765`, `scripts/practice/play_once.py:235`–`:241`, `:310`–`:313`). The runner refuses `--trials` above one before making a play directory or starting a child. The existing coordinator ends a trial by shutting down workers on this path (`miner/range_miner_coordinator.py:10808`–`:10811`, `scripts/practice/play_once.py:113`, `tests/test_play_once.py:444`–`:457`). |
| 6. Result pointers | `report.jsonl` Step 1 `writes["learn/optimal_window_config.json"]` is the SHA-256 for the window and `bidirectional_count` in that same file (`window_optimizer.py:1218`–`:1264`, `window_optimizer_bayesian.py:1592`–`:1599`). The emitted survivor set is `writes["learn/bidirectional_survivors_binary.npz"]` in that row. The episode row has `writes["episode.json"]` for the episode record. The runner uses the existing fingerprint fields and the pointer test was already green on lt41 (`scripts/practice/play_once.py:18`, `:284`, `:313`, `tests/test_play_once.py:460`, `/tmp/lw41-red-final.log`). |
| 7. Owner handoff | The five lines in READY give the command, prerequisite, disk size, cleanup, and next M2 piece. The command follows the existing CLI (`scripts/practice/play_once.py:102`–`:109`). |

### Planted faults

One runner mutation per run. Each was restored before the next run. The earlier 22-fault attack is on record at `inputs_launcher/attack/ATTACK_l154a.md:137`–`:162`; this table covers this round.

| Fault | Selected proof | Exit and counts |
|---|---|---|
| Skip the study directory | `test_study_directory` | 1, 1 failed, 54 deselected |
| Omit the last Step 1 log line | `test_step1_early_exit_shows_last_log_line` | 1, 1 failed, 54 deselected |
| Restore the old RAM-disk refusal and prepares by running lt41 | `test_repeat_with_preload` | 1, 2 failed, 53 deselected |
| Omit the SIGHUP handler | `test_hangup[step1]` | 1, 1 failed |
| Drop the RANGE-MINER worker from the match list | `test_active_process_named[argv10]` | 1, 1 failed |
| Accept Step 1 anywhere in argv | `test_other_commands_ignored` | 1, 1 failed, 54 deselected |
| Include runner ancestors in the scan | `test_starter_ignored` | 1, 1 failed, 54 deselected |
| Accept zero exit with a missing output | `test_missing_output_fails` | 1, 5 failed, 50 deselected |
| Accept two trials | `test_multiple_trials_refused` | 1, 1 failed, 54 deselected |
| Omit the window and count file from the report | `test_result_pointers` | 1, 1 failed, 54 deselected |

### Tests and limits

~~~sh
(ulimit -v 6291456 && CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider tests/test_play_once.py)
~~~

- Red with the lt41 runner used the command above with `-k 'study_directory or last_log_line or repeat_with_preload or hangup or active_process_named or other_commands or starter_ignored or missing_output or multiple_trials or result_pointers or failed_process_probe'`. Exit 1, 31 failed, 2 passed, 22 deselected. The two passes were the existing result pointers and refusal on probe error. The removed directory refusal failed both preload cases, including the standalone Step 3 setup (`/tmp/lw41-red-final.log`, `/tmp/lw41-red-preload.log`).
- Green on `376c101` with the built runner used the command above. Exit 0, 54 passed, 1 skipped. The skip was the item 54 endpoint case (`/tmp/lw41-green-final.log`, `tests/test_play_once.py:470`).
- Green with `LT41_ITEM54_ROOT=/tmp/lw41-item54` used the same command. Exit 0, 55 passed. The endpoint proof and repeat cases use the real resolver with a made-up local and remote node; the preload uses only localhost (`/tmp/lw41-green-item54.log`, `tests/test_play_once.py:160`–`:177`, `:362`, `:470`).
- The tests used synthetic programs, SQLite, a test process list, and the real preload with its base moved and headroom supplied by a stand-in `df` (`tests/test_play_once.py:25`, `:121`, `:136`). The standalone Step 3 case ran the preload phase only. The real pipeline, GPU hand-back, timing, output size and experimental outcome remain unmeasured. The original 180-second listener wait remains (`scripts/practice/play_once.py:16`, `:161`; attack timing at `inputs_launcher/attack/ATTACK_l154a.md:82`). No excluded suite was needed.
- The Linux process check is a snapshot and needs visibility into local argv. It provides no reservation against concurrent starts. The signal handler honors inherited SIGHUP ignore under `nohup`. SIGKILL cannot run the handler (`scripts/practice/play_once.py:77`, `:265`, `inputs_launcher/attack/ATTACK_l154a.md:47`).
- The field-mapping schema from B40 remains a separate first-run uncertainty. `git ls-files -- '*field_mappings.json'` exited 0 with zero entries (`docs/TODO_CONSOLIDATED.md:370`, `inputs_launcher/attack/ATTACK_l154a.md:126`).

### Hand-landed paths

- `scripts/practice/play_once.py`
- `tests/test_play_once.py`

## READY

1. From the landed VM101 checkout run `nohup /home/michael/venvs/torch/bin/python scripts/practice/play_once.py /home/michael/m2_play_once_001 --commit HEAD </dev/null >/home/michael/m2_play_once_001.nohup.log 2>&1 &` (`inputs_launcher/pkg/READY_lt41.md:49`, `scripts/practice/play_once.py:102`).
2. Start with item 54 landed, the owner's go-ahead, idle TFM, a free local card and port 5700, and a fresh play directory (`inputs_launcher/pkg/READY_lt41.md:49`–`:55`, `scripts/practice/play_once.py:117`–`:127`).
3. Budget about 350 MB before results per play from the prior attack's clone estimate. Current HEAD has 5,371 tracked blobs totaling 107,803,649 bytes by `git ls-tree -rl HEAD` with an `awk` sum, exit 0. Result growth is unmeasured (`inputs_launcher/attack/ATTACK_l154a.md:91`).
4. After keeping the result files and logs needed for review, remove the entire play folder and its sibling nohup log to reclaim disk. The existing preload handles the RAM-disk copies at the next play (`scripts/practice/play_once.py:124`–`:137`, `ramdisk_preload.sh:196`–`:218`).
5. The next M2 piece needs WATCHER to start and hand back a play during an idle period, then use the recorded artifact paths and hashes as inputs to later experimental memory (`docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:147`, `:184`, `:303`–`:306`).

File SHA-256 sums follow. `SHA256SUMS` also records the digest of this finished report and omits its own entry.

~~~text
63b377d207d064aa3b671985f7d8f836b414d15fab7d000cb13f30446255706a  scripts/practice/play_once.py
9bd368bef50b4299182450a57a46b68c93c7034378996a5d43604fc886af3d73  tests/test_play_once.py
3dd9c859a6a85c9d0f3b7f2de67a014376e639b82ce890faad63b113f390890f  docs/drafts/m2_play_once3_20261224/package_lw41.diff
0bd46c34e5ebe9f1da0c93295b531a2ecc4276bbff9c7bf3175a56bd4f2dc381  docs/drafts/m2_play_once3_20261224/delta_since_lt41.diff
~~~
