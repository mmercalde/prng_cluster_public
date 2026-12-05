# MAP: B17 (Step 2 results in the main tree) and the `/dev/shm/prng` name-only ramdisk check

Session s42r, 2026-12-02. Read only: no code changed, no suite run (none touched), no relay, no GPU, no ssh.
Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-072126-s42r_b17map`, HEAD `75dc413` (clean apart from this
`docs/drafts/step06_v1/` folder). All `file:line` below were read in this session at `75dc413` unless marked.
These are plumbing faults. Nothing here is a statement about TFM hit rate.

## Prior record

### Searches run

| # | Command (scope) | Result |
|---|---|---|
| S1 | `/bin/grep -c -i -E 'scorer_trial_results\|B17\|main.tree\|main-tree\|Plan C3\|plan C3\|already loaded\|Already loaded\|by file name\|by name only\|verify_ramdisk_files\|/dev/shm/prng\|stale ramdisk\|ramdisk'` on `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`; `-l` on `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange/` (recursive) | catalog 2, TODO 4, BACKLOG 0, LEADS 3; TB_RULING_REQUEST_CPU_PARALLELISM_S175 (ramdisk, other subject); 8 PROPOSAL files (ramdisk design history); 17 CHAPTER files; 7 audits; ~70 exchange files (the broad `main.tree` term) |
| S2 | Narrowed: `/bin/grep -rn -E 'scorer_trial_results\|Already loaded\|already loaded\|verify_ramdisk_files\|by file name\|by name only\|Plan C3\|plan C3\|B17'` on `docs/exchange`, TODO, LEADS, catalog, Ch3/4/9/12 audits, `docs/PROPOSAL_*`, `docs/TB_RULING_*` | hits listed in "Documents found"; TODO, LEADS, catalog: none on these subjects |
| S3 | `/bin/grep -rln 'B17\b' docs` | 11 files; the `B17` in `CHAPTER_13_AUDIT.md:165`, `:277` and Ch14 audit is a **different item with the same label** (Ch13 frozen-parameter / auto-accept). The B17 of this task is the one in the item 7 runbook |
| S4 | `/bin/grep -n -E 'C3\|scorer_trial_results\|main tree\|run root\|ramdisk' docs/drafts/PLAN_STEP2_REPAIR_20261122.md`; `/bin/grep -rln 'Plan C3\|plan C3' docs/drafts` | Step 2 repair plan F9 / C3 |
| S5 | `/bin/grep -n -i -E 'B16\|O-6\|ramdisk\|step 0-6\|main.tree' docs/TODO_CONSOLIDATED.md` | `:60` (Step 0-6 test pass row) |
| S6 | `/bin/grep -rln 'WATCHER_MANAGED_RAMDISK' docs`; `/bin/grep -rln 'worker_sha256' docs` | Ch4 audit D3 and item 4/4c drafts; `worker_sha256`: **0 files** |
| S7 | Code: `grep -rn 'scorer_trial_results'`, `collect_scorer_results`, `verify_ramdisk_files\|ramdisk_preload\|Already loaded`, `WATCHER_MANAGED_RAMDISK\|clear_ramdisk\|/dev/shm/prng` over `*.py`, `*.sh`, `tests/` | sections A and B |
| S8 | Drafts of earlier sessions (read only): `.../20261201-192617-s36a_step23fix/docs/drafts/step06_v1/READY_STEP23_FAULTS_20261201.md` and `.../20261201-204510-s37x_step23attack/docs/drafts/step06_v1/ATTACK_STEP23_FAULTS_20261201.md` (grep for `N1\|P1\|P2\|B17\|ramdisk\|by name\|stale`, then the hit sections read) | sections A and B |
| S9 | Owner rulings in the main tree, read only: `ls`/`grep` of `logs/e2e_session/OWNER_RULING_*` for `O5\|C3\|B17\|ramdisk\|step23` | two files, below |

### Documents found that already record, decide or schedule the subjects

- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt` (main tree): owner, "lets fix the two known step 2-3
  faults- first." Its **Effect** line names the two faults as **B16** (Step 3 main-tree coupling) and **O-6** (Steps 2-3
  bare-metal addresses), not B17 and the ramdisk check. See "Scope note" below.
- `logs/e2e_session/OWNER_RULING_step23_default_follow_20261202.txt`: "# 1 yes" (Steps 2-3 follow the rig map default by
  hand too); records an Alpha call (unmapped localhost path stops the run, rc 2, override flag). Neither names B17 or the
  ramdisk.
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:62` (B17 **ALREADY RECORDED** there), `:169` (P-check: main
  tree `scorer_trial_results` must be empty), `:430-436` (7.1, B17 traced), `:562` (abort leaves `trial_*.json` in
  `$MAIN/scorer_trial_results/`; their removal is the owner's act).
- `run_scorer_meta_optimizer.sh:213-215` (code comment `TODO(step2-e2e)`: results read and deleted in the main tree, "not a
  run root ... Plan C3"; its `worker :509` is stale, the line is now `:559`), `:101-105` (localhost ramdisk copy bound;
  remote copies "on existence alone", "Plan C3 (fleet)").
- `docs/drafts/PLAN_STEP2_REPAIR_20261122.md:124-143` (F9: localhost cwd, worker results dir, collector; fix (b) "one run
  root: pass `--results-dir`"; test: scratch `HOME`, mutant restoring `Path.home()`), `:277` (change **C3**, owner_land,
  Beta yes), `:21`, `:290` (owner question **O5**: Step 2 on VM101 alone or the fleet; "With O5 = VM101-only, C3 shrinks
  to the results-dir part"). No owner answer to O5 found (S9; `PLAN_ITEM7_v3_20261201.md:719` OQ-5 recommends a local
  VM101 route, a recommendation, not a ruling).
- `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:235` (F9, three fleet surfaces), `:576` (result path row), `:950` (main-tree
  `scorer_trial_results/` empty at audit time).
- `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:94` and `:159` row 5: "`/dev/shm/prng/step3` 'already loaded' is by
  file name only", **NEW, open** there (anchors `ramdisk_preload.sh:63-76`, `:110-112`); `:158` row 4 main-tree coupling.
- `docs/exchange/to_beta/X-ITEM4-STEP2_R2_ALPHA_REVIEW_REQUEST_code.md:31`, `:67` (histories checked by name only: carried,
  not fixed by 4b).
- `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:53` (Beta finding 3: a failed on copy can change the next off run;
  warm `.ready` plus same names). Read-only for sessions; it bounds how the off preload may change.
- `docs/CHAPTER_4_AUDIT.md:156` (D3: WATCHER's preload is "Standalone mode"; `WATCHER_MANAGED_RAMDISK` unset only controls
  clearing).
- s36a report (other worktree, uncommitted) `READY_STEP23_FAULTS_20261201.md:53-54` (labels), §4 `:219-243` (ramdisk:
  traced, not fixed), §6 `:263-278` (**P1** ramdisk design needs a brief and Beta; **P2** B17 two-line diff, not applied).
- s37x report (other worktree, uncommitted) `ATTACK_STEP23_FAULTS_20261201.md:60`, `:82`, `:218`, `:248-261` (**N1**: the
  exported node cache does not survive into a child shell; NEW there), `:353` (N1 needs its own brief).
- `docs/TODO_CONSOLIDATED.md:60`: Step 0-6 test pass row lists blockers B16 and O-6; it does **not** list B17 or the ramdisk
  check. BACKLOG and LEADS: nothing on either subject.

### Scope note (no ruling changed)

The task names "(A) B17" and "(B) the stale ramdisk check" as the two Step 2-3 items. The ruling file it cites records the
two faults as B16 and O-6 (`OWNER_RULING_step23_faults_first_20261201.txt`, Effect line). This map does not change that
ruling. B16 and O-6 are being built in s36a/s42a; B17 and the ramdisk check are the items those builds left open (s36a
P1, P2). Whether B17 and the ramdisk fall under "the two known step 2-3 faults" is **the owner's call**.

### Labels

| # | Item | Label |
|---|---|---|
| A1 | B17: Step 2 localhost trials run in the main tree (cwd and code) | **ALREADY RECORDED** (runbook `:62`, `:430-436`; plan F9 / C3; `run_scorer_meta_optimizer.sh:213-215`) |
| A2 | B17: worker writes and collector reads+deletes `~/distributed_prng_analysis/scorer_trial_results` | **ALREADY RECORDED** (same; s36a P2) |
| A3 | The worker's path follows `$HOME`, not cwd, so moving the localhost cwd alone (s36a/s42a `--local-tree launch`) does not move Step 2 results | **ALREADY RECORDED** in effect (s36a P2 says "two lines ... plus a flag"); **measured here** (demo B) |
| A4 | Concurrent Step 2 runs on one host share the directory and the file names `trial_0000.json...` (trial ids restart at 0 per study); collection deletes every `trial_*.json` | **NEW** as a statement (the runbook records leftovers after an abort, `:562`, not concurrency) |
| A5 | The Step 2 pin's `worker_sha256` hashes the launch tree's `scorer_trial_worker.py` while localhost trials ran the main tree's copy | **NEW** (S6: `worker_sha256` in no doc) |
| A6 | No gate exercises the real `save_local_result` / `_read_local_scorer_results` paths | **NEW** as a gap; the test is **ALREADY RECORDED** as planned (plan F9 "Test") |
| B1 | `/dev/shm/prng/step3` "already loaded" by name: same-named files with other bytes are kept and read by off runs | **ALREADY RECORDED** (MAP_E2E `:159` row 5; X-ITEM4-STEP2 R2 `:31`; s36a §4); **measured here** (demo A) |
| B2 | Remote `/dev/shm/prng/step2` copies trusted on existence | **ALREADY RECORDED** (`run_scorer_meta_optimizer.sh:104-105`) |
| B3 | N1: a child shell inherits `_RAMDISK_NODES_CACHED=1` without the node list and preloads zero nodes | **ALREADY RECORDED** (s37x `:248-261`); **measured here** (demo A) |
| B4 | WATCHER sets no `WATCHER_MANAGED_RAMDISK` and clears nothing, so under WATCHER the check is the same as by hand | **ALREADY RECORDED** in part (Ch4 audit D3 `:156`); "clears nothing" is **NEW** as a statement (0 hits, S7) |
| B5 | No gate covers an **off** run with stale same-named bytes | **NEW** as a gap (item 4c's stale gates are on-path: `G1.stale_default_ramdisk_not_read`) |
| — | Anything that changes a ruling | **none** |

### Not searched

The rigs and Proxmox hosts (no ssh; their `/dev/shm/prng` and `scorer_trial_results` state is unknown); the host beyond
`ls`/`cat` of two ruling files and `ls` of the main tree's `scorer_trial_results/`; ser8 archives; the private repository;
project files outside the repository (session handoffs after 2026-11-21); `docs/exchange/` beyond the S2 hits (the ~70 S1
hits on the broad `main.tree` term were not opened); the concurrent worktree `20261202-072120-s42a_step23auto` beyond
`git diff --stat` (in progress).

---

## A. B17: Step 2 results land in the main tree, not the run tree

### A.1 Code path (read at `75dc413`)

1. `run_scorer_meta_optimizer.sh` has no `cd` (S7): cwd = the launch tree. It dispatches with
   `scripts_coordinator.py --jobs-file scorer_jobs.json --output-dir scorer_trial_results --preserve-paths` (`:201-204`).
2. Localhost jobs: `cd '{node.script_path}' && ... distributed_worker.py ...` (`scripts_coordinator.py:991-996`) and
   `subprocess.run(..., cwd=node.script_path)` (`:887-894`). `script_path` for localhost is
   `/home/michael/distributed_prng_analysis` (`distributed_config.json:4`, `:8`). So localhost runs the **main tree's**
   `distributed_worker.py` and `scorer_trial_worker.py`.
3. Inputs are not coupled: the trial args are absolute `/dev/shm/prng/step2/<name>` paths (`generate_scorer_jobs.py:31-37`,
   `:125-128`), and the localhost NPZ copy is bound to this generation before dispatch (`run_scorer_meta_optimizer.sh:106-110`).
4. Output: `save_local_result` writes `Path.home() / "distributed_prng_analysis" / "scorer_trial_results" /
   f"trial_{trial_id:04d}.json"` (`scorer_trial_worker.py:556-563`); `trial_id = int(sys.argv[4])` (`:592`), which is the
   job index `0..N-1` (`generate_scorer_jobs.py:125-129`, `str(i)`). The result JSON carries no study name (`:565-573`).
5. Collection: `MultiGPUCoordinator('ml_coordinator_config.json').collect_scorer_results(trials)`
   (`run_scorer_meta_optimizer.sh:243-244`) → localhost `_read_local_scorer_results` reads **and deletes** every
   `~/distributed_prng_analysis/scorer_trial_results/trial_*.json` (`coordinator.py:2599-2618`, path `:2603`, `os.remove`
   `:2613`); remote nodes the same over sftp at `/home/{user}/distributed_prng_analysis/scorer_trial_results`
   (`coordinator.py:2638-2664`, `sftp.remove` `:2664`).
6. Binding: results are accepted only if `trial_id` is in this study and the params equal the study's asked params; else
   **foreign**, duplicates refused; any foreign or duplicate, or fewer than `MIN_COLLECTED` (default = `TRIALS`, `:69`), →
   exit 4 and no `optimal_scorer_config.json` (`run_scorer_meta_optimizer.sh:250-298`).
7. Pin mode only: `worker_sha256: sha256_file('scorer_trial_worker.py')` (`:325`), relative to the launch tree.
8. Other callers of `collect_scorer_results`: `run_full_scoring.sh:81`, `steps/step2_execution_manager.py:241-249`.

**Demo B (measured):** `docs/drafts/step06_v1/evidence_s42r/demo_b17_results_dir.py` imports the real
`scorer_trial_worker.save_local_result` with `HOME` set to a scratch dir and cwd set to another scratch dir. The file landed
at `$HOME/distributed_prng_analysis/scorer_trial_results/trial_0007.json`; nothing under cwd
(`demo_b17_results_dir.out`, sha256 `3fb21f1b...73bc`; script sha256 `0ec7c3dd...3214`). The scratch dirs were removed
after the run; the script recreates them. The main tree's `scorer_trial_results/` was not touched (`ls`: empty, mtime
2026-03-11).

### A.2 What a run gets wrong today, and when

| Launch condition | Effect | Loud or silent |
|---|---|---|
| Step 2 started from any tree other than `/home/michael/distributed_prng_analysis` (a run tree or worktree), by hand or by WATCHER (WATCHER's `Popen` passes no `cwd`, so the child inherits WATCHER's: `agents/watcher_agent.py:3124-3133`) | (a) Localhost trials execute the **main tree's** worker code (step A.1.2). Same results only if the main tree is at the same commit with clean Step 2 files (runbook P15 checks this by hand, `:430-436`). (b) Each trial writes into the main tree; collection deletes there: a run-tree run writes into the main tree. (c) In pin mode the pin's `worker_sha256` names the launch tree's worker, not the code that ran on localhost (A5) | (a), (c) **silent**; (b) silent |
| Two Step 2 runs at once on one host, any trees (localhost or the same rig) | Same directory and same file names (`trial_0000.json`...): one run overwrites the other's file, and the first collection deletes both runs' files | **loud**: the other run sees missing or foreign trials, exit 4 (`:281-298`). A lost trial is never silently scored |
| A Step 2 aborted after trials wrote and before collection (runbook `:562`) | Leftover `trial_*.json` in the main tree (or on a rig) | **loud** at the next Step 2: foreign → exit 4. Removal from the main tree is the owner's act |
| Proxmox boot (B18): remote jobs fail and are retried on VM101 (`scripts_coordinator.py:739-741`, `:1068-1104`, per runbook `:438-441`; not re-read here) | Every trial goes through the localhost path above | as row 1 |
| Step 2 started **from the main tree** | No code-version or location mismatch; rows 2-3 still apply | — |

The binding at A.1.6 guards **which results are accepted**. It does not isolate the run, and it does not check which code
produced a result (`run_scorer_meta_optimizer.sh:213-215` says the same).

### A.3 Smallest fix options (none applied)

| Option | What it does | Touches | Covers | Notes |
|---|---|---|---|---|
| **B17-a: explicit results dir** (plan F9(b)) | Worker takes `--results-dir DIR` (default = today's path); the Step 2 shell passes the launch tree's absolute `scorer_trial_results`; `collect_scorer_results(total, local_results_dir=None)` reads it on localhost; `None` = today's path, so `run_full_scoring.sh:81` and `step2_execution_manager.py:249` are unchanged | `scorer_trial_worker.py` (`:556-563`, arg parse `:596-613`), `generate_scorer_jobs.py` (`:125-133`), `coordinator.py` (`:2564`, `:2599-2603`), `run_scorer_meta_optimizer.sh` | A2, and A4 for localhost across trees | The jobs file is shared by all nodes: an absolute launch-tree path does not exist on a rig. The worker must fall back to today's path when the dir's tree is absent, or the arg is localhost-only. That choice needs the brief |
| **B17-b: per-study subdirectory** | Worker writes `scorer_trial_results/<study_name>/trial_NNNN.json` (it already receives `--optuna-study-name`, `generate_scorer_jobs.py:131`); collector takes `study_name` and reads only that subdir, local and remote | `scorer_trial_worker.py`, `coordinator.py` (both collect methods), `run_scorer_meta_optimizer.sh:244` | A4 on every node, A1.6 leftovers of other studies | Results still land in the main tree (A2 open). Smallest change that removes the concurrency and leftover failure on rigs too |
| **B17-c: localhost cwd = launch tree for Step 2** | Extend the s36a/s42a `--local-tree launch` mode (built for Step 3) to Step 2's `--preserve-paths` dispatch (s36a P2: today Step 2 stays in `config` mode) | `run_scorer_meta_optimizer.sh:201-204` (one flag), relies on the uncommitted `scripts_coordinator.py` change | A1 (code version), and with B17-a or `Path.cwd()` A2 | Alone it moves the code, **not** the results (demo B). s36a's two-line `Path.cwd()` diff (`READY...:267-277`) makes it complete for localhost |
| **B17-d: fail-closed code check** | When localhost is in the node set and launch tree ≠ `script_path`, the shell compares sha256 of the two `scorer_trial_worker.py` (and `distributed_worker.py`) and stops on mismatch; pin records the localhost hash | `run_scorer_meta_optimizer.sh` only | A1 and A5 (detects; does not relocate) | Stop-gap; no change to coordinator or worker |

Recommendation, for the owner to rule: **B17-c + the s36a `Path.cwd()` two lines** if the s36a/s42a localhost-cwd mode
lands, plus **B17-b** for rigs. If Step 2 runs on VM101 alone (plan O5), B17-a or B17-c alone is enough.

**Review class.** `coordinator.py` is coordinator code: Beta before commit (CLAUDE.md "Beta reviews"); s36a calls it a
Step 1 file, owner's call (`READY...:273`). Every build gets an attack agent first. `scorer_trial_worker.py` is not
governed (plan F9 "Files").

**Existing gates.**
- `tests/test_step2_launcher_c1.py`: the collection gate (foreign, duplicate, minimum collected, `K-STALE-RAMDISK`), but
  it **stubs** `coordinator.py` (`:19-23`, `:123-125`), so the real paths at `coordinator.py:2603` and
  `scorer_trial_worker.py:559` are not exercised. Its mutant MS5 (`:478-479`) is on the shell.
- No gate on the real result path (A6). The planned test (plan F9 "Test": scratch `HOME`, no file under
  `~/distributed_prng_analysis`, results under the run root, mutant restoring `Path.home()`) would be new; demo B is its
  first half.
- The s36a/s42a `tests/test_step23_runtree_endpoints_*.py` (uncommitted) cover the Step 3 localhost cwd, not Step 2.

---

## B. The `/dev/shm/prng` ramdisk "already loaded" check is by file name

### B.1 Code path (read at `75dc413`)

1. `RAMDISK_BASE="/dev/shm/prng"`, `RAMDISK_DIR=.../step${RAMDISK_STEP_ID}` (`ramdisk_preload.sh:20-23`): host-wide, shared
   by the main tree and every run tree.
2. `verify_ramdisk_files` checks only `[ -f "$RAMDISK_DIR/$basename" ]`, local or over ssh (`:63-76`).
3. `preload_ramdisk`: if `.ready` exists and every name exists, print "✓ Already loaded (verified)" and `continue`
   (localhost `:110-113`, remote `:132-135`). Only otherwise clear (standalone, `:114`, `:136`) and copy (`:116-120`,
   `:138-142`).
4. Step 3 preloads `bidirectional_survivors_binary.npz`, `optimal_scorer_config.json`, `train_history.json`,
   `holdout_history.json` (`run_step3_full_scoring.sh:98-105`). Off jobs (default `STEP2_APPLY="off"`, `:139`) read
   **`/dev/shm/prng/step3/train_history.json` and `holdout_history.json` by name** (`generate_step3_scoring_jobs.py:240-248`).
   On runs copy the CLI files to a digest-named dir and do not read the default names (`run_step3_full_scoring.sh:288-330`,
   `:373-380`).
5. Step 2 preloads the NPZ and both histories (`run_scorer_meta_optimizer.sh:89-96`). The worker ignores the histories
   (`scorer_trial_worker.py:165-170`). The localhost NPZ copy is content-bound (`:106-110`, exit); remote copies are not
   (`:104-105`).
6. Node list: resolved once, cached in `_RAMDISK_NODES_CACHED` and a bash array `_RAMDISK_CLUSTER_NODES`, both
   `export`ed (`:26-40`). Bash does not export arrays.
7. WATCHER: no `WATCHER_MANAGED_RAMDISK`, no `clear_ramdisk`, no `/dev/shm` in `agents/watcher_agent.py` (S7, 0 hits);
   child env is `os.environ.copy()` (`:3113`).

**Demo A (measured):** `docs/drafts/step06_v1/evidence_s42r/demo_ramdisk_name_only.sh` runs HEAD's `ramdisk_preload.sh`
(`git show HEAD:`) with `RAMDISK_BASE` redirected to a scratch dir and a localhost-only config. (1) With `.ready` and
`train_history.json` = `OLD_TRAIN` in the ramdisk and `NEW_TRAIN` in the run dir, preload printed "✓ Already loaded
(verified)" and the ramdisk still held `OLD_TRAIN`. (2) A child `bash -c` of a shell that sourced the preload saw
`_RAMDISK_NODES_CACHED=1`, `_RAMDISK_CLUSTER_NODES` empty, and `CLUSTER_NODES` count 0 (N1). Output
`demo_ramdisk_name_only.out` sha256 `9398c334...73bc`; script sha256 `55ddcce5...b7f5`. No write to `/dev/shm`. Scratch dir
removed after the run; the script recreates it.

### B.2 What a run gets wrong today, and when

| Launch condition | Effect | Loud or silent |
|---|---|---|
| Step 3 with `--step2-apply off` (the default), by hand or under WATCHER, on any node whose `/dev/shm/prng/step3` holds `.ready` and the four names from an earlier Step 3 (main tree, another run tree, an older window) with **different history bytes** | That node prints "Already loaded (verified)" and its jobs score against the **old** `train_history.json` / `holdout_history.json`. Each node decides alone, so nodes can disagree | **silent**. The scored rows are then not the run's named inputs |
| Same, after a failed on copy (Beta finding 3, `X-ITEM4C_R1_BETA_REVIEW.md:53`) | A half-replaced cache is kept by the next off run | silent |
| Step 2 on a rig whose `/dev/shm/prng/step2` holds a stale NPZ under the same name (B2) | Rig trials score the old survivors; localhost is bound | silent for rig trials. Collection binds trial id and params, not the input bytes |
| Any shell that **sourced** `ramdisk_preload.sh` (for example the owner running `clear_ramdisk`, the s36a workaround) and then starts WATCHER or a Step 2/3 shell (N1) | Child preloads **zero** nodes and prints "Ramdisk preload complete". Jobs then read whatever is in `/dev/shm`, stale or missing | silent if stale files exist; a missing file fails the job |
| Two Step 3 runs at once on one host (any trees) | Standalone clear `rm -rf step3/*` (`:114`, `:136`) under the other run's readers | not measured |
| A host reboot | `/dev/shm` is tmpfs and is emptied, so the first run after reboot loads fresh. **UNVERIFIED** per rig; s36a reports `/dev/shm/prng` absent on VM101 at its run (`READY...:303`) | — |

The measurement that settles it for any real run, before launch: `sha256sum /dev/shm/prng/step3/{train,holdout}_history.json`
on each node against the run tree's files (s36a §4). That is a read; the owner runs it on the rigs.

### B.3 Smallest fix options (none applied)

| Option | What it does | Touches | Notes |
|---|---|---|---|
| **R-a: content check** | `verify_ramdisk_files` compares sha256 (local `sha256sum`; remote one `ssh ... sha256sum`) to the source files, not `-f` | `ramdisk_preload.sh:63-76` only | A mismatch falls through to clear+copy. Alone it can trigger exactly the partial reloads Beta finding 3 warns about (remote failure is non-fatal, `:150`): **not sufficient alone** (s36a P1) |
| **R-b: content check + no jobs for an unverified node** (s36a P1) | R-a, plus the preload exports the list of nodes that verify **after** copying; Step 3 off (and Step 2) dispatch only to those, as items 4b/4c already do for on | `ramdisk_preload.sh`, `run_step3_full_scoring.sh` dispatch, `run_scorer_meta_optimizer.sh` (closes B2 too) | Needs a brief and Beta (s36a `:263-264`). Off output changes only when the cache was stale or a node drops out |
| **R-c: manifest sentinel** | At copy time write `.ready` with `name sha256` lines; "already loaded" = manifest equals the source digests. One remote `cat` instead of one hash per file | `ramdisk_preload.sh` | Same Beta point as R-a; pair with R-b's node exclusion |
| **N1 fix** | Export the node list as a plain string under a non-array name, and re-resolve when the flag is set but the list is empty | `ramdisk_preload.sh:26-40` | Independent of R-a..c. s37x: own brief (`:353`) |
| **Workaround (not a fix)** | Owner clears `step2` and `step3` on every node before a run-tree run, or runs Step 3 with `--step2-apply on`; then `unset _RAMDISK_NODES_CACHED _RAMDISK_CLUSTER_NODES` before starting WATCHER (N1) | none | s36a §4, s37x N1 |

**Collision.** s36a, s37x and the in-progress s42a all modify `ramdisk_preload.sh` (`git diff --stat`: 13 lines, the
profile branch at `:26-36`). Any ramdisk fix must be built on top of whichever version lands first; line numbers above are
HEAD's.

**Review class.** `ramdisk_preload.sh` is the preload that item 4c keeps "exactly as at base" for off runs
(`run_step3_full_scoring.sh` item 4c fix 4 comment; Beta finding 3). Changing off behaviour goes to Beta before commit
(s36a P1).

**Existing gates.**
- `tests/test_item4c_history_binding.py` runs the **real** preload with `RAMDISK_BASE` rewritten (`:114`, `:146-149`).
  Its G0 gates (`G0.shell_full_off_identical`, `G0.b1_*`, `G0.refresh_*`) compare off runs to `--baseline-rev` using
  `warm_cache` with the **default** bytes (`:856-863`). A content check keeps those identical (bytes match). Its stale
  fixture `stale_ramdisk` (`:297-306`) is used only by on-path gates (`G1.stale_default_ramdisk_not_read`, `:592`;
  `G1.remote_stale_history_refused_retry_rescores`, `:663`). Its `BASELINE_REV` is stale: `G0.step5_off_identical` is red
  at clean `75dc413` (s37x A3, ALREADY RECORDED there).
- `tests/test_step2_launcher_c1.py` `K-STALE-RAMDISK` (`:38`, `:458`): localhost Step 2 NPZ copy, stubbed preload.
- `tests/test_item4b_input_binding.py` replaces the preload with a stub (`:34`, `:88-89`).
- No gate covers an **off** run over a stale same-named cache (B5) or N1. A new off-stale gate in item 4c's harness (stale
  bytes, off run, expect reload or node excluded) plus a mutant restoring `-f` would turn red on HEAD.

---

## Open for the owner

1. Are B17 and the ramdisk check inside "the two known step 2-3 faults", or are they next after B16 and O-6 (scope note)?
2. Plan O5: Step 2 on VM101 alone, or the fleet? It decides between B17-a/c alone and B17-c+b.
3. Ramdisk: R-b (with Beta) now, or the workaround for the Step 0-6 test run and R-b after it?

## Files written by this session

- `docs/drafts/step06_v1/MAP_B17_AND_RAMDISK_20261202.md` (this file)
- `docs/drafts/step06_v1/evidence_s42r/demo_ramdisk_name_only.sh`, `.out`; `demo_b17_results_dir.py`, `.out`
  (sha256 above). Nothing else; no write outside this worktree.
