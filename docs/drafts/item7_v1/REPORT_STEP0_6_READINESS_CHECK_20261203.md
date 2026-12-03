# REPORT · Independent readiness check: one Step 0-6 test pass under WATCHER at `aa29a31` (2026-12-03)

Agent s76r, read-only. Team Alpha. It is not the runbook's author. It did not read the runbook update now being written.
Worktree `/home/michael/.local/state/api-agents/worktrees/20261203-074908-s76r_ready06` at `aa29a31`.
Owner go: 2026-12-03 07:47 PST, "Yes", to the runbook update and the read-only checks.

What was done: files read, `git log`/`diff`/`show`, `ls`, `df`, `sha256sum`, `ss -ltn`, `pgrep`, `nvidia-smi --query`,
`python3 -c` that only imports or parses, and `watcher_agent.py --help`. No launch, no GPU job, no ssh, no ping, no
network call. Nothing was written outside this worktree. No draw value was read. Two read-only sub-walks (Steps 2-3;
Steps 4-6 plus the hash policy) read code in this worktree. Their key claims used below were checked against the code
by this agent: `run_step3_full_scoring.sh:196`, `:444`, `:535-536`; `ramdisk_preload.sh:112-118`, `:257-264`;
`run_scorer_meta_optimizer.sh:255-266`; `scripts_coordinator.py:1495`; the Step 5 W3 and compare lines named in §3.

**Yardstick.** This report gives no verdict on TFM. A Step 0-6 pass is one frozen pass. It shows whether the steps run
in order and hand over their files. It does not measure hit rate against `k/1000`.

## Prior record

### Searches run (worktree `aa29a31`; `/bin/grep`, so `.json` is not skipped)

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`.

| # | Command | Scope |
|---|---|---|
| R1 | `/bin/grep -l -i -E "Step 0-6\|0->6\|0→6\|run06\|test pass"`; `-rl` of `"Step 0-6\|0-6 test\|run06"` | `S`; `docs/exchange` |
| R2 | `/bin/grep -l -i -E "TFM_RIG_PROFILE\|TFM_RIG_SET_ID\|step23_endpoints"` | `S`; `docs/exchange` |
| R3 | `/bin/grep -l -i -E "survivor_source\|count-only"` | `S` |
| R4 | `/bin/grep -l -i -E "checkpoint_sha256\|dataset bytes\|file-hash\|hash policy"`; `-rl "hash polic"` | `S`; `docs/exchange` |
| R5 | `/bin/grep -l -i -E "/dev/shm/prng\|B-2"` | `S` |
| R6 | `/bin/grep -l -i -E "deploy.*(scorer_trial_worker\|full_scoring_worker)\|(scorer_trial_worker\|full_scoring_worker).*(deploy\|rig)"` | `S`, `docs/drafts/step06_v1/*.md` |
| R7 | `/bin/grep -n "B19"` | `docs/drafts/item7_v1/*.md docs/TODO_CONSOLIDATED.md`; `-rln` over `docs/drafts/step06_v1/` |
| R8 | `/bin/grep -rn -i "chunk.*copy.*fail\|chunk copies\|stale chunk\|scoring_chunks.*\|\| true\|chunk scp"` and `"N-6\|remote copy"` | `docs/drafts/step06_v1/*.md`, `docs/exchange/*/X-STEP23*`, `docs/CHAPTER_4_AUDIT.md`, `docs/CHAPTER_4_FULL_SCORING.md`, `docs/TODO_CONSOLIDATED.md`, `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md` |
| R9 | Read in full: CLAUDE.md, AGENTS.md, the 12-01 runbook, readiness report and verify report, TODO section 0 rows `:53`, `:60-72`, `X-STEP23-BATCH_R1_BETA_REVIEW.md`. Read in part: `READY_B17_20261202.md` §4, `READY_STEP23_BATCH_20261202.md` "What is not proven on a real rig" | docs |
| R10 | `ls logs/e2e_session/` in the main tree filtered for `step06\|run06\|o6_auto\|b17_ramdisk\|hash`; read four ruling files (named below) | host, read-only |

Hits were opened and read before use. R1-R5 hits are the chapter audits, the TODO and the exchange files named below.
R6 found the rig-worker caveat in the two step06 READY reports. R7 and R8 found no prior record (see labels).

### Documents that already decide, schedule or record this subject

| Document | What it records |
|---|---|
| `docs/TODO_CONSOLIDATED.md:62` | Step 0-6 row: NOT RUN; blockers (1) B16, (2) O-6 fixed by `2b71e40`; (3) Step 6 `survivor_source` open; runbook update owed |
| `docs/TODO_CONSOLIDATED.md:63` | B-2: two Step 2/3 runs on one host share `/dev/shm/prng/stepN`; fix after the Step 0-6 run |
| `docs/TODO_CONSOLIDATED.md:53`, `:65-71` | Hash policy LANDED `aa29a31`; open items A4 swap, H2, S5, A6, int `checkpoint_path`, OpenCL log line |
| `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md` | The runbook (B16-B18, OC-1..OC-5, U-1..U-22) |
| `docs/drafts/item7_v1/VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md` | B7, B2, B11, B12, B14 verified; B13 refuted (Step 6 default raises) |
| `docs/CHAPTER_7_AUDIT.md:44-47` | Step 6 intersection path raises on count-only stubs |
| `docs/CHAPTER_9_AUDIT.md:159-162`, `docs/CHAPTER_4_AUDIT.md:64` | O-6 |
| `docs/CHAPTER_12_AUDIT.md:26-30` | All manifests `file_exists`; `--no-llm` changes no decision |
| `docs/CHAPTER_4_FULL_SCORING.md:402-408` | Remote copy failure is non-fatal (preload) |
| `docs/drafts/step06_v1/READY_B17_20261202.md` §4; `READY_STEP23_BATCH_20261202.md` "What is not proven on a real rig" | Rig workers may hold old code; nothing in the batch was run on a real rig |
| `docs/exchange/from_beta/X-STEP23-BATCH_R1_BETA_REVIEW.md` | No objection; follow-ups A-1..A-6, N1; B-2 entry |
| `docs/exchange/from_beta/X-HASH-POLICY_R2_BETA_REVIEW.md` | No LIVE objection; open items carried |
| `logs/e2e_session/OWNER_RULING_step06_test_runbook_20261201.txt`, `OWNER_RULING_o6_automatic_20261201.txt`, `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt`, `OWNER_RULING_file_hash_policy_20261202.txt` (main tree, git-ignored) | Runbook go; O-6 automatic; B-1 "jobs only to verified rigs"; B-2 after the run; hash policy |

### Labels

Each row of the table below carries its label: `ALREADY RECORDED` (cited) or `NEW`. Nothing here is
`CHANGES A RULING`.

### Not searched

- The rigs, the Proxmox hosts, their boot state and their deployed files (no ssh allowed). Every "on the CTs" point is
  therefore UNVERIFIED.
- The ser8 archives, the private repository, project files outside the repository, session handoffs.
- `docs/exchange/` beyond R1, R2, R4 file names and the two Beta reviews named above.
- The runbook update being written now (by instruction).
- No test suite was run.

---

## The table

Classes: **STOPS THE RUN** · **NEEDS OWNER CHOICE** · **NEEDS FLEET CHECK** · **CLOSED** · **NOTE**.

| # | Item | Class | Label | Evidence (file:line) | What settles it |
|---|---|---|---|---|---|
| 1 | Step 6 with the default `survivor_source` raises on miner-path `forward_survivors.json`/`reverse_survivors.json` (count-only stubs). WATCHER then escalates and writes the halt file. No pool | **STOPS THE RUN** | ALREADY RECORDED (`CHAPTER_7_AUDIT.md:44-47`; `TODO_CONSOLIDATED.md:62` blocker 3) | `agent_manifests/prediction.json` `survivor_source: null`; `prediction_generator.py:140`, `:1690-1698`; WATCHER escalate `agents/watcher_agent.py:1824` | Add `"survivor_source": "scored", "survivors_scored": "survivors_with_scores.json"` to the Step 2-6 params. Both keys are declared in `prediction.json` (`:189-190`), so the filter passes them (`watcher_agent.py:2208-2216`); no other manifest declares them. Checked by reading only |
| 2 | Rigs must be up, in Proxmox and reachable from Step 0 to Step 6. Every step runs the execution-set freeze and preflight (HARD on ssh). Steps 0, 1, 4, 5, 6 run the P0.5 on-node digest check | **NEEDS FLEET CHECK** (stops the run if not met) | ALREADY RECORDED (VERIFY B7 item 7) | `watcher_agent.py:2112-2130`, `:2290-2345` | Runbook P02 before each pass; rigs not left idle-off between passes |
| 3 | Step 2 and Step 3 run their jobs on the CTs in `/home/michael/distributed_prng_analysis` with `/home/michael/rocm_env`. Step 2 pushes only `survivor_scorer.py`, `reinforcement_engine.py`, `scorer_trial_worker.py` and ignores a failed push. Step 3 pushes no code. `distributed_worker.py`, `full_scoring_worker.py`, `holdout_quality.py`, `utils/survivor_loader.py` and the rest must already be on each CT | **NEEDS FLEET CHECK** | ALREADY RECORDED (`READY_B17_20261202.md` §4; `READY_STEP23_BATCH_20261202.md`, "What is not proven on a real rig") | `run_scorer_meta_optimizer.sh:255-266`; `run_step3_full_scoring.sh:196`, `:444`; `scripts_coordinator.py:1222-1228`; `distributed_config.json` rig `script_path`, `python_env` | Owner: on each CT, `sha256sum` of those files against `aa29a31`, and `ls ~/rocm_env/bin/python`. A rig still holding the old `scorer_trial_worker.py` writes no per-study result; the job fails and reruns on VM101 (READY_B17 §4) |
| 4 | Step 3, default (`step2_apply` off): the chunk copy to a CT is `scp ... 2>/dev/null \|\| true`. If it fails for a node that passed the ramdisk check, that node's jobs read whatever `chunk_NNNN.json` already sits in the CT's `~/distributed_prng_analysis/scoring_chunks/`. The names repeat across runs. The worker does not check the chunk's bytes in off mode. The aggregator globs `chunk_*.json` with no expected-count check. Nothing in the log shows the failed copy | **NEEDS FLEET CHECK** | **NEW** (R8: no record found; Ch4 records only that a ramdisk copy failure is non-fatal) | `run_step3_full_scoring.sh:444`, `:535-536`, `:668` (sub-walk) | Owner, before pass 2: `ls -la` of `scoring_chunks/` on each CT. After the run: Step 3 rows scored must equal the NPZ row count, and the scored seeds must be the NPZ seeds. A fix (fail the node, or a hash check in off mode) is coordinator-path code, Beta before commit |
| 5 | Step 2 and Step 3 fall back to VM101 alone without stopping: a CT whose ramdisk check fails gets only a WARNING and no jobs; failed jobs rerun on localhost. The step stops only if no node verifies or localhost fails | **NOTE** (silent fallback) | ALREADY RECORDED in substance (VERIFY B2; owner B-1 ruling 2026-12-02 13:04) | `ramdisk_preload.sh:112-118`, `:257-264`; `scripts_coordinator.py:966-968`, `:1300-1341` | Grep the pass log for `no jobs go to` and `Retrying`. If present, the pass did not test fleet Steps 2-3 |
| 6 | Timeouts: WATCHER gives Steps 2, 3, 4, 6 120 minutes each, Step 5 360. One Step 3 job may run 7200 s; one Step 2 job 3600 s. If Step 2 or 3 falls back to VM101 (row 5), 100 trials or all chunks may not fit | **NEEDS OWNER CHOICE** (OC-5 trials) | ALREADY RECORDED (runbook U-8); the job-level numbers are NEW detail | `watcher_agent.py:362`, `:4242`; `generate_scorer_jobs.py:135`; `generate_step3_scoring_jobs.py:156` (sub-walk) | Log times of the pass; a timeout escalates and writes the halt file |
| 7 | Survivor-volume gate: run I's gate said REFUSE and ran on a one-off. Same configuration, same window | **NEEDS OWNER CHOICE** | ALREADY RECORDED (runbook P10; `OWNER_OVERRIDE_runI_cap.txt`) | `config_manifests/survivor_volume.cap` | P10, then the owner's own one-off if it refuses |
| 8 | Step 1 configuration (run I's), `--step2-apply` off, `--no-llm` are still not ruled one by one | **NEEDS OWNER CHOICE** | ALREADY RECORDED (`TODO_CONSOLIDATED.md:62` "NOT RULED"; ruling file `OWNER_RULING_step06_test_runbook_20261201.txt`) | — | Owner |
| 9 | The run I launcher's clean slate runs `pkill -f "[w]atcher_agent"` on VM101. That pattern matches any process whose argv contains `watcher_agent`. Measured today: `pgrep -af` with the runbook's P05 pattern listed two `claude -p` agent processes (their `--disallowedTools` list contains `*watcher_agent*--run-pipeline*`). The launcher would kill every such agent session, and P05 reports them as "running" | **NEEDS OWNER CHOICE** (stop API agents before P12, or accept the kill) | **NEW** | `~/skipsw_launch_i.sh:259`; runbook P05 `:166`; `pgrep` output this session (PIDs 2536460, 2536461) | Owner: launch pass 1 with no API agent running, or narrow the pattern in the run copy of the launcher (`[p]ython3 agents/watcher_agent`) |
| 10 | Runbook halt commands (`:408`, `:561`) run `python3 agents/watcher_agent.py --halt` without `PYTHONPATH=.`. Measured: without it the script stops at import, `ModuleNotFoundError: No module named 'agents'` (`agents/watcher_agent.py:75`). With `PYTHONPATH=.` `--help` lists `--halt` and `--clear-halt` | **NOTE** (stop control fails) | **NEW** | `agents/watcher_agent.py:75`; `--help` run this session | Runbook update: `PYTHONPATH=.` on both lines. The owner's own shell may set it (UNVERIFIED) |
| 11 | Runbook P18 (the B16 check) now gives a false "B16 still present". `scoring_jobs.json` still names `/home/michael/distributed_prng_analysis/scoring_chunks/...` by design (that is the CTs' path); the localhost remap to the run tree happens at dispatch, not in the jobs file | **NOTE** | **NEW** | `run_step3_full_scoring.sh:196`; `generate_step3_scoring_jobs.py:155`, `:239`; `scripts_coordinator.py:578-598`, `:657-702` (sub-walk) | Runbook update: drop P18, or check the coordinator's mapped localhost paths instead |
| 12 | Runbook OC-4 holds Steps 3-6 for B16. B16 is fixed in `2b71e40` | **CLOSED** (in code); runbook text out of date | ALREADY RECORDED (`TODO_CONSOLIDATED.md:62`) | `scripts_coordinator.py:497-503`, `:578-598`; `run_step3_full_scoring.sh:511` | Runbook update |
| 13 | Runbook P04 says "see B19". No B19 is defined in the runbook or the TODO for this subject (the TODO's B16-B19 at `:415` is TODO_SELFPLAY, another item). The intended item is likely B-2 (shared `/dev/shm/prng`) | **NOTE** | **NEW** | runbook `:158`; R7 | Runbook update: name B-2 |
| 14 | Runbook P05 and P15 check the main tree's `scorer_trial_results/`. After B17 the results go to `<run tree>/scorer_trial_results/<study>/` and are collected there | **NOTE** | ALREADY RECORDED (B17 fix, `2b71e40`) | `scorer_trial_worker.py:650-658`; `run_scorer_meta_optimizer.sh:279`, `:336` | Runbook update: check the run tree's folder; the main-tree check is harmless (0 today) |
| 15 | Step 6 checkpoint hash check runs only if the sidecar has `step5_identity.checkpoint_sha256`. Step 5 writes it under WATCHER (binding id set by WATCHER, diagnostics on), but any W3 failure is logged as non-fatal and the Step 6 check is then skipped without a refusal | **NOTE** (silent weakening) | NEW as a run-path observation; the W3 non-fatal rule is in the code | `meta_prediction_optimizer_anti_overfit.py:1434-1444`, `:3165-3170`; `prediction_generator.py:1253-1261`; `watcher_agent.py:2221-2227` | After Step 5: read `step5_identity` keys from `models/reinforcement/best_model.meta.json`; grep the log for `[W3]` warnings |
| 16 | Step 3 does not check that its NPZ is this generation's (only Step 2 does). Under one WATCHER sequence the symlink is the same, so this matters only if the tree changes between passes | **NOTE** | NEW | no `step2_input_check` call in the Step 3 files (sub-walk) | `readlink bidirectional_survivors_binary.npz` before pass 2 equals pass 1's generation (runbook P15 already prints it) |
| 17 | Every fresh run tree holds a tracked LightGBM model `models/reinforcement/best_model.txt` (commit `b2a89d8`, S122). Step 5's winner restore copies only the winner's files; Step 6 loads by the sidecar's `checkpoint_path` and its hash. The old file stays beside a non-LightGBM winner | **NOTE** | NEW | `git ls-files models/reinforcement/`; `meta_prediction_optimizer_anti_overfit.py:396-402`; `prediction_generator.py:425-488` | Nothing before the run; read the sidecar after Step 5 |
| 18 | `reinforcement_engine_config.json` is neither tracked nor ignored (`git check-ignore` exit 1). After Step 4 the run tree is not clean. Only a later clean-tree gate in the same tree (a re-run of the pass-1 launcher) would refuse | **NOTE** | NEW | `git ls-files`, `git check-ignore` this session; `scripts/gate12_cleantree_gate.py` (called at `~/skipsw_launch_i.sh:189`, `:302`) | Use a new tree for any re-run of pass 1 |
| 19 | Step 5 compare: LightGBM children are forced to CPU; CatBoost/XGBoost ask for CUDA; `train_single_trial.py` falls back to CPU with a message on stderr only | **NOTE** | ALREADY RECORDED in part (LightGBM CPU is deliberate, S88); the fallback is NEW as a run-path note | `meta_prediction_optimizer_anti_overfit.py:304-306`; `train_single_trial.py:262`, `:360`, `:441` (sub-walk; which trainer the children use is UNVERIFIED) | Grep Step 5 log for CPU fallback lines |
| 20 | Step 6 hash open item A6: a config read error other than not-found/bad-JSON drops the whole config to defaults (prng/mod defaults; `--k 20` from argv masks the k default) | **NOTE** | ALREADY RECORDED (`TODO_CONSOLIDATED.md:68`) | `prediction_generator.py:170`, `:1624-1626` | — |
| 21 | Step 6 argv carries `--k 20 --k 20` (`pool_size` mapped to `--k`) | **NOTE** | ALREADY RECORDED (`MAP_E2E_THIN_PATH_20261122.md:246-247`) | `agent_manifests/prediction.json:32` | — |
| 22 | Launcher: if Step 1 never binds port 5700 in the wait, the launcher kills the fleet and exits but does not stop WATCHER | **NOTE** | ALREADY RECORDED (VERIFY B7 item 4) | `~/skipsw_launch_i.sh:521-541` | Runbook 6.4 |
| 23 | The launcher hardcodes the coordinator address `192.168.3.177`; VM101 is DHCP | **NOTE** | ALREADY RECORDED (CLAUDE.md §3) | `~/skipsw_launch_i.sh:372`; `ip -4 addr` today: `enp6s18 192.168.3.177/24` | Re-check at launch |
| 24 | Netconsole receiver and senders | **NEEDS FLEET CHECK** | ALREADY RECORDED (`TODO_CONSOLIDATED.md:153` per runbook) | runbook P03 | Owner |
| 25 | B-2: one host, one `/dev/shm/prng/stepN` for every run | **NOTE** | ALREADY RECORDED (`TODO_CONSOLIDATED.md:63`) | `ramdisk_preload.sh:20-22` | Run nothing else that uses Steps 2-3 during the pass (none running today, row 30) |
| 26 | Step 2 under WATCHER is positional (`trials` only), so the pin file is never written and Step 3 `on` would refuse | **NOTE** | ALREADY RECORDED (runbook U-14; owner 2026-12-02 10:57 Q1: pin by default, after the run) | `agent_manifests/scorer_meta.json` `arg_style: positional`; `watcher_agent.py:2567-2580` | Keep `step2_apply` off for this pass |
| 27 | Governed files (10, `scripts/gate12_parity_gate.py:174`) unchanged `95fa8fa..aa29a31` | **CLOSED** | measured | `git diff --stat 95fa8fa aa29a31 -- <10 files>`: empty | The launcher's parity gate re-checks the rigs at launch |
| 28 | Step 1 search config does not depend on Step 0's output, so opening the search before Step 0 runs is safe | **CLOSED** | NEW (by reading) | `utils/step1_search_ledger.py` `presented_configuration` (no TRSE input) | — |
| 29 | Step 2-6 freshness in a fresh tree: no Step 2-6 output exists except the tracked `optimal_scorer_config.json`, which is older than Step 1's outputs, so every step runs | **CLOSED** for a first pass | NEW (by reading); re-run risk ALREADY RECORDED (U-15) | `watcher_agent.py:971-1002`; manifests `required_inputs`/`primary_output`; `git ls-files` this session | A re-run in the same tree: grep `skipping (output is fresh)` |
| 30 | VM101 local state (section 4 below) | **CLOSED** today | measured | §4 | Re-run the checks at launch time |

---

## 1. The TODO row's blockers, B16-B19 and the U-points at `aa29a31`

**TODO row `:62`, three blockers.**
- (1) B16, Step 3 reads the main tree: **CLOSED** for localhost. `--local-tree auto` maps localhost paths to the
  launch tree (`scripts_coordinator.py:497-503`, `:514-516`, `:578-598`, `:657-702`); Phase 4 reads the run tree's
  newest `full_scoring_results_*` (`run_step3_full_scoring.sh:511`). Remote jobs still use the CTs'
  `/home/michael/distributed_prng_analysis` (`:196`), by design. Row 4 is a new gap on that remote side.
- (2) O-6, bare-metal addresses: **CLOSED**. WATCHER hands the frozen profile and set id to Steps 2-3
  (`agents/watcher_agent.py:3099-3138`, `:3157-3158`); the scripts resolve through `step23_endpoints.py:80-122` and
  refuse a changed set (rc 2). Not run on a real rig (row 3).
- (3) Step 6 `survivor_source`: **OPEN** (row 1).

**B16, B17, B18, B19.** B16 closed (above). B17 closed: localhost trials run in the run tree
(`run_scorer_meta_optimizer.sh:279`; `scripts_coordinator.py:523-527`, `:551-552`) and results are collected from
`<cwd>/scorer_trial_results/<study>` (`run_scorer_meta_optimizer.sh:336`). B18 = O-6, closed. B19 is not defined
(row 13).

**U-points.**

| U | State at `aa29a31` |
|---|---|
| U-1 rig power/boot | OPEN (fleet; no ssh here) |
| U-2 Step 0 under WATCHER | OPEN (run-time). Step 0 needs `daily3.json` in the run tree (`trse.json` `required_inputs`) and runs P0.5 over the CTs |
| U-3 bind in 120 s | OPEN (run-time); VERIFY estimates 13-15 s |
| U-4 Step 1 on new code | OPEN. 33 commits `95fa8fa..aa29a31`; new since 12-01: the Step 1 dataset check (§3) |
| U-5 fresh TRSE context | OPEN (run-time); the search record is not affected (row 28) |
| U-6 volume gate | OPEN (row 7) |
| U-7 survivor count | OPEN |
| U-8 Step 2 duration | OPEN (row 6) |
| U-9 retries to down IPs | CHANGED: remote nodes are now the CTs; a failed node gets no jobs (row 5) |
| U-10 B16 March chunks | MOOT for localhost (B16 fixed); P18 no longer measures it (row 11); remote stale chunks are row 4 |
| U-11 preflight ramdisk remediation | OPEN. Only Step 3 is checked (`preflight_check.py:274`); remediation calls `bash ramdisk_preload.sh 3` from the WATCHER process (`:603-640`), without the hand-down env, so it resolves the map default `proxmox` itself (`step23_endpoints.py:80-94`). Not run |
| U-12 scored-file shape | SETTLED by reading: a list of dicts with seed, score, features, metadata (`run_step3_full_scoring.sh:700-713`, sub-walk) |
| U-13 `--no-llm` decisions | SETTLED (VERIFY B14: all `file_exists`) |
| U-14 `step2_apply on` | Unchanged (row 26) |
| U-15 freshness skip | First pass CLOSED (row 29); re-runs OPEN |
| U-16 walk-forward index | OPEN (separate step) |
| U-17 Step 6 on stub files | REPLACED by row 1 |
| U-18 single 0-6 launch | OPEN. Rows 1, 9 and 22 apply |
| U-19 netconsole | OPEN (row 24) |
| U-20 rig fault leads | OPEN (`docs/LEADS.md` L-6, L-7 per runbook) |
| U-21 Step 5 time | OPEN |
| U-22 Steps 4 and 6 under WATCHER | OPEN |

## 2. Where a step would refuse, hang, read a stale file or fall back silently

- **Refuse, certain:** Step 6 with default params (row 1).
- **Refuse, conditional:**
  - any rig unreachable at any step's preflight or P0.5 (row 2);
  - Step 2 exit 4 if fewer than 100 trials are accepted, including a W-2 digest mismatch or a result from an old
    worker (`run_scorer_meta_optimizer.sh:348-405`). A job that still fails after its localhost retry makes
    `scripts_coordinator.py` exit 1 (`:1495`), which stops Step 2 before collection (`set -e`);
  - Step 2 exit 3 if the NPZ is not the current generation (`utils/step2_input_check.py`);
  - Step 3 exit 1 below 46 features (Phase 6, sub-walk `:778-823`);
  - Step 1 `STEP1_DATASET_HASH_MISMATCH` if the dataset file changes after the freeze (`window_optimizer.py:748-779`);
  - Step 6 named checkpoint refusal, exit 1 (`prediction_generator.py:443-480`);
  - a 120-minute timeout on Steps 2-4, 6 (row 6).
- **Hang:** Steps 2-3 ssh calls carry no `ConnectTimeout` except the HIP cache and warmup calls
  (`scripts_coordinator.py:313`, `:386`); the per-job subprocess timeout (3600/7200 s) bounds them. The ramdisk ssh
  calls use no `ConnectTimeout` or `BatchMode` (`ramdisk_preload.sh:77`, `:105`, `:222-247`, sub-walk). A CT that
  accepts TCP and stalls would hold the step until a job timeout or WATCHER's 120 minutes. Hash open item S5 (FIFO) is
  not on this path.
- **Stale file:** row 4 (CT chunks). The main tree's `scoring_chunks/` (99 files, newest dated 2026-03-11) and
  `scorer_trial_results/` are no longer read by localhost jobs after B16/B17. The ramdisk is checked by sha256 against
  this run's sources (`ramdisk_preload.sh:92-108`), so a stale `/dev/shm/prng` copy is not used.
- **Silent fallback:**
  - to VM101 alone (row 5);
  - to CPU (row 19; `survivor_scorer.py:203` picks `cpu` if `torch.cuda.is_available()` is false, which on a CT
    depends on the ROCm torch build, UNVERIFIED);
  - to default config in Step 6 (row 20);
  - loss of the Step 6 checkpoint check (row 15).
  - Not a fallback: default `k` (argv carries `--k 20`, row 21).

## 3. The hash policy in a run tree

**Step 1 passes when:**
- the run tree holds `daily3_current.json`, the version file it names and `daily3.json`, byte-identical to the
  main tree's (runbook P07 copies and diffs them). WATCHER rewrites `lottery_file` to the frozen absolute version path
  (`watcher_agent.py:2278-2292`, `:898-928`);
- the child `window_optimizer.py` freezes the same pointer before `run_bayesian_optimization`
  (`window_optimizer.py:2186-2230`, sub-walk), so `run_frozen_dataset_sha256` returns a digest
  (`miner/dataset_authority.py:659-673`), and the precheck at `window_optimizer.py:966` compares it with the bytes it
  read;
- the file does not change between the freeze and the read.
- Then Step 1 records `hash_source: run_freeze` and the train/holdout file hashes (`window_optimizer.py` diff at
  `:1295-1300`).
- Today's measured values: pointer `sha256` `513648160d35...`, version file and `daily3.json` both hash to
  `513648160d356617c22a1e543ae1c9c65f4921ec21718989308b1f70c00768f6`.

**Step 6 passes when:**
- `models/reinforcement/best_model.meta.json` has `step5_identity.checkpoint_sha256` equal to the hash of the
  checkpoint at its `checkpoint_path`, before and after load (`prediction_generator.py:443-480`, `:1239-1272`,
  `:1756-1771`);
- on the scored route (needed, row 1), `data_context.training_input` names the sha256 and row count of
  `survivors_with_scores.json` (`:1302-1338`);
- `holdout_window.end_draw` is no greater than the history length. Step 5 sets it to train + 1000; with 18,068 records
  and an 80% train split that is 15,455 ≤ 18,068 (sub-walk; split at `window_optimizer.py` `step1_holdout_split_point`).

**Do WATCHER-driven Steps 1 and 5 produce this?** By reading, yes.
- Step 1 freezes and checks as above.
- Step 5 gets `--binding-run-id` from WATCHER (`watcher_agent.py:2221-2227`) and `--enable-diagnostics` from the
  manifest, so W3 writes `step5_identity` (`meta_prediction_optimizer_anti_overfit.py:1434-1441`; compare children get
  the binding id at `:322-326`).
- `--record-training-input` defaults to `on` (`:3485`) and is passed to each child (`:319-320`).
- Limits: a W3 failure is non-fatal and silently removes the Step 6 check (row 15). Step 6 itself does not re-check
  the dataset digest; it records it (B6). Not run end to end.

## 4. VM101 local state (measured 2026-12-03, read-only)

| Check | Result |
|---|---|
| Main tree HEAD and status | `aa29a315e5bd1952b2b2886fed22064332014920`; `git status --porcelain` empty |
| Free disk | `/` (holds `/home`) 409 G free of 916 G; `/mnt/scratch` 107 G free of 388 G; `/dev/shm` 11 G free, 0 used |
| `/dev/shm/prng` | absent |
| Main tree `scorer_trial_results/` | 0 entries |
| Main tree `scoring_chunks/` | 99 files; `chunk_0000.json` dated 2026-03-11 (not read by localhost jobs after B16) |
| Main tree `full_scoring_results/` | 14 entries (Jan-Feb 2026 names) |
| Port 5700 | free (`ss -ltn`) |
| Halt flag | `/tmp/agent_halt` absent (`KillSwitch().halt_file_path` = `/tmp/agent_halt`); `watcher_halt.flag` absent |
| Processes | no WATCHER, miner, sieve, coordinator or worker. Two `claude -p` agent processes match the `[w]atcher_agent` pattern (row 9) |
| GPU | RTX 3080 Ti, 369 MiB used; compute apps: `3717, sunshine` only |
| venv imports | `/home/michael/venvs/torch/bin/python3`: numpy 1.22.0, optuna 4.4.0, torch 2.5.1+cu121 (CUDA available True), lightgbm 4.6.0, xgboost 3.0.4, catboost 1.2.8; sklearn and zmq import |
| `daily3_current.json` | `version_id daily3-20260801T145551443433Z-513648160d35`, `record_count 18068`, `sha256 513648160d35...` |
| Dataset digests | version file and `daily3.json` both `513648160d356617...00768f6` (`sha256sum`) |
| Governed files `95fa8fa..aa29a31` | `git diff --stat` empty (10 files, `scripts/gate12_parity_gate.py:174`) |
| Run I launcher | `~/skipsw_launch_i.sh` sha256 `c8120aef...b879`, as the runbook records |
| VM101 address | `192.168.3.177/24` |

## 5. Step-by-step walk

WATCHER: `agents/watcher_agent.py`. Every child is `Popen` with no `cwd=` (`:3168-3177`), so the run tree must be the
launch directory. `REPO_ROOT` is the tree holding `agents/` (`:457`), so manifests, the dataset pointer and the
provisioning file resolve in the run tree. Per step:
- the execution set is frozen once (`:2112`);
- then preflight (`:2117`);
- then freshness (`:2152-2195`);
- then the manifest-scoped param merge (`:2198-2216`);
- then P0.5 for dataset keys (`:2278-2355`);
- then the argv build (`:2560-2638`) and dispatch with the step timeout (`:2677`).
Steps 2 and 3 alone get the hand-down env (`:3157-3158`).

| Step | Command WATCHER builds | Inputs (where) | Outputs (where) | Hosts (config) | Refusals on the path | Hands to next |
|---|---|---|---|---|---|---|
| 0 | `python3 trse_step0.py` with the resolved invocation (dataset as the frozen absolute path, output absolute) (`:2135-2150`, `:2241-2245`) | `daily3.json` → frozen version file (run tree) | `trse_context.json`, `trse_context_confirmed_windows.json` (run tree) | CTs for P0.5 (execution set, `rig_profiles_config.json` `proxmox`) | P0.5 block; `skip_on_fail` turns a failure into proceed (VERIFY B14); timeout 1 min (`:4242`) | Context for Step 1 (`trse_context` param) |
| 1 | `python3 window_optimizer.py ... --step1-search-id <id>` with the seven pins only on Step 1 (`:2240`, `:2656-2671`) | frozen dataset; `trse_context.json`; `prng_analysis.db` (cwd, `database_system.py:46`); `distributed_config.json`; `dataset_provisioning.json` | `optimal_window_config.json`, `train_history.json`, `holdout_history.json`, NPZ symlink, stub `forward/reverse_survivors.json` (run tree); miner ledger in `staging_dir` | CTs (execution set) via the launcher's parked fleet; coordinator on `.177:5700` | no open search (clean stop); search mismatch; id not routed; P0.5; preflight; `STEP1_DATASET_HASH_MISMATCH`; launcher gates | NPZ, histories, window config |
| 2 | `bash run_scorer_meta_optimizer.sh 100` (`:2560-2575`), env `TFM_RIG_PROFILE`, `TFM_RIG_SET_ID` | NPZ, histories (cwd); `/dev/shm/prng/step2/` copies (sha-checked); `ml_coordinator_config.json`, `distributed_config.json` | `optimal_scorer_config.json` (tracked; overwritten), `scorer_jobs.json`, `optuna_studies/`, `scorer_trial_results/<study>/` (run tree) | localhost + verified CTs (`step23_endpoints.py`) | rc 2, 3, 4, 5 (`run_scorer_meta_optimizer.sh:70-459`); preflight; timeout 120 min | `optimal_scorer_config.json` |
| 3 | `bash run_step3_full_scoring.sh --survivors ... --config optimal_scorer_config.json --train-history ... --holdout-history ... --chunk-size 1000` (unknown options ignored, `:237-240`) | NPZ, config, histories (cwd); `/dev/shm/prng/step3/`; remote chunks at the CTs' `REMOTE_BASE` | `scoring_chunks/`, `scoring_jobs.json`, `full_scoring_results/<run>/`, `survivors_with_scores.json` (run tree) | localhost + verified CTs | rc 1, 2 (profile, inputs, no run dir, < 46 features); preflight ramdisk check for Step 3 (`preflight_check.py:373-406`); timeout 120 min | `survivors_with_scores.json` |
| 4 | `python3 adaptive_meta_optimizer.py --window-results optimal_window_config.json --lottery-data train_history.json --mode full --apply` | those two + tracked `adaptive_meta_optimizer_config.json` (cwd) | `reinforcement_engine_config.json` (untracked, not ignored), `optimization_results/` | CTs for P0.5 (`lottery_data` declared) | non-zero exit; content rule `survivor_pool`; P0.5; timeout 120 min | `reinforcement_engine_config.json` (Step 5 required input; Step 6 `--config`; read for nothing that matters, VERIFY B11) |
| 5 | `python3 meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json --lottery-data train_history.json --compare-models --trials 20 --output-dir models/reinforcement --enable-diagnostics --model-type catboost --enable-vmap --k-folds 20 --binding-run-id <id> --binding-run-started-at <ts> --diagnostics-level full` | scored file, train history (cwd) | `models/reinforcement/best_model.*` + sidecar, `diagnostics_outputs/`, compare archive | CTs for P0.5; VM101 GPU | `--persistent-workers` refusal not reached; stamped rows refused under off; training-health retry; timeout 360 min | sidecar with `step5_identity`, `training_input` |
| 6 | `python3 prediction_generator.py --config reinforcement_engine_config.json --survivors-forward ... --survivors-reverse ... --lottery-history <frozen abs> --k 20 --k 20 --models-dir models/reinforcement` + (needed) `--survivor-source scored --survivors-scored survivors_with_scores.json` | config, `optimal_window_config.json`, sidecar, checkpoint, scored file, history | `predictions/next_draw_prediction.json`, `predictions/history/` (run tree) | CTs for P0.5 (`lottery_history`) | row 1; checkpoint hash; exit 3 signal gate, 4 NN scaler, 1 refusal; timeout 120 min | the pool (unsealed) |

## What could not be checked

- Anything on the CTs or Proxmox hosts: boot state, deployed code versions, `rocm_env`, stale `scoring_chunks/`,
  `/dev/shm/prng` on the rigs, netconsole.
- Run-time behaviour of any step; durations; whether ROCm torch on a CT reports CUDA available.
- Paramiko connect timeouts in `MultiGPUCoordinator` (sub-walk: UNVERIFIED).
- Which trainer the Step 5 compare children use for the tree families (sub-walk: UNVERIFIED).
- The runbook update in progress (not read, by instruction).
