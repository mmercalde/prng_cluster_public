# READY: Step 2-3 faults B16 (main-tree coupling) and O-6 (addresses), s36a, 2026-12-01

Worktree `/mnt/scratch/tfm_worktrees/sub/20261201-192617-s36a_step23fix`, base `75dc413`. Nothing is committed.
Owner ruling for this work (read-only, main tree): `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`,
verbatim: "lets fix the two known step 2-3 faults- first. in our todo list what is pending?" Its effect line says nothing
lands without the owner's yes. These are plumbing faults. Nothing here says anything about TFM's hit rate.

## Prior record

**Searches run** (`/bin/grep -rl -i`, then the hit lines were opened and read):

| # | Pattern | Scope | Files hit |
|---|---|---|---|
| S1 | `main-tree coupling\|main tree coupling\|B16\|O-6\|REMOTE_BASE\|remote_base_path\|ROCM_HOSTNAMES\|TFM_RIG_PROFILE\|verify_ramdisk_files\|already loaded\|by file name` (plus two rig-profile/Steps 2-3 phrasings) | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/` | 0, 0, 0, 1, 10, 4, 1, 0, 0, 10 |
| S2 | `step23\|steps 2-3.*fault\|step 2-3 fault` | `docs/exchange/`, `docs/TODO_CONSOLIDATED.md` | none on this subject (hits are Brief I "STEP23" closure) |
| S3 | `B16` | `docs/drafts/item7_v1/*.md` | `RUNBOOK_STEP0_6_TEST_RUN_20261201.md` |
| S4 | `TFM_RIG_PROFILE\|RIG_PROFILE` | whole repo (`git grep`) | `scripts/launch_fleet_manual.sh:29` and its drafts use `RIG_PROFILE`; `TFM_RIG_PROFILE` is unused |

The 10 `docs/exchange/` hits were listed and two were read: `from_beta/X-ITEM4C_R1_BETA_REVIEW.md:53` (ramdisk cache) and
`LEDGER.md:19` (a sha256 that contains "cb16"; not this subject). The other eight are review requests and closing notes
for LL6, rig GPU probe, PWC stage 4 and Ch14; not opened. The `B16` labels in `CHAPTER_13_AUDIT.md:160` and
`CHAPTER_14_AUDIT.md:238` are other items with the same label.

**Documents that already record these subjects:**
- `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:93` (labels: hard-coded main-tree output path, Step 3 localhost reads main-tree
  `scoring_chunks/`, `/dev/shm/prng/step3` reused by file name) and `:158` (blocker table rows 4 "Main-tree coupling" and 5
  "already loaded is by file name only", both **NEW, open** there).
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:61` (B16 ALREADY RECORDED), `:102` (OC-4: Steps 3-6 under WATCHER
  held until B16 is fixed), `:419-434` (7.1: B16, B17 Step 2 localhost runs in the main tree, B18 bare-metal addresses down
  under Proxmox), `:505-517` (release condition for 7.4, check P18).
- `docs/CHAPTER_9_AUDIT.md:162` (open item **O-6**: `scripts_coordinator.py`, `ramdisk_preload.sh`,
  `run_scorer_meta_optimizer.sh` push IPs and `ml_coordinator_config.json` read bare-metal addresses; "not labelled BROKEN"
  because the resolved-set brief scoped only six Step-1 mechanisms).
- `docs/CHAPTER_4_AUDIT.md:64` (Q6: O-6 confirmed for Step 3).
- `docs/drafts/item7_v1/VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md:28-60` (labels; B2 "WATCHER cannot be told the rig
  profile through `--params`" NEW there) and `:290-310` (boot target cannot satisfy both WATCHER and Steps 2-3).
- `docs/TODO_CONSOLIDATED.md:60` (Step 0-6 test pass NOT RUN; blockers (1) B16 and (2) O-6, both ALREADY RECORDED; "coordinator
  code, Beta before commit").
- `docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md` §2 (six consumers, "re-pointed, not retired"), §5 (do not modify
  `distributed_config.json`'s addresses).
- `run_scorer_meta_optimizer.sh:177-178` (HEAD) `TODO(step2-e2e)`: the code push to three hard-coded IPs, left pending the lead's
  decision (READY_C1 Q1); `:216-218` (HEAD) Step 2 results read in the main tree, plan C3.
- `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:53` (finding 3: the warm `.ready` cache and same-named histories; an
  on copy could change the next off run). This governs how far the ramdisk check below may be changed.

**Labels:**

| Item in this report | Label |
|---|---|
| B16: Step 3 localhost jobs read/write the main tree; output path hard-coded | ALREADY RECORDED (`MAP_E2E...:93`, `:158` row 4; runbook `:419-427`). The fix is NEW |
| O-6: Steps 2-3 read bare-metal addresses, not the resolved set | ALREADY RECORDED (`CHAPTER_9_AUDIT.md:162`; `CHAPTER_4_AUDIT.md:64`). The fix is NEW |
| WATCHER cannot pass the rig profile through `--params` | ALREADY RECORDED (`VERIFY...:41`, NEW there). The environment route below is NEW |
| `/dev/shm/prng/step3` "already loaded" by name | ALREADY RECORDED (`MAP_E2E...:158` row 5). The traced consequence for a run tree (stale histories on every node, off runs) is NEW as a statement; not fixed (section 4) |
| B17: Step 2 localhost trials and result collection run in the main tree | ALREADY RECORDED (runbook `:428-434`; `TODO(step2-e2e)` plan C3). Left as is; exact diff in section 6 |
| `ROCM_HOSTNAMES` (`scripts_coordinator.py:79`) would miss the CT addresses after a re-point | NEW (found while building; fixed) |
| Step 2 collection (`MultiGPUCoordinator('ml_coordinator_config.json')`) would read the bare-metal addresses while the trials went to the CT addresses | Part of O-6 (`CHAPTER_9_AUDIT.md:162` names `ml_coordinator_config.json`); the traced effect is NEW |
| Anything that changes a ruling | none. `distributed_config.json` addresses unchanged; the six Step-1 mechanisms untouched |

**Not searched:** the host beyond the one ruling file named above; the rigs and Proxmox hosts (no ssh); the ser8 archives; the
private repository; project files that are not in the repository (session handoffs after 2026-11-21); the eight
`docs/exchange/` hits named above (listed, not opened).

## 1. What changed

Five files changed, two added. `git diff --stat`: `ramdisk_preload.sh` 13 lines changed, `run_scorer_meta_optimizer.sh` 23,
`run_step3_full_scoring.sh` 24 (added only), `scripts_coordinator.py` 173 (4 files, 221 insertions, 12 deletions). New: `step23_endpoints.py` (175 lines),
`tests/test_step23_runtree_endpoints_build.py` (446 lines). Not touched: `miner/`, the 22-array contract, Step 1 code
(`window_optimizer*.py`, `coordinator.py`, `execution_set.py`), `agents/watcher_agent.py`, `agent_manifests/*.json`,
`distributed_config.json`, `ml_coordinator_config.json`, `rig_profiles_config.json`.

**Design rule followed throughout: with `TFM_RIG_PROFILE` unset, every script behaves and prints exactly as at `75dc413`
when started from the main tree.** The existing suites that compare against a baseline commit byte for byte all pass
(section 3).

### 1.1 B16, main-tree coupling (`scripts_coordinator.py`)

| Where | Change |
|---|---|
| `scripts_coordinator.py:409-438` | New constructor arguments `local_tree` (`auto` default, `config`, `launch`), `job_base`, `resolved_set`. |
| `:470-479` | `job_base` = `--job-base`, else the **localhost node's configured `script_path`** read from `--config`. That is the value the old hard-coded string stood for. |
| `:490-500` | Local tree. `launch`: localhost's `script_path` becomes the directory the coordinator was started from (it must hold `distributed_worker.py`, else `LocalTreeError`, `:205`). `auto`: `launch` for run-scoped jobs (Step 3: the coordinator owns and rewrites their outputs), `config` under `--preserve-paths` (Step 2: the worker owns its output path), and `config` if the directory is not a TFM tree. `config`: the behaviour at HEAD. |
| `:520-537` `_map_path_for_node` | Under an effective `launch`, and **only for localhost**, a job path equal to or under `job_base` is moved to the launch tree. Remote nodes get the path unchanged. |
| `:589-592` | `--output-file` was `"/home/michael/distributed_prng_analysis"/…` (HEAD `:498`); now `job_base`/…, the same string with the committed config, then mapped per node. |
| `:1088-1091` | The job payload's `args` and `expected_output` are mapped per node. |
| `:1121` | `_check_output` maps the path before checking it. |
| `:922-924` | The run manifest goes to the localhost node's tree (HEAD used `nodes[0]`, which is localhost in the committed config). |
| unchanged lines | `cwd=node.script_path` (`:1000`) and `cd '{node.script_path}'` (`:1100`) now follow the re-pointed localhost path, as do `_create_output_dirs` and `_retry_on_localhost`. |
| `:1266-1278` | CLI `--local-tree`, `--job-base`. |

Effect for a Step 3 run started in a run tree `$T`: localhost jobs `cd $T`, read `$T/scoring_chunks/chunk_NNNN.json`, write
`$T/full_scoring_results/<run_id>/`, and the manifest lands there too. That is where Phase 4 (`LATEST_RUN`) and the
aggregator look. Remote nodes still get `REMOTE_BASE` paths and their own `script_path`. Started from the main tree, the launch
tree and the configured path are the same directory, so no path changes (test `test_b16_unchanged_against_head`).
`run_step3_full_scoring.sh` needs no new argument for this. Only a comment was added at `:160-162`.

**Not changed, deliberately:** `REMOTE_BASE` (`run_step3_full_scoring.sh:163`) and `generate_step3_scoring_jobs.py:155`, `:324`
still hold `/home/michael/distributed_prng_analysis`. They name the **remote** nodes' tree, which is what remote nodes should
use, and it equals their `script_path` in `distributed_config.json`. Localhost no longer uses them because of the mapping above.
Reading them from the config instead (no-hardcoding rule) breaks three baseline-identity gates whose fixtures give remote nodes
`script_path` `/nowhere` (`tests/test_item4b_input_binding.py:276-277`, `:872-873`) or a per-tree path
(`tests/test_item4_step2_reach.py:354-356`). That was measured: the first suite pass in this session had
`G1.shell_off_identical` and `G0.shell_off_identical` red with that change. It is open point P3.

### 1.2 O-6, addresses (`step23_endpoints.py` and four consumers)

`step23_endpoints.py` (new):
- `requested_profile` (`:56-67`): `--rig-profile` beats `TFM_RIG_PROFILE` beats nothing. `default` = the map's
  `default_profile`; `baremetal`/`proxmox` = that profile; unset or blank = no set (config addresses, unchanged).
- `resolve_for_steps23` (`:70-96`) calls `execution_set.resolve_execution_set` with `backend="legacy"`, no `declared_nodes`, and
  `rig_profile=None` for `default`. That is the same call WATCHER makes (`agents/watcher_agent.py:1971-1977`), where
  `rig_profile` and `execution_set_nodes` are always `None` because neither is a declared Step 1 manifest key
  (`agent_manifests/window_optimizer.json` `default_params`, checked this session; filter `agents/watcher_agent.py:1914-1917`).
  Test `test_o6_same_resolver_as_watcher` asserts equal `set_id` and endpoints.
- `repoint` (`:99-122`) freezes the set (`freeze_execution_set`) and runs the nodes through `execution_set.filter_config_nodes`.
  This is the consumer pattern of `coordinator.py:119-124`, `:313`. It keeps each node's config hostname beside it.
- CLI `hosts | remote-hosts | map | describe` for the shell scripts. Exit 2 when a requested set cannot be resolved (fail
  closed; no fallback to bare metal).

Consumers:

| Consumer | Change | No profile |
|---|---|---|
| `scripts_coordinator.py` `load_config` `:481-488`, `main` `:1304-1316`, `:1331-1335` | Resolves from `--rig-profile`/`TFM_RIG_PROFILE` against `--fleet-config` (default `distributed_config.json`; `--config` may be the item 4b dispatch subset), then `repoint`. Banner shows endpoints and `describe()` (`:694-704`, printed only when something differs from the config). | Node list as read; nothing frozen (`test_o6_no_profile_unchanged`) |
| `scripts_coordinator.py` `NodeConfig` `:219-229` | New `config_hostname`. `is_rocm` true if the endpoint **or** the config hostname is in `ROCM_HOSTNAMES`, so a re-pointed `.122` still gets `ROCM_ENV_VARS` and `HIP_VISIBLE_DEVICES`. | Same result as HEAD |
| `ramdisk_preload.sh:26-37` | With `TFM_RIG_PROFILE` set, `CLUSTER_NODES` comes from `step23_endpoints.py hosts`. A failure returns 1 from the sourced file, which stops both callers (`set -e`). | The old Python snippet, unchanged (`:37-50`) |
| `run_step3_full_scoring.sh:148-158` | With the variable set, `REMOTE_NODES` comes from `remote-hosts`, and the set is echoed. Phase 2 scp, Phase 4 pulls and the preload then all use the endpoints. | Old snippet only |
| `run_step3_full_scoring.sh:418-427` (item 4b on, dispatch config) | Maps the Phase 2 endpoint lists back to config hostnames, so the existing filter line (kept byte-identical; item 4b mutants match its text) still selects the right nodes. | Not entered |
| `run_scorer_meta_optimizer.sh:192-204` | Code-push targets from `remote-hosts` when the variable is set. | The same three literals as before |
| `run_scorer_meta_optimizer.sh:254-263` | Collection: freezes the set before `MultiGPUCoordinator('ml_coordinator_config.json')`, so `coordinator.py`'s existing seam (`_execution_set_nodes`, `:119-124`; `load_configuration` `:313`) re-points the collection hosts to where the trials went. `coordinator.py` is not edited. | Not entered |
| Step 2 dispatch (`run_scorer_meta_optimizer.sh` calling `scripts_coordinator.py`) | No edit: the coordinator reads `TFM_RIG_PROFILE` itself. | Unchanged |

`ml_coordinator_config.json` is not edited. Its hostnames equal `distributed_config.json`'s (read this session), so
`filter_config_nodes` matches them by config hostname.

### 1.3 How the profile reaches Steps 2-3 from WATCHER

`--params` cannot carry it. `rig_profile` is not declared in any step manifest (`git grep rig_profile agent_manifests/` gives no
hits), and WATCHER drops undeclared keys for Steps 2-3 (`agents/watcher_agent.py:2210-2216`) and for its own set
(`:1914-1917`). WATCHER does copy its whole environment into every step child (`agents/watcher_agent.py:3113`,
`env = os.environ.copy()`, passed at `:3131`).

**Route built (smallest that works without editing owner-by-hand files):** launch WATCHER with `TFM_RIG_PROFILE=default`
in its environment. For example, prefix the owner's usual `nohup` WATCHER command with `TFM_RIG_PROFILE=default`. Steps 2-3
then resolve the map's `default_profile`. That is the profile WATCHER and Step 1 resolve, because they always pass
`rig_profile=None` (above). To run under the other boot target, flip `default_profile` in `rig_profiles_config.json`. That file's
note (`:9`) says this moves all consumers together. Setting `TFM_RIG_PROFILE=baremetal` or `proxmox` directly under WATCHER would
let Steps 2-3 differ from WATCHER's own set if it differs from the map default. Use `default` under WATCHER.

**Exact WATCHER diff that would make it automatic (NOT applied; `agents/watcher_agent.py` is owner-by-hand):**

```diff
--- a/agents/watcher_agent.py
+++ b/agents/watcher_agent.py
@@ -3113,2 +3113,11 @@ def _run_step_streaming(self, cmd, step, timeout_seconds):
         env = os.environ.copy()
         env["PYTHONUNBUFFERED"] = "1"
+        # [s36a O-6] Steps 2-3 resolve the same rig profile as this run's frozen set.
+        # Resolver owner, so the non-counting peek (same reason as _ensure_execution_set).
+        try:
+            from execution_set import _peek_execution_set
+            _xs = _peek_execution_set()
+        except ImportError:
+            _xs = None
+        if _xs is not None:
+            env["TFM_RIG_PROFILE"] = _xs.rig_profile
```

With it, every WATCHER-launched Step 2-3 follows the frozen set without an operator variable. That would also change today's
default WATCHER behaviour for Steps 2-3, from bare metal to the set's profile, which is the point of O-6. It needs the owner's yes.

## 2. Tests: `tests/test_step23_runtree_endpoints_build.py`

CPU only, temp dirs, fake nodes. ssh/scp calls from the coordinator are replaced by a recorder that refuses them (`no_ssh`);
the one CLI check that reaches `_create_output_dirs` uses a fake `ssh` first on `PATH`. The only real child is a stub
`distributed_worker.py` in a temp run tree. **Result: 19 passed in 0.95 s** (`python -m pytest -q
tests/test_step23_runtree_endpoints_build.py`, torch venv).

| Test | Asserts |
|---|---|
| `test_b16_localhost_reads_and_writes_launch_tree` | End to end with the defaults: one job from a temp run tree, config naming a temp "main" tree, jobs written against main. Output in the run tree holds the **run tree's** chunk rows (222, not main's 111); manifest in the run tree; main gets no `full_scoring_results/` |
| `test_b16_explicit_launch` | The same with `--local-tree launch --job-base` |
| `test_b16_config_mode_is_the_old_coupling` | `config` mode reproduces the fault (the check goes red) |
| `test_b16_remote_keeps_configured_path` | Localhost command has `cd '<run>'` and run-tree paths; remote command keeps `cd '<remote tree>'`, remote chunk and output paths, and no run-tree path |
| `test_b16_unchanged_against_head` | Commands and node tuples equal **HEAD's `scripts_coordinator.py`** (`git show HEAD:`) for `config`, for `--preserve-paths` (auto gives config) and outside a tree (auto gives config); `launch` and `auto` started from the configured tree equal `config` |
| `test_b16_launch_outside_a_tree_refuses` | `LocalTreeError` |
| `test_b16_mutants_turn_red[identity_map]` | Mutant: mapping disabled. Red: the localhost job fails its output check (the worker wrote under main) |
| `test_b16_mutants_turn_red[localhost_cwd_config]` | Mutant: localhost keeps the configured path. Red: "no output in the run tree" |
| `test_o6_requested_profile_sources` | Unset/blank gives None; env `default`; CLI beats env |
| `test_o6_default_profile_is_the_maps` | `default` resolves `proxmox` from the map; rigs re-pointed to `.122/.156`, config hostnames kept, `is_rocm` true, command carries `HSA_OVERRIDE_GFX_VERSION=10.3.0` and `HIP_VISIBLE_DEVICES` |
| `test_o6_explicit_profiles` | `proxmox` and `baremetal` |
| `test_o6_same_resolver_as_watcher` | Same `set_id` and endpoints as a WATCHER-shaped call |
| `test_o6_no_profile_unchanged` | Config addresses, ROCm flags as before, nothing frozen |
| `test_o6_unknown_profile_fails_closed` | `Step23EndpointError` |
| `test_o6_mutants_turn_red[no_repoint]` | Mutant: re-point skipped. Red: nodes still `.120/.154` |
| `test_o6_mutants_turn_red[rocm_by_hostname_only]` | Mutant: HEAD's `is_rocm`. Red: "192.168.3.122 lost ROCm detection" |
| `test_o6_helper_cli` | `remote-hosts`/`hosts`/`map` with and without the variable; bad profile gives exit 2 and empty stdout |
| `test_o6_ramdisk_preload_node_list` | Sourcing the real `ramdisk_preload.sh` (sets variables only; no `/dev/shm` write): unset gives `localhost .120 .154`; `default` gives `localhost .122 .156`; bad profile gives a non-zero exit |
| `test_o6_scripts_coordinator_cli_env_route` | `scripts_coordinator.py --dry-run` with `TFM_RIG_PROFILE=default`: banner shows `node .122 (config .120)`, `profile=proxmox`; the fake ssh saw exactly `michael@.122`, `michael@.156` |

Each mutant was also run outside pytest to read its failure message (quoted above), so each goes red for the intended reason.

## 3. Existing suites touched by these files (run side by side, outputs under `logs/s36a/`, git-ignored)

| Suite | Result |
|---|---|
| `tests/test_item4_step2_reach.py` | **80/80 gates pass**, 241 s |
| `tests/test_item4b_input_binding.py` | **SUMMARY gates 34/34 mutants 30/30**, 383 s |
| `tests/test_item4c_history_binding.py` | **SUMMARY gates 53/55, red-on-base 35/35, mutants 54/54**, 1277 s. `G0.shell_full_off_identical` (the real Step 3 shell with the real `ramdisk_preload.sh`, off, new against base: stdout, rows, aggregate, ramdisk files) **passes**. Two reds: (1) `Z.worktree_unchanged`: `git status` changed during the run because I wrote this report into the worktree while it ran. (2) `G0.step5_off_identical`: Step 5 `data_context` differs from base `12751d0` (`tests/test_item4c_history_binding.py:107`). By reading, this is a stale baseline and not this change: `12751d0` precedes `d1dfa3f` (`git merge-base --is-ancestor`), where Step 5 began recording `training_input` by default (`meta_prediction_optimizer_anti_overfit.py:3474`; 0 occurrences of `record-training-input` at `12751d0`). `dc_core` (`:1456-1464`) does not drop that key, and `meta_prediction_optimizer_anti_overfit.py` is unchanged in this worktree. **UNVERIFIED** as red at `75dc413`: the measurement that settles it is one run of this suite in a clean `75dc413` worktree (about 21 min); not run |
| `tests/test_step2_launcher_c1.py` | **18/18 cases PASS; 14/14 mutants KILLED**, RESULT: PASS |
| `tests/test_e2e_vote_harness.py` | **gates 15/15 pass, mutants 17/17 killed**, 140.9 s |

A first pass of the same suites (an earlier build) went red. It found (a) `_build_command` called on a bare
`object.__new__` instance (`tests/test_item4_step2_reach.py:998`), now tolerated (`getattr` in `_map_path_for_node`);
(b) fixtures that do not copy the new helper, so the helper is now called only when the variable is set; (c) changed argv and
text in `run_step3_full_scoring.sh`, now avoided. The item4c run of that first pass was stopped and re-run alone into
`logs/s36a/item4c_b`, because a second pass had started on the same output folder. Not run: `tests/test_s172_resolved_execution_set.py`
(`execution_set.py` is not changed) and the full suite list (the lead's fresh-copy proof).

## 4. The `/dev/shm/prng/step3` "already loaded" check (`ramdisk_preload.sh`, now `:74-87`, `:121-122`, `:143-144`)

**It can serve stale data to a run tree. Not fixed.**

How, by reading: the check passes if the `.ready` sentinel exists and each file **name** exists in `/dev/shm/prng/step3`
(`verify_ramdisk_files`), on localhost and on each remote node. The directory is host-wide, shared by the main tree and every
run tree. Step 3 jobs with `--step2-apply off` read the train and holdout histories from there by name
(`generate_step3_scoring_jobs.py:240-241`). So if an earlier Step 3 run, from the main tree or another run tree, loaded
`train_history.json`/`holdout_history.json` with other bytes, a run tree's preload prints "Already loaded (verified)" and every
node scores against the old histories. Nothing fails. With `--step2-apply on`, item 4c copies the CLI-named files into a
digest-named on-only directory and the workers check the bytes (`run_step3_full_scoring.sh` Phase 2), so on runs are not
exposed. Two runs at the same time from two trees would also share the directory. That is a separate effect, not measured.

What it predicts for hit rate: Step 3 features computed against a different history than the run's own. That makes it a
different scored set from the one the run names, so its pools are not a measurement of that run. The measurement that settles
it is cheap: compare `sha256sum /dev/shm/prng/step3/{train,holdout}_history.json` on each node with the run tree's files before
the run.

Why not fixed here: the small fix (compare content instead of name) changes the off preload, which item 4c keeps "exactly as at
base 2eb65de" on purpose (`run_step3_full_scoring.sh` item 4c fix 4 comment; Beta `X-ITEM4C_R1_BETA_REVIEW.md:53`). Beta's
concern there is that a reload on some nodes and not others (headroom skip, or a WATCHER-managed partial copy that does not
clear the directory) mixes new histories on one node with old ones on another. A content check would trigger exactly those
reloads. So the fix needs its own small design: content check plus "a node whose content does not verify gets no jobs", as item
4b/4c do for on. That is open point P1. **Workaround for the test run, owner act:** run `clear_ramdisk 3` (and `2`) on every node
before the run, or run Step 3 with `--step2-apply on`.

## 5. UNVERIFIED without the rigs

- Any ssh/scp to a CT100 endpoint (`.122/.156/.164`) from these scripts: Phase 2 scp, Phase 4 pulls, the coordinator's remote
  jobs, HIP cache clear, warm-up and allocator reset, the ramdisk preload's ssh, the Step 2 code push and paramiko collection.
  All of them now receive the endpoint. None was run.
- That ROCm jobs run correctly on a CT under the re-pointed address. The env string is asserted; execution is not.
- The real `MultiGPUCoordinator('ml_coordinator_config.json')` with a frozen set in the Step 2 collection. Checked by reading
  only: `coordinator.py:119-124`, `:313` call `filter_config_nodes`, and no module-level read precedes the freeze. Not run
  (heavy import, opens ssh).
- WATCHER passing `TFM_RIG_PROFILE` to a real Step 2/3 child. Checked by reading `agents/watcher_agent.py:3113`, `:3131`; not run.
- A real Step 3 from a real run tree (`P18` in the runbook). That check reads `scoring_jobs.json`, which still names `REMOTE_BASE`
  by design. After this change the fixed state shows in the coordinator, not the jobs file: its banner prints `Local tree:
  launch` and `node localhost: tree $T` when started in `$T`. P18's "fixed" criterion needs that update (open point P4).
- Dataset provisioning cross-check: in production the resolver also reads `dataset_provisioning.json` if it is present
  (`execution_set.py:382-407`). The tests point it at a missing file.

## 6. Open points

- **P1 (ramdisk).** Content-verified preload with no jobs for a node that does not verify. Needs a brief, and Beta, because of
  X-ITEM4C finding 3. Until then: owner clears `/dev/shm/prng/step2`, `step3` before a run-tree run, or uses `--step2-apply on`.
- **P2 (B17, Step 2 localhost in the main tree).** Under `--preserve-paths` the coordinator stays in `config` mode (auto), so Step 2
  is unchanged: localhost trials run the main tree's `scorer_trial_worker.py`. They write
  `~/distributed_prng_analysis/scorer_trial_results/` (`scorer_trial_worker.py:559`), and Step 2 reads and deletes them there
  (`coordinator.py:2603-2614`). Moving Step 2 too needs two lines outside this scope plus a flag:
  ```diff
  --- a/scorer_trial_worker.py
  -    local_results_dir = Path.home() / "distributed_prng_analysis" / "scorer_trial_results"
  +    local_results_dir = Path.cwd() / "scorer_trial_results"   # cwd = the node's tree (distributed_worker cd)
  --- a/coordinator.py   (Step 1 file: owner's call)
  -        local_path = Path.home() / "distributed_prng_analysis" / "scorer_trial_results"
  +        local_path = Path.cwd() / "scorer_trial_results"
  --- a/run_scorer_meta_optimizer.sh
  -    --preserve-paths
  +    --preserve-paths --local-tree launch
  ```
  Other callers of `collect_scorer_results` (`run_full_scoring.sh:81`, `steps/step2_execution_manager.py:241`) would then read
  their cwd. Their cwd was not checked. Not applied.
- **P3 (`REMOTE_BASE` / `remote_base_path` from the config).** Needs re-baselined fixtures in item 4/4b (section 1.1).
- **P4 (runbook P18).** Update its "fixed" criterion (section 5).
- **P5 (WATCHER diff).** Section 1.3, owner-by-hand.
- **Beta class.** `scripts_coordinator.py` is coordinator code; the runbook (`:509-510`) and `TODO_CONSOLIDATED.md:60` record a
  before-commit Beta review for this fix. No relay was run (task rule). Every build also gets an attack agent that did not write
  the code before any Beta round (CLAUDE.md); none was run in this session.
- Line numbers inside comments in `run_step3_full_scoring.sh` that cite `ramdisk_preload.sh:106`, `:136`, `:148-150` are now off by
  +11 because of the 11 lines added at `ramdisk_preload.sh:26-36`. The comments were not edited.

## 7. One write into the main tree (rule breach, reported)

At 19:36 an earlier version of `test_o6_scripts_coordinator_cli_env_route` ran `scripts_coordinator.py --dry-run` with a fixture
config whose localhost `script_path` was the literal main-tree path. The coordinator's default was then `config`, and
`_create_output_dirs` runs before the dry-run stop. It created one **empty** directory:
`/home/michael/distributed_prng_analysis/full_scoring_results/full_scoring_results_20261201_193614` (`ls -la`: empty, mtime
19:36). It also updated the parent directory's mtime. Nothing else in the main tree has a newer mtime from this session, apart
from `logs/e2e_session` (only read here, with `cat`). The directory is **not removed**, because the task forbids writing there.
Effect if left: in the main tree, `run_step3_full_scoring.sh` Phase 4 picks the newest `full_scoring_results_*` (`ls -td … | head
-1`). A new run makes a newer one, so only a re-aggregation of the March run without a new run would pick this empty directory.
Owner's call: `rmdir /home/michael/distributed_prng_analysis/full_scoring_results/full_scoring_results_20261201_193614`.
The test now gives every fixture node a `script_path` inside its temp dir (`_helper_tree`). A re-run with the main tree's
`full_scoring_results/` listing hashed before and after showed it unchanged. `/dev/shm/prng` does not exist (no write there).

