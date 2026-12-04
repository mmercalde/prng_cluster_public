# MAP: old rig and Zeus addresses in the repository (task s39a, 2026-12-01)

Read-only map. **No address was changed.** Worktree HEAD `75dc413`; the main tree
`/home/michael/distributed_prng_analysis` is at the same HEAD and was only read (grep), never written.
No test suite was run, because no code was touched.

- Owner ruling for this work: `logs/e2e_session/OWNER_RULING_lift_baremetal_address_rule_20261201.txt` (main tree):
  *"yes- lift the ""must not be corrected" rule and task an agent(s) to map every instance of the old addresses"*.
  Effect stated there: map first; the CLAUDE.md text, the to-do line and the changes land later with the owner's yes.
- Context ruling: `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: *"lets fix the two known step 2-3
  faults- first."* One of the two is O-6 (Steps 2-3 use the bare-metal addresses). This map is its input.
- Companion file: `docs/drafts/addr_v1/MAP_OLD_ADDRESSES_REPO.csv`, 1,973 rows over 969 files,
  sha256 `0406defba43281b07d8caa984968467230d80f085fdd3fe446fa7639166f508b`. Columns: file, line, kind (ADDRESS | NAME),
  text, class, git (tracked | ignored), reach/reader/reason, change-together-with, breaks-if-changed-alone.
  The generator is outside the repository (`/tmp/s39a/gen_csv.py`, working file, not cited evidence); the CSV is the record.

Old: `192.168.3.120`, `.154`, `.162` (rig bare metal) and `.127` (Zeus bare metal); names `rig-6600`, `rig-6600b`,
`rig-6600c`, `rig6600*`, `zeus` where it stands for `.127`, and lists such as `ROCM_HOSTNAMES`.
Current: CT100 workers `.122`, `.156`, `.164`; Proxmox hosts `.121`, `.155`, `.163`, `.128`; VM101 `.177`.

---

## Prior record

### 1. Searches run (this session)

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rIlE '192\.168\.3\.(120\|154\|162\|127)([^0-9]\|$)' --exclude-dir=.git .` | the whole main tree, tracked and git-ignored (16 GB). 917 files: 254 tracked, 663 ignored |
| S2 | the same pattern with `-c` per file | 1,426 matching lines in tracked files; 179,116 in ignored files (176,789 of them under `logs/`) |
| S3 | `/bin/grep -rnIE '(^\|[^r])rig-?6600\|ROCM_HOSTNAMES\|ROCM_HOSTS'` over `*.py *.sh *.json *.yaml *.yml *.toml *.cfg *.ini *.txt`, excluding `.git logs docs dataset_provenance full_scoring_results test_scoring_results` | main tree, old host names in code and config |
| S4 | `/bin/grep -nE "(ssh\|scp\|rsync).{0,40}\bzeus\b\|['\"]zeus['\"]\|\bzeus:"` over tracked `*.py *.sh *.json` outside `docs/` | `zeus` used as a host |
| S5 | `/bin/grep -nE 'O-6\|B16\|bare-metal address\|192\.168\.3\.(120\|154\|162\|127)\|wiped'` in `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md` | to-do, backlog, leads, catalog |
| S6 | `/bin/grep -rlE 'O-6' docs`; `/bin/grep -rlE 'O-6\|bare-metal address\|192\.168\.3\.120' docs/exchange docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*` | exchange, rulings, ruling requests, proposals |
| S7 | `/bin/grep -rnIiE '(must not\|never\|not to) be .?corrected\|addresses (are\|stay\|remain).{0,40}deliberate\|deliberate.{0,30}(CLAUDE\.md )?§3\|bare-metal addresses.{0,60}deliberate'` | whole main tree (statements of the old rule); also `~/.claude/skills/` |
| S8 | `/bin/grep -rnE '2026-11-28' docs CLAUDE.md AGENTS.md \| /bin/grep -iE 'bare\|wipe\|ubuntu\|rig'` | record of the 2026-11-28 wipe |
| S9 | `/bin/grep -rnE 'rrig6600.{0,80}(prelude\|HOST in\|rig-6600")\|prelude.{0,120}rrig\|hostname-gated' docs` | record of the ROCm prelude name fault |
| S10 | `/bin/grep -nE 'O-6'` in `docs/CHAPTER_*_AUDIT.md`, `docs/CHAPTER_4_FULL_SCORING.md`, `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md`, `docs/drafts/item7_v1/VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md` | chapters and audits |
| S11 | for each tracked non-docs hit file: grep its basename / `import <module>` / `from <module> import` over tracked `*.py *.sh *.json` | who calls or imports each file (results in the CSV "reach" column) |
| S12 | `git log -1 --format='%ad %h' -- <file>` for the candidate live tools | last change date, used in DEAD judgements |

`docs/` prose was searched (S1, S5-S10) but is **not itemised** in this map, as the task asked; the CSV carries one
count row per `docs/` prose file (class `DOC-PROSE`, 99 files). Operating documents are itemised (section 5).

### 2. Documents found that already decide, authorise, schedule or record the subject

| Document | What it records |
|---|---|
| `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1742` (§16 O-6) and `docs/CHAPTER_9_AUDIT.md:162` | O-6: `scripts_coordinator.py`, `ramdisk_preload.sh`, `run_scorer_meta_optimizer.sh`, `ml_coordinator_config.json` do not consume the resolved execution set; Steps 2-3 target bare-metal endpoints only |
| `docs/CHAPTER_4_AUDIT.md:64` (Q6) | O-6 confirmed for Step 3: `run_step3_full_scoring.sh` REMOTE_NODES, `ramdisk_preload.sh`, `scripts_coordinator.py:430-448` read `distributed_config.json` hostnames |
| `docs/CHAPTER_4_FULL_SCORING.md:236`, `:379`, `:1442`, `:1491` | same O-6, from Step 3's side |
| `docs/TODO_CONSOLIDATED.md:60` (Step 0-6 test-pass row) | blocker (2): "The Step 2-3 scripts use the bare-metal addresses while WATCHER and Step 1 use the Proxmox ones (ALREADY RECORDED, O-6) ... under Proxmox Steps 2-3 fall back to VM101" (the fall-back is that row's claim; not re-verified here) |
| `docs/drafts/item7_v1/VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md:33`, `:304` | O-6 cited as the open item before the 0-6 run |
| `run_scorer_meta_optimizer.sh:190-191` | in-code TODO: "code push to three hard-coded IPs, failures ignored (Ch3 audit F9(a)); left as is pending the lead's decision (READY_C1 Q1)" |
| `docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md:1173` (F-5); `docs/CHAPTER_4_FULL_SCORING.md:1454` (B1); `docs/TODO_CONSOLIDATED.md:268`; `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:85`; `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md:2368` (E31) | the ROCm prelude keyed on `rig-6600*` never fires on the `rrig6600*` CT100s. TODO:268: "do not rename hosts; any repair keys from a profile property" (status REVIEW) |
| `docs/drafts/pwc_backup_stage1_v1/README.md:63`, `:276`; `tests/test_pwc_backup_step1.py:828-833` | the PWC worker's `.127` fallback; the removing hunk is HELD for an owner decision (`HELD_pwc_worker_service.diff`) |
| `docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md` §1 (`:59-62`), §5 (`:111`) | the resolved-set brief: both topologies retained (Beta ruling 3); "Do not modify `distributed_config.json`'s addresses" |
| `docs/TODO_CONSOLIDATED.md:284`, `:377` | `n_parallel=1` is binding; NP2 (`n_parallel>1`) is separate new work |
| `docs/PROJECT_FILE_CATALOG.md:996-1001` (§6.4) | the bare-metal addresses "must not be corrected" (rule text) |

### 3. Label per item this map raises

| Item | Label |
|---|---|
| A. The full inventory of old addresses and names (this map, CSV) | **NEW** (no earlier whole-tree map found by S1-S10) |
| B. Steps 2-3 read the bare-metal addresses, not the resolved set (`scripts_coordinator.py`, `run_scorer_meta_optimizer.sh:192`, `run_step3_full_scoring.sh`, `ramdisk_preload.sh`, `ml_coordinator_config.json`) | **ALREADY RECORDED** (O-6, `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1742`; `CHAPTER_4_AUDIT.md:64`; `TODO_CONSOLIDATED.md:60`) |
| C. `scripts_coordinator.py:79` `ROCM_HOSTNAMES` holds the old addresses, so a config-only address change turns the Step 2-3 ROCm env off | **NEW** as a coupling fact (the list is not named in the O-6 records found) |
| D. Other non-set readers of the node list: `gpu_cleanup.py:112-130` (called by WATCHER `agents/watcher_agent.py:2046`), `zmq_sqlite_coordinator.py:429-432`, `ramdisk_config.py:80`, `clear_ramdisk.sh:34` | **NEW** (not in the O-6 list) |
| E. `execution_set.set_id()` hashes `config_hostname` (`execution_set.py:283-293`), so changing the config addresses changes the set_id of every later run | **NEW** |
| F. Step 1 `n_parallel>1` partitions name config addresses (`window_optimizer_integration_final.py:2898-2901`) but `coordinator.py:329-331` filters the allowlist **after** `:313` re-points hostnames to the profile endpoint; under a frozen proxmox set P1 would match no node (`ValueError`, `:335`). Read, not run | **NEW** (n_parallel>1 itself is ALREADY RECORDED as not binding, `TODO_CONSOLIDATED.md:377`) |
| G. ROCm prelude name tuples (`rig-6600*`) | **ALREADY RECORDED** (Ch2 F-5, Ch4 B1, TODO:268) |
| H. PWC worker `.127` fallback (`persistent/pwc_worker_service.py:816`) | **ALREADY RECORDED** (HELD hunk, owner decision) |
| I. The bare-metal installs were wiped 2026-11-28 | **NEW to the repository**: S8 found no record in `docs/`, `CLAUDE.md` or `AGENTS.md`. The owner ruling file calls it "project record"; that record is outside the repo |
| J. Lifting the "must not be corrected" rule; the rule statements listed in section 7 | **CHANGES A RULING**: CLAUDE.md §3 and the resolved-set brief §1/§5 (Beta ruling 3). The owner lifted it (ruling file above); every listed text changes only with the owner's yes, per that ruling |
| K. The runbook ping check "`.120/.154/.162` UP = rig is in Ubuntu: STOP" (`RUNBOOK_STEP0_6_TEST_RUN_20261201.md:133`; `RUNBOOK_RUN_I_20261123.md:251`) | **NEW**: with the bare-metal installs gone the check no longer tells boot state; if DHCP hands one of those addresses to another device, it gives a false STOP |

### 4. What was not searched

- The hosts themselves: the rigs' CT100s and Proxmox hosts (no ssh, by rule), VM101 outside the repo tree
  (`~/.ssh/config`, crontabs, systemd units, `/etc/hosts`), Zeus `.127`. Sibling task s39b maps hosts.
- ser8 archives, the private repository's history (`git log -S` was not run over history), GitHub.
- Project files that are not in the repository (Claude project documents, the session handoffs held there).
- `~/.claude/skills/` was grepped **only** for the rule text (S7), not for addresses.
- Binary files (`grep -I` skips them): `.npz`, `.npy`, `.db`, `.pkl`, sqlite ledgers, tarballs (`agents_*.tar.gz`).
  One `.docx` matched as text (`COMPLETE_OPERATING_GUIDE.docx`) and is listed.
- Other worktrees under `/mnt/scratch/tfm_worktrees/` and `~/tfm_worktrees/`; `~/skipsw_run_*`; `/dev/shm/prng`; `~/miner_staging`.

---

## 1. Counts

| Set | Files | Matching lines | CSV rows |
|---|---|---|---|
| Tracked, address | 254 | 1,426 | itemised per line, except docs/ prose (count row) |
| Ignored, address | 663 | 179,116 | runtime logs and result records: **one row per file** (count + first line); every other ignored file per line |
| Old names in code/config (S3) | ~170 code/config files + ~29,500 result JSONs | — | per line in code; `results/` collapsed to one row per directory |

Per-line text for any collapsed row: `/bin/grep -nE '192\.168\.3\.(120|154|162|127)([^0-9]|$)' <file>` (address) or the S3 pattern (names).

CSV rows by class: CONFIG 12, LIVE-PIPELINE 45, LIVE-TOOL 57, TEST 30, DOC-OPERATING 439, DOC-PROSE 99 (count rows),
DEAD 1,291.

## 2. CONFIG: files that hold the old addresses, and who reads them

### 2.1 `distributed_config.json:13`, `:24`, `:35` — `"hostname": "192.168.3.120" / ".154" / ".162"`

Readers (file:line read this session):

| Reader | How | Through the resolved set? |
|---|---|---|
| `execution_set.py:571-574` `_load_config_nodes` + `_cross_check` `:496-529` | keys `config_hostname` against the config; requires baremetal endpoint == config hostname (`:516-522`) | it **is** the set |
| `execution_set.py:283-293` `content()` → `set_id()` `:296-298` | `config_hostname` is part of every set_id | — |
| `coordinator.py:313` | `_execution_set_nodes` → `execution_set.filter_config_nodes` (`:899-935`) re-points hostname to the profile endpoint | yes |
| `persistent_worker_coordinator.py:994` | same helper (`:106-111`) | yes |
| `preflight_check.py:317` | same helper (`:179-184`) | yes |
| `scripts_coordinator.py:430-448` `load_config` | Steps 2 and 3 node list, used verbatim | **no** (O-6) |
| `run_step3_full_scoring.sh:140-146` (REMOTE_NODES), `:354`, `:402-410` (item 4b dispatch config), `:425` | Step 3 | **no** (O-6) |
| `ramdisk_preload.sh:26-35` | sourced by `run_scorer_meta_optimizer.sh:90` and `run_step3_full_scoring.sh:99` | **no** (O-6) |
| `ramdisk_config.py:80`, `clear_ramdisk.sh:34` | ramdisk helpers | no |
| `gpu_cleanup.py:112-130` `cleanup_all_nodes` | called by WATCHER `agents/watcher_agent.py:2046` | no (warnings only, per its docstring `:20-22`) |
| `zmq_sqlite_coordinator.py:429-432` `_load_nodes` | Step 1 `--use-zmq-sqlite` path (`window_optimizer_integration_final.py:2341`) | no |
| `gate12_launch.sh:273` | `dc[n["config_hostname"]]["gpu_count"]` | keyed on config_hostname |
| `scripts/launch_fleet_manual.sh:258-262` | `by_host.get(node["config_hostname"])`, exits if missing | keyed on config_hostname |
| `scripts/cluster_boot_notify.sh:41-45` | `cfg.get(n.get("config_hostname"))` | keyed on config_hostname |
| `scripts/env_freeze_gate.py:150-160` | `by_host.get(node.config_hostname)`, KeyError if missing | keyed on config_hostname |
| `modules/system_monitor.py:140` | reads hostnames for display | no (old UI) |

**Must change together with it:** `rig_profiles_config.json` `config_hostname` and `endpoints.baremetal` for the three
rigs (same commit, or `_cross_check` refuses); `scripts_coordinator.py:79` `ROCM_HOSTNAMES` (or replace that test, see
group 1); the tests that assert the old list (section 4); `s172_prelaunch_check.py:46`; the n_parallel partitions
(`window_optimizer_integration_final.py:2899-2900`) and their two tests.

**What breaks if it alone changes** (read from code, not run):
1. `resolve_execution_set` raises `FLEET DEFINITION INCOHERENT` (`execution_set.py:574-582`), because
   `config_hostname '192.168.3.120' is not a node` (`:511-515`). Everything that freezes a set refuses: WATCHER Step 1
   (miner and PWC), the CLI, Gate-12 gates (`scripts/gate12_*_gate.py`, `scripts/env_freeze_gate.py:150`).
2. `gate12_launch.sh:273` and `scripts/launch_fleet_manual.sh:260-262` fail (KeyError / `sys.exit`).
3. Steps 2-3: `NodeConfig.is_rocm` (`scripts_coordinator.py:217-218`) turns False for the rigs, so `_build_command`
   (`:968-975`) stops prefixing `ROCM_ENV_VARS` (`:67-74`: `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `HSA_ENABLE_SDMA=0`,
   ROCm paths). Note: the HIP cache clear and ROCm warmup test `python_env` instead (`:266`, `:318`) and are unaffected.
   Whether dropping those variables matters on the current rigs is not measured here; Chapter 9 records that no override
   is required for the current rigs and RANGE-MINER sets none (`REGISTER_GPU_FAULT_PRIOR_WORK.md:2368`, E31). It is a
   GPU-environment change either way and must be decided, not happen as a side effect.
4. Every later run gets a new `set_id` (item E); comparing provenance with earlier runs by set_id stops matching.

### 2.2 `rig_profiles_config.json:29`, `:34`, `:41`, `:46`, `:52`, `:57`

`config_hostname` and `endpoints.baremetal` for the three rigs. Readers: `execution_set.py:85` (`load_profile_map`),
`gate12_launch.sh:273`, `scripts/launch_fleet_manual.sh:258`, `scripts/cluster_boot_notify.sh:41`,
`scripts/rig_gpu_recorder.py:73`, and every gate through `resolve_execution_set`.
Changes with: `distributed_config.json` (same commit); `execution_set.py:516-522` (the rule "baremetal endpoint ==
config hostname" and its message, which cites CLAUDE.md §3); `tests/test_s172_resolved_execution_set.py:257`, `:362-411`
(they require a `baremetal` profile whose endpoints differ from `proxmox`). Alone: the cross-check refuses (as above).
The `_default_profile_note` (`:9`) states the old rule.

### 2.3 `ml_coordinator_config.json:13`, `:23`, `:33`

A second copy of the node list. Readers: `agents/step_runner/step_executor.py:346` (default `coordinator_config`) and
`run_anti_overfit_optimizer.sh:95`, `:115`. `agents/step_runner` is not reached from WATCHER's `STEP_SCRIPTS`
(`agents/watcher_agent.py:414-422`); S11 found it referenced only by its own `__init__` and test. Changes alone safely
(only those two readers move); O-6 names it.

## 3. LIVE-PIPELINE hits (with call path)

| Hit | Call path | Change with | Alone |
|---|---|---|---|
| `scripts_coordinator.py:79` `ROCM_HOSTNAMES = ['192.168.3.120', '192.168.3.154', '192.168.3.162', 'rig-6600', 'rig-6600b', 'rig-6600c']` | Step 2: `agents/watcher_agent.py:417` → `run_scorer_meta_optimizer.sh:201` → `scripts_coordinator.py` `load_config` `:430-448` → `is_rocm` `:217-218` → `_build_command` `:968`. Step 3: `watcher_agent.py:418` → `run_step3_full_scoring.sh:423/:425` → same | `distributed_config.json` | if the list changes and the config does not, nothing changes (the config still says `.120`); if the config changes and the list does not, see 2.1 point 3 |
| `run_scorer_meta_optimizer.sh:192` `for node in 192.168.3.120 192.168.3.154 192.168.3.162; do scp ...` | Step 2, before dispatch; failures echoed and ignored (`:194-195`) | the node list `scripts_coordinator.py` dispatches to (config or set) | code reaches the CT100s while jobs still go to the config hosts |
| `window_optimizer_integration_final.py:2895-2896` (comment), `:2899-2900` `_PARALLEL_PARTITIONS` | Step 1, used only when `n_parallel > 1` (`:2931`); manifest default `n_parallel: 1` (`agent_manifests/window_optimizer.json:265`) | `harness_nparallel/test_partition_structure.py:40-41`, `:97-99` (asserts the literal source text); `tests/dry_run_s115.py:219-254`, `:285-286`, `:476-477` | item F above: the allowlist already does not match under a frozen proxmox set |
| `window_optimizer_integration_final.py:3308` `_all_rig_ips` (ssh `pkill` before fork) | same `n_parallel > 1` block | the partition list | kill goes to unreachable hosts; non-fatal (`:3318-3319`) |
| `persistent/pwc_worker_service.py:816` `host = os.environ.get("PWC_HOST", "192.168.3.127")` | PWC TCP rig worker `__main__`; PWC exports `PWC_HOST` (`persistent_worker_coordinator.py:1510-1516`), so the fallback is reached only without that env | the HELD hunk and `tests/test_pwc_backup_step1.py:766-768`, `:832` | ALREADY RECORDED; owner decision pending |
| `persistent_worker_coordinator.py:523`, `:541`, `:1322`, `:1514`, `:2355` | comments and one error message | — | text only |
| `zmq_sqlite_coordinator.py:422` `s.connect(("192.168.3.120", 80))` in `_get_zeus_ip` (`:419-427`) | Step 1 `--use-zmq-sqlite` (`window_optimizer_integration_final.py:2341`) → `__init__` `:392` | — | a UDP connect sends no packet; any routable LAN address gives the same local address; falls back to `"localhost"` on error |
| `zmq_sqlite_worker.py:12`, `:47` | help text | — | text only |
| `gpu_cleanup.py:28`, `:32`, `:262` | docstring examples; live call is WATCHER `:2046` → `cleanup_all_nodes` (reads the config) | — | text only |
| `coordinator.py:218`, `:230` | dashboard URL printed as `http://192.168.3.127:5000` | `web_dashboard.py:2247` | wrong URL printed |
| ROCm prelude name tuples: `sieve_gpu_worker.py:28`, `sieve_filter.py:27`, `reverse_sieve_filter.py:55`, `distributed_worker.py:18`, `:100`, `:130`, `:354`, `survivor_scorer.py:22`, `:147`, `scorer_trial_worker.py:100`, `full_scoring_worker.py:90`, `:99`, `reinforcement_engine.py:49`, `anti_overfit_trial_worker.py:53`, `aggregate_reinforcement_shards.py:20`, `enhanced_gpu_model_id.py:5`, `sieve_filter_INTEGRATED.py:38`, `reverse_sieve_filter_INTEGRATED.py:16` | rig workers for Steps 1-3 and 5; `socket.gethostname()` on a CT100 is `rrig6600*` (`rig_profiles_config.json` `worker_hostname`), so the guard never fires | `scripts/pwc_sieve_filter_import_proof.py:26`, `:181` | ALREADY RECORDED (F-5). Renaming the tuple **alone starts** exporting `HSA_OVERRIDE_GFX_VERSION=10.3.0` / `HSA_ENABLE_SDMA=0` on rigs where none is set today: a GPU-env change, not a rename |
| `integration/metadata_writer.py:352`, `agents/agent_core.py:416` `"nodes": ["zeus", "rig-6600", ...]` | static label written into result / agent metadata; not a dial target. Reach beyond grep importers UNVERIFIED | — | label only |

## 4. TEST hits (does it assert the old address?)

| Test | Asserts the old address? |
|---|---|
| `tests/test_s172_resolved_execution_set.py:822-825` | **yes**: config hostnames == `["localhost", ".120", ".154", ".162"]`, message "they are deliberate" |
| `tests/test_s172_resolved_execution_set.py:405` | **yes**: `.120` in the baremetal view, `.122` in the proxmox view |
| `tests/test_s172_resolved_execution_set.py:305`, `:714` | `.120` **not** in the proxmox endpoints: stays true after a change |
| `tests/test_s172_admission_binding.py:586-589` | **yes**: config hostnames == old list |
| `tests/test_gate12_gpu_gate.py:437` | **yes**: `declared.get("192.168.3.120") == 8` |
| `tests/test_pwc_backup_step1.py:474` | `.127` **absent** from launch scripts: stays true |
| `tests/test_pwc_backup_step1.py:766-768`, `:832` | mutant text must match `pwc_worker_service.py:816`; HELD |
| `harness_nparallel/test_partition_structure.py:40-41`, `:97-99`, `:255-261` | **yes**: the literal partition strings in the source |
| `tests/dry_run_s115.py:112-136`, `:219-254`, `:285-286`, `:476-477`, `:614` | **yes**: partitions and allowlists with old addresses / names |
| `test_persistent_worker_harness.py:94-110` (repo root) | fixture config with old hostnames; whether it asserts them is UNVERIFIED; not in a suite list found |

`tests/test_s172_resolved_execution_set.py` and `tests/test_s172_admission_binding.py` are certified suites; editing their
assertions is a certified-test change and goes with the owner's yes (and Beta, as coordinator-adjacent).

## 5. LIVE-TOOL hits

Standalone tools with a fixed old list (each changes alone; only that tool is affected): `verify_cluster.sh:14-16`, `:22`;
`gpu_health_check.sh` (used by the `benchmark_*.sh` scripts); `monitor_all.sh`; `s170_cluster_health.sh`; `fix_gpu_rigs.sh`;
`deploy_to_rigs.sh` (`:9`, `:35-37` by name; `apply_s161_dashboard_hostname_v2.py:7` records that Zeus cannot resolve
`rig-6600`); `deploy_to_remotes.sh`; `debug_gpu_failures.sh`; `scripts/check_telegram_rrig6600b.sh`;
`scripts/diagnose_conf_rrig6600b.sh`; `gpu_monitor.py:169-170` (imported by `web_dashboard.py`); `web_dashboard.py:903-917`,
`:2247`; `scripts/pwc_sieve_filter_import_proof.py:26`, `:181`; `s172_prelaunch_check.py:46` (its "4 expected nodes"
check fails once the config changes). Lines are in the CSV.

## 6. DOC-OPERATING (listed separately, as asked)

| Document | Lines | Note |
|---|---|---|
| `CLAUDE.md` | `:172-175` (topology table), rule text `:184-189` | the rule being lifted; table still calls bare Ubuntu the default boot target |
| `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md` | `:25`, `:133` (+ `:129` text) | the current 0-6 runbook; `:133` ping check, item K |
| `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md` | `:251` | same ping check |
| `docs/CLAUDE_CODE_INSTRUCTIONS_TOPOLOGY_DOC_CORRECTION_v2.md` | `:26-29`, `:100` | topology table copy |
| `docs/REMOTE_NODE_SETUP_CHECKLIST.md` | `:103`, `:203`, `:233` | stale per `PROJECT_FILE_CATALOG.md` §6.4 |
| `docs/CLAUDE_CODE_INSTRUCTIONS_PWC_BACKUP_STEP1_20261114.md` | `:77` | describes removing `.127` |
| `docs/drafts/pwc_backup_stage1_v1/README.md` | `:63`, `:276` | the HELD `.127` hunk |
| `README.md` (root, 3 lines, in CSV); `docs/README.md:135` | | |
| `Cluster_operating_manual.txt` (41), `docs/Cluster_operating_manual.txt` (35), `instructions.txt` (80), `docs/instructions.txt` (74), `instructions.txt.before_results_section` (71), `instructions_10-16.txt` (44), `instruction_rocm.txt` (7), `COMPLETE_OPERATING_GUIDE.docx` (3), `docs/COMPLETE_OPERATING_GUIDE_v1_1.md`, `_v2_0.md`, `docs/complete_workflow_guide_v2_PULL_UPDATED.md` (55), `docs/complete_workflow_guide_update_v2_1.md`, `docs/INSTRUCTIONS_NPZ_ADDITION.md` | per line in CSV | old operating manuals of the bare-metal cluster |

`AGENTS.md`: no hit. No `docs/RUN4_LAUNCH_CHECKLIST.md`, `docs/RUNBOOK_NETCONSOLE_REARM.md` or other runbook in `git ls-files` beyond the above carries an old address (S1).

## 7. DEAD (why)

1,291 rows. Reasons, as recorded per row in the CSV:
- **Runtime records** (ignored): `logs/` (481 files, 176,789 lines), `data/run*/console.log`, `dataset_provenance/*.json`
  (98), `full_scoring_results/*/scripts_run_manifest.json`, `benchmark_logs/`, root `*.log`, `.recovery/*.progress`,
  `results/**` (~29,500 JSONs carry an old worker hostname; one row per directory). History written by earlier runs;
  not read back as a host list. These must **not** be edited.
- **Backups**: `*.bak`, `*_bak*`, `backups/`, `distributed_config.json.bak`, `.s172_bak_20260430_203958`,
  `.s172_threshold_fix_bak`, `distributed_config_1rig.json`, `persistent_worker_coordinator.py.s17x_bak`, etc.
- **One-off patches / doc updaters / benchmarks** (`apply_*`, `patch_*`, `update_*`, `fix_*`, `benchmark_*`): name
  prefix and no caller (S11).
- **Superseded code**: `steps/step2_execution_manager.py` (no importer; last change `90b6789`, two rigs only; replaced by
  `run_scorer_meta_optimizer.sh` + `scripts_coordinator.py`); `chunk_size_config.py` (no importer); `launch_s174*.py/.sh`,
  `manual_bundle_s174_baseline.sh` (S174 experiment, 2026-05); `s172_restore_config_baseline.py` (one-off, 2026-04-30);
  2025 UI layer (`unified_system_working.py`, `system_core.py`, `modules/visualization_manager.py`, `gpu_data_collector.py`);
  `coordinator_adapter.py:342-348` (demo data); root ad-hoc `test_*.py`; root copies `full_scoring.json`,
  `reinforcement.json` (live manifests in `agent_manifests/` carry no `preferred_nodes`, and no `.py` reads it).
- **Session records** at the root: `CHANGELOG_S163.md`, `SESSION_CHANGELOG_*.md`, `S148/S162_CHAT_PROMPT.md`,
  `S170_RESULTS_TABLE.md`.

## 8. Proposed order of change (small safe groups)

Nothing here is changed by this task. Each group lands only with the owner's yes; groups 1-3 touch coordinator or worker
code and are Beta before-commit classes (CLAUDE.md "Beta reviews").

1. **Decouple Steps 2-3 from the literal addresses (O-6; the owner's "faults first").** Make `scripts_coordinator.py`,
   `run_scorer_meta_optimizer.sh:192`, `run_step3_full_scoring.sh:140-146`/`:402-410` and `ramdisk_preload.sh:26-35`
   take their node list from the resolved execution set (the same `filter_config_nodes` seam Step 1 uses,
   `execution_set.py:899-935`), with no set frozen meaning today's behaviour. Replace the `ROCM_HOSTNAMES` address test
   (`scripts_coordinator.py:79`, `:217`) by the rule the same file already uses for cache clear and warmup
   (`'rocm' in python_env`, `:266`, `:318`) or by `gpu_type` as `coordinator.py:377-382` does, so `is_rocm` stops
   depending on any address. `distributed_config.json` is **not** touched in this group, and the ROCm env the rigs get
   is unchanged. Tests: a Step 2/3 dry run under `--rig-profile proxmox` showing CT100 endpoints, and one with no set
   showing today's list.
2. **The fleet definition, as one atomic change.** `distributed_config.json` hostnames + `rig_profiles_config.json`
   (`config_hostname`, `endpoints.baremetal`) + `execution_set.py:516-522` (rule and message) + the asserting tests
   (`test_s172_resolved_execution_set.py:405`, `:822-825`, `:257`, `:362-411`; `test_s172_admission_binding.py:586-589`;
   `test_gate12_gpu_gate.py:437`) + `s172_prelaunch_check.py:46` + `ml_coordinator_config.json`. Owner question first:
   keep a `baremetal` profile (for a future reinstall) or retire it; the tests at `:257`, `:362-411` assume two distinct
   profiles. Record in the commit that every later `set_id` differs (item E). Only after group 1, so no reader still
   compares hostnames to the old literal.
3. **Step 1 `n_parallel>1`** (not binding today): derive `_PARALLEL_PARTITIONS` and `_all_rig_ips`
   (`window_optimizer_integration_final.py:2898-2901`, `:3308`) from the resolved set, and fix the allowlist-after-rewrite
   order (item F); with `harness_nparallel/test_partition_structure.py` and `tests/dry_run_s115.py`. Can wait for NP2.
4. **PWC worker `.127` fallback**: the owner's pending decision on the HELD hunk; with `tests/test_pwc_backup_step1.py:766-768`, `:832`.
5. **ROCm prelude names**: not an address cleanup. ALREADY RECORDED (F-5; TODO:268 says key from a profile property, do
   not rename hosts). Changing it changes the rigs' GPU env. Separate item, owner + Beta.
6. **Live tools and cosmetic prints**: `verify_cluster.sh`, `gpu_monitor.py`, `web_dashboard.py`, `deploy_to_rigs.sh`,
   `debug_gpu_failures.sh`, the `rrig6600b` scripts, `coordinator.py:218,:230`, `web_dashboard.py:2247`: read the list
   from `rig_profiles_config.json`, or the owner retires the tool. Independent of each other.
7. **Operating documents and rule texts** (section 9), with group 2 or after it; CLAUDE.md and its pasted copy together
   (CLAUDE.md header). Runbook ping checks (item K) rewritten to test the CT100 / Proxmox addresses only.
8. **DEAD**: leave as history. Logs, results, provenance and backups are records and are not edited.

## 9. Rules and documents that state the old rule (S7)

Code and config: `CLAUDE.md:184-189` (§3); `rig_profiles_config.json:9`; `execution_set.py:60`, `:519-522`;
`coordinator.py:310-312`; `tests/test_s172_admission_binding.py:507`, `:589`; `tests/test_s172_resolved_execution_set.py:825`;
`tests/test_s172_phase4_coordinator.py:2257`.

Documents: `docs/TFM_PROJECT_FACTS_SKILL.md:468`, `:2975-2976` (the fact file; the installed skill
`~/.claude/skills/tfm-project-facts/SKILL.md:468`, `:2975-2976` and its `synced/` copy carry the same text, outside the repo);
`docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md:59-62` (§1) and `:111` (§5 "Do not modify ... addresses");
`docs/PROJECT_FILE_CATALOG.md:996-1001` (§6.4); `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:953`, `:1635`;
`docs/CHAPTER_9_AUDIT.md:42`; `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1436`; `docs/CHAPTER_3_ALIGNMENT_AUDIT.md:370`;
`docs/FLEET_STATE_REQUIREMENTS_v1.md:443`; `docs/S172_PHASE_7_PREREQ_REPORT.md:70`;
`docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_0_ROCM_PARITY.md:48`; `docs/CLAUDE_CODE_INSTRUCTIONS_TRSE_STEP0_AUDIT.md:111`;
`docs/CLAUDE_CODE_INSTRUCTIONS_CHAPTER_1_AUDIT.md:78`; `docs/CLAUDE_CODE_INSTRUCTIONS_CHAPTER_1_P0_CORRECTION.md:180`;
`docs/CLAUDE_CODE_INSTRUCTIONS_CHAPTER_1_P1_P2_CORRECTION.md:121`; `docs/CLAUDE_CODE_INSTRUCTIONS_CHAPTER_2_SOURCE_GATHERING.md:102`;
`docs/TEAM_ALPHA_FLEET_STATE_SUBMISSION.md:142`; `docs/SESSION_CHANGELOG_20260801_RESOLVED_EXECUTION_SET.md:55`;
`docs/SESSION_CHANGELOG_20260801_ADMISSION_BINDING.md:198`; `docs/drafts/PLAN_STEP2_REPAIR_20261122.md:53`, `:208`.
Beta ruling 3 ("both topologies retained") is cited by the resolved-set brief `:59`; the ruling text in
`docs/exchange/from_beta/` was not opened. S7 hits that are not the rule (`TEAM_ALPHA_PHASE_6_P0_SUBMISSION.md:27`,
`SESSION_CHANGELOG_20260802_CHAPTER_1_AND_2_CLOSURE.md:179`) are excluded.

## 10. Limits

- Reachability is from grep of callers and imports plus the call sites read above. Dynamic calls (strings built at run
  time, `subprocess` of a computed name) may be missed; a file marked DEAD on "no caller found" is a reading, not proof.
- Item F (n_parallel allowlist) and the Step 2-3 "falls back to VM101" behaviour were not executed.
- No host state was checked (no ssh, no ping).
