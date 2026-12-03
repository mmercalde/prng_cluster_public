# ATTACK: s42a Step 2-3 automatic addresses (O-6 default follow, WATCHER hand-down, W5b refusal), s43x, 2026-12-02

Agent s43x (attack; did not write the build). Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-075805-s43x_step23autoattack`,
HEAD `75dc413`. Nothing committed or pushed. No pipeline, GPU, rig job, ssh to a rig, relay. CPU only (`CUDA_VISIBLE_DEVICES=""`);
every subprocess in the reproducer ran under `unshare -r -n` (no network) with fake `ssh`/`scp` that log argv.

Owner ruling for this work (main tree, read only, read this session):
`logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first." Also read:
`OWNER_RULING_o6_automatic_20261201.txt` (owner verbatim: "yes "WATCHER hands its own rig addresses down to Steps 2 and 3, so they
always match.""; the lead's Effect line under it: "WATCHER passes its frozen set profile to Steps 2-3").

These are plumbing faults: which addresses Steps 2-3 reach, and which tree localhost jobs read. Nothing here says anything about
TFM's hit rate.

## Prior record

**1. Searches run** (this session, from the worktree root). Scope variable
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`, command `/bin/grep -rl -i -- PATTERN $SC`:

| Pattern | Files hit |
|---|---|
| `O-6` | CHAPTER_4_AUDIT, CHAPTER_4_FULL_SCORING, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE, TODO_CONSOLIDATED |
| `TFM_RIG_PROFILE` | none |
| `step23_endpoints` | none |
| `s42a\|s42t\|s43x` | none |
| `allow-unmapped\|allow-configured-tree` | none |
| `hand.down\|hands down\|hand-down` | none |
| `_RAMDISK_NODES_CACHED\|_RAMDISK_CLUSTER_NODES` | none |
| `set_id` | BACKLOG (`:345`, the Phase-7 miner set; another subject), `exchange/to_beta/X-MINER-SKIP-SWITCH_R3_ALPHA_REPLY.md:35` (checkpoint digest; another subject) |
| `W5b` | none |

Also read outside that scope: the s42a `READY_STEP23_AUTO_20261202.md` (whole), the s37x `ATTACK_STEP23_FAULTS_20261201.md`
(its findings table and section headings, so as not to repeat them), the s42t `tests/test_step23_auto_proof.py` (whole), and the
three owner ruling files in the main tree's `logs/e2e_session/` whose names carry `step23` or `o6`.

**2. Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60`: Step 0-6 test-pass blockers (1) B16 and (2) O-6.
- `docs/CHAPTER_9_AUDIT.md:162` (O-6), `docs/CHAPTER_4_AUDIT.md:64` (O-6 for Step 3), per the s42a READY's prior record (hit
  lists re-run above; those lines not re-read this session).
- s37x `ATTACK_STEP23_FAULTS_20261201.md` §0: W3 (dry-run / directory creation mechanism live), W4 (no cross-process pin), N1
  (exported ramdisk node cache is an array; a child gets `_RAMDISK_NODES_CACHED=1` and no nodes).
- s42a `READY_STEP23_AUTO_20261202.md` §5 and Questions 1-3 (W5b refusal is an Alpha call; opt-out name; `config` under WATCHER).

**3. Labels:**

| Item in this report | Label |
|---|---|
| H1 hand-down carries the profile NAME; the child re-resolves the set from files (endpoint edit after the freeze) | NEW (measurement). The owner's words say "addresses"; the Effect line says "profile"; which one is meant is the owner's |
| W5b-1 relative `../`, `--opt=/abs` and absolute `script` forms are neither refused nor mapped | NEW |
| R1 a resolver that raises something other than `ImportError`/`ExecutionSetError`: CLI rc 1 + traceback, not ERROR rc 2 | NEW |
| M1 coordinator reads the map next to `execution_set.py`, the helper reads it in the cwd | NEW |
| C1 ramdisk node cache is profile-blind | the array-export half is ALREADY RECORDED (s37x N1); the profile-blind string case is NEW |
| F1 override flag name differs from the s42t spec | NEW (naming only) |
| Coordinator `--dry-run` still makes remote `mkdir -p` calls (seen in the fake ssh log) | ALREADY RECORDED (s37x W3). Status, not a finding |
| Anything that changes a ruling | None |

**4. Not searched:** the host beyond the three ruling files and read-only `ls -la` of the main tree's `optuna_studies/` and
`full_scoring_results/`; rigs and Proxmox hosts; ser8 archives; the private repository; project files not in the repository
(session handoffs); `docs/drafts/` beyond the files named.

## 0. Result

**No BREAK found.** In every case tried, no remote address outside the resolved profile was reached before a stop, and no run
went on silently against the wrong tree on a path a committed producer writes. Six WEAK/NOTE items, each with a trigger that no
committed script produces today.

| # | Label | Where (read this session) | What | Evidence (`docs/drafts/step06_v1/evidence_s43x/`) |
|---|---|---|---|---|
| H1 | **WEAK** | `agents/watcher_agent.py:3125`; `step23_endpoints.py:113-122` | WATCHER hands down `proxmox`, not its frozen set. A rig's proxmox endpoint edited after the freeze: with no `dataset_provisioning.json` the child resolves `.123` (frozen set: `.122`), rc 0; with a copy of the live manifest the child stops, rc 2 | `results/handdown.json`, `results/handdown_with_provisioning.json` |
| W5b-1 | **WEAK** | `scripts_coordinator.py:599`, `:551-571` | `../cfgtree/...`, `--seeds-file=/cfg/...` and an absolute `script` read the configured tree; not refused, not mapped. No producer writes these forms | `results/w5b.json` |
| R1 | **WEAK** | `step23_endpoints.py:105-126`, `:204`; `scripts_coordinator.py:1419-1426` | resolver raises `SyntaxError`/`KeyError`: helper CLI rc 1 + traceback, coordinator rc 1 + traceback (no `ERROR:` line, not rc 2). Still stops; no address reached; the shell pin blocks turn it into rc 2 + ERROR | `results/broken.json` (`resolver_syntax`, `resolver_raises`) |
| M1 | **WEAK** | `scripts_coordinator.py:1421-1423` (no `repo_root`), `execution_set.py:117-118`, `:560`; `step23_endpoints.py:201` (`repo_root=os.getcwd()`) | coordinator started by absolute path from another directory: coordinator resolves the code tree's map (`proxmox`), helper resolves the cwd map (`baremetal`); cwd map missing: helper rc 2, coordinator rc 0 | `results/mapsrc.json` |
| C1 | **WEAK** | `ramdisk_preload.sh:26`, `:52` | a launching environment holding `_RAMDISK_NODES_CACHED=1` and a string node list: pinned `proxmox`, preload's ssh goes to `.120/.154/.162`. A bash parent cannot export the array, so the realistic case is s37x N1 (empty list), still present | `results/cache.json` |
| F1 | NOTE | `scripts_coordinator.py` CLI flag | build: `--allow-unmapped-local-paths`; s42t spec: `--allow-configured-tree-paths` | proof file line 49 adjusted |

The s42t proof file against this build: **21 passed, 0 failed** (§2).

## 1. Attack by attack

### 1.1 Default follow with no variable, and the opt-out value (`results/tokens.json`)

Helper `remote-hosts`, the real Step 3 pin block (cut from `run_step3_full_scoring.sh` between its `BEGIN pin`/`END pin` markers)
followed by `source ./ramdisk_preload.sh`, and `scripts_coordinator.py --dry-run` on the committed `distributed_config.json` and
`rig_profiles_config.json`:

| `TFM_RIG_PROFILE` | helper | pin exports | preload list | coordinator ssh (fake log) |
|---|---|---|---|---|
| unset / `""` / `default` | `.122 .156 .164` | `proxmox` | `localhost .122 .156 .164` | `.122 .156 .164` |
| `config` | `.120 .154 .162` | `config` (nothing printed) | `localhost .120 .154 .162` | `.120 .154 .162` |
| `" config"`, `"config "` | `.120 .154 .162` | `config` (one INFO line) | `.120 …` | `.120 …` |
| `CONFIG` | rc 2 (unknown profile) | rc 2 | not reached | rc 2, none |
| `baremetal` | `.120 .154 .162` | `baremetal` | `.120 …` | `.120 …` |

Python strips (`step23_endpoints.py:83-86`, `scripts_coordinator.py:1407`) and the shells compare the raw string
(`run_step3_full_scoring.sh:107`). For a padded `config` the shell calls the helper, the helper answers `config`, and the pin
exports the exact token (`step23_endpoints.py:213`). From that point every consumer sees the same value. **No finding.** (The
coordinator's banner also prints the config addresses as `(config .120)`; the fake ssh log shows only the endpoints.)

### 1.2 Missing or broken map, resolver or helper (`results/broken.json`)

Eight variants × two settings (unset, `config`). Consumers: the helper CLI, both pin blocks, `source ramdisk_preload.sh`, the
coordinator CLI `--dry-run`, and the Step 2 collection freeze block (cut from `run_scorer_meta_optimizer.sh`, the lines from
`if os.environ.get('TFM_RIG_PROFILE'` to `sys.exit(EXIT_COLLECTION_FAILED)`).

- Unset, every variant (`nomap`, `badjson`, `unknown_default`, `map_shape`, `resolver_missing`, `resolver_syntax`, `resolver_raises`,
  `helper_missing`): **fake ssh log empty in all 8**. Pin blocks rc 2 with ERROR; preload rc 1 with `[ERROR]`; collection rc 4
  with ERROR; coordinator rc 2 with an ERROR line, except R1 below.
- `config` with every variant: all consumers rc 0, config addresses `.120/.154/.162`, nothing resolved. The opt-out works with no
  map, as designed. (The `helper_missing` helper row is rc 2 only because the file is gone; nothing calls it under `config`.)

**R1 WEAK.** `resolver_syntax` (a `SyntaxError` in `execution_set.py`) and `resolver_raises` (a `KeyError` from
`resolve_execution_set`): the helper CLI exits **1** with a traceback and no `ERROR:` line, and so does the coordinator CLI
(`['SyntaxError: invalid syntax']`, `["KeyError: 's43x injected'"]`). Cause: `resolve_for_steps23` catches only `ImportError`
(`step23_endpoints.py:107`) and `ExecutionSetError` (`:123`). The CLI catches `Step23EndpointError, OSError, ValueError`
(`:204`), and the coordinator catches `Step23EndpointError` (`scripts_coordinator.py:1424`). The run still stops before any
address, and in the shells the pin block runs first and gives rc 2 with ERROR. The gap is the "ERROR, rc 2" contract the READY
states for every consumer (§1.1); WATCHER treats rc 1 and rc 2 the same (`agents/watcher_agent.py:2683`). Trigger: a broken
resolver file. Suggested: catch `Exception` around the import and the resolve call in `resolve_for_steps23` and re-raise as
`Step23EndpointError`.

### 1.3 WATCHER hand-down when the map changes after the freeze; `default` versus the name (`results/handdown*.json`)

The build's H1 and the s42t S4 tests flip `default_profile` after the freeze, and both are green. This attack edits the
**endpoint** instead. Driver: freeze from the sandbox's committed map (`proxmox`, set `a247b4331814`), call the real
`WatcherAgent._hand_down_rig_profile(env, 3)` (returns `proxmox`; env gets `TFM_RIG_PROFILE=proxmox`, the name, never `default`,
`agents/watcher_agent.py:3125`), then set `rrig6600`'s proxmox endpoint to `192.168.3.123` and start the child helper with that env.

| Sandbox | child rc | child remote hosts | frozen remote hosts |
|---|---|---|---|
| no `dataset_provisioning.json` (a fresh clone: the file is git-ignored, `execution_set.py:386-393`) | 0 | `.123 .156 .164` | `.122 .156 .164` |
| copy of the main tree's `dataset_provisioning.json` (read only at source) | **2** (cross-check: the map disagrees with the manifest) | none | `.122 .156 .164` |

**H1 WEAK.** The child resolves the set again from the files on disk with the handed-down name. A mid-run edit therefore either
stops Steps 2-3 (live box: rc 2, the step fails rather than running on the frozen set), or, where the provisioning manifest is
absent or edited too, sends Steps 2-3 to addresses WATCHER did not freeze, with rc 0. Trigger: a deliberate fleet edit during a
run. The owner's words were "hands its own rig addresses down … so they always match", while the Effect line says "profile".
Under the first reading, the build's hand-down covers the `default_profile` flip but not an endpoint edit. A small closure, offered
but not applied: also hand down `set_id()` and have `step23_endpoints.resolve_for_steps23` refuse when the resolved `set_id`
differs. **Question for the owner** (below).

No frozen set: by reading, `_ensure_execution_set` runs first in every `run_step` (`agents/watcher_agent.py:2112`), before
`_run_step_streaming`, so the "no frozen set" branch is not reached on the WATCHER path. Partial sets: `execution_set_nodes` and
`rig_profile` are declared in no manifest (`/bin/grep -rln` over `agent_manifests/`: no hit), so the frozen set is always the full
map default, and the child's full-set resolve matches it.

### 1.4 Unmapped localhost path refusal (rc 2) and its override, symlinks, relative paths (`results/w5b.json`)

Sandbox: a configured tree `cfgtree/`, a symlink `link -> cfgtree`, and a launch tree `runtree/` holding a localhost-only
`distributed_config.json` whose `script_path` is `cfgtree`. `TFM_RIG_PROFILE=config`, `--dry-run`, with and without
`--allow-unmapped-local-paths`. The mapped values come from the class's own `_map_path_for_node`.

| Job path form | refused (rc) | override rc | what the localhost worker would read |
|---|---|---|---|
| `/cfg/scoring_chunks/c.json` (what the generator writes) | no (0) | 0 | run tree (mapped) |
| `/link/...` (symlink to cfg) | **yes (2)** | 0 | (cfg) |
| `/run/../cfgtree/...` | **yes (2)** | 0 | (cfg) |
| `//cfg/...` | **yes (2)** | 0 | (cfg) |
| `/cfg/./...` | no (0) | 0 | run tree (mapped by prefix) |
| `../cfgtree/...` (relative) | **no (0)** | 0 | **cfg** |
| `--seeds-file=/cfg/...` (one token) | **no (0)** | 0 | **cfg** |
| `script` = `/cfg/full_scoring_worker.py` | **no (0)** | 0 | runs the **cfg** tree's worker code |

**W5b-1 WEAK.** The check skips any value that does not start with `/` (`scripts_coordinator.py:599`), so it misses relative
paths that climb out and `--opt=/abs` tokens. It also never looks at `job.script`, which goes into the payload unmapped
(`:1173-1177`); the worker runs `[sys.executable, '-u', script]` in its cwd (`distributed_worker.py:343`, `:369`). No
committed producer writes these forms: Step 3 jobs use separate absolute tokens and a relative script
(`generate_step3_scoring_jobs.py:245-251`, `:271`); Step 2 uses `"script": "scorer_trial_worker.py"`
(`generate_scorer_jobs.py:124`) and runs under `--preserve-paths`, where the check is off by design. Suggested: also check
`realpath(join(tree, v))` for relative values, the right-hand side of `--x=/...`, and `job.script`.

The override works as documented for every refused form (rc 0, WARNING line).

### 1.5 Do the Step 3 and Step 2 shells pass rc 2 up? (`results/rcpass.json`)

This was measured on the shells' **own dispatch lines**, cut from the script text (not retyped) and run under each script's
error mode:
- Step 3 (`run_step3_full_scoring.sh:467-472` under `set -e`, `:59`), with a W5b-refused job set: **rc 2**, the line after the
  dispatch is not reached, and the coordinator's `ERROR: 1 localhost job(s) still name the configured tree … Refused …` is printed.
- Step 2 (`run_scorer_meta_optimizer.sh:234-237` under `set -euo pipefail` + `set -e`, `:15`, `:143`), with an unresolvable
  profile: **rc 2**, not continued, ERROR line printed.

No `trap` or `set +e` in either script (`grep`, this session). WATCHER marks any non-zero rc as failed
(`agents/watcher_agent.py:2683-2688`). **No finding.** Limit: not run as a whole script; the s42t S3 test runs the whole scripts
for missing map or resolver and they stop non-zero (green, §2).

### 1.6 One profile for every address path in one run (dispatch, ramdisk, push, collect, control)

The s42t S6 test runs whole Step 2 and Step 3 scripts in a namespace and sorts every logged address into
ramdisk / dispatch / push / collect / control. It asserts that none is outside the proxmox set and that each of the four main
paths reaches all of it: **green for both steps** (§2). By reading, every path after the pin re-resolves with the pinned name
(`run_step3_full_scoring.sh:174`, `:439-448`; `run_scorer_meta_optimizer.sh:219`, `:280-286`; `ramdisk_preload.sh:31`).

**C1 WEAK (profile-blind ramdisk cache).** `ramdisk_preload.sh:26` skips resolution whenever `_RAMDISK_NODES_CACHED` is set,
and `:52` uses whatever `_RAMDISK_CLUSTER_NODES` holds. Measured:
- (a) parent shell `TFM_RIG_PROFILE=config; source ramdisk_preload.sh`, then a default-follow child: pinned `proxmox`,
  `CN=` **empty**, no ssh. This is s37x N1 (ALREADY RECORDED, pre-existing): bash cannot export the array, so the ramdisk
  preload is silently skipped for every node.
- (b) a launching environment with the cache as plain strings (`_RAMDISK_NODES_CACHED=1`,
  `_RAMDISK_CLUSTER_NODES="localhost 192.168.3.120 192.168.3.154 192.168.3.162"`), as a Python parent or a hand `export` would
  pass it: pinned `proxmox`, dispatch would use `.122 .156 .164`, but the preload's headroom ssh went to **`.120 .154 .162`**.

No committed producer of (b) was found: only `ramdisk_preload.sh` and `apply_unified_ramdisk_v2.py` (an installer that writes the
same snippet) set these names, and WATCHER does not (`/bin/grep -rn` over `*.py`/`*.sh`, tests and docs excluded). Hence WEAK.
Suggested: key the cache on the pinned profile (store `_RAMDISK_NODES_PROFILE` and re-resolve on mismatch). That would also give
N1 a natural fix.

### 1.7 ROCm environment at translated addresses

s42t S7 (green, both steps) finds every rig job sent to `.122/.156/.164` carrying every `ROCM_ENV_VARS` name. By reading:
`NodeConfig.is_rocm` (`scripts_coordinator.py:241-243`) keys on the endpoint or the config hostname, and `_build_command` adds
`ROCM_ENV_VARS` + `HIP_VISIBLE_DEVICES` when it is true (`:1161-1165`). The HIP clear and warm-up key on `python_env`
(`:291`, `:343`). Step 2 collection's `coordinator.py` `_is_rocm` keys on `gpu_type` (`coordinator.py:377-382`), with no address
involved. **No finding.** NOTE (pre-existing, outside this build): the worker's own HIP injection checks
`socket.gethostname()` against `rig-6600*` names (`distributed_worker.py:353`), while CT100s report `rrig6600*` (CLAUDE.md §3).
The coordinator's env prefix already sets `HIP_VISIBLE_DEVICES`, so by reading it is unaffected. UNVERIFIED on a rig.

### 1.8 Map source differs between consumers (M1, `results/mapsrc.json`)

The coordinator calls `resolve_for_steps23` without `repo_root` (`scripts_coordinator.py:1421-1423`), so the map is read next to
the imported `execution_set.py` (`execution_set.py:117-118`, `:352-353`, `:560`). The helper CLI passes `repo_root=os.getcwd()`
(`step23_endpoints.py:201`). Measured, code tree map `proxmox`, cwd (a launch tree) map `baremetal`, both scripts started by
absolute path from the launch tree:
helper → `.120 .154 .162`; coordinator → set `a247b4331814 profile=proxmox`, ssh to `.122 .156 .164`. With no map in the cwd:
helper rc 2, coordinator rc 0. **WEAK:** the shells call both by relative name from their own directory, so cwd = code tree on
the WATCHER path and in the committed scripts; only a hand run by absolute path splits them. Suggested: pass
`repo_root=os.getcwd()` in the coordinator too (or have both use one rule).

### 1.9 Hand run inside a WATCHER-exported environment

- WATCHER exports nothing into its own environment; `_hand_down_rig_profile` writes only the child `env` copy
  (`agents/watcher_agent.py:3144-3147`). A Step 2/3 child's pin re-exports the same name (`run_step3_full_scoring.sh:115`), so
  grandchildren agree (s42t S4 `*_watcher_env`, green).
- A hand run started from a shell that holds a pinned `TFM_RIG_PROFILE=proxmox` keeps `proxmox` even after the map's default
  flips. That is the documented precedence (variable beats default, `step23_endpoints.py:75-89`). No finding.
- `config` in WATCHER's env is overridden with a WARNING (`agents/watcher_agent.py:3121-3125`), which is the READY's Question 3,
  already put to the owner.
- The ramdisk cache variables in that environment: C1 above.

## 2. s42t proof file against this build

`tests/test_step23_auto_proof.py` copied from `/mnt/scratch/tfm_worktrees/sub/20261202-072123-s42t_step23autoproof/tests/`.
Constants at lines 47-51: `PROFILE_ENV_VAR="TFM_RIG_PROFILE"`, `OPT_OUT_VALUE="config"`, `S5_REFUSE_RC=2` and `ERROR_RE=\bERROR\b`
match the build. **Line 49 differed** (`--allow-configured-tree-paths`) and was changed to `--allow-unmapped-local-paths`;
that is the only edit (`diff` against the source shows one line). Run with `TFM_RIG_PROFILE` unset, torch venv,
`CUDA_VISIBLE_DEVICES=""`, in six parallel `pytest -k` lanes, each with its own `--basetemp` under the git-ignored `logs/s43x/proof/`:

| Test | Result |
|---|---|
| `test_s1_no_variable_reaches_map_default_endpoints[s3_auto_proxmox]` | green |
| `test_s1_no_variable_reaches_map_default_endpoints[s2_auto_proxmox]` | green |
| `test_s1_guard_follows_map_default_baremetal` | green |
| `test_s2_opt_out_value_gives_raw_config_addresses[s3_optout]` | green |
| `test_s2_opt_out_value_gives_raw_config_addresses[s2_optout]` | green |
| `test_s3_missing_map_or_resolver_stops_with_error[s3_nomap]` | green |
| `test_s3_missing_map_or_resolver_stops_with_error[s2_nomap]` | green |
| `test_s3_missing_map_or_resolver_stops_with_error[s3_noresolver]` | green |
| `test_s3_missing_map_or_resolver_stops_with_error[s2_noresolver]` | green |
| `test_s4_watcher_child_env_carries_frozen_profile[proxmox]` | green |
| `test_s4_watcher_child_env_carries_frozen_profile[baremetal]` | green |
| `test_s4_child_with_watcher_env_reaches_frozen_endpoints[s3_watcher_env]` | green |
| `test_s4_child_with_watcher_env_reaches_frozen_endpoints[s2_watcher_env]` | green |
| `test_s5_unmapped_configured_tree_path_refused` | green |
| `test_s5_override_flag_lets_the_run_proceed` | green |
| `test_s5_guard_correct_paths_not_refused` | green |
| `test_s6_every_address_path_uses_one_profile[s3_auto_proxmox]` | green |
| `test_s6_every_address_path_uses_one_profile[s2_auto_proxmox]` | green |
| `test_s7_rig_jobs_at_translated_addresses_carry_rocm_env[s3_auto_proxmox]` | green |
| `test_s7_rig_jobs_at_translated_addresses_carry_rocm_env[s2_auto_proxmox]` | green |
| `test_guard_no_config_written_and_isolation_held` | green |

**21 passed, 0 failed.** Lane logs: `evidence_s43x/results/proof_lane1.log` … `proof_lane6.log`. Each lane builds the module-scoped
`world` fixture once, about 15 s per lane. The copied, one-line-adjusted file is left untracked at `tests/test_step23_auto_proof.py`
in this worktree.

## 3. What I ran, guards, limits

- Start state: `git apply` of `STEP23_AUTO_COMBINED_20261202.patch` succeeded (3 whitespace warnings, as the READY says).
  `WATCHER_HANDDOWN_20261202.patch` then **did not apply** (`patch failed: agents/watcher_agent.py:3096`). `git apply --check -R`
  of it succeeded, so its hunk is already in the combined patch. It was applied once, through the combined patch, as the READY §3
  instructs ("If the combined patch is applied, do not apply this one too").
- Reproducer: `docs/drafts/step06_v1/evidence_s43x/s43x_repro.py`, cases `tokens broken handdown w5b cache mapsrc rcpass`, each
  run once (one lane per case, in parallel). Three harness bugs were fixed and the affected case re-run once: the `handdown`
  driver lacked the repo on `sys.path`; the `cache` case quoted its probe with `json.dumps` instead of `shlex.quote`; and the
  `rcpass` Step 3 cut started at the wrong `if`. The `handdown` case also ran once with `S43X_PROVISIONING` set to the live
  manifest (copied, read only). Results and `SHA256SUMS` are in `evidence_s43x/` (repro sha256 `4023f421a1c19eb3…`).
- Suites: only the copied proof file (§2). The build's own suites were not re-run (not touched).
- Guards: `git status --porcelain` before and after equal; the main tree's `optuna_studies/` and `full_scoring_results/`
  `ls -la` before and after equal (`cmp`); `/dev/shm/prng` absent before and after. Nothing written in `~/distributed_prng_analysis`.
  Sandboxes are under the git-ignored `logs/s43x/`.
- UNVERIFIED (no rigs): any real ssh/scp to `.122/.156/.164`, ROCm jobs on a CT, the real paramiko collection, a real WATCHER
  Step 2/3 run.
- No product code written.

## Questions for the owner

1. **H1.** You said WATCHER "hands its own rig addresses down". The build hands down the profile **name**. Steps 2-3 then
   re-read the map: after a mid-run endpoint edit they stop (live box) or reach the new address (no provisioning manifest).
   Should the hand-down also carry the frozen `set_id`, so that Steps 2-3 refuse a set that differs from WATCHER's?
2. **W5b-1, R1, M1, C1** are small and none has a committed producer. Fix them in this round, or record them and land the build
   as it is?
