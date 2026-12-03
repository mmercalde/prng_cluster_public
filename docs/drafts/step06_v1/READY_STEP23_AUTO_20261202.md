# READY: Step 2-3 address fault (O-6) made automatic, s42a, 2026-12-02

Agent s42a (build), worktree `/mnt/scratch/tfm_worktrees/sub/20261202-072120-s42a_step23auto`, HEAD `75dc413`, start state =
`STEP23_FIXUP_COMBINED_20261201.patch` (s36a build + s38f fix-up) applied. Nothing committed or pushed. No pipeline, GPU, rig
job, ssh or relay. CPU only (`CUDA_VISIBLE_DEVICES=""`).

Owner rulings this work rests on (main tree, read only, read this session):
- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- `logs/e2e_session/OWNER_RULING_o6_automatic_20261201.txt`: "yes "WATCHER hands its own rig addresses down to Steps 2 and 3,
  so they always match.""
- `logs/e2e_session/OWNER_RULING_step23_default_follow_20261202.txt` (07:19): "# 1 yes." to "Row 3: yes to hand runs following
  the map default?" The same file records W5b refusal with an override as an **Alpha call, not an owner ruling**.

These are plumbing faults: which addresses Steps 2-3 reach, and where localhost jobs read and write. Nothing here says
anything about TFM's hit rate.

## Prior record

**1. Searches run** (this session). `/bin/grep -rl -i -- PATTERN` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
docs/exchange`; hit lines then read with `/bin/grep -n`:

| Pattern | Files hit |
|---|---|
| `O-6` | CHAPTER_4_AUDIT, CHAPTER_4_FULL_SCORING, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE, TODO_CONSOLIDATED |
| `TFM_RIG_PROFILE`, `step23_endpoints`, `s42a`, `allow-unmapped`, `hand.down\|hands down\|hand-down` | none |
| `default_profile` | CHAPTER_1_WINDOW_OPTIMIZER, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE |
| `rig_profile` | CHAPTER_1, CHAPTER_4 (+audit), CHAPTER_9 (+audit), CHAPTER_CORRECTIONS_REPORT_20261111, two `from_beta` reviews (RIG-GPU-FAULT R1, MINER-NO-TORCH R1) |
| `ROCM_HOSTNAMES` | CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE (`:1655`) |
| `W5b\|unmapped` | 8 files; the lines read are other subjects (KPI governance, GPU fault "mapped and unmapped" buffers). Not this subject |

Also read outside that scope: the three input reports in `docs/drafts/step06_v1/` (s36a READY, s37x ATTACK, s38f READY
FIXUP), the six owner ruling files listed in the main tree's `logs/e2e_session/` from 2026-12-01/02 whose names touch this
subject, and the s39a address map `/mnt/scratch/tfm_worktrees/sub/20261201-213053-s39a_addrmap_repo/docs/drafts/addr_v1/MAP_OLD_ADDRESSES_REPO_20261201.md`
(§8, label C).

**2. Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60`: Step 0-6 test pass blockers (1) B16 and (2) O-6, "Beta before commit".
- `docs/CHAPTER_9_AUDIT.md:162` and `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1742`: O-6 recorded, "not labelled BROKEN".
- `docs/CHAPTER_4_AUDIT.md:64` (Q6): O-6 confirmed for Step 3; WATCHER freezes a set each `run_step`, nothing on the Step 3
  path reads it.
- s36a `READY_STEP23_FAULTS_20261201.md` §1.3 (the WATCHER diff, not applied, "P5"); s37x `ATTACK_STEP23_FAULTS_20261201.md`
  §1 (A1: opt-in; proof file red without the variable); s38f `READY_STEP23_FIXUP_20261201.md` Questions 1 (A1) and 2 (W5).
- s39a map §8 group 1 and label C: `scripts_coordinator.py:79` `ROCM_HOSTNAMES` holds the old addresses, so a config-only
  address change turns the Step 2-3 ROCm env off.
- Owner rulings above; `OWNER_RULING_remove_baremetal_profile_20261201.txt` and `..._lift_baremetal_address_rule_20261201.txt`
  (later group 2: retire the baremetal profile and the old addresses, after Steps 2-3 read the resolved set).

**3. Labels:**

| Item in this report | Label |
|---|---|
| (1) Default follow: no variable = the map's `default_profile` in all five consumers | ALREADY RECORDED as an open question (s37x A1; s38f Q1); RULED by the owner 2026-12-02 07:19 ("# 1 yes."). The build is NEW |
| Opt-out value `TFM_RIG_PROFILE=config` (config addresses, HEAD behaviour) | NEW (task requirement) |
| Missing map or resolver = ERROR, no fall back | NEW (task requirement); consistent with the resolver's own fail-closed posture (`execution_set.py:356-360`) |
| (2) WATCHER hands the frozen set's profile NAME down to Steps 2-3 | ALREADY RECORDED (s36a §1.3 P5); RULED 2026-12-01 21:21. Applied here, NEW as applied code |
| (3) W5b refuses (rc 2) with `--allow-unmapped-local-paths` | ALREADY RECORDED (s38f Q2); Alpha call recorded in the 2026-12-02 ruling file, **not** an owner ruling. NEW as built |
| ROCm env on translated addresses: works today | ALREADY RECORDED (s36a fixed `is_rocm`; s39a label C, the coupling). Check result NEW (§4) |
| Four suites set the opt-out at module top | NEW |
| Anything that changes a ruling | None. `distributed_config.json`, `rig_profiles_config.json`, `agent_manifests/`, `execution_set.py` not touched. CLAUDE.md §3 not edited (its lifting is ruled but lands later with the owner) |

**4. Not searched:** the host beyond the ruling files named and read-only `ls -la` of the main tree's `optuna_studies/` and
`full_scoring_results/`; rigs and Proxmox hosts; ser8 archives; the private repository; project files not in the repository
(session handoffs); `docs/drafts/` beyond the files named.

## 0. Result

| # | What | Where | Test (`tests/test_step23_runtree_endpoints_build.py`) | Mutant, and why it goes red (message read this session) |
|---|---|---|---|---|
| 1 | Default follow, helper | `step23_endpoints.py:60-67` (`CONFIG_TOKEN`), `:75-89` (`requested_profile`), `:105-112` (resolver missing = error), `:208-214` (`profile` prints `config` for the opt-out) | `test_d1_no_variable_follows_map_default` (`:858`), `test_o6_requested_profile_sources` (`:314`), `test_o6_helper_cli` (`:410`), `test_w4_profile_cli` (`:751`) | `test_d1_mutant_opt_in_turns_red` (`:862`): the s38f opt-in. `'192.168.3.120' != '192.168.3.122'` |
| 1 | Default follow, coordinator | `scripts_coordinator.py:1400-1427` | `test_d1_scripts_coordinator_cli_no_variable[unset,default]` (`:877`): banner `node .122 (config .120)`, fake ssh saw only `.122/.156`; with `config` only `.120/.154` | (covered by D1/D2 mutants; the CLI imports the same helper) |
| 1 | Default follow, shells | `run_step3_full_scoring.sh:98-118` (pin), `:173`, `:439-440`; `run_scorer_meta_optimizer.sh:89-109` (pin), `:218`, `:280-290`; `ramdisk_preload.sh:26-33` | `test_w4_shell_pins_resolved_profile[both]` (`:747`): unset pins the map's name; `config` keeps `config`, prints nothing, needs no helper; `test_o6_ramdisk_preload_node_list` (`:425`) | `test_w4_mutant_no_export_turns_red` (s38f, unchanged) |
| 1 | No map / no resolver = ERROR | as above | `test_d2_missing_map_is_error` (`:923`); `test_d2_every_consumer_stops_without_map_or_resolver[map,resolver]` (`:942`): coordinator CLI rc 2, helper rc 2 + empty stdout, preload non-zero, both pin blocks rc 2, fake ssh never called | `test_d2_mutant_silent_fallback_turns_red` (`:927`): fall back to config. `assert 0 == 2` with `.120/.154` printed |
| 1 | Proof file, no variable | `tests/test_step23_runtree_endpoints_proof.py` (unchanged from s36b) | **19/19 with no variable set** (`env -u TFM_RIG_PROFILE`) | s37x: 5 red at the s38f build without the variable |
| 2 | WATCHER hand-down | `agents/watcher_agent.py:3099-3128` (`_hand_down_rig_profile`), `:3146-3147` (call, Steps 2 and 3, after `env = os.environ.copy()` at `:3144`) | `test_h1_watcher_hands_frozen_profile_to_steps_2_3` (`:1024`): real `_run_step_streaming`; set frozen under `proxmox`, then the map flipped to `baremetal`; Step 2 and Step 3 children print `ENV=proxmox` and resolve `proxmox`; also with `TFM_RIG_PROFILE=config` in WATCHER's env; Step 4 child untouched. `test_h1_no_frozen_set_leaves_env` (`:1028`) | `test_h1_mutants_turn_red[no_hand_down]`: `['ENV=<unset>', 'baremetal']`; `[hand_down_default_token]`: `['ENV=default', 'baremetal']` |
| 3 | W5b refuses | `scripts_coordinator.py:771-790` (raise unless override), `:432`, `:454-455` (constructor), `:1372-1377` (CLI flag), `:1440` | `test_w5_unmapped_localhost_path_refused` (`:565`): `LocalTreeError` naming the path and the flag, no output dir; with the override the s38f WARNING and the run goes on. `test_w5b_cli_refuses_rc2` (`:614`): one `ERROR:` line, rc 2, no `Job Distribution`, no output dir; override rc 0 | `test_w5b_mutant_warn_only_turns_red` (`:576`): `DID NOT RAISE LocalTreeError`. `test_w5_mutant_no_flag_turns_red` (`:569`): same message (check removed) |
| R | ROCm on translated addresses (check) | none needed (§4) | `test_r1_rocm_env_on_translated_addresses` (`:1088`): the committed `distributed_config.json` + `rig_profiles_config.json`, no variable | `test_r1_mutant_rocm_by_endpoint_only_turns_red` (`:1092`): `192.168.3.122 (config 192.168.3.120) lost ROCm detection` |

Build test file: **53 passed** (s36a/s38f 37 tests, 9 of them updated for the ruled behaviour, plus 16 new). Each new mutant was
run once with its `pytest.raises` removed (a scratch copy under the git-ignored `logs/s42a/`, deleted after) and the messages
in the table are what it printed.

## 1. What changed

### 1.1 Default follow (item 1)

Precedence, everywhere: `--rig-profile` > `TFM_RIG_PROFILE` > `default` (the map's `default_profile`, resolved through
`execution_set.resolve_execution_set` with `rig_profile=None`, the call WATCHER makes, `agents/watcher_agent.py:1971-1977`).

**Opt-out: the exact value `config`** (`TFM_RIG_PROFILE=config` or `--rig-profile config`) = no set, the node config's own
addresses, as at `75dc413`. Documented in `step23_endpoints.py:12-28`, `:60-67`, the coordinator's `--rig-profile` help
(`scripts_coordinator.py:1365-1371`) and each shell block's comment. Under the opt-out the coordinator does not import
`step23_endpoints` (s38f W1 kept: `scripts_coordinator.py:1407-1408` test the string), and the shell pin blocks call no Python,
print nothing and leave the value as is, so the existing off-identical gates compare the same bytes as at `75dc413`.

Fail closed: if `rig_profiles_config.json` is missing or invalid (`execution_set.py:356-360` raises), or `execution_set.py`
cannot be imported (`step23_endpoints.py:105-112`), or `step23_endpoints.py` cannot be imported (`scripts_coordinator.py:1408-1416`),
every consumer stops with an `ERROR` line: coordinator rc 2, helper CLI rc 2 with empty stdout, preload returns 1 (callers run
`set -e`), pin blocks `exit 2`, Step 2 collection exits 4 (`EXIT_COLLECTION_FAILED`, `run_scorer_meta_optimizer.sh:280-290`).
Nothing falls back to the config addresses.

The shell gates changed from "variable non-empty" to "variable is not `config`":
`run_step3_full_scoring.sh:107`, `:173`, `:439`; `run_scorer_meta_optimizer.sh:98`, `:218`, `:280`; `ramdisk_preload.sh:26`.
After each entry script's pin block the variable always holds a resolved name or `config`, so later consumers and children
agree.

`ScriptsCoordinator(resolved_set=None)` (the class API) is unchanged: `None` still means config addresses. Default follow is
applied where the profile is chosen (CLI `main()`, shells), so the many tests that build the class directly are unaffected.

### 1.2 WATCHER hand-down (item 2)

Verified this session: `env = os.environ.copy()` was at `agents/watcher_agent.py:3113` at `75dc413` (now `:3144`), inside
`_run_step_streaming`, whose `Popen` (`:3157`) is the only step-child launch in the file (`grep subprocess.Popen`: `:148`
is not a step launch). `_ensure_execution_set` (`:1929-1983`) freezes once per process and every later step returns the same
frozen set.

New method `_hand_down_rig_profile` (`:3099-3128`), called for `step in (2, 3)` (`:3146-3147`): reads the frozen set with
the resolver-owner peek (as s36a proposed, same reason as `_ensure_execution_set`), sets `env["TFM_RIG_PROFILE"]` to the
set's **profile name** (`proxmox`), logs one INFO line with the `set_id`, warns if it replaces a different inherited value
(including `config`), and leaves the env alone with a WARNING if no set is frozen. Handing down the name, not `default`, is
what keeps the child on the frozen profile when the map is edited after the freeze (H1 test and its second mutant).

Separate file for the owner's hand application: `docs/drafts/step06_v1/WATCHER_HANDDOWN_20261202.patch` (33 added lines, one
file). Checked: applies alone to a clean `75dc413` export and gives a file byte-identical to this worktree's.

**Without this patch** the four H1 tests are red (measured: the `75dc413` `watcher_agent.py` swapped in temporarily, then
restored and `cmp`-checked): the child prints `ENV=<unset>` and resolves `baremetal` after the flip, and the method is missing.
That red is the fault reproduced, not a test problem.

### 1.3 W5b refuses (item 3)

`scripts_coordinator.py:771-790`: the s38f check (a localhost job value that after mapping still resolves under the configured
tree and not the launch tree) now raises `LocalTreeError`; `main()` prints `ERROR: <N> localhost job(s) still name the
configured tree ... Refused ... pass --allow-unmapped-local-paths for a deliberate hand run.` and returns 2. It fires in the
banner, **before** `_create_output_dirs` (call `:799`) and before any dispatch (tested: no output directory). Override:
`--allow-unmapped-local-paths` (`:1372-1377`) / constructor `allow_unmapped_local_paths=True`: the s38f WARNING line and the run
continues. The correctly written job set (committed generator, `--job-base` unset) produces no hit, so a normal run is not
affected (test asserts it).

### 1.4 Tests touched outside the step23 files

One line each at module top, `os.environ["TFM_RIG_PROFILE"] = "config"`: `tests/test_item4_step2_reach.py:93`,
`tests/test_item4b_input_binding.py:56`, `tests/test_item4c_history_binding.py:101`, `tests/test_step2_launcher_c1.py:66`. These
suites compare the new scripts byte for byte with base commits in fixture trees that hold no rig map, so under default follow
they would either stop (no map) or print the pin and set lines. With the opt-out they test the HEAD path. Which of their gates
would go red without the line: **UNVERIFIED** (not run that way; by reading, every gate that runs the real Step 2 or Step 3
shell). `tests/test_e2e_vote_harness.py` runs none of these scripts (by reading: no subprocess call to them) and was not edited.

## 2. Suites (side by side, seven processes, torch venv, `CUDA_VISIBLE_DEVICES=""`, `TFM_RIG_PROFILE` unset in the launching shell; outputs `logs/s42a/`, git-ignored)

| Suite | Result | Log sha256 |
|---|---|---|
| `tests/test_item4_step2_reach.py --out logs/s42a/item4` | **80/80 gates pass**, 244 s; `Z.worktree_unchanged` PASS | `68f794a46ee87ae3…` |
| `tests/test_item4b_input_binding.py --out logs/s42a/item4b` | **SUMMARY gates 34/34 mutants 30/30**, 391 s; `G0.shell_off_identical` PASS | `53b29b4944937504…` |
| `tests/test_item4c_history_binding.py --out logs/s42a/item4c --baseline-rev d1dfa3f` | **SUMMARY gates 55/55 red-on-base 35/35 mutants 54/54**, 1287 s; `G0.shell_full_off_identical`, `G0.step5_off_identical`, `Z.worktree_unchanged` PASS | `0053728f16632039…` |
| `tests/test_step2_launcher_c1.py` | **18/18 cases PASS; 14/14 mutants KILLED**, RESULT: PASS | `c49e99d4b8014176…` |
| `tests/test_e2e_vote_harness.py --out-root logs/s42a/vote` | **gates 15/15 pass, mutants 17/17 killed**, 145.9 s | `48a4e35202f604d2…` |
| `tests/test_step23_runtree_endpoints_build.py` | **53 passed** | `29a8bb1e4cacdcfa…` |
| `tests/test_step23_runtree_endpoints_proof.py` (no variable) | **19 passed** | `49516336a72cb6e0…` |

Guards: `git status --porcelain` equal before and after; the main tree's `optuna_studies/` and `full_scoring_results/` `ls -la`
equal before and after; `/dev/shm/prng` absent before and after. One edit after the suites: a whitespace-only context line in
`agents/watcher_agent.py` restored to its `75dc413` form (keeps the hand patch at 33 pure additions). Re-run after it: the two
step23 files, 72 passed. The five other suites do not import `watcher_agent.py`; not re-run.

## 3. Patch check

- `docs/drafts/step06_v1/STEP23_AUTO_COMBINED_20261202.patch`, sha256 `b09e170492dea4c34f4b454c8d32256503b7974a803189c35216e9f3b55dbd92`,
  18 `diff --git` sections: 9 tracked files (`git diff 75dc413`) + 9 new files (`git diff --no-index /dev/null`):
  `step23_endpoints.py`, the two step23 test files, and in `docs/drafts/step06_v1/`: `READY_STEP23_FAULTS_20261201.md`,
  `ATTACK_STEP23_FAULTS_20261201.md`, `attack_step23_repro.py`, `attack_step23_drive_g0_off.py`, `READY_STEP23_FIXUP_20261201.md`
  (copied from the s38f folder), `WATCHER_HANDDOWN_20261202.patch`. Not in it: this report and the combined patch itself.
  It **supersedes** `STEP23_FIXUP_COMBINED_20261201.patch` (it contains all of it); apply one, not both.
- Check: `git archive 75dc413 | tar -x` into a scratch directory under `/mnt/scratch`, `git apply --check`, `git apply`: applied
  (3 whitespace warnings: the blank line at the end of `attack_step23_drive_g0_off.py`, as in its source, and lines inside the
  embedded patch file). All 18 files `cmp`-identical to this worktree; `run_step3_full_scoring.sh` keeps `-rwxrwxr-x`. In that
  export the two step23 files gave 71 passed, 1 failed: `test_b16_unchanged_against_head` runs `git show HEAD:scripts_coordinator.py`
  (`tests/test_step23_runtree_endpoints_build.py:221-223`) and the export had no commit (`exit status 128`). In a git checkout of
  `75dc413` it passes (52/53 + that one = 53 here). Scratch directories removed.
- `docs/drafts/step06_v1/WATCHER_HANDDOWN_20261202.patch`, sha256 `ef777fc6cce04e173e3f105a2cdac3a718d894e3ea27924482561a2c09b903d4`:
  the same `agents/watcher_agent.py` hunk as in the combined patch. **If the combined patch is applied, do not apply this one too.**
  It is for the owner's by-hand landing of `agents/watcher_agent.py` (owner-by-hand file).

## 4. ROCm environment on the translated addresses (check, not changed)

Read this session: `ROCM_HOSTNAMES` (`scripts_coordinator.py:79`) still lists only `192.168.3.120/.154/.162` and `rig-6600*`.
Three ROCm decisions in the coordinator:
1. `NodeConfig.is_rocm` (`:240-243`): true if the endpoint **or** the config hostname is in the list (s36a). A re-pointed node
   keeps `config_hostname = .120` etc. (`step23_endpoints.repoint`, `:129-153`), so `.122/.156/.164` get `ROCM_ENV_VARS` and
   `HIP_VISIBLE_DEVICES` in `_build_command` (`:1161-1166`).
2. HIP cache clear (`clear_hip_cache_on_nodes`, `:266-318`) and 3. warm-up (`warmup_rocm_on_nodes`, `:321-394`) key on
   `'rocm' in node.python_env` (`:290`, `:342`), not on an address; the committed config gives the rigs
   `/home/michael/rocm_env/bin/python`.

Test R1 runs this on the **committed** `distributed_config.json` and `rig_profiles_config.json` (copies; localhost
`worker_hostname` set to this box) with no variable: all three rigs on their CT endpoints, none of which is in the list, all
`is_rocm`, all `ROCM_ENV_VARS` in the command, HIP clear and warm-up ssh targets exactly the three CT endpoints. **Result: it
still applies. Not changed.**

Coupling that remains (ALREADY RECORDED, s39a label C and §8 group 1): `is_rocm` still depends on the config hostname being an
old address. When group 2 changes `distributed_config.json`'s hostnames to the CT addresses, `config_hostname` becomes `.122`
and `is_rocm` turns false unless the list or the rule changes in the same change. s39a proposes the `python_env` rule the file
already uses for (2) and (3). Not done here (out of scope: config addresses).

## 5. Not done, and limits

- Not in scope, not touched: B17, the ramdisk cache check (s36a P1), `distributed_config.json` addresses, `rig_profiles_config.json`
  content, `agent_manifests/`, `execution_set.py`, CLAUDE.md §3 text.
- **Other callers now default-follow too** (by reading; not run): `chapter_13_triggers.py:731-776` (`execute_standalone` runs
  `bash run_scorer_meta_optimizer.sh` / `run_step3_full_scoring.sh` directly, no WATCHER, so no hand-down: they follow the map
  default, as ruled for hand runs); `run_full_scoring.sh:17` sources `ramdisk_preload.sh`, so its preload node list now follows
  the map default (its own node list and dispatch not checked). Any caller started outside a tree that holds
  `rig_profiles_config.json`, `execution_set.py` and `step23_endpoints.py` now stops with an ERROR unless it sets
  `TFM_RIG_PROFILE=config`.
- The hand-down covers Steps 2 and 3 only, as ruled. Steps 1 and 4-6 children get WATCHER's env unchanged (none of them reads
  `TFM_RIG_PROFILE`; `git grep` at s36a found no other use).
- UNVERIFIED without the rigs (unchanged from s36a §5): any ssh/scp to `.122/.156/.164` from these scripts, ROCm jobs actually
  running on a CT, the real paramiko collection, a real WATCHER Step 2/3 run. The WATCHER hand-down is proven on the real
  `_run_step_streaming` with a fake child, not a real step.
- Beta before commit: `scripts_coordinator.py` is coordinator code (`docs/TODO_CONSOLIDATED.md:60`). No relay run (task rule).
  No attack agent run on this build (CLAUDE.md: every build gets one before Beta).
- Not run: the full suite list (the lead's fresh-copy proof).

## 6. Landing list

Tracked: `scripts_coordinator.py`, `run_step3_full_scoring.sh`, `run_scorer_meta_optimizer.sh`, `ramdisk_preload.sh`,
`agents/watcher_agent.py` (**owner by hand**, `WATCHER_HANDDOWN_20261202.patch`), `tests/test_item4_step2_reach.py`,
`tests/test_item4b_input_binding.py`, `tests/test_item4c_history_binding.py`, `tests/test_step2_launcher_c1.py`. New:
`step23_endpoints.py` (now required by default: must land with the coordinator and the shells), `tests/test_step23_runtree_endpoints_build.py`
(its H1 tests need the WATCHER patch), `tests/test_step23_runtree_endpoints_proof.py`, and the drafts listed in §3.

Order matters: if the scripts land without `agents/watcher_agent.py`, WATCHER-launched Steps 2-3 still follow the map default
by themselves (same profile as the frozen set unless the map is edited mid-run); the hand-down closes that last gap.

## Questions for the owner

1. **W5b refuses.** Built as the Alpha call in the 2026-12-02 ruling file: rc 2 with `--allow-unmapped-local-paths` as the hand-run
   override. Keep it?
2. **Opt-out name.** `TFM_RIG_PROFILE=config` (= "the addresses in the config"). Keep it, or another word? Once group 2 retires the
   baremetal profile and the old addresses, is the opt-out still wanted, or does it go with them?
3. **Under WATCHER, a `config` in WATCHER's own environment is overridden** by the frozen set (with a WARNING), so Steps 2-3 always
   match WATCHER. Is that what you want, or should `config` be honoured under WATCHER too?
