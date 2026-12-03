# READY: fix-up of the s42a Step 2-3 automatic-address build for s43x H1, R1, M1, W5b-1, s45f, 2026-12-02

Agent s45f (build). Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-083558-s45f_step23autofixup`, HEAD `75dc413`, start
state = `STEP23_AUTO_COMBINED_20261202.patch` from the s42a folder, applied with `git apply` (3 whitespace warnings, as s42a
reported). Nothing committed or pushed. No pipeline, GPU, rig job, ssh to a rig, Beta or Gemini relay. CPU only
(`CUDA_VISIBLE_DEVICES=""`). Nothing written in `~/distributed_prng_analysis`, `/dev/shm/prng` (absent after the work) or
`~/miner_staging`.

Owner rulings this work rests on (main tree, read only, read this session):
- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- `logs/e2e_session/OWNER_RULING_o6_automatic_20261201.txt`: "yes "WATCHER hands its own rig addresses down to Steps 2 and 3,
  so they always match."" (its Effect line, written by the lead, says "profile").
- `logs/e2e_session/OWNER_RULING_step23_default_follow_20261202.txt`: "# 1 yes." (hand runs follow the map default). The same
  file records W5b refusal as an Alpha call, not an owner ruling.

These are plumbing faults: which addresses Steps 2-3 reach and which tree localhost jobs read. Nothing here says anything about
TFM's hit rate.

## Prior record

**1. Searches run** (this session, worktree root). Scope `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`, command
`/bin/grep -rl -i -- PATTERN $SC`:

| Pattern | Files hit |
|---|---|
| `TFM_RIG_SET_ID`, `handdown_set_id`, `s45f\|s43x`, `TFM_RIG_PROFILE`, `step23_endpoints`, `hand.down\|hands down`, `allow-unmapped`, `W5b` | none |
| `set_id` | `docs/BACKLOG.md`, `docs/exchange/to_beta/X-MINER-SKIP-SWITCH_R3_ALPHA_REPLY.md` (both other subjects, per s43x §Prior record; not re-read) |
| `O-6` | CHAPTER_4_AUDIT, CHAPTER_4_FULL_SCORING, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE, TODO_CONSOLIDATED |

Also read, outside that scope, in full: the s43x `ATTACK_STEP23_AUTO_20261202.md` and `evidence_s43x/s43x_repro.py`; the s42a
`READY_STEP23_AUTO_20261202.md`; the three owner ruling files above. `AGENTS.md` §1 and the vision section read.

**2. Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60` (read this session): Step 0-6 test-pass blockers (1) B16 and (2) O-6.
- s43x `ATTACK_STEP23_AUTO_20261202.md` §0: H1, W5b-1, R1, M1 (each WEAK), C1, F1; Questions 1 and 2.
- s42a `READY_STEP23_AUTO_20261202.md` §1.2 (hand-down of the profile name), §1.3 (W5b refusal), §5 (limits).
- s37x `ATTACK_STEP23_FAULTS_20261201.md` W3 (dry run makes remote `mkdir -p`), cited by s43x.

**3. Labels:**

| Item in this report | Label |
|---|---|
| H1 fix: WATCHER also hands down a set id; every Step 2-3 resolve refuses a different set | ALREADY RECORDED as s43x H1 and its Question 1; built here on the lead's task wording, NEW as code. Does not change a ruling: it implements "rig addresses ... so they always match" |
| The handed-down id is the frozen set's `set_id()` with backend and admission put to the Steps 2-3 values (§1.1) | NEW (a design choice; question 1 below) |
| `config` with a handed-down set id refused in the helper CLI and the coordinator | NEW (follows from H1) |
| R1 fix | ALREADY RECORDED (s43x R1); NEW as code |
| M1 fix: one rule, the map next to `execution_set.py` | ALREADY RECORDED (s43x M1); NEW as code |
| W5b-1 fix | ALREADY RECORDED (s43x W5b-1); NEW as code |
| Coordinator `--dry-run` still makes remote `mkdir -p` (seen in the fake ssh logs here too) | ALREADY RECORDED (s37x W3). Status |
| The node config file (`--config`/`--fleet-config`) is still read from the cwd by both CLIs, while WATCHER and Step 1 read it next to `execution_set.py` | NEW (observation, not changed; §1.3) |
| C1, N1, B17, F1 | ALREADY RECORDED; not in scope, not touched |
| Anything that changes a ruling | None. `distributed_config.json`, `rig_profiles_config.json`, `agent_manifests/`, `coordinator.py`, `execution_set.py`, `scorer_trial_results` not touched; override flag name unchanged |

**4. Not searched:** the host beyond the three ruling files and a read-only check of the main tree's `optuna_studies/` and
`full_scoring_results/` (nothing newer than this session's start: `find -newermt "2026-12-02 08:35"` empty); rigs and Proxmox
hosts; ser8 archives; the private repository; project files not in the repository (session handoffs); `docs/drafts/` beyond the
files named.

## 0. Result

| # | Fix | Where (this worktree) | Test (`tests/test_step23_runtree_endpoints_build.py`) | Mutant and its red (message read this session) |
|---|---|---|---|---|
| H1 | WATCHER hands down `TFM_RIG_SET_ID` beside `TFM_RIG_PROFILE`; `resolve_for_steps23` refuses a different set | `agents/watcher_agent.py:3111-3140`; `step23_endpoints.py:66-67`, `:97-122`, `:163`; opt-out refusal `step23_endpoints.py:241-245`, `scripts_coordinator.py:1418-1422` | `test_h1b_endpoint_edit_after_freeze_refused[no_provisioning,provisioning]` (`:1203`): control (frozen set, rc 0 everywhere, fake ssh only to `.122/.156`), then rigA's proxmox endpoint edited to `.123`: helper rc 2, coordinator rc 2, both pin blocks rc 2, preload rc 1, collection rc 4, each with ERROR and no traceback, fake ssh/scp log empty. `test_h1b_non_legacy_watcher_backend_still_matches` (`:1207`, WATCHER backend `pwc`, admission 2), `test_h1b_hand_run_without_set_id_unchanged` (`:1237`), `test_h1b_watcher_child_env_through_run_step_streaming` (`:1246`, real `_run_step_streaming`; Step 4 gets neither variable; a stale inherited id is replaced), `test_h1b_opt_out_with_handed_down_set_refused` (`:1265`) | `test_h1b_mutant_set_id_ignored_turns_red` (`:1214`): `AssertionError ('helper', 0, '192.168.3.123\n192.168.3.156\n', 'ssh michael@192.168.3.123 mkdir -p …')`. `test_h1b_mutant_watcher_hands_name_only_turns_red` (`:1224`, the s42a WATCHER): same message |
| R1 | Any exception from importing or calling the resolver becomes `Step23EndpointError`; the coordinator catches any import failure of the helper | `step23_endpoints.py:140`, `:160-162`, `:181-186`; `scripts_coordinator.py:1427-1431` | `test_r1_broken_resolver_is_error_rc2[syntax,raises]` (`:1302`): helper CLI and coordinator CLI rc 2, exactly one `ERROR:` line, no `Traceback`, no node reached | `test_r1_mutant_narrow_catch_turns_red` (`:1307`, the s42a catches): `AssertionError ('step23_endpoints.py', 1, 'Traceback (most recent call last): …')` |
| M1 | Helper CLI no longer passes `repo_root=os.getcwd()`: both CLIs read the map next to the imported `execution_set.py` | `step23_endpoints.py:233-240` | `test_m1_helper_and_coordinator_read_one_map` (`:1345`): both started by absolute path from a launch tree whose map says `baremetal`; both resolve the code tree's `proxmox`; with no map in the launch tree both rc 0 | `test_m1_mutant_helper_reads_cwd_map_turns_red` (`:1349`): `AssertionError (True, '192.168.3.120\n192.168.3.154\n')` |
| W5b-1 | The unmapped-path check also resolves relative values against the launch tree (the worker's cwd), checks the value after `=` in `-…=…` tokens, and checks `job.script` (raw, as the payload sends it) | `scripts_coordinator.py:595-616` | `test_w5b1_more_path_forms_refused[abs_script,eq_form,relative_up]` (`:1397`): each refused (`LocalTreeError`, no output dir); the generator-shaped job set in the same check gives `[]` | `test_w5b1_mutant_absolute_args_only_turns_red` (`:1402`, the s42a check): `DID NOT RAISE LocalTreeError` (pytest-asserted) |

Build test file: **73 passed** (s42a's 53, unchanged except two lines, plus 20 new). The H1, R1 and M1 mutant messages above
were read by running each check once directly with the mutant (`evidence_s45f/s45f_mutant_messages.py`, output not kept beyond
this report).

## 1. What changed

### 1.1 H1: WATCHER hands down its set, not only the profile name

`WatcherAgent._hand_down_rig_profile` (`agents/watcher_agent.py:3099`, called for Steps 2 and 3 at `:3157-3158`) now also sets
`env["TFM_RIG_SET_ID"]` (`:3129-3136`), after dropping any inherited value. The value is
`step23_endpoints.handdown_set_id(frozen_set)` (`step23_endpoints.py:97-108`).

`step23_endpoints.resolve_for_steps23` resolves as before and then calls `_check_handed_down_set` (`:111-122`, called at
`:163`): if `TFM_RIG_SET_ID` is set and differs from `handdown_set_id` of the set just resolved, it raises
`Step23EndpointError`. With no `TFM_RIG_SET_ID` (a hand run) nothing is compared, so hand runs behave as at the start state
(`test_h1b_hand_run_without_set_id_unchanged`).

Every consumer that resolves goes through that one function, so no shell file was edited:
- helper CLI (`step23_endpoints.py:233-237`) → rc 2, used by both pin blocks (`run_step3_full_scoring.sh:107-117`,
  `run_scorer_meta_optimizer.sh:98-108`, unchanged) → `exit 2`, and by the ramdisk preload node list (`ramdisk_preload.sh:30-33`,
  **unchanged: 0 lines edited**, `cmp` with the start state) → returns 1;
- coordinator CLI (`scripts_coordinator.py:1436-1441`) → `ERROR:` + rc 2;
- Step 2 collection freeze (`run_scorer_meta_optimizer.sh:280-290`, unchanged) → ERROR + rc 4 (its existing
  `EXIT_COLLECTION_FAILED`; the task said rc 2 for all consumers; this one keeps its own code, which WATCHER treats as failed
  like any non-zero rc, s43x §1.5).

**Why the id is normalised.** `set_id()` covers backend and both admission counts (`execution_set.py:270-300`). WATCHER freezes
with Step 1's backend (`legacy`, `pwc`, `zmq` or `miner`) and admission request (`agents/watcher_agent.py:1955-1977`), while Steps
2-3 always resolve backend `legacy` with no admission (`step23_endpoints.py:147-154`). Comparing raw `set_id()` would refuse every
WATCHER run whose Step 1 is not plain legacy. `handdown_set_id` therefore puts those three fields to the Steps 2-3 values
(`dataclasses.replace`) and compares every other deciding field as is: profile, every node's id, endpoint, config hostname,
worker hostname, ssh user, local flag, GPU count and type, `partial`, resolver version. For a legacy WATCHER run with no admission
it equals the frozen `set_id()` exactly. Tested with a `pwc` set (`test_h1b_non_legacy_watcher_backend_still_matches`: the
unedited set passes, the edit is refused).

**Opt-out under a handed-down set.** `TFM_RIG_PROFILE=config` together with `TFM_RIG_SET_ID` is refused by the helper CLI
(`step23_endpoints.py:241-245`) and the coordinator (`scripts_coordinator.py:1418-1422`), rc 2, because the config addresses
are not WATCHER's set. WATCHER itself always writes both variables, so this arises only if something between WATCHER and the
consumer rewrites the profile. Limit: the shell pin blocks and the ramdisk preload test the string `config` without calling
Python and were not edited (no shell edits; `ramdisk_preload.sh` belongs to s43r now), so under that mix the preload's
headroom ssh would use the config list (§4).

If WATCHER cannot import `step23_endpoints` it logs an ERROR and hands down the name only (`agents/watcher_agent.py:3133-3136`);
the child cannot resolve without that module either, so it stops on its own.

### 1.2 R1

`resolve_for_steps23` catches any exception from the import (`step23_endpoints.py:140`) and from the resolve call (`:160-162`),
and `repoint` any exception from `freeze_execution_set`/`filter_config_nodes` (`:181-186`), and re-raises each as
`Step23EndpointError`, which both CLIs already turn into one `ERROR:` line and rc 2 (`step23_endpoints.py:248-250`,
`scripts_coordinator.py:1439-1441` and the `_errs` catch). The coordinator's import of `step23_endpoints` itself now catches any
exception too (`scripts_coordinator.py:1427-1431`), so a broken helper file is also rc 2.

### 1.3 M1: one rule, and which

Chosen rule: **the rig map (and the provisioning manifest) are read next to the imported `execution_set.py`**, i.e.
`repo_root=None` → `execution_set._repo_root()` (`execution_set.py:117-118`, `:352-353`, `:560`). Why: that is how WATCHER
(`agents/watcher_agent.py:1971-1977`, no `repo_root`) and Step 1 (`window_optimizer.py:2026` imports `resolve_execution_set`;
the call a few lines below passes no `repo_root`, read this session) find it, and the coordinator already did so
(`scripts_coordinator.py:1436-1438`). The helper was the odd one out. Only the helper changed (`step23_endpoints.py:233-240`).
On the committed paths (shells call the helper by relative name from their own tree) the two rules give the same file.

Two s42a tests called `s23.main()` in-process after `chdir` to a temp tree and relied on the cwd rule; they now point
`execution_set._repo_root` at that tree (`tests/test_step23_runtree_endpoints_build.py:843`, `:916`). Test plumbing only; their
assertions are unchanged.

Observation, not changed (NEW): the node config itself (`--config`, `--fleet-config`, default `distributed_config.json`) is
still read relative to the cwd by both CLIs, so both agree with each other; WATCHER and Step 1 read it next to
`execution_set.py`. Only a hand run by absolute path from another folder can tell the two apart.

### 1.4 W5b-1

`_unmapped_localhost_paths` (`scripts_coordinator.py:578-616`) now, for each localhost job:
- checks `job.script` without mapping (the payload sends it unmapped, `scripts_coordinator.py` `_build_command`, the
  `'script': job.script` line);
- resolves every value against the localhost node's tree (`os.path.join(loc.script_path, v)`, the worker's cwd, because
  `_build_command` runs `cd '{node.script_path}'`), so relative values that climb into the configured tree count;
- for a token that starts with `-` and contains `=`, also checks the part after the first `=` without mapping
  (`_map_path_for_node` maps whole tokens only).

A hit is still "under the configured tree and not under the launch tree" by real path, so a nested run tree (s38f W6) and
plain non-path values (`5`, `--seeds-file`) resolve under the launch tree and are not hits. The generator-shaped set passes in
the new check and in s42a's `check_w5_flags_unmapped`; the W6 nested test is green (73 passed).

## 2. s43x reproducer, before and after

`s43x_repro.py` (sha256 `4023f421a1c19eb3…`, copied unchanged to `evidence_s45f/s43x_repro.py`) run once per case from the
start-state copy (before) and from this worktree (after), all lanes in parallel. `handdown` ran twice per side: without and with
`S43X_PROVISIONING` (a copy of the main tree's `dataset_provisioning.json`, read only, sha256 `c5e0bb0c…`). Results:
`evidence_s45f/results/{before,after}/`.

| Case | Before (start state) | After (this fix-up) |
|---|---|---|
| handdown, no provisioning | child rc **0**, reaches `.123 .156 .164` (frozen `.122 .156 .164`) | child rc **2**: "differs from the set WATCHER froze and handed down (TFM_RIG_SET_ID=a247b4331814 …)"; no hosts; fake net log empty |
| handdown, provisioning | rc 2 (cross-check) | rc 2 (cross-check stops it first); fake net log empty |
| broken `resolver_syntax`, unset | helper rc **1**, coordinator rc **1** `SyntaxError`, no ERROR line | helper rc **2** + ERROR; coordinator rc **2** `ERROR: … cannot be imported (invalid syntax …)` |
| broken `resolver_raises`, unset | helper rc 1, coordinator rc 1 `KeyError` | helper rc 2 + ERROR; coordinator rc 2 `ERROR: … the resolver execution_set.py failed (KeyError: 's43x injected')` |
| broken, other 6 variants, unset | rc 2 / ERROR, net empty | same |
| broken, `config` (8 variants) | rc 0, config addresses; fake ssh `mkdir -p` to `.120/.154/.162` (dry-run, s37x W3) | same (opt-out as designed; no set id in this case) |
| mapsrc, launch-tree map `baremetal` | helper `.120 .154 .162`; coordinator set `profile=proxmox` | helper `.122 .156 .164`; coordinator `profile=proxmox` |
| mapsrc, no map in launch tree | helper rc **2**, coordinator rc 0 | helper rc **0**, coordinator rc 0 |
| w5b `good` (generator form) | rc 0 | rc 0 |
| w5b `symlink`, `dotdot_abs`, `double_slash` | rc 2 | rc 2 |
| w5b `dot` | rc 0 (mapped by prefix, reads run tree) | rc 0 |
| w5b `relative_up` | rc **0**, worker reads cfg | rc **2** refused |
| w5b `eq_form` | rc **0**, worker reads cfg | rc **2** refused |
| w5b `abs_script` | rc **0** (cfg tree's worker code) | rc **2** refused |
| w5b override, every form | rc 0 | rc 0 |

(The mapsrc coordinator IP list includes `.120/.154/.162` in both runs because its banner prints `node .122 (config .120)`.)

## 3. Suites (side by side, once; torch venv; `TFM_RIG_PROFILE` and `TFM_RIG_SET_ID` unset; logs in `evidence_s45f/results/`)

| Suite | Result | Log sha256 |
|---|---|---|
| `tests/test_step23_runtree_endpoints_build.py` | **73 passed** | `26e36fd563d58c54…` |
| `tests/test_step23_runtree_endpoints_proof.py` | **19 passed** | `39d0ce4e93f0f2bf…` |
| `tests/test_step23_auto_proof.py` (s42t, copied from the s43x worktree with its one-line flag adjustment, line 49) in three `-k` lanes | **15 + 7 + 1 passed, 0 failed**: all 21 tests ran; two (`test_s4_child_with_watcher_env_reaches_frozen_endpoints[s2_watcher_env]`, `[s3_watcher_env]`) were selected by two lanes (my `-k` split matched `s3`/`s2` in their ids) and ran twice, green both times | `b89889fd…`, `0e21fbbb…`, `30458f85…` |

Not run (not touched by the task's list): `tests/test_item4_step2_reach.py`, `test_item4b_input_binding.py`,
`test_item4c_history_binding.py`, `test_step2_launcher_c1.py`, `test_e2e_vote_harness.py`. `scripts_coordinator.py` changed in
`main()` (only when `config` meets a set id, or the helper import fails) and in `_unmapped_localhost_paths`. Whether any of
those suites writes a job with a relative path climbing into the configured tree, an `--x=/configured/...` token or an absolute
script under it: **UNVERIFIED** (by reading s42a §1.4 they run under `TFM_RIG_PROFILE=config` and the generator's forms). They
belong in the lead's fresh-copy proof.

Guards: `git status --porcelain` lists only the start state's files plus `tests/test_step23_auto_proof.py` and the new drafts;
the three shell scripts `cmp`-equal to the start state; `/dev/shm/prng` absent; nothing in the main tree's `optuna_studies/` or
`full_scoring_results/` newer than this session's start. Scratch copies are under the git-ignored `logs/s45f/`.

## 4. Not done, limits

- C1 and N1 (ramdisk node cache), B17, `scorer_trial_results`, `coordinator.py`, `distributed_config.json`,
  `rig_profiles_config.json`, `agent_manifests/`: not touched. **`ramdisk_preload.sh`: 0 lines edited** (H1 needed none: its
  resolve goes through the helper CLI, `ramdisk_preload.sh:30`).
- `config` + `TFM_RIG_SET_ID` in the shells and the preload: not refused there (§1.1). Only reachable if a process between
  WATCHER and the consumer rewrites `TFM_RIG_PROFILE` to `config`.
- The Step 2 collection's stop code stays 4 (§1.1).
- WATCHER importing `step23_endpoints` from a real WATCHER process: proven in the test process with the repo on `sys.path`;
  by reading, WATCHER imports `execution_set` from the same root (`agents/watcher_agent.py:1937`), so the import resolves the
  same way. A real WATCHER Step 2/3 run: UNVERIFIED (no rigs, no pipeline).
- UNVERIFIED without rigs, as before: real ssh/scp to `.122/.156/.164`, ROCm jobs on a CT, the paramiko collection.
- Beta before commit (coordinator code). No relay run (task rule). This fix-up has had no attack agent yet.

## 5. Deliverables and patch check

- `docs/drafts/step06_v1/STEP23_AUTO_FIXUP_ON_S42A_20261202.patch`, sha256
  `e64933ca1319dd084a6344ed6fdd670c174def1392c8a7c5aa0e0cc775245321`, 23 `diff --git` sections against the start state: 4
  modified (`agents/watcher_agent.py`, `scripts_coordinator.py`, `step23_endpoints.py`,
  `tests/test_step23_runtree_endpoints_build.py`) and new files `tests/test_step23_auto_proof.py` and
  `docs/drafts/step06_v1/evidence_s45f/**` (repro copy, mutant-message driver, before/after results, suite logs, `SHA256SUMS`).
  Not in it: this report and the two patch files. **Check:** `git archive 75dc413` into a scratch directory under
  `/mnt/scratch`, `git apply` of the s42a combined patch, then `git apply --check` and `git apply` of this patch: applied; all 22
  files it touches `cmp`-identical to this worktree. Scratch removed.
- `docs/drafts/step06_v1/WATCHER_HANDDOWN_V2_20261202.patch`, sha256
  `17da80f28f9adabbf48698cd59867ebcd536bd89ed3d42d7c4f2d480129d3acc`: the whole `agents/watcher_agent.py` change against clean
  `75dc413` (42 added lines, 0 removed), for the owner's by-hand landing. **Check:** applied alone to a clean `75dc413` export;
  result `cmp`-identical to this worktree's file. It **replaces** s42a's `WATCHER_HANDDOWN_20261202.patch`: land V2, not both.
  (The s42a combined patch also carries the old WATCHER hunk; combined + this fix-up gives the same file as V2.)

Landing order note: `step23_endpoints.py` with `handdown_set_id` must land with or before the WATCHER V2 file; otherwise WATCHER
logs the ERROR of §1.1 and hands down the name only.

## Questions for the owner

1. **What "rig addresses" covers.** Built: WATCHER hands down the profile name and an id over every address-deciding field of its
   frozen set (profile, nodes, endpoints, config hostnames, ssh users, GPU counts). Backend and admission are left out of the
   comparison because Steps 2-3 always run legacy dispatch; including them would stop every WATCHER run whose Step 1 uses the
   miner or the PWC. Is that the match you meant?
2. **`config` under a handed-down set** is refused by the helper and the coordinator but not by the shell blocks (no shell edits
   this round). Close it in the shells too in a later round, or leave it?
