# READY: Step 2-3 fault batch combined into one patch set, plus C5 and C1 (s50c, 2026-12-02)

Agent s50c (build). Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-111655-s50c_step23combine`, HEAD `d6b4235` (docs-only
on `75dc413`; the task text says `d8b4235`, the worktree's HEAD is `d6b4235`, `git log -1`). Nothing committed or pushed. No
pipeline, GPU or rig job, no ssh to a rig, no Beta or Gemini relay. Nothing written in `~/distributed_prng_analysis`, any
`~/skipsw_run_*` tree (the c1 suite reads a fixture from `~/skipsw_run_thr3030`, read only), `/dev/shm/prng` or `~/miner_staging`.
`agents/watcher_agent.py` and `agent_manifests/` not edited by me; `distributed_config.json` not touched.

Owner rulings this work rests on (main tree, read only, read this session):
- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- `logs/e2e_session/OWNER_RULING_b17_ramdisk_same_batch_20261202.txt`: "yes- lets see what beta responds" (B17 and the ramdisk
  check in this batch, Beta before commit).
- `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt`, entry 10:57: "C5 two-line fix (Step 3 results folder chosen
  once) joins the Step 2-3 batch: owner "yes"." (recorded by Alpha).

These are plumbing faults: which addresses Steps 2-3 reach, where localhost jobs read and write, which ramdisk copies are
trusted, which results folder is aggregated. Nothing here says anything about TFM's hit rate.

## Prior record

**1. Searches run** (this session, worktree root, at `d6b4235`). Scope
`SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`, command `/bin/grep -rl -i -E -- PATTERN $SC`, hit lines
then read with `/bin/grep -n`:

| Pattern | Files hit | Read as |
|---|---|---|
| `LATEST_RUN`, `ls -td` | none | — |
| `chosen twice\|chose.*twice\|newest.*mtime\|modification time` | `exchange/to_beta/X-PWC-STAGE4_R1_ALPHA_REVIEW_REQUEST_stage4_tooling.md:176,:360`; `exchange/from_beta/X-0001_R1_BETA_REVIEW.md:100,:160` | stale-file guard in PWC stage-4 tooling; ledger evidence. Other subjects |
| `_RAMDISK_NODES_KEY\|_RAMDISK_NODE_LIST\|_RAMDISK_NODES_CACHED`, `profile-blind\|node cache` | none | — |
| `TFM_RIG_SET_ID\|step23_endpoints\|TFM_RIG_PROFILE`, `local-tree launch\|per-study-results\|worker_sha256`, `s50c\|s43x\|s45f\|s43r\|s43b` | none | uncommitted work only |
| `O-6` | CHAPTER_4_AUDIT, CHAPTER_4_FULL_SCORING, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE, TODO_CONSOLIDATED | `docs/TODO_CONSOLIDATED.md:60` read in full (below) |
| `B16`, `B17` | Ch13/Ch14 chapters and audits, corrections report, hybrid-skip audit, exchange files | the Ch13/14 and TODO_SELFPLAY `B16`/`B17` are other items with the same labels (as s42r/s43b found); `TODO_CONSOLIDATED.md:404` is TODO_SELFPLAY B16-B19 |
| `LD_LIBRARY_PATH` (for §5) | `TB_RULING_REQUEST_ROCR_ISOLATION_S149.md:46`, `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:474` | ROCm env lists; other subject |
| `unbound variable` (for §5), over `$SC docs/drafts` | `docs/drafts/loop_v1/READY_LOOP_WF_20261123.md:413`, `READY_LAND_WF_VOTE_20261125.md:542` | the same `set -u` + venv `activate` fault, found and fixed in other files (`set +u; source …; set -u`) |

Also read in full, outside that scope: the four source READY reports (s42a `READY_STEP23_AUTO_20261202.md`, s45f
`READY_STEP23_AUTO_FIXUP_20261202.md`, s43r `READY_RAMDISK_20261202.md`, s43b `READY_B17_20261202.md`), the s43x
`ATTACK_STEP23_AUTO_20261202.md`, section 6 (and §1, §8) of s48d `PLAN_HASH_CHECKING_B8_C1_C5_20261202.md`, and the owner ruling
files above. Copies of the five reports are in this folder.

**2. Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60`: Step 0-6 test-pass blockers (1) Step 3 main-tree coupling (B16) and (2) O-6; "a code fix,
  coordinator code, Beta before commit".
- The five source reports above, each with its own prior record (not repeated).
- s48d plan §6 (C5, the two-line fix, "rides in the B16/O-6 batch", §8 "reviewed with it").
- s43x attack §1.6 (C1, suggested fix "key the cache on the pinned profile"); s37x N1 (array export), fixed by s43r.

**3. Labels:**

| Item in this report | Label |
|---|---|
| Combining s42a + s45f + s43r + s43b into one patch | ALREADY RECORDED (owner rulings above; each source's READY). The combination is NEW as one patch |
| Clash in `run_scorer_meta_optimizer.sh` dispatch line, resolved keeping both (§2) | NEW (resolution) |
| Mutant MS15 re-anchored (§2) | NEW (test plumbing) |
| C5 Phase 5 uses Phase 4's folder | ALREADY RECORDED (s48d plan §6; owner yes 10:57). NEW as code, gate and mutants |
| Two heredoc runners (item 4b, e2e selftest) pass `LATEST_RUN` (§3) | NEW (test plumbing caused by C5) |
| C1 ramdisk node cache keyed on profile and set id | ALREADY RECORDED (s43x C1, WEAK). NEW as code, gate and mutants. Measured NEW fact: after s43r's N1 fix the string list IS inherited, so the C1 case becomes reachable from a plain bash parent (§4) |
| s42t proof file stubs adapted to s43r and s43b (beyond lines 47-51) (§6) | NEW (test plumbing; reported because the task said only lines 47-51) |
| `run_scorer_meta_optimizer.sh:15-16` `set -u` then venv `activate`: dies when `LD_LIBRARY_PATH` is unset | Pattern ALREADY RECORDED (`docs/drafts/loop_v1/READY_LOOP_WF_20261123.md:413`); in this file NEW; pre-existing at HEAD; not fixed (§5) |
| s43r's two redefined item 4c gates and five re-aimed mutants | ALREADY RECORDED (s43r READY label 10, "for Beta"). Carried, listed in FOR BETA |
| Anything that changes a ruling | None |

Naming note: the s48d plan's "C1" (WATCHER compares recorded hashes) is not this report's C1. Here C1 is s43x's ramdisk finding,
as the task names it.

**4. Not searched:** the host beyond the three ruling files and a listing of `logs/e2e_session/`; rigs and Proxmox hosts (no ssh;
their `/dev/shm/prng` state is unknown); ser8 archives; the private repository; project files not in the repository (session
handoffs); `docs/exchange/` and `docs/drafts/` beyond the hits and files named.

## 0. Result

- **Combined:** s42a → s45f → s43r → s43b applied in that order on `d6b4235`. One textual clash (`run_scorer_meta_optimizer.sh:259`,
  the Step 2 dispatch line), resolved by keeping both flags (§2). `ramdisk_preload.sh` had no textual clash (§2).
- **C5** built (`run_step3_full_scoring.sh:532`, `:556-557`): Phase 5 aggregates the folder Phase 4 chose. Gate + 2 mutants (§3).
- **C1** built (`ramdisk_preload.sh:28-31`, `:44`, `:58`): the node cache is keyed on `TFM_RIG_PROFILE` and `TFM_RIG_SET_ID`. Gate +
  2 mutants (§4).
- **WATCHER:** `WATCHER_HANDDOWN_V2_20261202.patch` (s45f) still applies to `d6b4235` unchanged and was applied in every test lane.
  No V3.
- **Suites:** 12 suites, each once in its own clone, all green with nothing set in the shell (§7). Coordinator-starting suites ran
  first and together: **11:24:53 to 11:49:01** (2026-12-02); an earlier aborted attempt of the same group ran from **11:23:32 to
  about 11:24:40** (§7). No coordinator process was left running (`pgrep`, 11:49).
- **Test changes needed to pass, all reported:** MS15 re-anchored (§2); `LATEST_RUN` in two heredoc runners (§3); s42t proof file
  stubs adapted beyond its lines 47-51 (§6); one env name added to two drop lists (§4).
- **Observation, not fixed:** Step 2 exits 1 at its first lines when `LD_LIBRARY_PATH` is unset (pre-existing, §5).

## 1. What each source contributed (applied in the task's order on `d6b4235`)

| # | Source (sha256 of the patch as found) | Applied | Contributes |
|---|---|---|---|
| 1 | s42a `STEP23_AUTO_COMBINED_20261202.patch` (`b09e1704…dbd92`) | `git apply`, clean (3 whitespace warnings, as s42a reported) | B16 (`--local-tree`, Step 3 run-tree paths), O-6 default follow (`step23_endpoints.py`, pin blocks, coordinator `--rig-profile`, opt-out `config`), fail closed without map/resolver, W5b refusal + `--allow-unmapped-local-paths`, WATCHER hand-down of the profile name, `TFM_RIG_PROFILE=config` at module top of four suites, build + proof test files, earlier drafts |
| 2 | s45f `STEP23_AUTO_FIXUP_ON_S42A_20261202.patch` (`e64933ca…45321`) | `git apply`, clean | H1 (`TFM_RIG_SET_ID` handed down, `resolve_for_steps23` refuses another set; `config` + set id refused in helper and coordinator), R1 (any resolver exception = ERROR rc 2), M1 (helper reads the map next to `execution_set.py`), W5b-1 (relative, `--x=/…`, `job.script` forms refused), 20 new build tests, `tests/test_step23_auto_proof.py` (s42t's, line 49 adjusted), `evidence_s45f/` |
| 3 | s43r `RAMDISK_ON_S42A_20261202.patch` (`a4cbfe14…df99`) | `git apply`, clean | ramdisk "already loaded" by sha256 + `.ready`; no jobs for an unverified node (Step 3 off, Step 2: `ramdisk_dispatch_config`); localhost unverified / no node verified = ERROR; `.ready` removed before bytes change; N1 (string node list); RD scenario in item 4c, two item 4c gates redefined, five mutants re-aimed; C1 cases K-RD-*; `tests/test_s43r_ramdisk_dispatch_profile.py`; fake ssh in the endpoints proof runs the content check |
| 4 | s43b `B17_ON_S42A_20261202.patch` (`673bbc80…87a3`) | `git apply --reject`: 1 of 5 hunks of `run_scorer_meta_optimizer.sh` rejected (§2), every other hunk and file clean | B17: Step 2 `--local-tree launch`, worker writes `<cwd>/scorer_trial_results/<study>/`, collector reads per study (localhost and rig), pin checks localhost `worker_sha256` (exit 5), result trace (worker and NPZ sha256); `tests/test_step2_b17_results_tree.py`; endpoints-proof Step 2 stubs per study |
| — | s45f `WATCHER_HANDDOWN_V2_20261202.patch` (`17da80f2…d3acc`) | carried as its own file, unchanged; applies to `d6b4235` (`git apply`, in all 12 lane clones); applied to clean `HEAD:agents/watcher_agent.py` it gives a file `cmp`-identical to this worktree's | WATCHER hands down the profile name and `TFM_RIG_SET_ID` (44 added lines, 0 removed). **No V3 needed**: C5 and C1 do not touch WATCHER, and V2 still applies |

s42a's `WATCHER_HANDDOWN_20261202.patch` (V1) arrived in this folder through patch 1; it is superseded by V2 (s45f READY §5,
"land V2, not both") and was removed from the folder so the delivery holds one WATCHER patch.

## 2. Clash resolutions

**Only one textual clash** in the four patches: s43b's hunk 2 of `run_scorer_meta_optimizer.sh` (dispatch line) against s43r's
edit of the same line.

| File:line (this worktree) | s43r wanted | s43b wanted | Resolution (both kept) |
|---|---|---|---|
| `run_scorer_meta_optimizer.sh:259` | `--preserve-paths "${STEP2_RAMDISK_CONFIG[@]}"` (adds `--config step2_dispatch_nodes.json` only when a node's ramdisk did not verify, `:250-255`) | `--preserve-paths --local-tree launch` (B17: localhost runs this tree's code) | `--preserve-paths --local-tree launch "${STEP2_RAMDISK_CONFIG[@]}"` |

Behaviour kept: with every node verified the array is empty and the argv is s43b's; with a node down `--config` is appended after
`--local-tree launch` (argparse order-free). Measured: c1 K-RD-COPY-FAILS (real ScriptsCoordinator assignment on the written
config) and b17 F9 (`--local-tree launch` reached: localhost ran in the launch tree) both green on the merged line (§7).

Test plumbing that follows from it:
- `tests/test_step2_launcher_c1.py:594-596`: mutant MS15 (s43r) anchored on the old line text; re-anchored on the merged line,
  mutation unchanged (drops the ramdisk config array). The b17 mutant `mut_shell_no_launch`
  (`tests/test_step2_b17_results_tree.py:178-179`) replaces the substring `--preserve-paths --local-tree launch`, which the merged
  line still holds: unchanged. Both still kill (§7).

**`ramdisk_preload.sh`** (named in the task as a known clash): no textual clash. s42a edited the node-list block; s43r rewrote it
on top of s42a (s43r's start state); s45f made 0 edits (s45f READY §4); s43b made none. The only further edit is C1 (§4), made on
the combined text. The semantic overlap left by s45f (its §1.1 limit: `config` + a handed-down set id is not refused in the shells
and the preload) is unchanged by this batch; C1 makes the set id part of the preload's cache key, so the preload's list is at least
never reused across set ids (§4).

**Other files touched by two patches, no clash:** `tests/test_step23_runtree_endpoints_proof.py` (s43r: fake ssh runs the content
check `:115-119`; s43b: Step 2 stubs per study `:183-210`), `tests/test_step2_launcher_c1.py` (s43r K-RD cases + MS15 + MP1; s43b
stub keywords, MS5 anchor, K-LEGACY), `tests/test_item4c_history_binding.py` and `tests/test_item4_step2_reach.py` (s42a module-top
opt-out; s43r RD and env lists), `scripts_coordinator.py`, `step23_endpoints.py`, `tests/test_step23_runtree_endpoints_build.py`
(s42a then s45f, s45f made on s42a). All applied clean, and every suite that reads them is green (§7).

## 3. C5: Phase 5 aggregates the folder Phase 4 chose

Fault (s48d plan §6, re-read in this tree): Phase 4 picks the newest folder by modification time
(`run_step3_full_scoring.sh:488`, `ls -td`) and pulls the rigs' results into it (`:505-514`); Phase 5 picked again by name
(`sorted(...glob(...), reverse=True)`). They differ if anything writes into an older run folder after the newest was made; off
then aggregates the other folder without a message.

Fix (the plan's two lines, at this tree's line numbers):
- `run_step3_full_scoring.sh:532`: `LATEST_RUN="$LATEST_RUN" TRAIN_HISTORY=… STEP2_APPLY=… "$PYTHON_LOCAL" << 'AGGREGATE_EOF'`
- `run_step3_full_scoring.sh:557`: `run_dirs = [Path(os.environ["LATEST_RUN"])] if os.environ.get("LATEST_RUN") else []`
  (comment `:556` replaces the old "# Find latest run directory"). `os` is imported in the heredoc (`:535`); the existing "No run
  directories" exit (`:558-560`) covers an empty value; Phase 4 already exits on no folder (`:490-493`).

This makes the choice once; it is still Phase 4's date-based choice (the plan's full fix, the coordinator reporting its `run_id`,
is coordinator code and not in this batch, as the plan says).

Gate and mutants (`tests/test_s50c_c5_c1.py`; the shell's own text from `# Phase 4: Pull Results` through the `AGGREGATE_EOF`
terminator, cut verbatim, run under `set -e` with no remote nodes; two run folders, `…_20991231_000000` newest by name but older
mtime holding seed 2, `…_20200101_000000` newest mtime holding seed 1):

| Test | Shows |
|---|---|
| `test_c5_phase5_aggregates_the_directory_phase4_chose` (`:88`) | rc 0; `Latest run: …_20200101_000000`; `Scanning …_20200101_000000`; aggregate seeds `[1]` |
| `test_c5_agreeing_case_unchanged` (`:92`) | when name-newest is also mtime-newest: seeds `[2]`, as before the fix |
| `test_c5_mutant_second_pick_by_name_turns_red` (`:99`) | the pre-fix line restored: red (Phase 5 scans `…_20991231_000000`, seeds `[2]`) |
| `test_c5_mutant_no_handoff_turns_red` (`:105`) | `LATEST_RUN=` dropped from the heredoc line: red (`'rc', 1`, "No run directories found") |

Test plumbing C5 needed (two harnesses run the heredoc text directly, without the shell's Phase 4):
- `tests/test_item4b_input_binding.py:370-371` (`run_aggregate`): sets `LATEST_RUN` to the one results folder it builds; a
  baseline heredoc ignores it.
- `scripts/diagnostics/e2e_step3_selftest.py:216-218` (`parity`, gate H3): sets `LATEST_RUN` to the folder it copies the chunks
  into, relative, as `ls -td` gives it.

## 4. C1: the ramdisk node cache follows the rig profile and the handed-down set

Fault (s43x §1.6, read this session): `ramdisk_preload.sh` reused an inherited node list whenever the flag and the list were set,
whatever `TFM_RIG_PROFILE` said. On the combined code this is **more reachable than s43x measured**: s43x's case (a) (a bash parent
sourced under `config`, then a default-follow child) gave an empty list because bash cannot export arrays; s43r's N1 fix exports
the list as the plain string `_RAMDISK_NODE_LIST`, so the same parent now hands its **config** list to a child pinned `proxmox`.
Measured: mutant `test_c1_mutant_no_key_check_turns_red` (= the s43r code) goes red on exactly that case.

Fix (smallest change, `ramdisk_preload.sh`):
- `:30` `_RAMDISK_KEY="${TFM_RIG_PROFILE:-}|${TFM_RIG_SET_ID:-}"`
- `:31` `[ "${_RAMDISK_NODES_KEY-<none>}" = "$_RAMDISK_KEY" ] || _RAMDISK_NODE_LIST=""`: an inherited list made under another key,
  or with no key, is dropped; s43r's existing "list empty = resolve again" (`:32`, `:45`) then resolves it for this shell.
- `:44`, `:58` `export _RAMDISK_NODES_KEY="$_RAMDISK_KEY"` after each resolve (both branches).
- `:28-29` comment. Nothing else in the preload changed. Within one key the A2 cache ("resolve ONCE") is kept.

The set id is in the key so that under WATCHER (s45f H1) a list resolved under another frozen set is not reused: the child resolves
again, and the helper's set check then runs (a bogus id is refused, preload rc 1).

Gate and mutants (`tests/test_s50c_c5_c1.py`; real preload sourced in nested bash shells, real `step23_endpoints.py` and
`execution_set.py`, the build file's fake fleet; only the source-time list is read, no ssh):

| Test | Shows |
|---|---|
| `test_c1_cache_follows_profile_and_set_id` (`:174`) | (a) parent `config` → child `proxmox`: `localhost .122 .156`; (b) keyless inherited string cache `localhost .120 .154`, child `proxmox`: `localhost .122 .156`; (c) parent `proxmox` → child `config`: `localhost .120 .154`; (d) parent cached without a set id, child with `TFM_RIG_SET_ID=not_the_frozen_set`: preload rc 1, no list |
| `test_c1_same_key_cache_still_reused` (`:178`) | (e) same key: a sentinel list in the child is used as is (cache kept) |
| `test_c1_mutant_no_key_check_turns_red` (`:182`) | key check line removed (the s43r state): red at (a) `config parent -> proxmox child` |
| `test_c1_mutant_key_not_exported_turns_red` (`:188`) | key exports removed: red at (e) `same-key cache not reused` |

Hygiene: the new variable is added to the env lists the suites drop before starting the preload
(`tests/test_item4_step2_reach.py:414`, `tests/test_item4c_history_binding.py:1185`). s43r's N1 gate and both its N1 mutants are
unchanged and still green/killed (item 4c, §7).

Not done (as before): s45f §1.1's limit, `config` together with a handed-down set id is not refused in the shells or the preload
(only the helper and the coordinator refuse it). C1 does not change that.

## 5. Observation, not fixed: Step 2 dies at its first lines when `LD_LIBRARY_PATH` is unset

`run_scorer_meta_optimizer.sh:15` `set -euo pipefail`, then `:16` `source /home/michael/venvs/torch/bin/activate`, whose line 70
reads `${LD_LIBRARY_PATH}` unguarded: in an environment without `LD_LIBRARY_PATH` the shell exits 1 at `:16`
(`activate: line 70: LD_LIBRARY_PATH: unbound variable`). Same lines at `d6b4235` (`git show HEAD:…`): pre-existing, not from this
batch. Found because my first lane runner used `env -i` (§7). The user's login shell sets `LD_LIBRARY_PATH`, and WATCHER copies its
own environment to Step 2 (`env = os.environ.copy()`), so a WATCHER started from that shell is not affected; a launch from a bare
environment (cron, systemd) would be (by reading; not run). The same fault was fixed in other files with `set +u; source …; set -u`
(`docs/drafts/loop_v1/READY_LOOP_WF_20261123.md:413`). Not fixed here: outside this batch's faults, and the file is Step 2's launcher
(Beta before commit). A two-line fix is ready if wanted.

## 6. The s42t proof file

`tests/test_step23_auto_proof.py`, taken from s42t through s45f's patch. Against the s42t original (`diff`): line 49 only
(`--allow-unmapped-local-paths`, the build's flag; lines 47, 48, 50, 51 already matched: `TFM_RIG_PROFILE`, `config`, rc 2,
`\bERROR\b`). **That was not enough on the combined build**: 7 of 21 red (`logs/s50c/lane_auto_run1_stubs_red.log`), for two
integration reasons, neither a product fault:
- Step 2 (`s2_*`): its stub worker wrote `scorer_trial_results/trial_NNNN.json` while B17 dispatches with
  `expected_output = scorer_trial_results/<study>/trial_NNNN.json` and `--per-study-results`: "File missing … FILE_MISSING".
- Step 3 (`s3_*`): its fake `ssh` answered the s43r content check with nothing, so every rig was correctly unverified and got no
  jobs: "raw rigs not dispatched to".

Changed, exactly as s43r and s43b changed the same stubs in `tests/test_step23_runtree_endpoints_proof.py` (`:115-119`,
`:186-210`): `FAKE_NET_TOOL` runs the preload's `sha256sum` probe on the test's private `/dev/shm` (`:107-111`);
`STUB_SCORER_TRIAL_WORKER` honours `--per-study-results` + `--optuna-study-name` (`:167-170`); `STUB_GENERATE_SCORER_JOBS` takes
`--study-name` and passes it (`:182-186`). No assertion changed. Result: **21 passed** (§7). This goes beyond "only lines 47-51"; the
task also says a suite that needs a change to pass gets the change, reported: this is it.

## 7. Suites

Each lane in its own `git clone --shared` of this worktree at `d6b4235` under `/mnt/scratch/s50c_lanes/<lane>`, with
`STEP23_BATCH_COMBINED_20261202.patch` and `WATCHER_HANDDOWN_V2_20261202.patch` applied by `git apply`; all 32 changed files
`cmp`-identical to this worktree in all 12 clones before the runs. Shell: the user's normal environment with no `TFM_*`,
`_RAMDISK_*` or test variable set (checked: `env | grep` empty), torch venv first on `PATH`, `CUDA_VISIBLE_DEVICES=""` (no-GPU rule;
the only variable the runner sets). Runner `logs/s50c/run_lane.sh`; logs `logs/s50c/lane_<lane>.log` (git-ignored).

| Lane | Suite | Result | Start - end | Log sha256 (first 16) |
|---|---|---|---|---|
| i4 | `tests/test_item4_step2_reach.py --out logs/s50c_i4` | **80/80 gates pass**, 308 s; `Z.worktree_unchanged` PASS | 11:24:53 - 11:30:02 | `1652157cb931b98e` |
| i4b | `tests/test_item4b_input_binding.py --out logs/s50c_i4b` | **gates 34/34, mutants 30/30**, 446 s; `G0.shell_off_identical`, `Z.worktree_unchanged` PASS | 11:24:53 - 11:32:21 | `20dbb38aca58dd0c` |
| i4c | `tests/test_item4c_history_binding.py --out logs/s50c_i4c --baseline-rev d1dfa3f` (as s42a and s43r ran it) | **gates 68/68, red-on-base 41/41, mutants 62/62**, 1445 s; `G0.shell_full_off_identical`, `G0.step5_off_identical`, `G0.rd_correct_cache_off_identical_to_start`, both redefined `RD.refresh_*` gates, `RD.n1_*` and both N1 mutants, the five re-aimed `CM_ready_rm_*` mutants, `Z.worktree_unchanged`, `Z.dev_shm_prng_unchanged` PASS | 11:24:53 - 11:49:01 | `ccb48ee60d799f5d` |
| c1 | `tests/test_step2_launcher_c1.py` | **20/20 cases PASS; 16/16 mutants KILLED** (MS15 on the merged line, MP1); RESULT: PASS | 11:24:53 - 11:26:45 | `cfece0293162f09f` |
| build | `tests/test_step23_runtree_endpoints_build.py` (H1 tests need V2: applied) | **73 passed** | 11:24:53 - 11:25:15 | `5b4e58c3e7a248c8` |
| proof | `tests/test_step23_runtree_endpoints_proof.py` | **19 passed** | 11:24:53 - 11:25:08 | `d2e470ef526d5fb5` |
| auto | `tests/test_step23_auto_proof.py` (s42t; §6) | first run 14 passed / 7 failed (stubs, §6; `95de52c004a18e22`); after the stub changes **21 passed** | 11:24:53 - 11:25:19; rerun 11:26:02 - 11:26:12 | `5506cb6b5481459e` |
| b17 | `tests/test_step2_b17_results_tree.py` | **16 passed** (incl. its 8 mutants red for their named reason) | 11:24:53 - 11:25:25 | `194edc72ff59f0ff` |
| c2 | `tests/test_step2_worker_c2.py` (worker changed by s43b) | **10/10 gates PASS; 10/10 mutants KILLED; GPU modules loaded: none** | 11:49:18 - 11:49:19 | `a577c011dd2356da` |
| prof | `tests/test_s43r_ramdisk_dispatch_profile.py` | **2 passed** | 11:49:18 - 11:49:20 | `ccc775c74db914f3` |
| s50c | `tests/test_s50c_c5_c1.py` (new) | **8 passed** (4 gates, 4 mutants red) | 11:49:18 - 11:49:20 | `63d536fb8bbe6ed3` |
| selftest | `scripts/diagnostics/e2e_step3_selftest.py` (H3 runs the launcher's heredoc; edited for C5) | **18/18 gates**, 93.7 s; `H3 parity with launcher AGGREGATE_EOF` PASS (heredoc lines 532-743), `W no writes outside` PASS | 11:49:18 - 11:50:52 | `a70d492f455c8de3` |

Group 1 (every suite that starts a process named `scripts_coordinator.py`: the real coordinator via the Step 2/3 shells, or c1's
stub of that name) ran first and together, **11:24:53 - 11:49:01**. Group 2 after it, **11:49:18 - 11:50:52**.

Not run: `tests/test_e2e_vote_harness.py` (no patch touches it; by `grep` it only names `run_step3_full_scoring.sh` in a comment,
`:11`, and runs none of the changed scripts).

**Repeat runs, all listed.**
- An aborted first attempt of group 1 (**11:23:32 - about 11:24:40**, then stopped and every lane process killed; `pgrep` clear):
  my runner used `env -i`, which removed `LD_LIBRARY_PATH`; every suite that runs the Step 2 shell died at its line 16 (§5).
  Build passed (73), proof, b17 and auto went red for that reason. Logs kept in `logs/s50c/aborted_envi/`. All twelve clones were
  then deleted and made again from the patch, and group 1 rerun once in the user's normal environment.
- The auto lane: once red (stubs, §6), once green after the stub change.
- The new `tests/test_s50c_c5_c1.py` ran once in this worktree during development (1 red on its own wrong assertion, then 8
  passed), before its lane run.

Guards: `ls -la` of the main tree's `optuna_studies/`, `full_scoring_results/`, `scorer_trial_results/` and of `/dev/shm/prng`
(absent) plus this worktree's `git status --porcelain`, before and after all lanes: identical (`logs/s50c/guard_before.txt`,
`guard_after.txt`, `diff` empty). Item 4/4b/4c `Z.worktree_unchanged` and the selftest's W PASS in their clones.

Patch check after the last edit: a fresh `git clone --shared` at `d6b4235`, `git apply` of the combined patch then of V2: applied;
all 32 changed or new files `cmp`-identical to this worktree; `run_step3_full_scoring.sh` keeps `-rwxrwxr-x`. The lane clones were
made from the patch before the §6 stub edit; the only file that differs between that patch and the final one is
`tests/test_step23_auto_proof.py`, which only the auto lane reads, and that lane ran the final bytes (`cmp` with this worktree).

## FOR BETA

Review class: coordinator code (`scripts_coordinator.py`, `coordinator.py` collector), worker (`scorer_trial_worker.py`), the Step 2
and Step 3 launch paths and `ramdisk_preload.sh`: Beta before commit (CLAUDE.md "Beta reviews"; `docs/TODO_CONSOLIDATED.md:60`).

1. **s43r redefined two item 4c gates** (Beta X-ITEM4C R3 finding 2 had them). `G0.refresh_remote_headroom_off_equals_base` and
   `G0.refresh_watcher_partial_remote_off_equals_base` required a stale remote whose reload was skipped (headroom) or incomplete
   (WATCHER-managed) to keep getting jobs and score its old bytes. They are now
   `RD.refresh_remote_headroom_stale_node_left_out` and `RD.refresh_watcher_partial_remote_node_left_out`
   (`tests/test_item4c_history_binding.py:1081-1082` and their checks): WARNING names the node, it runs no job, localhost holds the
   new bytes, no retry, and the off aggregate equals the baseline's noskip aggregate. `G0.refresh_noskip_off_equals_base` unchanged.
2. **s43r re-aimed five fix-4 mutants** (`tests/test_item4c_history_binding.py:2126-2135`): `CM_ready_rm_local_back_headroom` →
   `G1.stale_default_ramdisk_not_read`; `CM_ready_rm_both_back_headroom` → `G1.remote_history_fail_then_off_gets_defaults`;
   `CM_ready_rm_local_back_watcher` → `G1.partial_local_copy_then_off_gets_defaults`; `CM_ready_rm_remote_back_watcher` →
   `G1.remote_history_fail_then_off_gets_defaults`; `CM_ready_rm_both_back_noskip` → `G1.stale_default_ramdisk_not_read`. Reason
   (s43r): with the content check, an on run that removes `.ready` only costs the next off run a reload, so a bytes-only gate can no
   longer see it; the sentinel gates still do. All killed in this run (§7).
3. s43r Alpha calls (not rulings): an unverified localhost stops the run (ERROR) rather than being left out; a headroom-skipped
   node is verified in place; on path unchanged; `run_full_scoring.sh` gets the content check but not the exclusion.
4. s43b Alpha calls: pin exit 5 on a localhost `worker_sha256` mismatch, rig hashes only recorded; rig result path from
   `ml_coordinator_config.json` (equal today to `distributed_config.json`'s).
5. s45f: the handed-down set id normalises backend and admission (Steps 2-3 always run legacy); `config` + set id refused in helper
   and coordinator, not in the shells.
6. s42a: W5b refusal (rc 2, `--allow-unmapped-local-paths`) is an Alpha call, not an owner ruling.
7. This build: the clash resolution (§2), C5 (§3), C1 and its key choice (§4), the test-plumbing edits (§2, §3, §6).
8. Not yet done: an attack agent on this combined build (CLAUDE.md: every build gets one before Beta). s43x attacked s42a only;
   s45f, s43r, s43b and this combination have had none.

## What is not proven on a real rig

All UNVERIFIED without the fleet (no ssh, no rig, no GPU here): any real ssh/scp to `.122/.156/.164` from these scripts; the real
`sha256sum` probe over ssh on a CT's `/dev/shm/prng` and its cost at real NPZ sizes; whether any rig's `/dev/shm/prng` holds stale
copies today; ROCm jobs on a CT; the real paramiko listing, sftp and `rmdir` of the per-study collector on a CT; a rig still holding
the old `scorer_trial_worker.py` (by reading, its result lands flat, the job fails the file check and is retried on localhost, s43b
§4); a real WATCHER Step 2/3 run with the V2 hand-down; the coordinator `--dry-run` remote `mkdir -p` (s37x W3, status). C5 is
proven on the shell's own text with local folders; the Phase 4 scp pull into the chosen folder from a rig is not run.

## Deliverables

In `docs/drafts/step06_v1/`:
- `STEP23_BATCH_COMBINED_20261202.patch`, sha256 `b13e8468fc7d27b4e54140a91780269ea30f6fa1a83ca48bda2a1cb5bb5a5ac9`, 31
  `diff --git` sections against `d6b4235`: 11 tracked files (every changed tracked file except `agents/watcher_agent.py`, which has
  no section) and 20 new files (`step23_endpoints.py`, 6 test files, the drafts and `evidence_s45f/**`, and copies of the five
  source reports). Not in it: this report, the V2 patch, the patch itself. It **supersedes** the four source patches and s42a's
  earlier combined patches: apply this one alone, then V2.
- `WATCHER_HANDDOWN_V2_20261202.patch` (s45f, unchanged), sha256 `17da80f28f9adabbf48698cd59867ebcd536bd89ed3d42d7c4f2d480129d3acc`:
  the whole `agents/watcher_agent.py` change against `d6b4235` (44 added lines). Applies alone to a clean `d6b4235`; gives a file
  `cmp`-identical to this worktree's.
- `READY_STEP23_BATCH_20261202.md` (this file).
Scratch outside the repo: `/mnt/scratch/s50c_lanes/` (13 clones, deletable); runner and lane logs in this worktree's git-ignored
`logs/s50c/`.

## Landing list (owner by hand)

Tracked: `scripts_coordinator.py`, `coordinator.py`, `scorer_trial_worker.py`, `run_step3_full_scoring.sh`,
`run_scorer_meta_optimizer.sh`, `ramdisk_preload.sh`, `scripts/diagnostics/e2e_step3_selftest.py`, `tests/test_item4_step2_reach.py`,
`tests/test_item4b_input_binding.py`, `tests/test_item4c_history_binding.py`, `tests/test_step2_launcher_c1.py`,
`agents/watcher_agent.py` (**owner by hand, V2 patch only**). New: `step23_endpoints.py` (required by default follow; lands with the
coordinator and the shells, and with or before WATCHER V2), `tests/test_step23_runtree_endpoints_build.py` (its H1 tests need V2),
`tests/test_step23_runtree_endpoints_proof.py`, `tests/test_step23_auto_proof.py`, `tests/test_s43r_ramdisk_dispatch_profile.py`,
`tests/test_step2_b17_results_tree.py`, `tests/test_s50c_c5_c1.py`, and the drafts in `docs/drafts/step06_v1/`.
Overlap with other open builds: s47h edits `tests/test_item4_step2_reach.py` and `tests/test_item4c_history_binding.py` too
(`git status` of that worktree, read this session); whichever lands second needs a re-apply check.
