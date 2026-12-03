# READY: ramdisk "already loaded" by content, no jobs for an unverified node, N1 (s43r)

Session s43r, 2026-12-02. BUILD. Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-075810-s43r_ramdiskfix`, HEAD `75dc413` +
the s42a combined patch (`.../20261202-072120-s42a_step23auto/docs/drafts/step06_v1/STEP23_AUTO_COMBINED_20261202.patch`) =
the **start state**. Nothing committed, pushed or launched. No GPU, no rig, no ssh, no relay. `/dev/shm/prng` not written
(item 4c `Z.dev_shm_prng_unchanged` PASS; all harnesses redirect `RAMDISK_BASE`). These are plumbing faults; nothing here is a
statement about TFM hit rate.

Deliverables: this file and `RAMDISK_ON_S42A_20261202.patch` (sha256 `a4cbfe1480b9277ce2ada63bd5173b31f3a3114d2c25204e9cb0d64645b2df99`, 8 files, `git apply --check` clean), **against the start state**.
Checked: three fresh `git clone --shared` copies at `75dc413` + `git apply` s42a + `git apply` this patch (`logs/s43r/clone_c4c`,
`clone_c4`, `clone_c4b`); the 8 files are byte-identical to this worktree (`cmp`); the item 4c, 4 and 4b suites ran in them.

## Prior record

### Searches run (this session)

| # | Command (scope) | Result |
|---|---|---|
| S1 | `/bin/grep -c -E 'verify_ramdisk_files\|Already loaded\|already loaded\|_RAMDISK_CLUSTER_NODES\|_RAMDISK_NODES_CACHED\|by file name\|by name only\|name-only\|stale ramdisk\|ramdisk_dispatch\|unverified node\|R-b'` on `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` | 1, 0, 0, 0 (the catalog hit is `git diff --name-only`, other subject) |
| S2 | same pattern, `-l`, on `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` | 2 proposals, 13 chapter/audit files; all chapter/audit hits read: `--name-only` (git), other subject |
| S3 | same pattern, `-rl`, `docs/exchange/` | 15 files |
| S4 | narrowed (`verify_ramdisk_files\|_RAMDISK_CLUSTER_NODES\|_RAMDISK_NODES_CACHED\|by file name\|by name only\|name-only\|stale ramdisk\|Already loaded \(verified\)`) with line numbers on the S2/S3 hits; the ITEM4C R1/R3/R4 and X-E2E-GRADE R1 lines read in full | listed below |
| S5 | `/bin/grep -rn -i ramdisk` on TODO, LEADS, BACKLOG | none |
| S6 | owner rulings (main tree, read only): `ls logs/e2e_session/ \| grep -E 'b17_ramdisk\|step23_faults_first'`, the b17_ramdisk file read in full | two files |
| S7 | the s42r map in full (`.../20261202-072126-s42r_b17map/docs/drafts/step06_v1/MAP_B17_AND_RAMDISK_20261202.md`), its file:line re-checked against the start state (`git -C logs/s43r/startstate show HEAD:<file>`; the s42a patch moves lines: preload HEAD `:63-76` is `:74-88`, HEAD `:26-40` is `:25-52`; Step 2 HEAD `:101-105` is `:122-126`) | section B used as the start of this record |
| S8 | code: `grep -rn '_RAMDISK_CLUSTER_NODES\|_RAMDISK_NODES_CACHED\|_RAMDISK_VERIFIED\|_RAMDISK_NODE_LIST'`; `grep -rln 'source.*ramdisk_preload'` over `*.py`, `*.sh`, `tests/` | callers listed in "Open" |

### Documents found that already record, decide or schedule the subject

- `logs/e2e_session/OWNER_RULING_b17_ramdisk_same_batch_20261202.txt` (main tree): owner, "yes- lets see what beta responds".
  Effect: B17 and the ramdisk check are built now on top of s42a and go to Beta with the batch; nothing lands without a further
  owner yes. Alpha's calls (not rulings): "ramdisk fix = content check plus no jobs for a node that fails it (map option R-b)
  plus the N1 fix".
- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- s42r map §B (`MAP_B17_AND_RAMDISK_20261202.md`): B1 name-only check, B2 remote Step 2 copies on existence, B3 N1, B5 no off
  stale gate; options R-a/R-b/R-c/N1.
- `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md:53` (finding 3: a failed on copy can change the next off run) and `:44`
  (Q4: invalidate `.ready` before mutating; skip a remote whose invalidation fails; exercise partial local / remote copy then
  off). Read only.
- `docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md:4`, `X-ITEM4C_R4_BETA_REVIEW.md:4`: "the name-only default cache check"
  ALREADY RECORDED (Beta), pointing at `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:53` (the shell preloads the
  conventional file names before parsing `--holdout-history`; "the preload can accept existing files by name").
- `docs/exchange/to_beta/X-ITEM4-STEP2_R2_ALPHA_REVIEW_REQUEST_code.md:31`, `:67` (histories checked by name only, carried).
- `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:159` row 5 (via the map; not re-read here).
- s37x `ATTACK_STEP23_FAULTS_20261201.md:248-261` (N1) and A3 (item 4c `BASELINE_REV` stale), via the map; not re-read.
- `run_scorer_meta_optimizer.sh:122-126` at the start state (HEAD `:101-105`; the `TODO(step2-e2e)` on remote copies "on existence alone").

### Labels

| # | Item | Label |
|---|---|---|
| 1 | "Already loaded" by name (+ `.ready`), localhost and remote, Step 2 and Step 3 | **ALREADY RECORDED** (map B1, Beta R3/R4 `:4`, E2E-GRADE R1 `:53`); **fixed here** |
| 2 | Remote Step 2 NPZ copies trusted on existence (map B2) | **ALREADY RECORDED** (start-state `run_scorer_meta_optimizer.sh:122-126`); **fixed here** |
| 3 | N1: node list lost in a child shell | **ALREADY RECORDED** (s37x, map B3); **fixed here** |
| 4 | No jobs for an unverified node (map R-b) on Step 3 off and Step 2 | **ALREADY RECORDED** as the option (map, s36a P1) and as Alpha's call in the 2026-12-02 ruling file; **built here** |
| 5 | `.ready` removed before any byte changes; a remote whose `.ready` cannot go gets no copy and no jobs | **ALREADY RECORDED** (Beta R1 Q4 `:44`) for the on path; **built here** in the preload |
| 6 | Under `set -e` (Step 3 `run_step3_full_scoring.sh:59`, Step 2 `:15`) an unprotected `ssh mkdir`/`ssh touch` in the preload ended the whole run on one unreachable node (by reading the start state `ramdisk_preload.sh:143,157`; not run against a real dead host) | **NEW** as a statement; both now `\|\| true`, the node then fails verification and is left out |
| 7 | An unverified **localhost** stops the run (ERROR) instead of being left out | **NEW** (Alpha call, see §2); not a ruling |
| 8 | Off jobs read the cache under the default names, which the preload fills from the run dir's default files before the CLI is parsed: `--train-history`/`--holdout-history` other than the defaults are not what off jobs read | **ALREADY RECORDED** (Beta E2E-GRADE R1 `:53`); **not changed** (out of scope; off must stay byte-identical) |
| 9 | item 4c `BASELINE_REV` stale (`G0.step5_off_identical` red at the default rev) | **ALREADY RECORDED** (s37x A3); reported, not fixed (§4) |
| 10 | Item 4c fix-4 gates `G0.refresh_remote_headroom_*` and `G0.refresh_watcher_partial_remote_*` (Beta X-ITEM4C R3 finding 2) required a stale, unreloaded remote to keep scoring its old bytes; redefined as RD gates, five mutants re-aimed (§1 Tests) | **NEW** (changes a Beta-reviewed gate, not a ruling): for Beta |
| — | Anything that changes a ruling | **none** |

### Not searched

The rigs and Proxmox hosts (no ssh: their `/dev/shm/prng` state is unknown); the host beyond two ruling files; ser8 archives;
the private repository; project files outside the repository; `docs/exchange/` beyond the S3/S4 hits; `docs/PROPOSAL_*` hits
(`Unified_Ramdisk_Steps_3_and_5_v1_1`, `WATCHER_KPI_GOVERNANCE_STATES_v1_1`) were not opened (design history, by the map).

## 1. What changed (start state → this patch)

**`ramdisk_preload.sh`**
- `:74-94` `verify_ramdisk_files`: true only when `.ready` exists **and** `sha256sum` of every ramdisk copy equals the source
  file's (`_ramdisk_want`, `:78-81`). Localhost: one `sha256sum` in the dir. Remote: **one ssh per node**
  (`cd $RAMDISK_DIR && [ -f .ready ] && sha256sum -- <names>`). The source digests are taken once per preload (`:158-159`).
- `:96-106` `_ramdisk_mark`: after a copy, or after a headroom skip (`:163`), the node is verified again; failing nodes get
  `WARNING: ramdisk copies on <node> do not match the source files (sha256); no jobs go to <node>`.
- `:135`, `:221-231`: each `preload_ramdisk` call sets and exports `_RAMDISK_VERIFIED_NODES` / `_RAMDISK_DOWN_NODES` (plain
  strings). **No verified node → `[ERROR] ... no node holds verified copies`, return 1. Localhost not verified → `[ERROR] ...
  localhost copies not verified`, return 1** (both callers run under `set -e`, so the run stops before dispatch).
- `:172` localhost and `:197-201` remote: `.ready` is removed before any byte is changed; a remote whose removal fails is named
  in a WARNING, nothing is copied there, and it is left out (Beta R1 Q4).
- `:108-130` `ramdisk_dispatch_config SRC OUT`: `SRC` less every node in `_RAMDISK_DOWN_NODES`, endpoints mapped back to config
  hostnames through `step23_endpoints.py map` unless `TFM_RIG_PROFILE=config`; writes `OUT` with a `ramdisk_dispatch` record
  (excluded nodes, reason), prints `OUT`, WARNING on stderr.
- N1, `:25-54`: the node list is exported as the plain string `_RAMDISK_NODE_LIST`; `CLUSTER_NODES` is built from it; the list is
  resolved again when the flag is set but the list is empty (both branches, `:28`, `:40`).
- `:191`, `:211`: `ssh mkdir` / `ssh touch` no longer end the caller under `set -e` (label 6).

**`run_step3_full_scoring.sh`** (off path only; on path unchanged)
- `:470-473`: when `_RAMDISK_DOWN_NODES` is non-empty, Phase 3 dispatches with `ramdisk_dispatch_config distributed_config.json
  step3_dispatch_nodes.json`; `:502-503`: Phase 4 pulls only from the verified remotes. When every node verified, the `else`
  branch is the start state's line, unchanged (same argv, nothing written, nothing printed).

**`run_scorer_meta_optimizer.sh`**
- `:232-241`: the same for Step 2 (`step2_dispatch_nodes.json`, `--config` added only when a node is down; otherwise the argv is
  the start state's). `:122-124`: the comment that said remote copies are not checked is corrected (comment only).

**Tests** (all touched suites run, §3)
- `tests/test_item4c_history_binding.py`: new RD scenario `:1176-1396` (`sc_rd`, `rd_mutants`, `run_rd`), `--rd-only`
  (`:1809`), `tree()` takes a preload override for mutants (`:159`), header paragraph `:70-71`, `:78-87`. `stale_ramdisk` (`:310-327`) now
  also writes the same other bytes into the run dir's default files: the on-path G1 gates assumed the preload keeps a
  **non-matching** cache by name, which is the fault fixed here. With the fix they still test what they were for (on jobs read
  the CLI bytes from the on-only dir, never the default names, which now hold verified bytes ≠ the CLI's).
- Same file, **two G0 gates redefined** (`:1076-1086`, `:1149-1167`): `G0.refresh_remote_headroom_off_equals_base` and
  `G0.refresh_watcher_partial_remote_off_equals_base` required that a stale remote whose reload is skipped (headroom) or
  incomplete (WATCHER-managed) **still gets jobs and scores its old bytes** (equal to the baseline). That is the fault fixed here,
  so they went red (`logs/s43r/final/i4c_stopped_stale_harness.log`: baseline stubnode scored `('old','old')` /
  `('new','old')`). They are now `RD.refresh_remote_headroom_stale_node_left_out` and
  `RD.refresh_watcher_partial_remote_node_left_out`: WARNING names stubnode, it runs no job, localhost holds the new bytes, no
  retry, and the off aggregate equals the baseline's **noskip** aggregate (every row on the new bytes).
  `G0.refresh_noskip_off_equals_base` is unchanged and green. The five fix-4 mutants that aimed at those cases
  (`CM_ready_rm_*_headroom`, `_watcher`, `_both_back_noskip`, `:2124-2135`) are re-aimed at the G1 gates that check the default
  `.ready` itself (`G1.stale_default_ramdisk_not_read`, `G1.partial_local_copy_then_off_gets_defaults`,
  `G1.remote_history_fail_then_off_gets_defaults`): with the content check, an on run that removes `.ready` only costs the next
  off run a reload, so a bytes-only gate can no longer see that mutation; the sentinel gates still do (all five KILLED).
- `tests/test_step2_launcher_c1.py`: `K-RD-REMOTE-STALE`, `K-RD-COPY-FAILS` (`:456-546`, real preload, stand-in remote ramdisk,
  real `ScriptsCoordinator` assignment), launcher mutant `MS15` (`:594`), preload mutant `MP1` (`:598-602`).
- `tests/test_s43r_ramdisk_dispatch_profile.py` (new): `ramdisk_dispatch_config` under a resolved profile (map default
  `proxmox`): an unverified endpoint drops its config node, and the real resolver over the output has no target at that
  endpoint; mutant (mapping line removed) goes red.
- `tests/test_step23_runtree_endpoints_proof.py:115-119`: its fake `ssh` (log, exit 0, no output) now runs the preload's
  `sha256sum` check on the private `/dev/shm` the preload just filled (a rig holding the copies). Without that, every fake rig
  is correctly unverified and gets no jobs, and 7 of its 19 tests went red (`logs/s43r/final/s23p_before_stub_fix.log`).
- `tests/test_item4_step2_reach.py:412-413`: the env names the preload reads now include the new cache variables.

## 2. Alpha calls (not rulings; for Beta and the owner)

1. **Localhost unverified stops the run** rather than being left out: the coordinator retries failed remote jobs on localhost
   (start state `scripts_coordinator.py:929-931`, `_retry_on_localhost` `:1263-1276`), so a localhost with stale bytes would score them. The start state already
   stops on an incomplete localhost copy (start state `ramdisk_preload.sh:138-140`, now `:186-188`, `return 1`).
2. **A node skipped for headroom is verified in place**: if its cache already matches it keeps its jobs (the item 4c `G0.b1_*`
   gates stay identical), otherwise it is left out (remote) or stops the run (localhost).
3. **On path unchanged.** On jobs read their histories from the on-only dir with the worker's hash check (item 4c); the
   exclusion applies to off and to Step 2, as the task names.
4. `run_full_scoring.sh:17` also sources the preload: it gets the content check and the two ERROR stops, but it dispatches via
   `coordinator.py` (out of scope) and does not read `_RAMDISK_DOWN_NODES`. Open.

## 3. Evidence (each touched suite once, side by side; CPU only, `CUDA_VISIBLE_DEVICES=""`)

Logs under `logs/s43r/final/` (git-ignored).

| Suite | Result |
|---|---|
| `tests/test_item4c_history_binding.py --baseline-rev d1dfa3f` (as s42a ran it), **own clone** | **gates 68/68, red-on-base 41/41, mutants 62/62**, 1382 s; `G0.shell_full_off_identical`, `G0.step5_off_identical`, `G0.rd_*`, `Z.worktree_unchanged`, `Z.dev_shm_prng_unchanged` PASS (`i4c_ownclone.log`, sha256 `8da27d07d9e018db…`) |
| `tests/test_item4c_history_binding.py --rd-only` (development run, before the final lane) | gates 17/17, S. rows 6/6 red at the start state, mutants 8/8 killed, 129 s (`logs/s43r/rd1.log`) |
| `tests/test_step2_launcher_c1.py` | 20/20 cases PASS; 16/16 mutants KILLED (MS15 by `k_rd_node_copy_fails`, MP1 by `k_rd_remote_stale_reloaded`); RESULT: PASS (`c1.log`, `557be5274b9404d1…`) |
| `tests/test_item4_step2_reach.py`, **own clone** | **80/80**, 256 s (`i4_ownclone.log`, `67b9efc947d5f80a…`). First run in the shared worktree: 79/80, the red `Z.worktree_unchanged` from my lanes (§4) |
| `tests/test_item4b_input_binding.py`, **own clone** | **gates 34/34, mutants 30/30**, 395 s (`i4b_ownclone.log`, `62acbaa271757254…`). Shared-worktree run: 33/34, same `Z` cause |
| `tests/test_step23_runtree_endpoints_build.py` | 53 passed (`s23b.log`, `cd2a80554832da1a…`) |
| `tests/test_step23_runtree_endpoints_proof.py` (`env -u TFM_RIG_PROFILE`) | 19 passed (`s23p.log`, `721a0a860cbec47f…`) after the fake-ssh change; 12/19 before it, same product code |
| `tests/test_s43r_ramdisk_dispatch_profile.py` | 2 passed (positive + mutant red) (`s43r_profile.log`, `05d81d848cb307fa…`) |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18 in its own clone (`logs/s43r/startstate/`; `e2e3_ownclone.log`, `f9123e1867c6e2fa…`); 17/18 in the shared worktree, the red being W "no writes outside" from my other lanes |

**The new gates (item 4c RD scenario; real preload, real Step 3 shell, real ScriptsCoordinator assignment, ssh/scp stand-ins
that run against a per-node directory):**

| Gate | What it shows | Red at the start state (S. row) | Mutant that turns it red |
|---|---|---|---|
| `G0.rd_correct_cache_off_identical_to_start` | correct warm cache, full off run: stdout, coordinator argv (`--config distributed_config.json`), aggregate and job-path bytes equal the start state's preload + shell; no dispatch file | (G0: must be green on both) | — |
| `RD.off_stale_same_named_cache_reloaded` | `.ready` + same names, other history bytes on both nodes: no "Already loaded", both nodes reloaded, aggregate = the correct-cache aggregate | yes: "Already loaded" printed, both nodes scored STALE bytes | `RD_name_only_check_restored` (the `-f` loop back) |
| `RD.off_node_copy_fails_gets_no_jobs` | stale stubnode whose copy fails: WARNING names it, dispatch config = localhost only, real assignment localhost only, aggregate = correct-cache | yes: stubnode got jobs on STALE bytes | `RD_no_post_copy_verify`, `RD_off_dispatch_ignores_unverified` |
| `RD.remote_ready_not_removable_no_copy_no_jobs` | `.ready` removal fails on stubnode: WARNING, nothing copied, no jobs | yes | `RD_ready_removal_unchecked` |
| `RD.localhost_unverified_stops` | localhost stale and cannot reload (85% headroom): ERROR, rc 1, no dispatch | yes: rc 0, dispatched | `RD_localhost_unverified_allowed` |
| `RD.no_node_verified_stops` | only node's copy fails: ERROR, preload rc 1 | yes: "Ramdisk preload complete", rc 0 | `RD_none_verified_allowed` |
| `RD.n1_child_shell_keeps_node_list` | child of a sourcing shell and a flag-only env both see `localhost stubnode` | yes: `NODES=` (empty) | `RD_N1_array_name_restored`, `RD_N1_no_reresolve_on_empty_list` |

Step 2 (C1 harness): `K-RD-REMOTE-STALE` stubnode's stale same-named NPZ is reloaded (sha256 = generation), no "Already
loaded", argv unchanged, real assignment both nodes; `K-RD-COPY-FAILS` WARNING, `--config step2_dispatch_nodes.json`, real
assignment 5/5 trials on localhost, config written.

## 4. Faults and limits, reported with full force

- **My first proof lanes shared one worktree**, against CLAUDE.md ("each lane in its own clone"). Measured effect: item 4 and
  4b `Z.worktree_unchanged` red and the selftest's W red, from `data/` (the selftest's own output, since moved to
  `logs/s43r/`) and my new test file appearing mid-run. I re-ran those suites and item 4c, each in its own clone: all green
  (§3). C1, step23 build/proof and the profile test ran in the worktree; none has a worktree-state gate.
- **Repeat runs, all listed:** step23 proof twice (red, then after the fake-ssh change); item 4c four times: an `--only-gates`
  run stopped part-way (`logs/s43r/i4c_gates0`; its four on-path reds are the fixture premise in §1 Tests, and its
  `G0.step5_off_identical` red at the default `BASELINE_REV` 12751d0 is s37x A3, reported and not fixed, as instructed), the
  `--rd-only` development run, a full lane in the shared worktree stopped after its two `G0.refresh_*` reds when I redefined
  them (`i4c_stopped_stale_harness.log`), and the final own-clone run; items 4 and 4b twice (shared worktree, own clone); the
  selftest twice (same).
- `run_scorer_meta_optimizer.sh` received a comment-only edit (`:122-124`) after the C1 lane had read the launcher; the
  delivered bytes differ from the C1-tested bytes in that comment only.
- **Cost, UNVERIFIED on real sizes:** each preload hashes the sources once and runs `sha256sum` over each node's copies (one ssh
  per node, plus one more after a copy). The NPZ size on the real run was not measured.
- **Not addressed:** two runs on one host at once (the preload verifies, then the jobs read later; a second run can change the
  cache in between: map B.2 row "two Step 3 runs at once", not measured); label 8 (off jobs read the default names);
  `run_full_scoring.sh` exclusion (§2.4); Step 2 collection still asks every node in `ml_coordinator_config.json`
  (`coordinator.py`, out of scope; an excluded node had no jobs for this study, so it returns none of them).
- The rigs were not touched. Whether any rig's `/dev/shm/prng` holds stale copies today is unknown; with this patch a stale
  copy is reloaded or that rig gets no jobs, and the run's stdout names it.

## 5. Review class and landing

`ramdisk_preload.sh` is the preload item 4c keeps "exactly as at base" for off; changing off behaviour goes to **Beta before
commit** (map, s36a P1). Off output with a correct cache is unchanged (`G0.rd_*`, item 4c G0 gates, item 4 G0/G1 shell gates).
Off output changes only when a cache was stale (now reloaded) or a node is left out (WARNING), which is the point of the fix.
Files: `ramdisk_preload.sh`, `run_step3_full_scoring.sh`, `run_scorer_meta_optimizer.sh`, four test files, one new test file.
Beta should look at label 10 (two item 4c fix-4 gates redefined, five mutants re-aimed) and the Alpha calls in §2.
Not touched: `coordinator.py`, `agents/watcher_agent.py`, `distributed_config.json`, `scorer_trial_worker.py` (B17).
Hunks are kept small for combining with the other s43 patches; `ramdisk_preload.sh` is the file most likely to collide.
