# READY · Item 4b fix 1 · Step 2 "on": one down node no longer stops the run · 2026-11-29

Team Alpha task agent s12i. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-090324-s12i_item4bfix1`
(= `/home/michael/tfm_worktrees/sub/…`), on main `4135951` plus the item-4b set. Nothing was committed, pushed or
launched. No pipeline, WATCHER, relay, rig or ssh was used. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python
command). TMPDIR was `/mnt/scratch/tmp_item4bfix1/tmp`. Synthetic data only. The main tree was only read. Every
suite ran in a private tmpfs `/dev/shm` (`fix4b1_logs/shmjail.sh.txt`); nothing was written under the host `/dev/shm`.

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` in this worktree (= main `4135951`).

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "reroute\|re-route\|down node\|unreachable node\|dispatch config\|step3_dispatch_nodes\|transfer fail\|failed transfer"` | SC |
| S2 | `/bin/grep -rn -i -E "retry.{0,20}localhost\|localhost.{0,20}retry"` | SC |
| S3 | `/bin/grep -n -i -E "item 4b\|item4b\|B-1"` | `docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` |
| S4 | `ls` filtered for `item4\|4b` | main tree `docs/exchange/from_beta/`, `logs/e2e_session/` (read only) |
| S5 | Read in full: the attack report and repro; READY 4b §2, §5, §7 | as named below |

### 2. Documents that decide or record the subject

- Beta R1 Q4: "A failed transfer needs to stop dispatch for that copy or route the job to a verified one"
  (`docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md:53`).
- READY 4b §5, second bullet: "Reroute was not built. On a failed transfer the whole on run stops (exit 3)"
  (`docs/drafts/item4_v1/READY_ITEM4B_20261129.md`).
- Attack B-1 (class 4, BREAK): under on, one unreachable node stops the whole run; off finishes it via the localhost
  retry; gap N-d: no gate has one down node and one good node under on
  (`/home/michael/tfm_worktrees/sub/20261129-082858-s12h_item4battack/docs/drafts/item4_v1/ATTACK_ITEM4B_20261129.md` §2, §4).
- Failed jobs are retried once, on localhost (`docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:438`;
  `docs/CHAPTER_9_AUDIT.md:59`; code `scripts_coordinator.py:739-741`, `:1068-1111`).
- Unreachable node with no preflight, a past failure (`docs/PROPOSAL_Infrastructure_Improvements_v1_0.md:17`, `:303`).
- CLAUDE.md §3: `distributed_config.json` holds the bare-metal rig addresses, which are down while the rigs boot Proxmox.
- Owner scope for item 4 (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt`, main tree): unchanged here.
- S1 other hit `docs/PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_2_ADDENDUM.md:336` ("pre-route" in WATCHER dispatch): read, not
  this subject. S2 other hit `docs/PROPOSAL_STEP2_OBJECTIVE_FUNCTION_v1_3_0.md:171`: Step 2 seeds on retry, not this subject.
  S3: no hits, so item 4b and B-1 are not in TODO, BACKLOG or LEADS.

### 3. Labels

| Item | Label |
|---|---|
| B-1 fix: under on, a failed transfer drops that node from dispatch and pull; its jobs go to the nodes that took the chunks | ALREADY RECORDED as a gap (Beta R1 Q4 ":53"; READY 4b §5; attack B-1); the code is NEW |
| Gates for one down + one good node under on (attack N-d) | ALREADY RECORDED as a gap (attack §4 N-d); the gates are NEW |
| c2 suite `G-F5-HEAD-RED` red on `4135951` (section 4) | NEW as a record (stale baseline after item 4 landed); not a fix here |
| Histories not bound; TOCTOU re-read; old aggregate left; N5 | ALREADY RECORDED (READY 4b §5, FIX1 §7). Status, unchanged |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository, project files not in the repository, the rigs, the live
fleet, and other agents' sessions.

---

## 1. Setup

Copied with `cp -p` from `/home/michael/tfm_worktrees/sub/20261129-041051-s12g_item4b` the 7 files in READY 4b §7 and
`docs/drafts/item4_v1/fix4b_logs/`. All 6 code/test sha256 match READY 4b §7 (`79442f49…`, `d31f5419…`, `8cff3662…`,
`6fe52009…`, `c7bdf366…`, `67b9607b…`), and all 28 `fix4b_logs/` sha256 match (`sha256sum -c`: all OK).

## 2. What changed

Only `run_step3_full_scoring.sh` (production) and `tests/test_item4b_input_binding.py` (suite). The other four 4b files are
the 4b copies, byte for byte.

**`run_step3_full_scoring.sh`, all new behaviour under `--step2-apply on` only:**
- Phase 2 (`:232-260`): a failed chunk `scp` no longer exits 3. It prints
  `WARNING: [item 4b] chunk transfer to <node> failed (--step2-apply on); no jobs go to <node>` (`:250`), records the node
  as down (`:251`) and goes on to the next node. A node whose scp works is recorded as good (`:254`).
- After Phase 2 (`:262-282`): writes `step3_dispatch_nodes.json` = `distributed_config.json` with `nodes` cut to localhost
  plus the good nodes (`:274-275`), and a `step2_dispatch` record `{source, excluded_nodes, reason}` (`:276-277`). The file
  name matches `.gitignore:41` (`*.json`) and not `!*_config.json` (`:43`).
- Phase 3 (`:291-296`): the coordinator gets `--config step3_dispatch_nodes.json`. So the real round-robin
  (`scripts_coordinator.py:534-558`) never gives the down node a job, and its pre-flight cache-clear and warm-up never ssh it.
- Phase 4 (`:318-323`): results are pulled only from the good nodes.
- Off: no file is written, the coordinator line and the pull loop are the old ones (`:295`, `:319`).

**Why every rerouted job is still verified.** A job's binding lives in its own args (`--chunk-sha256`, `--step2-pin-digest`,
from `bind_jobs`, `utils/step2_config.py:481-493`), not in the node. Whichever node runs it, the worker checks both args and
hashes the bytes it then parses (`full_scoring_worker.py:627-640`). A node that took a stale copy is refused there, and the
coordinator's localhost retry (`scripts_coordinator.py:739-741`, `:1068-1111`) scores the generator's own chunk. The
aggregate check (`utils/step2_config.py:548-610`) and Step 5 (`meta_prediction_optimizer_anti_overfit.py:3307`) are unchanged.

## 3. Gates and mutants: `tests/test_item4b_input_binding.py`

**Result: 34/34 gates, 30/30 mutants KILLED, rc 0, 361 s** (`fix4b1_logs/suites/item4b.txt`).
(4b had 29 gates / 21 mutants. One gate is replaced, 5 gates and 9 mutants are new, and 1 mutant is retargeted.)

**Fixture.** The 4b fixture (generations A and B, pins with equal config bytes and other digests). The config holds
`localhost`, `downnode` (stub ssh exits 255, stub scp exits 1 with "No route to host") and `stubnode` (stub scp copies the
chunks into a per-node copy root). `downnode` sits second, so with 2 jobs the real round-robin gives it a job whenever it is in
the config the coordinator gets. The coordinator stub (`COORD_RUN_STUB`) loads the **real** `scripts_coordinator.py` and runs
its `load_config`, `load_jobs` and `assign_jobs_to_nodes` on the config the shell passes. It runs each assigned job with the
real worker on CPU, reading the chunk from that node's copy root. It retries each failed job once on localhost, as
`_retry_on_localhost` does. The real coordinator is not run end to end: it writes to the hard-coded live tree path
(`scripts_coordinator.py:499`) and would bind a GPU. The shell, generator, worker, aggregate heredoc and Phase 6 are real.

| Gate | What it shows | On the pre-fix 4b shell |
|---|---|---|
| G1.transfer_fail_drops_node (replaces G1.transfer_fail_stops_dispatch) | on, the only remote's scp fails: dispatch is reached with `--config step3_dispatch_nodes.json`, nodes `[localhost]`, excluded `[stubnode]` | FAIL (rc 3, no dispatch) |
| G1.down_node_run_completes | on, down + good node: rc 0, `survivors_with_scores.json` and the sidecar written, sidecar pin B, 2 jobs | FAIL (rc 3) |
| G1.down_node_gets_no_jobs | coordinator config = localhost + stubnode, excluded `[downnode]`; real assignment gives downnode nothing, stubnode a job; no run and no pull touches downnode | FAIL (no dispatch) |
| G1.rerouted_jobs_verified | every job, including the one that would have gone to downnode, ran with `--chunk-sha256` = its chunk file's sha and pin B, was not refused, and its rows carry `{pin B, its chunk sha}`; stubnode read its own transferred copy | FAIL (no dispatch) |
| G1.reroute_target_stale_refused | stubnode's scp "succeeds" but leaves generation A's bytes: its worker exits 1, "Step 2 chunk refused", no rows; the localhost retry scores the fresh bytes; shell rc 0; rows equal the clean run's (timestamp removed) | FAIL (no dispatch) |
| G0.down_node_off_unchanged | off, same 3-node config, new files vs `4135951`: stdout, stderr, the ssh/scp call log, coordinator argv/config/assignment/runs, result rows and aggregate equal; downnode still gets a job that is retried on localhost (today); no dispatch config or sidecar written | PASS (off was not changed by 4b either) |

The pre-fix column is from `fix4b1_logs/gates_on_prefix.txt` (the same gate code with the 4b shell, sha `6fe52009…`); the
fixed column is `fix4b1_logs/gates_on_fixed.txt`. Every new G1 gate is red on the current 4b code.

**New and retargeted mutants (all KILLED, each for the gate's own reason):**

| Mutant | Change | Gate turned red |
|---|---|---|
| CM_shell_scp_swallowed (retargeted) | `{ scp … \|\| true; }` | G1.transfer_fail_drops_node (stubnode kept, excluded `[]`) |
| CM_fix_down_stops_all | failed scp → `exit 3` (the 4b behaviour) | G1.down_node_run_completes (rc 3) |
| CM_fix_dispatch_full_config | on coordinator gets `distributed_config.json` | G1.down_node_gets_no_jobs (downnode in config) |
| CM_fix_down_kept | failed node recorded as good | G1.down_node_gets_no_jobs (downnode kept) |
| CM_fix_filter_drops_good | filter keeps localhost only | G1.down_node_gets_no_jobs (stubnode gets nothing) |
| CM_fix_pull_all | on pull loop over every remote | G1.down_node_gets_no_jobs (pull from downnode) |
| CM_fix_gen_no_bind | generator binding off | G1.rerouted_jobs_verified (all refused, rows 0) |
| CM_fix_worker_no_verify | worker byte check → `pass` | G1.reroute_target_stale_refused (stale bytes scored, rc 0; the aggregate then refused on seeds, rc 1) |
| CM_fix_dispatch_ungated | dispatch config used under off too | G0.down_node_off_unchanged (off rc 1) |
| CM_fix_pull_ungated | good-node pull under off too | G0.down_node_off_unchanged (call log differs) |

All other 4b gates and mutants still pass and kill as in READY 4b §3.

## 4. Other suites (one at a time, each in a private `/dev/shm`; `fix4b1_logs/run_suites.sh.txt`)

Found with `/bin/grep -rlE "run_step3_full_scoring" tests scripts` (`*.py`, `*.sh`): the 4b suite, the reach suite,
`tests/test_e2e_vote_harness.py`, `scripts/diagnostics/e2e_step3_harness.py` (run by `e2e_step3_selftest.py`). Plus the
suites the task names.

| Suite | Result | Log |
|---|---|---|
| `tests/test_item4b_input_binding.py` | **34/34 gates, 30/30 mutants, rc 0**, 361 s | `suites/item4b.txt` |
| `tests/test_item4_step2_reach.py` | first run 79/80, rc 1: the only red is `G9.c2_suite` (the c2 suite below). Rerun with `STEP2_TEST_BASE=435a46b`: **80/80 gates (27/27 mutant gates), rc 0**, 231 s | `suites/reach.txt`, `suites/reach_base435a46b.txt` |
| `tests/test_step2_launcher_c1.py` | 18/18 cases, 14/14 mutants, rc 0 | `suites/c1.txt` |
| `tests/test_step2_worker_c2.py` | first run 9/10, 10/10 mutants, rc 1: `G-F5-HEAD-RED` "HEAD did not raise". Same result on a clean clone of `4135951` with none of my files (`suites/c2_clean4135951.txt`). Rerun with `STEP2_TEST_BASE=435a46b`: **10/10, 10/10, rc 0** | `suites/c2.txt`, `suites/c2_base435a46b.txt` |
| `tests/test_step5_old_vmap_guard.py` (pytest) | 33 passed, rc 0 | `suites/vmap_guard.txt` |
| `tests/test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants, rc 0 | `suites/vote.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | 18/18, rc 0 | `suites/e2e_step3.txt` |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | **108/108, rc 0**, 2041 s | `suites/e2e_wf.txt` |

**Why c2 is red on `4135951`, and why that is not this fix.** The c2 suite compares against `STEP2_TEST_BASE`, or else
`git merge-base HEAD main` (`tests/test_step2_worker_c2.py:74-81`). On `4135951` that merge-base is `4135951` itself, which
already holds the c2 fix (item 4 landed it), so "the old code raises" can no longer be shown. The 4b run passed because its base
was `435a46b`, before item 4. The suite tests `scorer_trial_worker.py`, which no item-4b file touches. With the suite's own
override set to the pre-item-4 commit, it passes. Fixing the default baseline is a test-maintenance item for the lead. It is not
done here.

## 5. Limits and carried items

- **The coordinator was stubbed.** Assignment is the real code; execution and the localhost retry are mimicked by the stub
  (one retry, as `scripts_coordinator.py:1068-1111`). The real coordinator was not run end to end (live-tree output path
  `:499`, GPU). Not run on a rig or the live fleet: UNVERIFIED there.
- **Down = the chunk scp failed.** A node that takes the chunks but then fails its jobs is handled as before: the coordinator
  retries on localhost, the worker refuses wrong bytes, the aggregate refuses missing results.
- **A node dropped under on gets no Phase-4 pull**, so a late result it might write is never mixed in. Its old chunk files stay
  on it. They are never scored in this run because it gets no jobs.
- **Throughput.** With a rig down, its share of jobs goes to the remaining nodes (round-robin over fewer nodes). That is
  slower, not wrong. With the committed bare-metal addresses and the rigs booted into Proxmox (CLAUDE.md §3), an on run would
  now run on localhost alone. UNVERIFIED on the live fleet.
- `step3_dispatch_nodes.json` is rewritten on every on run and never read under off.
- Carried, unchanged: histories not bound; TOCTOU re-read; a refused aggregate leaves the older file; N2, N3, N5-N8; rig deploy
  of the 4b worker (READY 4b §5).
- c2's `G-F5-HEAD-RED` baseline is stale now that item 4 is on main (section 4). Repairing that suite is not part of this fix.
- No attack agent has reviewed this fix yet (CLAUDE.md "API-credit agents"). That is the lead's step before a Beta round.

None of this is a hit-rate result. It lets an on arm run while a configured node is down, so on and off can be paired on the
same unseen draws. The measurement that settles item 4 is still walk-forward on back draws, off vs on, same `k`, against `k/1000`.

## 6. `/dev/shm/prng` and `data/`

- Host `/dev/shm/prng` before and after the suite chain: absent (`fix4b1_logs/host_shm_before.txt`, `host_shm_after.txt`,
  same sha256). Every suite ran in a private tmpfs `/dev/shm`. Nothing under the host `/dev/shm` was written.

`data/` was moved out at the end to `/mnt/scratch/tmp_item4bfix1/data_moved/data/`. No `.py` remains under `data/`. Suite
scratch under `logs/` is git-ignored.

## 7. Landing file list (sha256; changed and new vs `4135951`)

Changed vs `4135951` (production):

    79442f492b4537aef6a09d1f5e7335c6c85b8f3d79c8c1726ecf2357d72acd5d  full_scoring_worker.py                      (= 4b, unchanged here)
    d31f5419cb9e43d0e89d3112862b7e549e925c537326507d98d03b21a7949355  generate_step3_scoring_jobs.py              (= 4b, unchanged here)
    8cff3662a03b3bb6499b76cf636270659356197faefed9d88c8e5d9e3708fde1  meta_prediction_optimizer_anti_overfit.py   (= 4b, unchanged here)
    a4690197909f23d221acce06dcb9d08868b23b80657f51626aff2edd175e0fbc  run_step3_full_scoring.sh                   (CHANGED in this fix; 4b was 6fe52009…)
    c7bdf366e330bacdd6dac9cab13b9467518d80b81dfcf5fe1e43b48dcdbb546b  utils/step2_config.py                       (= 4b, unchanged here)

New vs `4135951`:

    086376bdeb9f2c098afe45b81b4a0e284394a26e8c6a97438eb9536845f44e0a  tests/test_item4b_input_binding.py          (CHANGED in this fix; 4b was 67b9607b…)
    97a58cf9a22e78f6f0d8e668b9f2c36203dafe97489379d7d6ec7368ec5e4a06  docs/drafts/item4_v1/READY_ITEM4B_20261129.md   (= 4b)
    (this file)                                                        docs/drafts/item4_v1/READY_ITEM4B_FIX1_20261129.md
    docs/drafts/item4_v1/fix4b_logs/ (28 files)                        = 4b, sha256 as READY 4b §7 (checked with sha256sum -c)

Evidence `docs/drafts/item4_v1/fix4b1_logs/` (new):

    f670b10069bafe21840765acf3ac4e2a802171e91f6f9be8b70539625a85e002  dev_down.py.txt        (gate driver for the pre-fix/fixed comparison)
    09afd1f12f8272a6e3a6c9cf7bd47446c4da095280c9df272ff31b10a14ffee9  gates_on_fixed.txt
    ea18d7b868914f0ee34e25ea1fc034c68bfe3f046d9585a5d4fbd3a74d0f4d7a  gates_on_prefix.txt
    cdfbd411fa3ad2df87be8cf574ff65b9cbcca2d34db194374f4346139ab840c0  host_shm_after.txt
    cdfbd411fa3ad2df87be8cf574ff65b9cbcca2d34db194374f4346139ab840c0  host_shm_before.txt
    8916356585b0daa14e9b33980e5892b0624cfe7951f894a00a5eaa10aaff04c6  run_suites.sh.txt
    79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2  shmjail.sh.txt
    6395fdc1816210254d11cefc9e52967321f87cd2744058bbac9bdb2e4a664c44  suites/c1.txt
    a02bffa227edb5b21bb03daf54ef71ec1ef0b5f9ff7626ea98e09530805cd630  suites/c2_base435a46b.txt
    186485e60b410acf3dc57fdd51acdf0109af65ad8cae68c29dafd4a5be187e0d  suites/c2_clean4135951.txt
    0d372e082f07e3c6ca1bff11d549a70d31989d1960e54d83a1b70c53c5563f29  suites/c2.txt
    c700174924531942ddf04fbe323df5760b66e83bfadf5ca9224dda4aef794051  suites/e2e_step3.txt
    c98ee75b1f6b514cdce5428ee59ae5dfa69e99df6e29e5f8ef6a22164be6d320  suites/e2e_wf.txt
    694c28af6c9635b5b02f69ea96e8263e2bff412a9f937890c4cc58cf291125c5  suites/item4b.txt
    d3e97f042d6235de2d99aa857914d88d22a0dc42c0459fde2566f30ee07203c9  suites/reach_base435a46b.txt
    15aa50fa328450f86fd8f74be633e2572d80835d4884ed247fb24318cc26c61e  suites/reach.txt
    582bd649ba9ca7123fe7672a55549baf9a494e7a6a9a4065fc9b4bfd1a99f6f1  suites/summary.txt
    6ba71077a48327664f2fbc485781f8e7852d2db812b452fb64e862f27e8ea4a3  suites/vmap_guard.txt
    a26220bb24e4d6a5176db1187ce21a93d5d376c5136507d44863ceab767153f2  suites/vote.txt

Owner-by-hand: none of these files is in the hand-landed set (`watcher_agent.py`, `agent_manifests/`, `miner/`,
`gate12_launch.sh`, governed files).
