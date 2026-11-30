# ATTACK · Item 4b · Step 2 "on" input binding · 2026-11-29

Team Alpha attack agent s12h. I wrote none of this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261129-082858-s12h_item4battack` (= `/home/michael/tfm_worktrees/sub/…`), main
`4135951` plus the item-4b set. Nothing was committed, pushed or launched. No pipeline, WATCHER, relay, rig or ssh was used.
No GPU (`CUDA_VISIBLE_DEVICES=""`). TMPDIR was `/mnt/scratch/tmp_item4battack/tmp`. Synthetic data only. The main tree was
only read. The one run I made was inside a private tmpfs `/dev/shm` (`unshare -rm`). The host `/dev/shm/prng` was absent before
and after.

## Prior record

### 1. Searches run

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "reroute\|retry_on_localhost\|unreachable node\|chunk transfer\|stopping before dispatch\|step2_binding"` | main tree `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` |
| S2 | `ls docs/exchange/from_beta/ \| grep -i item4`; `ls logs/e2e_session/ \| grep -i "item4\|4b"` | main tree |
| S3 | Read Beta `X-ITEM4-STEP2_R1_BETA_REVIEW.md` Positions, Q2, Q4; the READY report in full | as named |

### 2. Documents found

- Beta R1 Q4: "A failed transfer needs to stop dispatch **for that copy** or route the job to a verified one"
  (main tree `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md`, Answers, Q4).
- READY §5: "Reroute was not built. On a failed transfer the whole on run stops (exit 3)"
  (`docs/drafts/item4_v1/READY_ITEM4B_20261129.md` §5, second bullet).
- Chapter 9 records that failed jobs are retried once on localhost (`docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:438`).
- An unreachable node with no preflight is a known past failure (`docs/PROPOSAL_Infrastructure_Improvements_v1_0.md:303`).
- CLAUDE.md §3: `distributed_config.json` holds the bare-metal rig addresses, which are down while the rigs run Proxmox.
- History files read by name at `/dev/shm/prng/step3`: recorded (`MAP_E2E_THIN_PATH_20261122.md:159`, READY §5).
- S1 other hit `docs/PROPOSAL_STEP2_OBJECTIVE_FUNCTION_v1_3_0.md:171`: it is about Step 2 seeds on retry. Not this subject.

### 3. Labels

| Item | Label |
|---|---|
| B-1 one down node stops every on run (below) | ALREADY RECORDED as a choice (READY §5); counted as a BREAK by the stopping rule (class 4). It is narrower than Beta Q4 allows ("for that copy") |
| Histories not bound; TOCTOU re-read; old aggregate left in place; error rows stamped (N5) | ALREADY RECORDED (READY §5, FIX1 §7). Status, not findings |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository, project files not in the repository, the rigs, the live fleet.

---

## 1. Setup

I copied the 7 files in READY §7 from `/home/michael/tfm_worktrees/sub/20261129-041051-s12g_item4b` with `cp -p`, plus
`fix4b_logs/`. All 6 code/test sha256 match READY §7 (`79442f49…`, `d31f5419…`, `8cff3662…`, `6fe52009…`, `c7bdf366…`,
`67b9607b…`). `git diff` against `4135951` touches only the 5 files named in READY §2.

## 2. BREAKS

### B-1 (class 4) · Under on, one unreachable node in the config stops the whole run; off finishes it on localhost

**What happens.** Phase 2 loops over every non-localhost node in `distributed_config.json`
(`run_step3_full_scoring.sh:86-93`, `:230`). Under on, the first node whose `scp` fails ends the run with exit 3
(`run_step3_full_scoring.sh:239-245`). Under off the same failure is swallowed (`:247`). The coordinator then sends the jobs,
the jobs on the down node fail, and the coordinator retries them on localhost (`scripts_coordinator.py:740-741`,
`:1068-1111`). The localhost worker reads the chunk the generator just wrote, so its bytes are correct, and the 4b worker check
would pass them (`full_scoring_worker.py:631-635`).

So an on run with all-correct bytes is refused because a node it did not need is down. The chunk check at the worker
(`full_scoring_worker.py:635`) and the aggregate check (`utils/step2_config.py:548-610`) already stop any stale bytes from that
node. The whole-run stop is not needed for safety. Beta Q4 asked for a stop "for that copy" or a reroute.

**Why it matters today.** CLAUDE.md §3 says the committed config holds the bare-metal rig addresses
(`192.168.3.120/.154/.162`), and those are down while the rigs run Proxmox. In that state every on run with the committed config
exits 3 at the first rig. Off runs still finish via localhost retry. This is a reading of the code plus the §3 record. It is
UNVERIFIED on the live fleet (no ssh was allowed).

**Reproduction** (`docs/drafts/item4_v1/attack4b_logs/repro_down_node.py.txt`; it reuses the 4b suite's own fixture and stubs):

```
CUDA_VISIBLE_DEVICES="" unshare -rm bash -c 'mount -t tmpfs tmpfs /dev/shm && \
  python3 -B docs/drafts/item4_v1/attack4b_logs/repro_down_node.py.txt "$PWD"'
```

The config has localhost, `stubnode` (scp works) and `downnode` (scp and ssh fail). Generation B, the suite's pin B, chunk
size 20, 2 jobs. The ramdisk preload, ssh, scp and the coordinator are stubs.

| Mode | rc | Dispatched | Line |
|---|---|---|---|
| on | 3 | no | `ERROR: [item 4b] chunk transfer to downnode failed (--step2-apply on); stopping before dispatch` (`attack4b_logs/shell_on.log.txt:66`) |
| off | 1 (later: the stub coordinator makes no run dir) | yes | `[stub coordinator] dispatched` (`attack4b_logs/shell_off.log.txt:68`) |

The on jobs were bound (`shell_on.log.txt:42`). The off rc 1 comes from the stub, not from the shell.

**Hit-rate link.** None directly. An on arm that cannot run cannot be paired against off on the same unseen draws, so the
walk-forward on/off measurement of item 4 cannot be taken while any configured node is down.

**Suggested fix (for the lead; not made here).** Make the transfer stop per node: under on, drop a node whose scp failed from
the coordinator's node list, or skip it and let the worker check plus the localhost retry carry its jobs. A gate: one down node
and one good node under on, so the run reaches dispatch and the aggregate passes.

Evidence sha256:

    ac6734e1c3f3de060573c22bf42f269f667d647e5a455d6c5e16f96b79fe8e3e  attack4b_logs/repro_down_node.py.txt
    8a6b7a1ce8f8755c9a9518c9621ac78ac813a3db88e0cf396f3b2b92840f813a  attack4b_logs/shell_on.log.txt
    f6017d2b2f7fe9637b63eff38b18c7ba087807e730b30267df51c6acad218213  attack4b_logs/shell_off.log.txt

## 3. What I tried that held (no break)

- **Off unchanged (class 1).** No off job gets the new args: binding runs only when `scorer_config_json is not None`
  (`generate_step3_scoring_jobs.py:427`). The worker branch runs only if a delivery or a binding arg is present
  (`full_scoring_worker.py:627`). The off load path is the old function, split with the same body (`:176-204`). The aggregate
  check runs only for `STEP2_APPLY == "on"` (`run_step3_full_scoring.sh:360`), and the sidecar only when the summary is set (`:462`).
- **Stale or foreign chunk at the worker (class 2).** The worker hashes the bytes it then parses (`full_scoring_worker.py:634-635`,
  `:669-670`), so there is no gap between check and read. A half-bound job is refused (`:629-632`).
- **Stale, partial, extra or other-job results at the aggregate (class 2).** Every job's file must be present, every row must carry
  `{pin, chunk}` equal to that job's, the seed multiset must equal the chunk's, and no unnamed `chunk_*.json` may be present
  (`utils/step2_config.py:566-606`). The aggregate reads the same glob in the same dir (`run_step3_full_scoring.sh:341`, `:414`).
  A result from another job carries another chunk sha, so it is refused. Duplicate seeds compare as a multiset (`:578`, `:600`).
- **Different pin at Step 5 (class 2).** Every row's pin digest must equal the supplied pin's (`utils/step2_config.py:520-545`;
  `meta_prediction_optimizer_anti_overfit.py:3308`). Step 5 fits on the same `--survivors` file it checked (`:3465`, `:3550`).
  The compare-models children re-check (`:308-310`).
- **Old or mixed rig code.** A rig with a pre-4b worker rejects `--chunk-sha256` (argparse). A rig with the new worker but the old
  `utils/step2_config.py` raises ImportError inside the branch, which is not caught (`full_scoring_worker.py:628`, `:636`), so it
  exits nonzero with no rows. Both fail closed, and the coordinator retries on localhost. Read, not run.
- **NPZ fallback.** `load_survivors` falls back to a JSON sibling only when the NPZ is missing (`utils/survivor_loader.py:158-167`).
  The pin check has already hashed the NPZ, so it exists.
- **Labels (class 3).** No 4b line touches `holdout_hits`, `holdout_quality` or `holdout_features`. The worker parses the same
  bytes with the same function.

## 4. NOTES (not breaks)

- N-a. Phase 4 picks the run dir by mtime (`run_step3_full_scoring.sh:274`). The aggregate picks it by name (`:336-341`). Both
  modes, not changed by 4b. Under on, the check runs on the dir that is aggregated, so a mismatch is refused or is the same pin and
  chunk.
- N-b. A rig job that times out can leave its worker running. Phase 4 then pulls whatever file is there (`:291`). A half-written
  file makes the on aggregate refuse ("not JSON"). This needs a timeout mid-write, an outside event.
- N-c. Recorded and unchanged: histories not bound; the TOCTOU re-read after `check_aggregate`; a refused aggregate leaves the older
  `survivors_with_scores.json` (Step 5 still requires the pin on every row); error rows stamped (N5). READY §5.
- N-d. Test gap: no gate has a mix of one down node and one good node under on (the B-1 case).
- N-e. I did not re-run the 4b suite or the other suites. Their results are as READY §3-4 reports.

`data/` does not exist in this worktree. No `.py` is under `data/`. Scratch is under git-ignored `logs/attack_item4b/`.
