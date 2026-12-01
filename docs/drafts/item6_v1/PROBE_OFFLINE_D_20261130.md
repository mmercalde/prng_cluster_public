# PROBE · Can a loop clone be made fleet-offline by files? (item 6, lane D, first task)

2026-11-30. Team Alpha build agent, item 6 lane D (s23d). Worktree = main `2eb65de`. CPU only
(`CUDA_VISIBLE_DEVICES=""`). No rig, no ssh reached the network, no real run, no pipeline, no relay.
Synthetic draws only (60 rows, random values, never printed). Nothing committed or pushed.

**Yardstick.** This probe measures transport and verification paths only. It says nothing about hit rate
against `k/1000` on unseen draws (UNAVAILABLE here).

## Prior record

Searches (scope `S` of the plan, `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
docs/exchange/`, this worktree, `/bin/grep -rlE`):

| Pattern | Hits read | Label |
|---|---|---|
| `execution_set_nodes\|execution-set-nodes\|declared_nodes` | `docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md` (contract: partial set must be explicit; WATCHER and CLI share the resolver); Beta R3 Q4 | ALREADY RECORDED (contract); the loop use NEW |
| `offline\|zero.node\|local-only` | plan v4 §3.11, L41; Beta R3 Q4 (`docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md`, Q4) | ALREADY RECORDED (Beta measured the resolver part) |

Documents that decide the subject: Beta R3 Q4 (zero-node manifest still resolves three remote targets; empty
explicit set refused; asks for an explicit local-only set that keeps real P0.5 verification); plan v4 §3.11 and
L41; owner `OWNER_RULING_item6_build_after_r3_20261130.txt` (R3 LIVE points are required gates).
Not searched: host outside the lane dirs, ser8, private repo, project files outside the repo, other agents'
worktrees (lane D is blind to A, B, C, G, N by instruction).

## What was run

One fresh process per leg (the execution set freezes once per process). Each leg used its own `git clone` of this
worktree at `2eb65de` under `/home/michael/agent_lanes_20261130/s23d_item6D/probe_offline/clones/<leg>`.
Observers, which decide nothing: `ssh`/`scp` shims first on `PATH` (log, exit 255); `sys.addaudithook` logging
every `subprocess.Popen` and `socket.connect`; the progress writer replaced by a recorder so the shared
`/tmp/cluster_progress.json` was not touched. Real code kept: `execution_set.resolve_execution_set` and its
freeze, `WatcherAgent.run_step(6)` with `_ensure_execution_set`, `_run_preflight_check` → `PreflightChecker`,
P0.5 (`p05_freeze_dataset`, verification targets, `fleet_preflight`, `write_run_provenance`), argv build, `Popen`.
The loop's pin is imitated by freezing the synthetic publication before `run_step` (plan §3.4). Step 6's script
in each clone is a stub that records its argv and exits 0 (dispatch boundary only). Step 6 is the step the loop
runs every cycle, and its manifest declares `lottery_history` (`agent_manifests/prediction.json:180`), so P0.5 runs
for it (`agents/watcher_agent.py:499`, `:2263`).

Driver and setup: `probe_offline_D_20261130/probe_driver.py.src`, `setup_probe.sh.src` (stored as `.src`, no
untracked `.py`). Raw results: `probe_offline_D_20261130/<leg>.json`, `shim_<leg>.log`, `SHA256SUMS`.

## Results

| Leg | Clone files | Params | Resolved set | Preflight | P0.5 | Dispatch | ssh shim calls | socket connects |
|---|---|---|---|---|---|---|---|---|
| R-a | as committed | — (resolver only) | 4 nodes, 3 remote | — | — | — | 0 | 0 |
| R-b | + zero-node `dataset_provisioning.json` | — | 4 nodes, 3 remote (Beta R3 Q4 reproduced) | — | — | — | 0 | 0 |
| R-c | as committed | `declared_nodes=[]` | **refused** "explicit execution set ... names no nodes" | — | — | — | 0 | 0 |
| R-d | as committed | `declared_nodes=["localhost"]` | 1 node, local, `remote_execution` false | — | — | — | 0 | 0 |
| W-1 | + zero-node manifest | `{}` | 4 nodes, 3 remote | **BLOCKED** `SSH unreachable: [.122, .156, .164]` (HARD) | not reached | none | **6** (3 `echo OK`, 3 `rocm-smi`) | 0 |
| W-2 | + zero-node manifest | `{"execution_set_nodes": "localhost"}` | 4 nodes, 3 remote: the key is **dropped** | BLOCKED, same | not reached | none | 6 | 0 |
| W-3 | + zero-node manifest, **Step 1 manifest declares `execution_set_nodes: null`** | `{"execution_set_nodes": "localhost"}` | 1 node `localhost`, `remote_execution` false | passed, zero remote nodes | **local verification ran** (`bash -lc` stat + sha256sum on target), provenance `fleet_status PASS`, `[localhost PASS]` | Step 6 child launched; `--lottery-history` = the frozen abs version path | **0** | **0** |
| W-4 | `rig_profiles_config.json` cut to the local node | `{}` | 1 node local | passed | local verification PASS | launched | 0 | 0 |
| W-5 (control of W-3) | as W-3; version file changed **after** the freeze | as W-3 | 1 node local | passed | **FAIL BEFORE DISPATCH** `DIGEST MISMATCH on node localhost` | **none** | 0 | 0 |

Anchors: drop of an undeclared key, `agents/watcher_agent.py:1914` (step-scoped filter in
`_step1_declared_params`); set read, `:1964-1975`; preflight after the freeze, `:2097-2112`; P0.5 targets from the
set, `:2297-2306`; `fleet_preflight`, `:2325`; local verification path `miner/dataset_authority.py:757-758`; empty
explicit set refused, `execution_set.py:593-597`; `None` kept off argv, `agents/watcher_agent.py:2614-2615`.

## What this says (facts, with limits)

1. **Files alone in the plan's form do not make a clone offline.** A zero-node provisioning manifest leaves three
   remote targets (R-b), and through the real `run_step` the WATCHER preflight then tries ssh to all three (W-1).
   This repeats Beta R3 Q4 on the full `run_step` path, not only the resolver.
2. **Loop params alone cannot ask for a local-only set at `2eb65de`.** `execution_set_nodes` is not a declared
   Step 1 default (`agent_manifests/window_optimizer.json` default_params has no such key), so the step-scoped
   filter drops it (W-2).
3. **An explicit local-only set works and keeps real P0.5 local verification** when the Step 1 manifest declares
   `execution_set_nodes` (default `null`) and the loop passes `"localhost"` (W-3). The resolver, the freeze, the
   preflight, P0.5 and the fail-before-dispatch decision are the real code. W-5 shows the local verification is
   real: a changed file refuses before dispatch. Zero shim calls and zero socket connects in W-3 are backed by the
   preflight record, the P0.5 provenance record and the recorded dispatch (Beta R3 Q4: a zero count alone is not
   proof).
4. W-4 also works but edits the tracked fleet definition and gives an **implicit** one-node set; it does not meet
   "a partial set must be explicit". Not recommended.
5. Side effect seen: with a remote set, Step 3's preflight would run `ramdisk_preload.sh` locally on a failed ramdisk
   check (`preflight_check.py:373-384`, `:603-630`). The harness therefore checks the offline precondition and
   aborts before any Step 3 dispatch if the set is not local-only.
6. Observed, not judged: the Step 6 argv carried `--k 20` twice (W-3, W-4 dispatch records). UNVERIFIED whether
   this is recorded; it is outside lane D's files.

## What the harness and the build need (proposal; the current algorithm stays the default)

- **Manifest key (owner hand-lands, lane E fragment):** `agent_manifests/window_optimizer.json` default_params
  `"execution_set_nodes": null`. Default `null` is dropped from argv (`agents/watcher_agent.py:2614-2615`) and gives
  `declared_nodes=None` (`:1964`), so every non-loop run is unchanged. With a value, Step 1's child gets the same
  declaration (`--execution-set-nodes`, `window_optimizer.py:1737`, `:2037`), so WATCHER and the child resolve
  the same set.
- **Loop (lane A interface, not built here):** the loop puts the workspace's declared set into each step's params
  as `execution_set_nodes`. `scripts/make_loop_workspace.py` writes it into `loop_workspace.json`
  (`"execution_set_nodes": "localhost"`), so it comes from a file in the clone, not from a flag typed per run.
- **Until the key lands in `agent_manifests/`:** `make_loop_workspace.py --offline-local` writes the one key into
  the **clone's** Step 1 manifest and records the clone delta (path, sha256 before and after) in the marker. L41
  asserts that the clone's only tracked delta is that one key, and that the set the run froze is local-only.
- **L41 / L09 / L25 / L28 precondition:** each normal-entry leg reads the P0.5 provenance record (`fleet_status`,
  node list = `[localhost]`, verified on target), the frozen set (`remote_execution` false), the preflight record,
  and the leg's dispatch or refusal, before it asserts zero shim calls and zero non-loopback connects.

Limits: one step (Step 6) was driven through `run_step`; Steps 1, 3 and 5 were not. The Step 6 child was a stub.
`run_pipeline` and `--loop` were not run (no loop code exists at `2eb65de`). The audit hook sees connects made by
this Python process only; a child process is covered by the ssh/scp shims and by the stub, not by the hook.
