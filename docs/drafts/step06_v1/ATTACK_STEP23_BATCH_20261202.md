# ATTACK: combined Step 2-3 fault batch (s50c: s42a + s45f + s43r + s43b + C5 + C1), s54x, 2026-12-02

Agent s54x (attack; did not write any of the build). Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-121140-s54x_step23batchattack`,
HEAD `d6b4235`, with `STEP23_BATCH_COMBINED_20261202.patch` then `WATCHER_HANDDOWN_V2_20261202.patch` applied by `git apply`
(both applied; one whitespace warning, as s50c reports). Nothing committed or pushed. No pipeline, GPU or rig job, no ssh to a
rig, no relay. CPU only (`CUDA_VISIBLE_DEVICES=""`). No product code written.

Owner ruling for this work (main tree, read only, read this session):
`logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first." Also read:
`OWNER_RULING_file_hash_policy_20261202.txt` (entries 07:48 to 11:56).

These are plumbing faults: which addresses Steps 2-3 reach, which ramdisk copies are trusted, which results are collected. Nothing
here says anything about TFM's hit rate.

## Prior record

**1. Searches run** (this session, worktree root). Scope `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`, command
`/bin/grep -rl -i -E -- PATTERN $SC`; hit lines then read with `/bin/grep -n` or `sed`:

| Pattern | Files hit | Read as |
|---|---|---|
| `_RAMDISK_NODES_KEY\|_RAMDISK_NODE_LIST\|_RAMDISK_DOWN_NODES\|_RAMDISK_VERIFIED_NODES` | none | uncommitted work only |
| `TFM_RIG_SET_ID\|handdown_set_id\|TFM_RIG_PROFILE` | none | uncommitted work only |
| `ramdisk_dispatch_config\|step2_dispatch_nodes` | none | — |
| `per-study-results\|worker_sha256_by_host`, `survivors_sha256` | none | — |
| `run_full_scoring` | `PROJECT_FILE_CATALOG.md:948`; `PROPOSAL_S172_RANGE_MINER_v1_4_4.md`; five `PROPOSAL_Unified_Agent_Context_Framework_v3_2_*`; `exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md:73` | catalog `:948` lists `run_full_scoring.sh` as **superseded by** `run_step3_full_scoring.sh`; the others name it in passing |
| `CM_ready_rm\|refresh_remote_headroom` | none | — |
| `unbound variable\|LD_LIBRARY_PATH` | `TB_RULING_REQUEST_ROCR_ISOLATION_S149.md`, `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md` | ROCm env lists; other subject (as s50c found) |
| `two runs at once\|same step dir\|/dev/shm/prng/step3` | CHAPTER_4 / CHAPTER_9 / CHAPTER_12 chapters and audits, `PROPOSAL_Infrastructure_Improvements_v1_0.md`, X-ITEM4-STEP2 R1/R2, X-ITEM4C R1 | `CHAPTER_4_AUDIT.md:74`, `:195`, `:215` and `CHAPTER_9_AUDIT.md:215` name the path; `X-ITEM4-STEP2_R1_BETA_REVIEW.md:41` is a test writing the shared ramdisk. None records two runs racing the cache |
| `LATEST_RUN\|ls -td`, `s54x\|s50c\|s43r\|s43b\|s45f` | none | — |

Also read in full, outside that scope: `READY_STEP23_BATCH_20261202.md` (s50c), `ATTACK_STEP23_AUTO_20261202.md` (s43x),
`ATTACK_STEP23_FAULTS_20261201.md` (s37x, findings tables and sections 0-4); and the parts named below of `READY_RAMDISK_20261202.md`
(s43r §2, §4), `READY_STEP23_AUTO_20261202.md` (s42a §5), `READY_B17_20261202.md` (s43b, `:104`).

**2. Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60`: Step 0-6 blockers (1) B16 and (2) O-6, "Beta before commit".
- s43r `READY_RAMDISK_20261202.md:188`: "Not addressed: two runs on one host at once (the preload verifies, then the jobs read
  later; a second run can change the cache in between ... not measured)"; `:136` and `:190`: `run_full_scoring.sh` exclusion open;
  `:186`: cost UNVERIFIED on real sizes.
- s42a `READY_STEP23_AUTO_20261202.md:211`: `run_full_scoring.sh:17` "its preload node list now follows the map default (its own node
  list and dispatch not checked)".
- s50c READY §4 last paragraph and FOR BETA 5: `config` + a handed-down set id is refused only in the helper and the coordinator,
  not in the shells or the preload (s45f §1.1 limit). FOR BETA 1-2: the two redefined item 4c gates and five re-aimed mutants.
  FOR BETA 4: rig `worker_sha256` only recorded (s43b Alpha call). §5: the `LD_LIBRARY_PATH` observation.
- s37x N4 (`ATTACK_STEP23_FAULTS_20261201.md:281-284`): shared `/dev/shm/prng/step3` across runs "is recorded"; W4 (mid-run edit).
- s43x H1 / C1 (`ATTACK_STEP23_AUTO_20261202.md` §1.3, §1.6).
- s48d plan §6 (C5 full fix = the coordinator reports its `run_id`), per s50c READY §3.
- Memory `lane-runner-no-env-i`: the Step 2 shell dies on venv activate without `LD_LIBRARY_PATH` (agent memory, not a repo record).

**3. Labels:**

| Item in this report | Label |
|---|---|
| B-1 ramdisk exclusion is a deny-list; a dispatch node the preload never checked gets jobs; reached via the C1 cache under one key after an endpoint edit (Steps 2 and 3, whole scripts) | NEW |
| B-2 two preloads of one step on one host: run A's verified cache is replaced by run B's bytes before A's jobs read it | ALREADY RECORDED (s43r READY `:188`, "not measured"). **Status**; the measurement is NEW |
| W-1 `config` + handed-down set id: addresses reached before the coordinator refuses; WATCHER with no frozen set passes inherited values through | the limit is ALREADY RECORDED (s50c FOR BETA 5, s45f §1.1). What is reached before the stop is NEW (measured) |
| W-2 Step 2 records `survivors_sha256` per trial and never compares it | NEW |
| W-3 three of the five re-aimed item 4c mutants are exact duplicates of existing mutants; the other two add no scenario | NEW (test quality). The re-aim itself is ALREADY RECORDED (s50c FOR BETA 2) |
| N-1..N-9 notes (§2) | marked per note |
| Report section 5 (`LD_LIBRARY_PATH`): CONFIRMED; launch routes named | ALREADY RECORDED (s50c §5); the route list is NEW |
| Anything that changes a ruling | None |

**4. Not searched:** the host beyond the two ruling files named and read-only listings of the main tree's `optuna_studies/`,
`full_scoring_results/`, `scorer_trial_results/` and five ramdisk source files (`ls`, size); rigs and Proxmox hosts (no ssh; their
`/dev/shm/prng` and login-shell behaviour unknown); ser8 archives; the private repository; project files not in the repository
(session handoffs); `docs/drafts/` beyond the files named.

## 0. Result

**One BREAK found (B-1, new) and one recorded BREAK-class item measured (B-2, status).** Three WEAK items, nine notes. Section 5
of the s50c report is confirmed.

| # | Label | Where (read this session) | What | Evidence (`evidence_s54x/`) |
|---|---|---|---|---|
| B-1 | **BREAK** | `ramdisk_preload.sh:30-32`, `:116-128`; `run_step3_full_scoring.sh:470-475`, `:502-503`; `run_scorer_meta_optimizer.sh:251-259` | Exclusion lists only nodes the preload saw fail. A launching env holding the cache under the run's own key (`proxmox\|`) after a map endpoint edit: the preload checks `.122`, dispatch, push and pull go to `.123`, which was never checked. Step 3 rc 0, no WARNING | `results/ns.json` (`s3_stale_samekey`, `s2_stale_samekey`), `results/cache.json` (a) |
| B-2 | BREAK-class, **status** | `ramdisk_preload.sh:22`, `:173-176`; `generate_step3_scoring_jobs.py:240`, `:247` | Run A verifies localhost; run B (another tree) reloads `/dev/shm/prng/step3`; A still lists localhost verified, and its off jobs' history path now holds B's bytes | `results/race.json` |
| W-1 | WEAK | `ramdisk_preload.sh:32`, `:45`; `run_step3_full_scoring.sh:107`, `:173`; `run_scorer_meta_optimizer.sh:98`, `:234`; `scripts_coordinator.py:1418-1422`; `agents/watcher_agent.py:3120-3123` | `TFM_RIG_PROFILE=config` + `TFM_RIG_SET_ID`: before the coordinator's rc 2, Step 3 ran ramdisk ssh/scp, Phase 2 push and control ssh at `.120/.154/.162`; Step 2 ran ramdisk and code push there. WATCHER with no frozen set returns before it drops an inherited id | `results/ns.json` (`*_optout_setid`), `results/handdown.json` |
| W-2 | WEAK | `scorer_trial_worker.py:664`; `run_scorer_meta_optimizer.sh:312-400` | The per-trial `survivors_sha256` is written and never compared with this run's NPZ identity; only tests read it | `results/trace_consumers_grep.txt` |
| W-3 | WEAK (tests) | `tests/test_item4c_history_binding.py:2118-2135`, `:1966-1969` | `CM_ready_rm_local_back_headroom` = `…_local_back_stale`; `…_local_back_watcher` = `…_local_back_partial`; `…_remote_back_watcher` = `…_remote_back_fail` (same pairs, gate, scenario). "62/62 mutants" holds 3 duplicates | `results/item4c_mutant_rows.txt` |
| §5 | CONFIRMED | `run_scorer_meta_optimizer.sh:15-16`; `~/venvs/torch/bin/activate:70`; `~/.bashrc:6-8`, `:121-130` | rc 1, "LD_LIBRARY_PATH: unbound variable", with the variable unset; non-interactive and login non-interactive shells leave it unset | `results/ldpath.json`, `results/ldpath_head_check.txt` |

## 1. Findings

### B-1 BREAK: a node the ramdisk preload never checked still gets jobs (items 2, 6 and 7)

**Mechanism.** s43r excludes nodes by a deny-list. `preload_ramdisk` walks `CLUSTER_NODES` (the source-time list,
`ramdisk_preload.sh:60`, `:167`) and puts a node that fails the sha256 check in `_RAMDISK_DOWN_NODES` (`:109-110`, `:205`). Callers
exclude exactly those nodes (`:116-128`; Step 3 `run_step3_full_scoring.sh:470-475`, Step 2 `run_scorer_meta_optimizer.sh:251-259`;
Step 3 pull `:502-503`). The coordinator then resolves its own node set (`scripts_coordinator.py:1436`, re-point at `:504`). A node
in the coordinator's set that is **not** in the preload's list is neither verified nor down, so it gets jobs, and the run says the
ramdisk is verified.

**How the two lists come apart: the C1 cache under one key.** s50c's C1 key is `"$TFM_RIG_PROFILE|$TFM_RIG_SET_ID"`
(`ramdisk_preload.sh:30-31`). It names the profile, not the addresses the profile resolves to. With no set id (every hand run), an
inherited list made under the same profile name is reused after the map's endpoints change.

Source time only (`results/cache.json`, case a): parent `TFM_RIG_PROFILE=proxmox`, `source ramdisk_preload.sh`, which exports
`_RAMDISK_NODES_KEY=proxmox|` and `_RAMDISK_NODE_LIST=localhost .122 .156 .164`. Then `rrig6600`'s proxmox endpoint is set to
`192.168.3.123`. The child reuses `localhost .122 .156 .164`, and the resolver now says `localhost .123 .156 .164`.

Whole scripts (`results/ns.json`). The real `run_step3_full_scoring.sh` and `run_scorer_meta_optimizer.sh` ran in `unshare -r -m -n`
with the s42t proof world (temp tree bind-mounted over the configured path, private `/dev/shm`). Fake `ssh`/`scp` logged every
argv, and the fake `ssh` runs the preload's sha256 probe on the private ramdisk. The map default was `proxmox` with `.122` → `.123`. The env carried
the inherited cache (`TFM_RIG_PROFILE=proxmox`, `_RAMDISK_NODES_CACHED=1`, `_RAMDISK_NODE_LIST=localhost 192.168.3.122 …`,
`_RAMDISK_NODES_KEY=proxmox|`):

| Run | exit | ramdisk (ssh/scp naming `/dev/shm`) | Phase 2 push | dispatch | collect | printed |
|---|---|---|---|---|---|---|
| `s3_stale_samekey` | **0** | `.122 .156 .164` | `.123 .156 .164` | `.123 .156 .164` | `.123 .156 .164` | "→ 192.168.3.122 ✓ Already loaded (verified)"; no WARNING; coordinator "execution set 99e00770ff26" |
| `s2_stale_samekey` | 1 (stub limit, below) | `.122 .156 .164` | `.123 .156 .164` | `.123 .156 .164` | `.123 .156 .164` (paramiko) | same; no WARNING |

`.123` received jobs (`✗ full_scoring_0001 → 192.168.3.123:GPU0`, then retried on localhost because the fake ssh runs nothing). It
was sent 7 ssh (Step 3) and 5 (Step 2), none of them a sha256 probe. `.122` was sent only the 3 preload ssh. One run used two
address sets: the ramdisk path used the old one and every other path used the new one (item 7). On a real rig, `.123` would run Step 3 off
jobs that read `/dev/shm/prng/step3/train_history.json` and `holdout_history.json` (`generate_step3_scoring_jobs.py:240-248`),
whose content nobody checked: stale data used silently. Step 2 would read the NPZ and histories there the same way. Step 2's exit 1 is the
harness's stub limit, the same one the s42t proof records (`tests/test_step23_auto_proof.py` `_assert_completed`): it printed
"Collected 4 trial results" first.

**Trigger and producers.** The launching environment must hold the three `_RAMDISK_*` names under the run's own key with no set id,
and the map's endpoints must have changed since. Only `ramdisk_preload.sh` itself exports them (`:42-44`, `:56-58`). No committed
script sources it and then starts Step 2 or 3 (`/bin/grep` of the callers, §3). The realistic producer is a person: Step 2's own
refusal tells the operator to `clear_ramdisk 2` (`run_scorer_meta_optimizer.sh:127`), which needs the preload sourced in their
shell. If that shell also has `TFM_RIG_PROFILE=proxmox` exported, every later hand run from it carries the cache. Under WATCHER the
set id is in the key and the pin refuses an edited set (s45f), so WATCHER runs are not exposed. That is why the trigger is narrow,
but the effect is in the BREAK class.

Case b of `results/cache.json` is the same fault without a pin. It is a direct `source` with no profile (key `|`), with the map
default flipped from proxmox to baremetal in between. The child reuses the proxmox list while the resolver now says baremetal. The
only committed direct sourcer without a pin is `run_full_scoring.sh:16-17` (superseded, N-8).

**Turned into a hit-rate prediction:** a run where B-1 fires scores some survivors from history copies nobody checked. If those
are stale, the Step 3 features for those rows come from the wrong draws, so the Step 4-5 inputs differ from a run on verified
copies. Measurement that settles it: one Step 3 off run with a deliberately stale history on one never-checked node versus a
clean run, then compare the aggregates row by row. It needs a rig and was not run here.

**Options, none applied (flag-selectable; the current code stays the baseline):**
1. Allow-list: dispatch (and Step 3 pull) only to the nodes in `_RAMDISK_VERIFIED_NODES`, or have `ramdisk_dispatch_config` also
   drop every config node whose endpoint is in neither list.
2. Key on content: put the resolved list itself in the comparison. The resolve is one `python3 step23_endpoints.py hosts` call
   (`:37`), so re-resolving and comparing costs about that one call.
3. The two launch shells `unset _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY` before `source` (they pin first anyway,
   `run_step3_full_scoring.sh:107-118`, `run_scorer_meta_optimizer.sh:98-109`).

### B-2 BREAK-class, status: two preloads of one step on one host (item 2, race)

ALREADY RECORDED (s43r READY `:188`, "not measured"); measured here (`results/race.json`, `unshare -r -m`, private tmpfs on `/dev/shm`,
localhost only, `TFM_RIG_PROFILE=config` with a localhost-only config):
- Run A (tree A) `preload_ramdisk train_history.json holdout_history.json`: rc 0, `_RAMDISK_VERIFIED_NODES=" localhost"`; A's train
  sha256 starts `9dfd5e4a5d3e70ad`.
- Run B (tree B, other bytes) preloads the same step: rc 0. Standalone mode, `rm -rf /dev/shm/prng/step3/*` and copy
  (`ramdisk_preload.sh:178-188`).
- A's off jobs read `/dev/shm/prng/step3/train_history.json`, which now starts `63e2dad1b262e5b1` (B's). A still lists localhost
  as verified.

The `.ready` + sha256 check closes the window **during** B's reload: between B's `rm -f .ready` (`:178`) and its `touch` (`:188`),
A's check fails, and after the `touch` the hashes are B's, so the check fails again. Either way A fails closed. The hole is after
A's check (time of check to time of use). The ramdisk folder is keyed only on the step number (`:22`), not on tree or run, and B16 makes runs
from separate trees ordinary. The off Step 3 worker does not check history bytes; on jobs do (item 4c, on-only dir). Possible
closure, not applied: a per-run or per-tree subfolder, or an off-path byte check in the worker as item 4c does for on.

### W-1 WEAK: opt-out with a handed-down set id reaches the config addresses before it stops (item 1)

The limit is recorded (s50c FOR BETA 5). Measured (`results/ns.json`, real set id from `handdown_set_id` of the tree's proxmox set,
`a247b4331814…`):

| Run | exit | reached before the stop |
|---|---|---|
| `s3_optout_setid` | 2 (coordinator: "TFM_RIG_PROFILE=config … with TFM_RIG_SET_ID handed down by WATCHER … Refused.") | ramdisk preload ssh + scp to `.120 .154 .162` (5 ssh, 1 scp each), Phase 2 chunk push and control `mkdir` there |
| `s2_optout_setid` | 2 (same line) | ramdisk preload and the code push (`scp survivor_scorer.py …`) to `.120 .154 .162` |

So the shells' `config` branches (`run_step3_full_scoring.sh:107`, `:173`; `run_scorer_meta_optimizer.sh:98`, `:234`;
`ramdisk_preload.sh:32`/`:45`) send files to addresses outside WATCHER's set before the coordinator refuses. In standalone mode the
preload also runs `rm -rf /dev/shm/prng/stepN/*` on each node it reaches (`:208`). Under the boot-selector model the config address
of a Proxmox-booted rig is down, so on today's fleet those calls fail. Under WATCHER the hand-down overwrites `config`
(`agents/watcher_agent.py:3124-3128`), so this needs a hand run that inherited `TFM_RIG_SET_ID`.

Related, by measurement (`results/handdown.json`): with no frozen set, `_hand_down_rig_profile` returns at `:3120-3123`, **before**
`env.pop("TFM_RIG_SET_ID")` (`:3129`). An inherited `TFM_RIG_PROFILE=config` and a stale `TFM_RIG_SET_ID` reach the child unchanged,
which is the case above. On the WATCHER path `_ensure_execution_set` runs first (`agents/watcher_agent.py:2112`) and blocks the step
if it cannot freeze, so "no frozen set" needs `_peek_execution_set` to fail its import (`:3118-3119`). Suggested, not applied: drop
the inherited id (and `config`) before the early return, and refuse `config` + id in the two pin blocks, which already run the
helper on every other value.

Retry and resume (by reading): `_ensure_execution_set` returns the process's frozen set (`:1950-1952`), so a WATCHER retry hands down
the same id. After a map edit between attempts, every retry refuses (rc 2): fail closed. A resume is a new process and freezes from
the files at that time. Neither the Step 2 pin nor the Step 3 output records the set id, so a Step 3 resumed under another set than
Step 2's cannot be told apart later (N-6). Steps 1 and 4-6: the hand-down runs only for `step in (2, 3)` (`:3157`). The others get
`os.environ.copy()` (`:3155`), and no Step 1/4/5/6 code reads `TFM_RIG_*` (`/bin/grep -rn` over `*.py`/`*.sh`/`*.json`, tests and
docs excluded: only the two shells, the preload, `step23_endpoints.py`, `scripts_coordinator.py` and WATCHER). No finding there.

### W-2 WEAK: the B17 trace is recorded and not used (item 3)

`scorer_trial_worker.py:660-665` writes `worker_path`, `worker_sha256`, `survivors_path` and `survivors_sha256` into each result. The
Step 2 collection gate (`run_scorer_meta_optimizer.sh:321-371`) binds results by trial number and params only. The pin check
(`:390-400`) compares `worker_sha256` for results whose `hostname` is this host's, and only in `pin` mode. Nothing compares
`survivors_sha256` with the NPZ identity bound at the start (`INPUT_IDENTITY`, `:80`). `/bin/grep` finds no non-test reader
(`results/trace_consumers_grep.txt`). A trial scored on other NPZ bytes, for example a rig whose copy changed after the preload's
check (B-2 on a rig), is accepted. The owner's hash policy (07:55: "A step that checks whether a file is "the right one" checks by
hash") and Q3 at 10:57 ("Fail") bear on this. Whether the collection should refuse on a mismatch is the owner's call. The check
itself is one comparison per result.

### W-3 WEAK (tests): the five re-aimed item 4c mutants (item 2, last part)

`results/item4c_mutant_rows.txt` (parsed from `tests/test_item4c_history_binding.py:2118-2135`):
- `CM_ready_rm_local_back_headroom` has the same pairs (`RM_LOCAL`), gate (`G1.stale_default_ramdisk_not_read`) and scenario
  (`sc_shell(...("stale",))`) as `CM_ready_rm_local_back_stale`. `…_local_back_watcher` is identical to `…_local_back_partial`, and
  `…_remote_back_watcher` to `…_remote_back_fail`. `…_both_back_headroom` and `…_both_back_noskip` apply `RM_LOCAL + RM_REMOTE` on
  gates the single-pair mutants already kill.
- **Is anything they used to catch now uncaught?** At the line level, no. The two mutated lines (`RM_LOCAL` `:1966-1967`, `RM_REMOTE`
  `:1968-1969`) are each still killed by a G1 gate, and s50c's lane shows 62/62 killed. What no gate exercises any more is the
  outcome of a reinstated `.ready` removal **followed by** a headroom-skipped or WATCHER-partial off run. By reading s43r's code,
  that outcome is now "node left out" (remote, `ramdisk_preload.sh:169`, `:109`) or an ERROR stop (localhost under headroom,
  `:169` then `:233-236`), where before s43r it was mixed bytes. That costs capacity or stops the run; no stale data is used.
  The two redefined `RD.refresh_*` gates (`:1081-1084`) check the stale case, not this one.
- Effect: the reported mutant count holds three duplicates. Each added mutant should either target its named scenario or be
  dropped from the count.

### §5 of the s50c report: CONFIRMED (item 8)

`results/ldpath.json`. The text of `run_scorer_meta_optimizer.sh:1-16`, cut verbatim and identical at `d6b4235`
(`results/ldpath_head_check.txt`), was run under bash:
- `LD_LIBRARY_PATH` unset: rc **1**, "activate: line 70: LD_LIBRARY_PATH: unbound variable"; line 17 not reached.
- set to a value, or set to empty: rc 0. Only "unset" fails, because `${LD_LIBRARY_PATH}` under `set -u` trips only on an
  unset variable.

Where the variable comes from: only `~/.bashrc:121`, `:123`, `:130`, **after** the interactive guard at `~/.bashrc:6-8`
(`*) return;;`). `/etc/environment` has only `PATH`, and no `/etc/profile.d` file sets it (read this session). Measured: `bash -c`
→ UNSET; `bash -lc` (login, non-interactive) → UNSET; `bash -ic` (interactive) → set.

Launch routes:

| Route | `LD_LIBRARY_PATH` | Step 2 |
|---|---|---|
| WATCHER started from an interactive shell (VM101 web terminal at `127.0.0.1:7681`, desktop terminal) with `nohup` | inherited; WATCHER copies its env to Step 2 (`agents/watcher_agent.py:3155`, `:3175`) | runs |
| WATCHER or Step 2 started by `ssh <vm101> '<cmd>'` (non-interactive) | unset | **exits 1 at line 16** |
| `qm guest exec` + `su - michael -c '…'` (CLAUDE.md §0 route; login, non-interactive) | unset | **exits 1** |
| `chapter_13_triggers.py execute_standalone` (`:773`, `subprocess.run` with no env) | whatever its own parent had | as its parent |
| cron or systemd | unset | would exit 1. None configured today: `crontab -l` "no crontab for michael"; only `sunshine.service` in `~/.config/systemd/user/` |
| harness or lane runner with `env -i` (s50c's first group-1 attempt) | unset | exits 1 |

Step 3 is not affected: `run_step3_full_scoring.sh` has `set -e` only (`:59`) and does not source `activate`. Pre-existing at HEAD.
The fix s50c offers (`set +u; source …; set -u`) is the one used elsewhere.

## 2. Notes (checked, no finding unless marked)

- **N-1 one profile across all paths, with a down node (item 7).** `s3_down156` and `s2_down156` (`results/ns.json`): map default
  proxmox, and the fake probe for `.156` returns a wrong hash. Every address is in `{.122 .156 .164}`. `.156` gets a WARNING, and the
  written dispatch config is `['localhost', '192.168.3.120', '192.168.3.162']` (config names; `.154` dropped through the map). The
  coordinator dispatched only to `.122/.164`, and the Step 3 pull skipped `.156`, with rc 0. `.156` still receives the Phase 2 chunk
  push and control ssh (Step 3), and the code push plus a collection connect (Step 2, s43r READY `:190`).
- **N-2 merged dispatch line (item 4).** `run_scorer_meta_optimizer.sh:259` `--preserve-paths --local-tree launch
  "${STEP2_RAMDISK_CONFIG[@]}"`. Both flags took effect in `s2_down156`: the written config excludes `.156`, and the 4 localhost
  trials ran the tree's stub (`workers_local: 4`). Empty array under `set -euo pipefail` on bash 5.1.16 expands to nothing, rc 0
  (`results/misc.json`). On bash < 4.4 the same expansion fails under `set -u`; VM101 is the only host that runs this shell (by
  reading). A failure of `ramdisk_dispatch_config` under `set -e` stops the script through the assignment at `:253` (fail closed).
- **N-3 C5 (item 5).** No finding. Phase 4's glob matched only the run folder in both Step 3 runs (`scripts_run_manifest.json` sits
  inside it). An empty value gives "No run directories" rc 1 (`run_step3_full_scoring.sh:557-560`). A relative value works because
  the heredoc has the shell's cwd. The two edited harnesses (item 4b `run_aggregate`, selftest H3) build one folder, so they never
  could see a second pick; the s50c gate and mutants do. What is left is Phase 4's own mtime choice (`:488`), whose full fix is
  recorded (s48d plan §6).
- **N-4 C1 key cases (item 6).** A profile or set id that differs from the inherited key → re-resolve (s50c gate (a)-(d)); key unset
  → dropped (`:31`, `<none>`); nested shells keep the key. The same key with a changed map is B-1.
- **N-5 cost of the check (item 2).** `sha256sum` of 1 GiB on VM101: 5.28 s (`results/cost.json`). Today's sources total about
  129 kB (NPZ 4,398 B; read-only `stat` of the main tree). Per remote node the preload sends 3 ssh on a hit (headroom, mkdir,
  probe; `s3_stale_samekey` `.122`: exactly 3). On a miss it sends 4 more ssh (rm `.ready`, rm, touch, probe) plus one scp per file.
  Real NPZ sizes and CT CPU speed: UNVERIFIED.
- **N-6 a correct node left out (item 2).** UNVERIFIED on the CTs. The probe compares the remote stdout byte for byte
  (`ramdisk_preload.sh:97-99`), so a rig login that prints to stdout for non-interactive ssh would leave a correct node out every
  run (fail closed, WARNING printed). Pre-existing, unchanged by the batch: `:221` (`ssh … rm -f .ready` with no `|| true`, same line
  at HEAD) runs inside `preload_ramdisk`, which both callers run as a plain command under `set -e` (Step 3 `:59`/`:122`, Step 2
  `:15`/`:114`). A rig that answers the earlier ssh and then dies during its copy stops the whole step, where the comment says
  "non-fatal".
- **N-7 B17 (item 3).** HEAD's worker ignores unknown flags (`else: i += 1`; `results/misc.json`), so a rig still running the old
  worker writes its result flat. The job fails its `expected_output` check and is retried on localhost (s43b §4); the flat file is
  never collected and never deleted. `STUDY_NAME` has one-second resolution (`run_scorer_meta_optimizer.sh:145`). Two Step 2 runs
  from different trees in the same second share a rig's study folder, and the binding makes the run fail closed (foreign or
  duplicate, exit 4). The per-study folder of an aborted run is never removed on a rig, because `rmdir` runs only after a
  collection (`coordinator.py:2693`): disk only. Pin exit 5 checks localhost only, in `pin` mode only (Alpha call, s50c FOR BETA 4).
- **N-8 `run_full_scoring.sh` (superseded, `docs/PROJECT_FILE_CATALOG.md:948`).** Its preload follows the map, `localhost .122 .156
  .164`, while its own chunk push list (`:52-59`, cut and run) is `.120 .154 .162`, and it dispatches through `coordinator.py` with
  no frozen set. Two address sets in one script. ALREADY RECORDED as unchecked (s42a §5, s43r §2.4); measured here
  (`results/cache.json` c). It is referenced by `complete_whitepaper_workflow_with_meta_optimizer.py:291`.
- **N-9 `preflight_check.py:629-632`** runs `bash ramdisk_preload.sh <step>` as a program. At source time it now resolves the map, then
  loads nothing. Its "remediation" was a no-op before too; with the batch, a missing map makes it return non-zero. By reading;
  pre-existing behaviour otherwise.

## 3. What I ran, guards, limits

- **Reproducer:** `docs/drafts/step06_v1/evidence_s54x/s54x_repro.py` (sha256 `c133cc3bd0f81cf9…`), cases `ns cache race ldpath
  handdown cost misc`, **each run once, all seven at the same time, 12:21:35 to 12:21:44** (2026-12-02). The `ns` case is the only
  one that starts `scripts_coordinator.py` (through the shells): six whole-script runs, 12:21:36 to 12:21:44. An earlier launch at
  12:21:28 ran nothing: the redirect target `logs/` did not exist in this worktree, so the shell failed before Python started
  (output above). No other repeat run.
- **Harness bug, reported:** `results/ldpath.json` field `head_at_HEAD_identical: false` is wrong. My `sh()` helper keeps only the
  last 6000 characters, so the comparison read the wrong lines. A direct `diff` shows lines 1-16 identical at `d6b4235`
  (`results/ldpath_head_check.txt`).
- **Namespace runs** reuse `tests/test_step23_auto_proof.py` (s42t, as patched) helpers and stubs by import. The fake `ssh` is mine,
  with one change: the probe answers a wrong hash for hosts in `S54X_BAD_HOSTS`. The stdout and netlog of each run are copied to
  `results/ns_stdout/`.
- **Suites:** none run. No suite file was touched. The build's suites were run by s50c (§7 there).
- **Guards:** before and after, md5 of this worktree's `git status --porcelain` and of `ls -la` of the main tree's `optuna_studies/`,
  `full_scoring_results/`, `scorer_trial_results/`: equal (`results/s54x_guard_before.txt`, `s54x_guard_after.txt`).
  `/dev/shm/prng` absent before and after. `pgrep -af scripts_coordinator.py` after: none. Sandboxes are under the git-ignored
  `logs/s54x/`; the race and namespace cases mounted private tmpfs on `/dev/shm`. Nothing written in `~/distributed_prng_analysis`,
  `~/skipsw_run_*`, `/dev/shm/prng` or `~/miner_staging`.
- **Checksums:** `evidence_s54x/SHA256SUMS`.
- **UNVERIFIED (no fleet):** real ssh/scp to `.122/.156/.164`; CT login stdout; real `sha256sum` cost on CT CPUs and real NPZ sizes;
  whether any rig's `/dev/shm/prng` holds stale copies today; a real WATCHER Step 2/3 run with the V2 hand-down; real paramiko
  collection from a per-study folder.

## FOR BETA (adds to s50c's list)

1. B-1: the deny-list plus a cache keyed on the profile name lets a never-checked node take jobs. Options 1-3 in §1, owner's choice.
2. B-2 (status): the measurement for s43r's "not measured" row.
3. W-1, W-2, W-3 as above.

## Questions for the owner

1. **B-1.** Should Steps 2-3 dispatch only to nodes whose ramdisk copies verified in this run (an allow-list)? The alternative is
   to keep today's exclusion and make the preload's cached list follow the resolved addresses.
2. **W-2.** Should Step 2's collection refuse a trial whose recorded `survivors_sha256` differs from this run's NPZ (hash policy,
   Q3 "Fail")?
3. **§5.** Land the two-line `set +u; source …; set -u` fix with this batch, or separately?
