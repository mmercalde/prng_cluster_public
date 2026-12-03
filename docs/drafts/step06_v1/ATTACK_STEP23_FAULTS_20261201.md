# ATTACK: s36a Step 2-3 faults build (B16, O-6), s37x, 2026-12-01

Attack agent s37x. I did not write the code under attack. Target: the uncommitted s36a build in
`/mnt/scratch/tfm_worktrees/sub/20261201-192617-s36a_step23fix` (base `75dc413`) and its report
`docs/drafts/step06_v1/READY_STEP23_FAULTS_20261201.md` there. The build was brought into this worktree with
`git -C <s36a> diff | git apply` (4 files, 221 insertions, 12 deletions, the same as s36a's `--stat`), plus its untracked
`step23_endpoints.py` and `tests/test_step23_runtree_endpoints_build.py`, plus the s36b proof file
`tests/test_step23_runtree_endpoints_proof.py`. Nothing is committed. Owner ruling for this work, read-only in the main tree:
`logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`, verbatim: "lets fix the two known step 2-3 faults- first."
Its effect line: "Nothing lands without the owner yes."

These are plumbing faults. Nothing here says anything about TFM's hit rate or whether TFM works.

## Prior record

**Searches run** (`/bin/grep -rl -- PATTERN`, then the hit lines were opened and read with `/bin/grep -n` or `sed`).
Scope for every row: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.

| # | Pattern | Files hit |
|---|---|---|
| S1 | `B16` | CHAPTER_13_AUDIT, CHAPTER_13_LIVE_FEEDBACK_LOOP, CHAPTER_14_AUDIT, CHAPTER_14_TRAINING_DIAGNOSTICS, CHAPTER_CORRECTIONS_REPORT_20261111, TODO_CONSOLIDATED. Only `TODO_CONSOLIDATED.md:60` is this subject; `:404` and the chapter hits are TODO_SELFPLAY B16-B19, another item with the same label |
| S2 | `O-6` | CHAPTER_4_AUDIT, CHAPTER_4_FULL_SCORING, CHAPTER_9_AUDIT, CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE, TODO_CONSOLIDATED |
| S3 | `TFM_RIG_PROFILE` | none |
| S4 | `_RAMDISK_NODES_CACHED\|_RAMDISK_CLUSTER_NODES` | none in scope. Whole `docs/`: `docs/drafts/item4_v1/READY_ITEM4_FIX2_20261129.md:57` (a test harness drops both variables; no statement about the fault below) |
| S5 | `step5_off_identical` | `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:227` |
| S6 | `training_input` | TODO_CONSOLIDATED (`:46`), and eight `docs/exchange/` files (X-ITEM4C R1/R3, X-GRADING-LINK R2, X-ITEM6-PLAN R1, sync 2). Only `TODO_CONSOLIDATED.md:46` and `X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:227-230` were read |
| S7 | `dry.run.*mkdir\|_create_output_dirs\|dry run.*creat` | `docs/PROJECT_FILE_CATALOG.md:169` (miner D6 dry runs; another subject) |
| S8 | `run_id.*collision\|same second\|run_id.*clash` | none |
| S9 | `step23_endpoints\|s36a\|s36b` | none |
| S10 | `default_profile` | CHAPTER_1_WINDOW_OPTIMIZER, CHAPTER_9_AUDIT (`:42`), CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE |

Outside the scope, read because the s36a report cites them: `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:61-63`,
`:102`, `:421-434`; `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:94`, `:159`; `docs/CHAPTER_9_AUDIT.md:162`.

**Documents that already record these subjects:**
- B16, O-6 as blockers: `docs/TODO_CONSOLIDATED.md:60`; `docs/CHAPTER_9_AUDIT.md:162` (O-6, "not labelled BROKEN": no document
  said Steps 2-3 should consume the set); runbook `:61-63` (B16, B17, B18), `:102` (OC-4).
- The ramdisk "already loaded" check by name: `MAP_E2E_THIN_PATH_20261122.md:94`, `:159` row 5 (and s36a report section 4, P1).
- The item 4c G0 baseline: `X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:227-230` lists `G0.step5_off_identical` and records that on
  the port the B. rows were run with `--baseline-rev d1dfa3f`. `TODO_CONSOLIDATED.md:46`: Step 5 `--record-training-input`
  defaults on since `d1dfa3f` (owner ruling 2026-11-29).
- The default profile: `rig_profiles_config.json` `default_profile: "proxmox"` and `_default_profile_note` ("all six consumers
  move together"); `docs/CHAPTER_9_AUDIT.md:42`.

**Labels:**

| Item in this report | Label |
|---|---|
| A1: the 5 proof reds are the build's opt-in design (the proof requires `default_profile` with no variable) | NEW as a measurement. The question it raises (should Steps 2-3 follow the set with no variable?) is ALREADY RECORDED as open: s36a report P5 and section 1.3; `CHAPTER_9_AUDIT.md:162`. Deciding it either way is the owner's |
| A2: the proof's baremetal cases pass at HEAD too | NEW |
| A3: `G0.step5_off_identical` red at clean `75dc413` (VERIFIED), green against `d1dfa3f` | The stale baseline is ALREADY RECORDED in effect (`X-ITEM4C_R1...:229-230` used `d1dfa3f`); the measurement is NEW |
| W1: `scripts_coordinator.py` imports `step23_endpoints` with no variable set | NEW |
| W2: `auto` falls back silently to the configured (main) tree | NEW |
| W3: the `--dry-run` / `--preserve-paths` directory creation in the configured tree (s36a section 7 mechanism) survives | Breach ALREADY RECORDED (s36a section 7); that the mechanism survives is NEW |
| W4: no cross-process pin of the resolved set (profile flip mid-run) | NEW |
| W5: `--job-base` not checked; zero-mapped jobs not flagged | NEW |
| W6: a path already inside a nested run tree is mapped twice | NEW |
| W7: a config node absent from the profile map is dropped silently when the variable is set | NEW for Steps 2-3 (resolver behaviour, `execution_set.py:912`, shared with Step 1) |
| N1: exported ramdisk node cache is an array; a child shell gets `_RAMDISK_NODES_CACHED=1` and no nodes (HEAD too) | NEW |
| N2-N6 (notes) | NEW unless marked |
| Anything that changes a ruling | none |

**Not searched:** the host beyond the one owner ruling file and one `ls` of the main tree's `full_scoring_results/` (section 5);
the rigs and Proxmox hosts (no ssh); ser8 archives; the private repository; project files not in the repository (session
handoffs); the eight `training_input` hits in `docs/exchange/` other than the one named; `docs/drafts/` beyond the files named.

## 0. Result in one table

| ID | Label | Where | One line |
|---|---|---|---|
| A1 | (task 1) | proof file | 5 reds, all `*_configured_proxmox`; all 19 green with `TFM_RIG_PROFILE=default`. Build design, not a test defect |
| A2 | WEAK (proof) | proof `:571-616` | baremetal cases pass at HEAD: they do not discriminate |
| A3 | (task 4) | `tests/test_item4c_history_binding.py:107`, `:1514` | RED at clean `75dc413`; s36a's reading confirmed; all 6 G0 gates green on the build against `d1dfa3f` |
| W1 | WEAK | `scripts_coordinator.py:1306` | unconditional import; coordinator dies without `step23_endpoints.py` even with no variable |
| W2 | WEAK | `scripts_coordinator.py:490-500` | `auto` from a non-tree directory = the old coupling, nothing printed |
| W3 | WEAK | `scripts_coordinator.py:713` before `:724` | the section 7 write mechanism is still live |
| W4 | WEAK | each consumer re-resolves | Phase 2 and Phase 3/4 can resolve different profiles; no set id is passed down |
| W5 | WEAK | `scripts_coordinator.py:474`, `:520-537` | a relative or non-literal `--job-base` maps nothing, silently |
| W6 | WEAK | `scripts_coordinator.py:536-537` | nested run tree: an in-tree absolute path is doubled (no producer today) |
| W7 | WEAK | `execution_set.py:912` via `step23_endpoints.py:117` | node outside the map dropped silently under the variable |
| N1 | NOTE (pre-existing) | `ramdisk_preload.sh:26`, `:35-36`, `:48-51` | child of a sourcing shell gets an empty node list; the new branch is skipped |
| N2-N6 | NOTE | section 4 | symlinks, prefix, retry, two runs, remote = launch tree, collection freeze |

**No BREAK found.** No path reached a bare-metal address with the variable set in the cases tried (section 3). Every B16 case
in the task list either behaved correctly or is a WEAK edge with no current producer in the committed scripts.

## 1. Task 1: the proof file against the build, red by red

Runs (torch venv, CPU only):

| Run | Result | Evidence |
|---|---|---|
| Build, no variable | **5 failed, 14 passed** | `logs/s37x/proof.txt` sha256 `2b905113…cf58` |
| Build, `TFM_RIG_PROFILE=default` exported | **19 passed** | `logs/s37x/proof_env_default.txt` sha256 `544d880c…ef83b` |
| Clean `75dc413` (clone at `logs/s37x/clean`), no variable | **9 failed, 10 passed** (4 B16 + the same 5 O-6) | console output of this session; not saved to a file |

The proof selects the profile only by writing `default_profile` into the copy's `rig_profiles_config.json`
(`tests/test_step23_runtree_endpoints_proof.py:37-40`, `:287-288`) and passes its own environment through
(`:352`, `env = dict(os.environ)`). The build resolves a set only when `--rig-profile` or `TFM_RIG_PROFILE` is set
(`step23_endpoints.py:56-67`; `scripts_coordinator.py:1304-1316`; `run_step3_full_scoring.sh:152`; `run_scorer_meta_optimizer.sh:196`, `:258`;
`ramdisk_preload.sh:26`). With nothing set, it uses the config's addresses on purpose (s36a report section 1, "Design rule").

| Red | Assertion that failed | Cause |
|---|---|---|
| `test_o6_remote_addresses_follow_resolved_profile[step3_configured_proxmox]` | `:583` "profile proxmox resolves .122/.156/.164, but the script used" control ssh, dispatch, pull scp, push scp all to `.120/.154/.162` | Build: no variable, so no set; config addresses |
| `…[step2_configured_proxmox]` | `:583`, same, with `pull(socket)` (paramiko collection) also to `.120/.154/.162` | Build, same |
| `test_o6_push_and_pull_reach_profile_endpoints[step3_configured_proxmox]` | `:599` "no push to .122/.156/.164" | Build, same |
| `…[step2_configured_proxmox]` | `:599`, same | Build, same |
| `test_o6_rig_jobs_carry_rocm_env_under_either_profile[step3_configured_proxmox]` | `:609` "no job dispatched to a proxmox rig endpoint" | Build, same; the ROCm part is never reached |

**Verdict per red: it is the build's opt-in design, not a test fault.** Each red turns green when the variable is set, and with
the variable the same tests also prove what the build claims (dispatch, push, pull, the paramiko collection and the ROCm env all
on the CT endpoints). The test encodes a stronger requirement than the build: the map's `default_profile` honoured with no
variable. Which requirement is right is not decided anywhere I found: `CHAPTER_9_AUDIT.md:162` says no document says Steps 2-3
should consume the set; the map note ("all six consumers move together") names the six Step-1 consumers. **Owner's call.** Facts
for that call:
- Under WATCHER the gap is live today. `WatcherAgent.run_step` freezes the set on every step, Steps 2-3 included
  (`agents/watcher_agent.py:2112`, `_ensure_execution_set` `:1929-1983`, `rig_profile=p.get("rig_profile")` = None, so the map
  default). WATCHER's preflight for Steps 2-3 then runs against the proxmox set, while the Step 2-3 children, without the
  variable, use `.120/.154/.162`. The build closes this only if the operator puts `TFM_RIG_PROFILE=default` on the WATCHER
  launch line, or with the WATCHER diff in s36a section 1.3 (P5, owner-by-hand, not applied).
- The resolver's own docstring says production entry points always freeze a set, "so None never occurs on a real run"
  (`execution_set.py:811-812`). Steps 2-3 children are a production path where None does occur, with or without this build,
  unless the variable is set.

**A2, WEAK (proof file).** `step3_configured_baremetal` and `step2_configured_baremetal` pass at clean HEAD as well (clean run
above: only the 9 named tests are red). With the baremetal profile, the expected endpoints equal the config addresses, so those
cases cannot tell "resolved the set" from "read the config". They are not evidence for O-6. A discriminating baremetal case needs
a map whose baremetal endpoint differs from what an unresolved path would use, which `_cross_check` forbids
(`execution_set.py:517-523`). So only the proxmox cases discriminate. Nothing to fix in the build; note for whoever relies on the
proof's green count.

## 2. Task 2: B16 attacks

Reproducer: `docs/drafts/step06_v1/attack_step23_repro.py` (sha256 `a56d26e7…35ad7c`), run from this worktree as
`python3 -B docs/drafts/step06_v1/attack_step23_repro.py logs/s37x/repro`. Output `logs/s37x/repro.txt` (sha256
`00dca686…cb8f`). It builds a fake "main" tree and a run tree under `logs/s37x/repro/`; every node's `script_path` is inside it;
it runs no ssh (remote nodes are only used to build command strings).

| Case | Attack | Observed | Label |
|---|---|---|---|
| B1 | coordinator started in a sub-directory of the run tree (not a TFM tree), defaults | `effective_local_tree=config`; localhost command `cd '<main>'`; the banner's "Local tree" block is not printed (`scripts_coordinator.py:697-702` prints only when the localhost path differs from the job base) | **W2 WEAK** |
| B2 | `--local-tree launch --job-base .` | localhost `cd '<run>'` but still reads `<main>/scoring_chunks/…`; no warning | **W5 WEAK** |
| B2b | jobs written via a symlink to main, `--job-base` = the symlink's target | chunk still read via the link (main); no warning | **W5 WEAK** |
| B3 | run tree nested under the configured tree (`<main>/runs/T1`), a job path already inside the run tree | base paths map correctly; `<main>/runs/T1/scoring_chunks/c.json` becomes `<main>/runs/T1/runs/T1/scoring_chunks/c.json` | **W6 WEAK** |
| B4 | job base a string prefix of another path (`<main>2/…`) | not mapped (`:536` requires `base + '/'`) | OK |
| B5 | retry on localhost of a job first built for a remote node (same `Job` object) | remote command keeps the base path; localhost command gets the run tree; `expected_output` is run-relative and checked under the node tree (`:1121-1125`) | OK |
| B6 | run tree started through a symlink | localhost tree = the resolved target (`:493` `Path.cwd().resolve()`); jobs map to it | OK (N2) |
| B7 | `--preserve-paths` | auto gives `config` (`:491-492`); `--preserve-paths --local-tree launch` gives `launch` | NOTE (N3) |
| B8 | two coordinators in one second | equal `run_id` (`:447-449`, second resolution) | NOTE (N4, pre-existing) |
| B9 | a remote node whose `script_path` equals the launch tree | remote `cd '<run>'`, remote args keep the base path; remote paths are never mapped (`:527-529`), as at HEAD | NOTE (N5) |

### W1 WEAK: `scripts_coordinator.py:1306` imports `step23_endpoints` unconditionally

`main()` runs `from step23_endpoints import (Step23EndpointError, requested_profile, resolve_for_steps23)` before it checks
whether a profile was asked for. Reproducer (this session): `scripts_coordinator.py` copied alone into
`logs/s37x/repro/alone/` with a config and a stub worker, `--dry-run`, no variable:
`ModuleNotFoundError: No module named 'step23_endpoints'`, rc 1. The s36a report section 3 (b) says "the helper is now called
only when the variable is set"; that is true for the three shell scripts, not for the coordinator. Effect: (a) if the owner lands
the diff without the untracked `step23_endpoints.py`, every Step 2 and Step 3 dispatch fails at start, variable or not; (b) any
harness that copies `scripts_coordinator.py` without the helper goes red. The existing suites passed for s36a, so their fixtures
either copy the helper or do not run `main()`. Fix forward: import inside `if _req is not None:` (keeps the no-variable path
identical to HEAD), and list `step23_endpoints.py` in the landing list.

### W2 WEAK: `auto` falls back to the main tree silently (`scripts_coordinator.py:490-500`)

When the start directory has no `distributed_worker.py`, `auto` quietly becomes `config`: the B16 fault, with no message. The
committed Step 3 shell always runs the coordinator from its own directory (`run_step3_full_scoring.sh:446-450`, relative
`scripts_coordinator.py`), so a full run tree is safe. The risk is a hand-run or a partial tree. A one-line notice when `auto`
falls back with a run-scoped job set would make it visible without changing any output when started from the main tree (where
launch and config are equal and nothing would print).

### W3 WEAK: the section 7 write mechanism is still live (task 5)

`run()` calls `_create_output_dirs()` (`scripts_coordinator.py:713`) before the dry-run stop (`:724`), and localhost dirs are
made under `node.script_path` (`:614-617`). Reproduced in this session against the fake main tree (`logs/s37x/repro/main`):
- started from a non-tree directory with `--config` naming main, `--dry-run`: created
  `main/full_scoring_results/full_scoring_results_20261201_205157/`;
- started from the run tree with `--preserve-paths --output-dir scorer_trial_results --dry-run` (Step 2 shape): created
  `main/scorer_trial_results/`.

With the committed `distributed_config.json`, "main" is `/home/michael/distributed_prng_analysis`. So the breach in s36a section 7
can recur from any future test or hand-run that does a dry run outside a tree, with `--local-tree config`, or in Step 2 mode. The
specific cause s36a found is fixed: `test_o6_scripts_coordinator_cli_env_route` now uses `_helper_tree` (`script_path` = the temp
dir, `tests/test_step23_runtree_endpoints_build.py:382-389`, `:427`), and the tests that use `LEGACY_MAIN` (`:234`, `:315`, `:344`,
`:356`, `:365`) only build command strings and node tuples. None calls `run()` or `_create_output_dirs()` (read `:202-330`). The
proof file bind-mounts a temp directory over the configured path (`proof :26-30`). So **the s36a tests cannot recur it; the
coordinator still can.** The dry-run-mkdir order is pre-existing (HEAD has the same order). Not proposing a change to it here
(it is coordinator behaviour other callers may rely on); the owner may want a test-side guard such as hashing the main tree's
`full_scoring_results/` listing before and after each suite, which s36a did once by hand.

Main-tree state, read only: `ls -la /home/michael/distributed_prng_analysis/full_scoring_results/` this session shows **no
`full_scoring_results_20261201_193614`** (the empty directory s36a section 7 reported). The parent's mtime is
`2026-12-01 20:29:53`. Who removed it is UNVERIFIED. If it was the owner's `rmdir`, the item is closed.

### W5 WEAK: `--job-base` is not checked (`scripts_coordinator.py:474`, `:520-537`)

A relative `--job-base`, or one that is not the literal string the job files were written with (B2, B2b), maps nothing. The
localhost job then runs in the run tree but reads the main tree, which is the B16 fault again, with no error. The default
(`--job-base` unset = the localhost `script_path` from the config) is correct with the committed config and generator
(`generate_step3_scoring_jobs.py:155`, `:239-242`: all paths are `remote_base_path` + suffix), so only an operator-supplied
value hits this. Cheap guard: require an absolute `--job-base`, and under an effective `launch` print or refuse when a localhost
job has an absolute argument under the configured path that was not mapped.

### W6 WEAK: nested run tree, double mapping (`scripts_coordinator.py:536-537`)

If the run tree lies under the configured tree and a job argument is already an absolute path inside the run tree, it starts with
`job_base + '/'` and is mapped again (B3). Today no producer writes such a path (generator paths are all `remote_base_path`-rooted),
so it is latent. A guard: do not map a value that already starts with `tree + '/'`.

## 3. Task 3: O-6 attacks

Same reproducer and log as section 2 unless named.

| Case | Attack | Observed | Label |
|---|---|---|---|
| O1/N1 | owner's shell sourced `ramdisk_preload.sh` (as the s36a P1 workaround `clear_ramdisk` needs), then a child with `TFM_RIG_PROFILE=default` | child sees `_RAMDISK_NODES_CACHED=1` and **no** `_RAMDISK_CLUSTER_NODES`; `CLUSTER_NODES=[]`; same with HEAD's file (`git show 75dc413:ramdisk_preload.sh`, checked this session) | **N1 NOTE (pre-existing)** |
| O2 | `default_profile` flipped between two resolutions in one run | first `remote-hosts` = `.122 .156 .164`, second = `.120 .154 .162`, both rc 0 | **W4 WEAK** |
| O3 | a node in `distributed_config.json` and not in the profile map (`192.168.3.200`) | unset: listed; set: dropped, rc 0, only a `logger.info` (`execution_set.py:912`) | **W7 WEAK** |
| O4 | bogus profile | `step23_endpoints.py hosts` rc 2, empty stdout | OK |
| O4b | `ramdisk_preload.sh` sourced under `set -e` with a bogus profile | rc 1, the caller stops | OK |
| O5 | item 4b dispatch subset (config without `.154`) + resolved proxmox set | rig nodes `.122` (config `.120`), `.164` (config `.162`); both carry `HSA_OVERRIDE_GFX_VERSION` | OK |
| O6 | Step 2 collection freeze, real modules (`from coordinator import MultiGPUCoordinator`, `import optuna`, then the build's freeze, then `MultiGPUCoordinator('ml_coordinator_config.json')`), in `unshare -r -n` (no network), `TFM_RIG_PROFILE=default`, real repo files | `_READS` before freeze 0; no refusal; collection nodes `localhost, .122, .156, .164`; set `a247b4331814 … profile=proxmox`; worktree `git status` unchanged. `logs/s37x/step2_collection_freeze.txt` sha256 `cf649e24…4869` | OK (N6) |

### W4 WEAK: no cross-process pin of the resolved set

Each consumer resolves `default` from the map file on its own: the ramdisk preload at source time (`ramdisk_preload.sh:30`),
Phase 2 remote list (`run_step3_full_scoring.sh:153`), the item 4b map-back (`:422-424`), the coordinator (`scripts_coordinator.py:1304-1316`),
Phase 4 pull (uses Phase 2's list, `:473`), the Step 2 push (`run_scorer_meta_optimizer.sh:197`), and the Step 2 collection
(`:258-263`). Nothing passes a `set_id` or the resolved profile name from one to the next, and WATCHER's frozen set
(`agents/watcher_agent.py:1971-1977`) is not passed to the child either. If `rig_profiles_config.json` is edited during a run, Phase 2
pushes chunks to one profile and Phase 3 dispatches to the other (O2). The resolver's own rule is "a topology or config change
does not alter a run in progress" (`execution_set.py:769`); within one process that holds, across these processes it does not.
Trigger needs a mid-run edit, so WEAK. The fix is small: resolve once at the top of each shell script and export the **resolved
profile name** (not `default`) for the rest of the run; the s36a WATCHER diff (section 1.3) already exports `_xs.rig_profile`,
the resolved name, which would pin WATCHER-launched runs.

### W7 WEAK: silent fleet shrink under the variable

`_cross_check` only requires every map node to be in the config (`execution_set.py:511-515`), not the reverse; `filter_config_nodes`
then drops config nodes outside the set with an INFO log (`:910-914`). So a rig added to `distributed_config.json` but not to the
map gets no Step 2-3 work once the variable is set, and the run says nothing at WARNING level. Same behaviour as Step 1 under
WATCHER (shared resolver), so the effect on Steps 2-3 is consistent with Step 1, but it is a change from HEAD for Steps 2-3. The
s36a banner prints the node list only from the coordinator (`scripts_coordinator.py:697-704`); the shell `describe` line
(`run_step3_full_scoring.sh:157`) lists the surviving nodes. No count of dropped nodes is printed.

### N1 NOTE (pre-existing): the ramdisk node cache does not survive `export`

`ramdisk_preload.sh:35-36` (new branch) and `:48-49` (old branch) set `_RAMDISK_CLUSTER_NODES` as a bash **array** and then
`export` a string into it. Bash does not export arrays (`declare -p` this session: `declare -ax _RAMDISK_CLUSTER_NODES=([0]="localhost
192.168.3.120 …" [1]=…)`), so a child process gets `_RAMDISK_NODES_CACHED=1` and nothing else, skips both branches (`:26`, `:37`),
and preloads to **zero nodes** (`:51`). This is at HEAD too. It matters here for two reasons: (a) the new profile branch is gated
on the cache being empty, so in such a child it is never entered; (b) s36a's own P1 workaround ("run `clear_ramdisk 3` … on every
node") means sourcing `ramdisk_preload.sh` in the owner's shell; a WATCHER started later from that shell passes the stale
`_RAMDISK_NODES_CACHED=1` to Steps 2-3 (`agents/watcher_agent.py:3113`, `env = os.environ.copy()`). No bare-metal address is
reached (the list is empty), but no node is preloaded, and with the "already loaded by name" check (MAP_E2E row 5) a node may then
score against whatever histories were left in `/dev/shm`. Not measured beyond the empty list. Workaround: `unset
_RAMDISK_NODES_CACHED _RAMDISK_CLUSTER_NODES` before launching, or source in a subshell. A fix (export a plain string variable
under another name) is outside this build's scope and touches the item 4c "off identical" preload, so it needs its own brief.

### Does any path still reach a bare-metal address with the variable set?

Not in what I ran. With `TFM_RIG_PROFILE=default`: the proof's step3 and step2 scenarios (control ssh, dispatch, push scp, pull scp,
paramiko pull) used only `.122/.156/.164` (`logs/s37x/proof_env_default.txt`, 19 passed); O5 and O6 above. By reading: the
remaining literals in the four scripts are `run_scorer_meta_optimizer.sh:195` (overwritten when the variable is set, `:197`),
`run_step3_full_scoring.sh:140-146` (overwritten at `:153`), and `ROCM_HOSTNAMES` (`scripts_coordinator.py:79`, detection only).
`coordinator.py:218`, `:230` print a dashboard URL on `.127` (text only). Two indirect routes remain, both conditional: N1 (inherited
cache; reaches no node at all rather than a bare-metal one) and W4 (map edited mid-run). UNVERIFIED without the rigs: anything the
rig-side workers themselves contact.

## 4. Notes

- **N2 symlinks.** The launch tree is `Path.cwd().resolve()` (`scripts_coordinator.py:493`); the job base is the config string
  unresolved (`:476-479`). `/home/michael/tfm_worktrees` is itself a symlink to `/mnt/scratch/tfm_worktrees` (`ls -ld`, this
  session), so run trees there print their `/mnt/scratch` path. Behaviour correct (B6). The main tree path is not a symlink
  (`readlink -f`, this session), so started from the main tree, launch equals config as s36a says.
- **N3 `--preserve-paths --local-tree launch`.** Accepted, but Step 2's worker writes under `$HOME/distributed_prng_analysis`
  (`scorer_trial_worker.py:559`), so the output check would look in the wrong tree. Only reachable by passing `launch` by hand;
  s36a P2 already says moving Step 2 needs the worker and collector edits together.
- **N4 two runs at once.** `run_id` has one-second resolution (`scripts_coordinator.py:447-449`). Two runs started in the same second
  share the remote output directory and the `job_<id>.json` file in the remote node's `cd` directory (`:1100`). Pre-existing.
  The build removes the localhost half of this when the two runs are in different trees. The shared `/dev/shm/prng/step3` (s36a
  section 4) is the larger shared-state effect and is recorded.
- **N5 remote node with `script_path` = launch tree.** Remote paths are never mapped (`:527-529`), so such a node would `cd` into
  that path but read job-base paths: the same as HEAD; not created by this build.
- **N6 Step 2 collection.** Verified working with real imports (O6). In production the resolver also reads
  `dataset_provisioning.json` if present (`execution_set.py:382-407`); it is absent in this worktree, so that cross-check was not
  exercised (UNVERIFIED, as s36a section 5 says).
- **N7 Step 2 preload cwd.** `run_scorer_meta_optimizer.sh:90` sources `"$(dirname "$0")/ramdisk_preload.sh"`, but the new branch
  calls `python3 step23_endpoints.py` relative to the current directory (`ramdisk_preload.sh:30`). Started from another directory
  with the variable set, it fails closed (rc 1). The rest of that script also uses relative paths, so this is consistent.
- **N8** `run_scorer_meta_optimizer.sh:201`: the `describe` call sits inside `echo "$(…)"`, so a failure there does not stop the
  script under `set -e`. It has just succeeded for `remote-hosts` at `:197`, so only the display line could be empty.

## 5. Task 4: `G0.step5_off_identical` at clean `75dc413`

**RED at clean `75dc413`. VERIFIED.** The s36a report marked it UNVERIFIED; this settles it.

How: a fresh clone of this repository at `75dc413` in `logs/s37x/clean` (`git status` clean). A driver
(`docs/drafts/step06_v1/attack_step23_drive_g0_off.py`, sha256 `30ceeae3…4869`; a copy is in `logs/s37x/`) does the same setup as the
suite's `main()` (`tests/test_item4c_history_binding.py:1540-1576`: fixtures, alt histories, pins, base overrides) and runs
**only `sc_off`** (`:1471-1517`), the scenario that holds the six `G0.*` gates. Default baseline `12751d0` (`:107`).

| Tree | Baseline | Result | Evidence |
|---|---|---|---|
| clean `75dc413` | `12751d0` (suite default) | 5/6; **`G0.step5_off_identical` FAIL** "data_context+feature_schema equal False; stdout/stderr equal True" | `logs/s37x/g0_clean.txt` sha256 `4d12c372…dd7`; `logs/s37x/clean/logs/s37x_g0/results.json` `bbc27978…8f` |
| this worktree (s36a build) | `d1dfa3f` | **6/6 PASS**, including `G0.step5_off_identical` and `G0.shell_full_off_identical` | `logs/s37x/g0_build_d1dfa3f.txt` sha256 `a521d43c…99ae` |

The only differing `data_context` key at clean `75dc413` is `training_input` (new: `{"schema": "tfm.step5.training_input.v1", …,
"rows": 40}`, base: absent); `timestamp` also differs but `dc_core` drops it (`:1458-1460`). `12751d0` is an ancestor of
`d1dfa3f`, and `d1dfa3f` is in `75dc413` (`git merge-base --is-ancestor`, both true this session). So s36a's reading is right: the
gate's default baseline predates Step 5's `training_input` record and the red is not caused by this build. Against `d1dfa3f` (the
baseline the item 4c port itself used, `X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:229-230`) the build passes all six off-identity
gates. The suite's default `BASELINE_REV` (`:107`) is stale; re-baselining it is a test change for its owner, not part of this
build. Time: about 45 s per `sc_off` run, not the 21 min of the full suite.

## 6. Task 5: can the section 7 breach recur?

- **The s36a cause cannot recur from the s36a tests:** checked in section 2, W3 (fixture paths read at
  `tests/test_step23_runtree_endpoints_build.py:382-389`, `:202-330`, `:425-446`). The proof file cannot write there (bind mount,
  `proof :26-30`).
- **The mechanism can:** W3 reproduces it against a fake main tree in two ways. Any future dry run outside a tree, in `config`
  mode or in Step 2 mode, with the committed config, makes an empty directory in the main tree.
- **This session:** I wrote nothing in the main tree. My only access there was `cat` of the owner ruling and `ls -la`/`ls -d` of
  `full_scoring_results/`. Every coordinator run here had the fake main under `logs/s37x/repro/` as its configured path.

## 7. What I ran, and what I did not

- Runs: the proof file twice on the build (no variable; `TFM_RIG_PROFILE=default`), once at clean `75dc413`; the reproducer; the
  W1 and W3 reproducers (inline shell, outputs quoted above); the Step 2 collection freeze in `unshare -r -n`; `sc_off` twice (clean
  `75dc413` and the build against `d1dfa3f`), run side by side with the other work. `git status` of this worktree was compared before
  and after the two runs that load the real repo files (unchanged).
- Not run: the build's own test file (s36a reports 19/19; not my suite); the full item 4 / 4b / 4c / Step 2 / vote suites (the
  lead's fresh-copy proof); anything with ssh, a GPU or a rig; WATCHER.
- No production file was edited. New files: this report, `attack_step23_repro.py`, `attack_step23_drive_g0_off.py` (both in
  `docs/drafts/step06_v1/`), and git-ignored evidence under `logs/s37x/` (including a 2.5 GB clean clone at `logs/s37x/clean`, which
  can be deleted once this report is read).

## 8. Suggested fixes, smallest first (none applied)

1. W1: move the `step23_endpoints` import into the `if _req is not None:` block (`scripts_coordinator.py:1306`); add
   `step23_endpoints.py` to the landing list.
2. W5/W6: require an absolute `--job-base`; skip mapping a value already under the launch tree.
3. W2: one notice line when `auto` falls back to `config` for a run-scoped job set started outside a tree.
4. W4: each shell script resolves once and exports the resolved profile name for its children; with s36a's WATCHER diff (P5),
   WATCHER exports the frozen set's name.
5. W7: print the dropped config nodes at WARNING level in `step23_endpoints.py repoint` (the build's own module; `execution_set.py`
   is shared with Step 1 and is not touched).
6. A1: owner decision. Either keep opt-in (the build as is, with the operator variable or P5), or make Steps 2-3 resolve the map
   default with no variable. The second changes today's default behaviour of Steps 2-3 and breaks the "unset = HEAD" identity
   gates the build kept green. It is a ruling, not a fix.
7. N1 and W3: own briefs (preload cache export; a main-tree write guard in the suites).
