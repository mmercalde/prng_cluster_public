# ATTACK: the last two fix-ups, Step 2-3 batch V2 (s57f) and the combined hash patch §1 (s58h), s60x, 2026-12-02

Agent s60x (attack). I did not write either build. Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-141229-s60x_lastattack`,
HEAD `d6b4235`.

**Part 1** ran in this worktree. I applied `STEP23_BATCH_V2_20261202.patch` (sha256 `22523545…7c4a20`) and then
`WATCHER_HANDDOWN_V2_20261202.patch` (`17da80f2…d3acc`) with `git apply`. Both applied, with the one whitespace warning s57f
reports.

**Part 2** ran in a separate clone, `logs/s60x_part2/clone`. That clone is `d6b4235`, clean, plus
`HASH_POLICY_COMBINED_20261202.patch` only (`3c9dacca…6eedcf`). A fork of this agent did Part 2. Its findings file is
`evidence_s60x/part2/PART2_FINDINGS.md`. I spot-checked its two WEAK findings against the clone
(`window_optimizer.py:757-768`, `selfplay_orchestrator.py:1470-1490`).

What was not done:
- Nothing was committed or pushed.
- No pipeline, GPU or rig job ran, and nothing was sent over ssh. CPU only (`CUDA_VISIBLE_DEVICES=""`).
- No Beta or Gemini relay was used.
- No product code was written. Mutants ran only as copies inside temporary trees.
- Nothing was written in `~/distributed_prng_analysis`, `~/skipsw_run_*`, `/dev/shm/prng` or `~/miner_staging`.
  - c1 reads `~/skipsw_run_thr3030`, read only.
  - The namespace runs bind a temporary tree over the configured path inside a private mount namespace, as s42t, s54x and s57f
    did.

Owner ruling for this work (main tree, read only): `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`, "lets fix
the two known step 2-3 faults- first." These are plumbing faults: which nodes Steps 2-3 reach, which results Step 2 accepts,
which shells stop, and which bytes a hash record names. **Nothing here says anything about TFM's hit rate.**

## Prior record

**1. Searches run.** All from this worktree root.
- Scope: `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`.
- Command: `/bin/grep -rl -i -E -- PATTERN $SC`.
- Hit lines were then read with `/bin/grep -n`.

| Pattern | Files hit | Read as |
|---|---|---|
| `TFM_STEP23_VERIFIED_NODES\|ramdisk_verified_only\|_RAMDISK_VERIFIED_NODES` | none | uncommitted work only (s57f) |
| `STEP3_OFF_CONFIG\|ramdisk_dispatch_config` | none | — |
| `survivors_sha256\|SURVIVORS HASH`, `min-collected\|min_collected`, `LocalTreeError` | none | — |
| `set \+u\|nounset\|unbound variable` | `exchange/from_beta/X-GCVM-LOCATED_R3_BETA_REVIEW.md:74` | a Gate 12 launcher verifier; another subject |
| `TFM_RIG_SET_ID\|TFM_RIG_PROFILE=config`, `s57f\|s60x\|s54x` | none | — |
| `only_hosts\|collect_scorer_results` | `CHAPTER_3_ALIGNMENT_AUDIT.md:259`, `:272`, `:437`, `:664`, `:1027`, `:1054`; `CHAPTER_3_SCORER_META_OPTIMIZER.md`; `CHAPTER_9_*`; `CHAPTER_CORRECTIONS_REPORT_20261111.md` | F10 `collect_scorer_results(1)`, fixed before this batch; another subject |
| `optimal_window_config` | 8 proposals; `CHAPTER_3_ALIGNMENT_AUDIT.md:303-304`, `:473` (from a follow-up `/bin/grep -rn docs/CHAPTER_3_*`) | `:473` records that the Step 2 worker reads the side file `optimal_window_config.json` for `prng_type`/`mod` (note N7) |

The Part 2 searches are in `evidence_s60x/part2/PART2_FINDINGS.md` "Prior record".

Also read in full, outside that scope:
- s57f `READY_STEP23_BATCH_V2_20261202.md`;
- s54x `ATTACK_STEP23_BATCH_20261202.md`;
- s58h `READY_HASH_POLICY_COMBINED_20261202.md` §1. The fork read it: Prior record, §0, §1, §3, §4 and FOR BETA.

Also read by `/bin/grep`: s57f's lane log `logs/s57f/lane_i4c.log` (sha256 16 `bacea309979d9991`, lines 46-49 and 152-162).

**2. Documents that already record the subject:**
- s54x attack §1: B-1, B-2, W-1, W-2, W-3, N-6. The owner's 13:04 rulings on them are cited in s57f READY, lines 10-16.
- s57f READY:
  - §1.3: on-path exemption, an Alpha call;
  - §4: the Step 2 W-1a check is a second layer with no gate;
  - §5: `CM_ready_rm_both_back_noskip` left as is;
  - §7: B-2 to-do line, not built;
  - FOR BETA 9-12.
- s58h READY §1.1 "Still not caught": `--config-file` and the search's re-read (Part 2, P2-7).
- `docs/TODO_CONSOLIDATED.md:60`: the Step 0-6 blockers.
- `CHAPTER_3_ALIGNMENT_AUDIT.md:473`: the Step 2 worker's side file (N7).

**3. Labels.**

| Item in this report | Label |
|---|---|
| A-1 gate gap: Step 3 coordinator variable on the down-node branch | NEW |
| A-2 gate gap: `set -u` after the activate | NEW |
| A-3 gate gap: W-2 under `--min-collected` | NEW. The behaviour is ALREADY RECORDED (s57f FOR BETA 11); the gap in the gate is NEW |
| A-4 gate gap: scripts_coordinator's localhost rule | NEW |
| A-5 W-2 hashes one read and scores another | NEW. The race behind it is B-2, ALREADY RECORDED (s54x, s57f §7: fix after the Step 0-6 run) |
| A-6 `TFM_RIG_PROFILE="config "` with a set id | NEW |
| Notes N1-N8 | each marked in §2 |
| Part 2, P2-1 to P2-8 | as in `part2/PART2_FINDINGS.md`. P2-7 is ALREADY RECORDED (s58h §1.1); the rest are NEW |
| Anything that changes a ruling | None |

**4. Not searched:**
- the host, beyond the ruling file named and `pgrep`;
- rigs and Proxmox hosts (no ssh);
- ser8 archives;
- the private repository;
- project files not in the repository (session handoffs);
- `docs/drafts/`, beyond the files named.

## 0. Result

**No BREAK in either patch set.** Each change does what its report says, in every case I could build:
- the allow-list holds against a down node plus a mid-run endpoint edit;
- W-2 refuses under `--min-collected`;
- the opt-out refusal runs before any ssh or scp;
- N-6 leaves no dying node verified.

What I found: four gate gaps (mutants that survive the new gates), one narrow time-of-check gap in W-2, and one spelling of the
opt-out that slips the Step 3 shell check. Part 2 has two gate gaps and six notes.

| # | Label | Where (read this session) | What | Evidence (`evidence_s60x/`) |
|---|---|---|---|---|
| A-1 | **WEAK (tests)** | `run_step3_full_scoring.sh:496` | The coordinator variable on Step 3's off branch with down nodes has no gate. With it removed (M496) and with a down node plus a mid-run map edit, the never-probed `.123` gets control ssh and dispatch. M496 passes s57f's own gate scenario, which has no down node. The unmutated build holds | `results/ns.json`: `s3_down_midrun` (holds), `s3_down_midrun_m496` (`.123` reached), `s3_midrun_m496` (`_check_midrun` PASS) |
| A-2 | **WEAK (tests)** | `run_scorer_meta_optimizer.sh:19-21` | Removing the `set -u` after the activate leaves Step 2 without nounset (`$-` = `ehB`), and s57f's LD gate stays green. Its marker uses `${LD_LIBRARY_PATH:+set}` and never checks the flag | `results/units.json` `U1_LD` |
| A-3 | **WEAK (tests)** | `run_scorer_meta_optimizer.sh:395` | The product is right: a mismatch under `--min-collected 4` of 5 gives rc 4. Mutant MW raises the mismatch only when the accepted count is already below the minimum. It passes K-SURV-MISMATCH, which uses the default minimum, so the missing trial already fails the run. Under `--min-collected 4` it gives rc 0 and writes the config | `results/c1_w2.json` |
| A-4 | **WEAK (tests)** | `scripts_coordinator.py:570-574` | The rule "a verified list without localhost is refused, rc 2" has no gate. No test outside s57f's file names it, and s57f's file does not test it. With the raise removed, a rigs-only list runs with no localhost. The shell guard (`ramdisk_preload.sh:261-264`) is the first layer | `results/units.json` `U2_COORD` `mutant_no_localhost_raise…` vs `base_rig_only_list` |
| A-5 | **WEAK** | `scorer_trial_worker.py:664`; `:701-702` → `:183` | W-2 checks a hash taken by one read; the trial scores the bytes of a second read. A copy replaced in between is scored, and the result still carries the artifact's hash, so W-2 accepts it | `results/w2_toctou.json` |
| A-6 | **WEAK** | `run_step3_full_scoring.sh:65`, `:98-101`; `step23_endpoints.py:88-94`, `:241-245` | `TFM_RIG_PROFILE="config "` (trailing space) with a set id is refused, rc 2, with 0 network calls in both shells. But the Step 3 shell check compares exactly, so on `--step2-apply on` the item 4c binding record is removed before the refusal. The message is step23_endpoints', not the coordinator's | `results/ns.json`: `s3on_cfgws_setid` (binding gone), `s2_cfgws_setid` |
| Part 2 | 2 WEAK (tests), 6 NOTE | `window_optimizer.py:766-768`; `selfplay_orchestrator.py:1480` and others | P2-1: no gate for "frozen and unreadable raises before dispatch". P2-2: no FIFO-with-a-live-writer case for the S_ISREG check. P2-3 to P2-8: notes | `part2/` |

## 1. Findings, Part 1 (s57f V2)

### A-1 WEAK (tests): the Step 3 down-node branch's coordinator variable is not gated
Step 3 off has two coordinator lines, and both carry `TFM_STEP23_VERIFIED_NODES`:
- `:496`, used when any node is down, with `--config "$STEP3_OFF_CONFIG"`;
- `:498`, used when no node is down.

s57f's mutants cover the shell filter (`m_s3_no_allow`) and the coordinator's own read (`m_s3_coord_no_allow`), and the s57f
mid-run scenario has no down node, so only `:498` is exercised.

Measured (`unshare -r -m -n`, s57f's harness imported, one addition: a host in `S60X_BAD_HOSTS` answers the sha256 probe with a
wrong hash):

| Run | `.156` | `.123` (edited in after the probes) | s57f `_check_midrun` |
|---|---|---|---|
| `s3_down_midrun` (build as delivered) | down, WARNING; ramdisk probe only | not reached; `WARNING: [s57f] 192.168.3.123 (192.168.3.120): … no jobs go to it` | PASS |
| `s3_down_midrun_m496` (`:496` without the variable) | down | **control ssh ×4 and a dispatch** | FAIL (".123 … was reached") |
| `s3_midrun_m496` (s57f's own scenario, M496) | — | not reached (the run took `:498`) | **PASS: the mutant survives** |

- The product holds: the filter works on the down-node branch.
- The gap is one missing scenario: down node plus mid-run edit, under the existing `_check_midrun`.
- Hit-rate reading: none. A missing gate lets a later edit remove the protection unseen. That would put never-checked ramdisk
  bytes into Step 3 features, which is s54x B-1's prediction.
- Settled by: adding that scenario.
- For comparison, the same edit on Step 2's coordinator line (`:276`, `s2_midrun_m276`) is killed by s57f's existing gate
  function. That mutant is simply not on the list (N2).

### A-2 WEAK (tests): `set -u` restored after the activate is not gated
The fix is right as delivered. The base head gives `$-` = `ehuB`, and an unset variable after it stops the shell.

The gate `test_ld_step2_first_lines_run_with_ld_library_path_unset` cuts the script through the activate (and `set -u` if
present). It checks only rc 0 and `REACHED LD=set`. With line 21 deleted:
- the gate is still green;
- `$-` is `ehB`;
- an unset variable reads as empty (`units.json` `U1_LD.mutant_no_set_u_after`: `unset_var_read_ok: true`).

That is the "set -u left off afterwards" case. One way to close it: the marker line also tests `[[ $- == *u* ]]`.

### A-3 WEAK (tests): W-2 under `--min-collected` has no gate
- **Base (`base_minc4`):** 5 trials, `--min-collected 4`, trial 1 records `f…f`. Result: rc 4, `STEP2 SURVIVORS HASH MISMATCH`
  names trial 1, no config. FOR BETA 11 holds.
- **Mutant MW:** `if survivors_mismatch:` becomes `if survivors_mismatch and len(accepted) < min_collected:`.
  - `k_surv_mismatch(MW)`: **passes**, off and pin. Its default minimum is 5, and the refused trial already leaves 4 < 5.
  - `mw_minc4`: rc **0**, "Collection accepted: 4 of 5", `optimal_scorer_config.json` written. The mismatched trial is gone
    without an ERROR.
- Closing the gap needs one K-SURV case with `--min-collected TRIALS-1`.
- A side observation: a refused trial is also counted as "not collected" in the WARNING line (`base_minc4` stderr). It is named
  correctly in the ERROR.

### A-4 WEAK (tests): the coordinator's localhost rule is not gated
`scripts_coordinator.py:570-574` raises `LocalTreeError` when a verified list leaves out a configured localhost.

`/bin/grep -rn 'does not list localhost|VERIFIED_NODES_ENV|TFM_STEP23_VERIFIED_NODES' tests/ scripts/` finds only b17's
`TFM_STEP23_VERIFIED_NODES=localhost` (`tests/test_step2_b17_results_tree.py:657`). s57f's own file does not test the raise.

Measured in process (`units.json` U2):

| Code | List | Result |
|---|---|---|
| base | `192.168.3.120` | `LocalTreeError` |
| mutant (raise removed) | `192.168.3.120` | nodes `['192.168.3.120']`, no localhost, no error |

The shells reach this only if the preload's localhost guard (`ramdisk_preload.sh:261-264`, which returns 1 when localhost is
down) is bypassed. So this is a second layer with no gate, the same class s57f §4 records for the Step 2 W-1a check.

### A-5 WEAK: W-2 checks one read and scores another
The two reads:
- `scorer_trial_worker.py:660-665` hashes `survivors_file` into the trace before the parameters are parsed.
- `load_data` (`:701-702`) loads the file again later, through `load_survivors` (`:183`).

The result's `survivors_sha256` is therefore the hash of the first read, not of the bytes scored.

Reproducer `s60x_w2_toctou.py`: the real `main()`, in process, with two test hooks.
1. Right after the hash, the file is replaced with other bytes. That is what a second run's preload of
   `/dev/shm/prng/step2` does (B-2).
2. The load records the sha256 of what it reads, then stops the trial.

The error-path result is written with `survivors_sha256 = 6404f315…` (A, the artifact). The load read `defee24e…` (B).
`run_scorer_meta_optimizer.sh:361` would accept that trial.
- **Limits:** the window between the two reads is the parameter parse, milliseconds. It needs B-2 (two runs on one host, or a
  rig copy changed by another run), which the owner has put after the Step 0-6 run (s57f §7).
- **Hit-rate reading:** a trial scored on another run's survivors can still enter the Optuna study and the chosen config.
  W-2 narrows this window. It does not close it.
- **Settled by:** hashing the bytes the loader reads (one read, hashed and parsed), or B-2's per-run folder. Either is a
  flag-free fix inside the worker; not applied.

### A-6 WEAK: `TFM_RIG_PROFILE="config "` slips the Step 3 shell check
The checks compare the profile in two ways:
- the Step 3 and Step 2 shell checks and the preload check compare exactly: `run_step3_full_scoring.sh:65`,
  `run_scorer_meta_optimizer.sh:97`, `ramdisk_preload.sh:28`;
- `step23_endpoints.requested_profile` strips the value (`step23_endpoints.py:88-94`). With a set id it refuses the opt-out
  (`:241-245`).

So for `"config "` with an id, both shells stop at the pin block, rc 2, with **0 network calls**: no ssh and no scp. The fixed
property (nothing reached) holds.

Two things differ from the exact `config` case:
- Step 3 with `--step2-apply on` runs `rm -f survivors_with_scores.step2_binding.json` (`:98-101`) before the refusal.
  `s3on_cfgws_setid`: binding present `false`. s57f's own `_check_refused` asserts against exactly this for `config`.
- The ERROR line is step23_endpoints' (`…with TFM_RIG_SET_ID handed down by WATCHER; the config addresses are not WATCHER's set`)
  plus the s42a "rig profile not resolved" line, not the coordinator's wording.

How it arises: only a hand-set value with whitespace. WATCHER writes the frozen profile name. Effect: one binding record removed
by a run that was refused anyway. Item 4c's own design removes it on any stop after line 99.

One possible closure: strip before comparing in the three shell checks, as the Python side does.

## 2. Notes (checked; no finding unless marked)

- **N1 (a): `TFM_STEP23_VERIFIED_NODES` inherited from the launching shell.** NEW.
  - The off lines set it on their own command line (`run_step3_full_scoring.sh:496`, `:498`; `run_scorer_meta_optimizer.sh:276`,
    `:298`), so an exported value is overridden there.
  - Step 3 on (`:492`) and every other `scripts_coordinator.py` caller inherit it. The unset check is at
    `scripts_coordinator.py:560`. Measured in process (U2):

    | Inherited value | Config | Result |
    |---|---|---|
    | `localhost` | full | the three rigs dropped, each with a WARNING |
    | `""` | full | `LocalTreeError` |
    | `""` or `192.168.3.999` | rigs only | `[]`, no error |

  - It only ever drops nodes; it cannot add one.
  - My whole-script on-path run (`s3on_inherited_vn`) stopped at the generator, because my fixture had no Step 2 pin (exit 1). It
    is inconclusive and was not rerun.
- **N2 (a):** M276 (Step 2 coordinator line without the variable) is killed by s57f's `_check_midrun` (`s2_midrun_m276`: `.123`
  control ×4 and dispatch). It is not in s57f's mutant list. No gap.
- **N3 (a): a verified node dropped after the re-point.**
  - In both mid-run runs, `.122` verified, but the shell and the coordinator re-resolve `rrig6600` to `.123` and drop it. `.122`
    gets nothing: capacity only, with a WARNING for `.123`.
  - Duplicates (`localhost localhost .120 .120`) and the spelling `127.0.0.1` behave correctly (U2).
  - Collection after an edit made between dispatch and collection: by reading, the verified node's results are not collected
    (`coordinator.py:2594-2601`). Exit 4, or the trials count as missing under `--min-collected`: fail closed.
- **N4 (a):** a node in both lists is kept by `ramdisk_verified_only` (verified wins; U3 `[a a b]`). That needs the preload's node
  list to hold one endpoint twice, with the second pass failing. Even then `ramdisk_dispatch_config` drops it from dispatch by
  the down list; the Step 3 push and pull and the Step 2 push would still reach it. Contrived; NEW.
- **N5 (a), on path, what is read without a hash check.**
  - On jobs read the chunks (`--chunk-sha256`), the on-only histories (bound), and the scorer settings inline
    (`generate_step3_scoring_jobs.py:239-266`, `:425-444`). None of the default-name ramdisk copies is read.
  - Unhashed: the optional forward/reverse survivor files at `REMOTE_BASE` (`:255-261`), and the worker code. Both are
    pre-existing and not ramdisk.
  - s57f §1.3's exemption holds for ramdisk bytes.
- **N6 (e): N-6.**
  - The `|| true` is in the remote branch only (`ramdisk_preload.sh:247`). A localhost INCOMPLETE still returns 1 (`:216-219`).
  - `.ready` goes before the copy (`:228`, or the node is put down at `:229-231`), and verification needs `.ready`
    (`:103`, `:105`). So a node that dies or half-copies cannot verify. I found no path that leaves it verified.
  - Pre-existing, unchanged: the preload's ssh has no `ConnectTimeout`. A half-dead node can stall the step rather than fail it.
    UNVERIFIED on a real rig.
- **N7 (b): W-2, correct trials.**
  - The trace is written on every result path, legacy scoring included (`scorer_trial_worker.py:713-714`, `:724-725`,
    `:735-736`). It hashes content, so the ramdisk spelling against the source spelling does not matter.
  - `artifact_sha256` is checked equal to the NPZ bytes at the start (`utils/step2_input_check.py:85-88`). The localhost copy is
    bound at `run_scorer_meta_optimizer.sh:140`.
  - I found no case where a correct trial is refused.
  - If the generation symlink is re-pointed between `:85` and `:129`, every trial is refused (exit 4): fail closed.
  - The v4.0 worker ignores the histories (`:169-170`).
  - It reads `optimal_window_config.json` beside the survivor path (`:290-292`); that file is not preloaded or hashed. ALREADY
    RECORDED, `CHAPTER_3_ALIGNMENT_AUDIT.md:473`.
- **N8 (f): the retargeted item 4c mutants.**
  - s57f's lane log shows each retargeted mutant killed by its named G0.b1 gate (`lane_i4c.log:155-157`).
  - `CM_ready_rm_local_back_headroom`: off rc 1.
  - `…_remote_back_watcher` and `…_both_back_headroom`: stubnode left out.
  - In `CM_ready_rm_both_back_headroom` the `RM_LOCAL` half has no effect, because localhost is not skipped in the
    remote-headroom scenario. The kill (`off worker nodes ['localhost']`) is the `RM_REMOTE` half. It works as an RM_REMOTE-only
    mutant under a "both" name. NEW (naming).
  - `CM_ready_rm_both_back_noskip` has the same kill detail as `…_local_back_stale` (`:152`, `:158`). ALREADY RECORDED (s57f §5).
  - The count 61 is right; one entry is a duplicate in effect.
  - Not rerun: item 4c takes 25 minutes and starts the coordinator.

## 3. Part 2 (s58h §1), summary

Full table, reproducers and outputs: `evidence_s60x/part2/PART2_FINDINGS.md`.

**(a) Step 1 precheck: no finding.**
- A normal frozen run passes.
- A file changed after the freeze raises `Step1DatasetHashMismatchError` before dispatch.
- A frozen file that was removed raises.
- An unfrozen unreadable file is read later, as before.
- Every `run_bayesian_optimization` call is in `main()`, after the freeze (`window_optimizer.py:2230`, then `:2240`, `:2310`,
  `:2330`, `:2350`).
- The split and the TRSE identity use the checked bytes. The search's re-read and `--config-file` are ALREADY RECORDED (P2-7).

**Part 2 findings:**
- **P2-1 WEAK (tests):** mutant MP1 survives B2, W2 and W2R. It turns "frozen and unreadable raises" (`:766-768`) into
  "dispatch".
- **P2-2 WEAK (tests):** mutant MQ4 survives every B9_SOURCE_KINDS case. It hashes FIFOs and sockets (`:1480`). No case has a
  FIFO with a live writer.
- **P2-3 NOTE:** the emit probe opens a named FIFO for reading. That releases a blocked writer, which then dies of SIGPIPE
  (rc -13). Selfplay only.
- **P2-4 NOTE (c):** B6 resolves the real path at record time but hashed at read time. A symlink re-pointed in between gives an
  entry naming `B.json` with `A.json`'s hash.
- **P2-5 NOTE:** the precheck fails open on a different spelling of the frozen path, or on a failed import. `main()` can reach
  neither.
- **P2-6 NOTE:** a FIFO swapped in for the frozen file blocks the precheck. Pre-existing class.
- **P2-8 NOTE:** an `os.stat`-by-path mutant is equivalent outside a race.

**(b) O_NONBLOCK on a regular file:** content, size and mtime unchanged; atime only. A symlink to a FIFO, and a file swapped
for a FIFO between load and emit, both give `null` at once.

**(d) G-STEP6-SAME set-aside:** it does not weaken the gate. For the 4 appended entries it checks roles, key set and each hash;
the legacy two are still compared with the pinned Step 6 (`tests/test_selfplay_nn.py:1559-1573`). It does not check the `file`
and `required` values; the B6 gate checks the spelling.

## 4. What I ran, guards, limits

- **Group 1, the runs that start `scripts_coordinator.py`.** All were launched together, after a first launch failed:

  | Run | When | What |
  |---|---|---|
  | `s60x_ns.py`, first launch | 14:19:19 | Failed in its own setup (`ModuleNotFoundError: execution_set`; `results/ns_failed_launch_1.log`) before any scenario ran |
  | `s60x_c1_w2.py` | 14:19:19-14:19:32 | c1's stub coordinator; 4 Step 2 runs |
  | `s60x_ns.py`, relaunch after a one-line `sys.path` fix | 14:19:50-14:19:58 | 7 whole-script scenarios side by side, 14:19:51-14:19:57; each scenario ran once |

  Times are in `results/group1_times.txt`.
- **Other runs, once each:**
  - `s60x_units.py`: 14:21:13, in process, no coordinator process.
  - `s60x_w2_toctou.py`: 14:22:06-14:22:08.
  - Part 2: 14:17:58-14:19:26, with two reruns of its own harness, listed in its `run_times.txt`.
- **No suite was run in full.** I touched no suite. The gate functions I used were imported from s57f's files, unchanged.
- **Process check.** At 14:19:32 `pgrep` showed one `scripts_coordinator.py --jobs-file scoring_jobs.json --config
  distributed_config.json` (pid 1771793), gone seconds later. It was not mine: my namespace runs had not started, and c1 runs
  Step 2 only. Its origin is UNVERIFIED (another session on the box). After the relaunch, no coordinator process was left.
- **Guards.**
  - `/dev/shm/prng` is absent after the runs. The namespace runs used a private tmpfs on `/dev/shm`.
  - I took no before/after listing of the main tree's `optuna_studies/`, `full_scoring_results/` and `scorer_trial_results/`.
    Nothing I ran writes there: all trees were temporary copies under `logs/s60x/`, and in the namespace the bind mount is
    private.
  - Four `.pyc` files my imports wrote under `__pycache__/` and `tests/__pycache__/` were removed.
  - `git status`: only the two patches' changes, plus the untracked `docs/drafts/proof_20261202/`.
- **Checksums:** `evidence_s60x/SHA256SUMS` (Part 1). Part 2 has its own `part2/SHA256SUMS`.
- **UNVERIFIED (no fleet):**
  - real ssh/scp, the real sha256 probe and real paramiko collection with `only_hosts`;
  - a real rig dying mid-copy, or stalling;
  - real Step 2 timing between hash and load;
  - a real WATCHER Step 2/3 run with V2;
  - a real WATCHER Step 1 run through the s58h precheck.

## FOR BETA (adds to s57f FOR BETA 1-12 and s58h's list)

1. A-1 to A-4, P2-1, P2-2: missing gate cases. Each is one scenario or one assertion. Add them before Beta, or carry them.
2. A-5: W-2 binds the trace to one read, not the scored bytes. It narrows B-2 and does not close it. B-2 is owner-scheduled for
   after the Step 0-6 run.
3. A-6: the shells compare the opt-out exactly; the Python side strips. The two disagree on `"config "`.
4. N1: an exported `TFM_STEP23_VERIFIED_NODES` filters Step 3 on and every other `scripts_coordinator.py` caller. It only ever
   drops nodes.

**Is anything left that should stop these two patch sets going to Beta? No: neither has a BREAK. A-1 to A-6 and P2-1, P2-2 are
gate gaps, a narrow W-2 window and a spelling case, to add before Beta or to carry as the FOR BETA items above.**
