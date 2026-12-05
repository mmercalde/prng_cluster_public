# READY: Step 2-3 fault batch V2, the fix-up after attack s54x (s57f, 2026-12-02)

Agent s57f (build). Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-130449-s57f_step23fix`, HEAD `d6b4235`. Start state:
s50c `STEP23_BATCH_COMBINED_20261202.patch` then `WATCHER_HANDDOWN_V2_20261202.patch`, both applied by `git apply` (one
whitespace warning, as s50c reported). Nothing committed or pushed. No pipeline, no GPU or rig job, no ssh to a rig, no Beta or
Gemini relay. Nothing written in `~/distributed_prng_analysis`, any `~/skipsw_run_*` tree (the c1 suite reads
`~/skipsw_run_thr3030`, read only), `/dev/shm/prng` or `~/miner_staging`. `agents/watcher_agent.py` and `distributed_config.json`
not edited.

Owner rulings this work rests on (main tree, read only, read this session):
- `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`: "lets fix the two known step 2-3 faults- first."
- `logs/e2e_session/OWNER_RULING_b17_ramdisk_same_batch_20261202.txt`, 12:14: the `LD_LIBRARY_PATH` two-line fix joins the batch,
  "YES". 13:04, on s54x: (1) B-1 "lets check the rigs- then this eliminates the issue" (Alpha's reading: jobs only to rigs
  verified in this run); (2) W-2 "yes"; (3) B-2 to-do line now, fix after the Step 0-6 run, "yes- if you have determined this the
  best approach".
- `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt` (07:48 hash policy, 10:57 Q3 "Fail").

These are plumbing faults: which nodes Steps 2-3 reach, which results Step 2 accepts, which shells stop. Nothing here says anything
about TFM's hit rate.

## Prior record

**1. Searches run** (this session, worktree root). Scope `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"`, command
`/bin/grep -rl -i -E -- PATTERN $SC`, hit lines then read with `/bin/grep -n` / `sed -n`:

| Pattern | Files hit | Read as |
|---|---|---|
| `_RAMDISK_VERIFIED_NODES\|ramdisk_verified_only\|TFM_STEP23_VERIFIED_NODES\|allow-list\|allowlist` | catalog `:111`, `:792`; `CHAPTER_12_AUDIT.md:140`; `CHAPTER_12_WATCHER_AGENT.md:1202`, `:1215`; `CHAPTER_8_AUDIT.md:137`; `TODO_CONSOLIDATED.md:59`; four `TB_RULING_*` | `--node-allowlist` (WATCHER, description-only), miner variant allow-list, a test allowlist: other subjects. None is a ramdisk node allow-list |
| `survivors_sha256\|SURVIVORS HASH` | none | uncommitted work only (s43b) |
| `unbound variable\|set \+u` | none in scope | s50c found the pattern in `docs/drafts/loop_v1/READY_LOOP_WF_20261123.md:413` (outside scope; not re-read) |
| `TFM_RIG_SET_ID\|_hand_down_rig_profile`, `CM_ready_rm`, `s57f\|s54x` | none | uncommitted work only |
| `rm -f \$RAMDISK_SENTINEL\|non-fatal` | 12 files; read `CHAPTER_4_FULL_SCORING.md:402-408`, `CHAPTER_12_WATCHER_AGENT.md:912-916` | both record "a remote copy failure is non-fatal" for the preload: N-6 makes the code match that record |
| `two runs\|same ramdisk\|/dev/shm/prng/step` | 12 chapter/proposal files | as s54x read them: none records two runs racing the cache |

Also read in full, outside that scope: s50c `READY_STEP23_BATCH_20261202.md`, s54x `ATTACK_STEP23_BATCH_20261202.md` and its
`evidence_s54x/s54x_repro.py`, the three owner ruling files above; s43r `READY_RAMDISK_20261202.md` §1-§2 (on path, Alpha calls).
Copies of the s50c report and the s54x attack (with `evidence_s54x/`) are in this folder.

**2. Documents that already record the subject:**
- `docs/TODO_CONSOLIDATED.md:60` (Step 0-6 blockers B16, O-6; "Beta before commit").
- s54x attack §0-§2: B-1, B-2, W-1, W-2, W-3, N-6, §5 confirmed. s50c READY §5 (`LD_LIBRARY_PATH`), FOR BETA 1-8.
- s43r READY §2.3 ("On path unchanged") and `:188` (two runs on one host, "not measured").
- `CHAPTER_4_FULL_SCORING.md:408`, `CHAPTER_12_WATCHER_AGENT.md:916`: a remote copy failure is non-fatal (N-6).

**3. Labels:**

| Item | Label |
|---|---|
| 1 B-1 allow-list (Steps 2-3 push, dispatch, pull only to nodes verified in this run) + launch shells drop the inherited node cache | ALREADY RECORDED (s54x B-1; owner 13:04). NEW as code, gates, mutants |
| 1 Step 3 `--step2-apply on` not filtered by the preload's list (§1.3) | NEW (Alpha call, for Beta; follows s43r Alpha call 3) |
| 2 W-2 Step 2 refuses a result whose `survivors_sha256` is not this run's NPZ, or has none | ALREADY RECORDED (s54x W-2; owner 13:04 "yes"). NEW as code |
| 3 `LD_LIBRARY_PATH`: `set +u; source activate; set -u` | ALREADY RECORDED (s50c §5; owner 12:14 "YES"). NEW in this file |
| 4a `config` + `TFM_RIG_SET_ID` refused in both shells and the preload before any ssh, scp or rm | ALREADY RECORDED (s54x W-1, s50c FOR BETA 5). NEW as code |
| 4b WATCHER: V2 kept, no V3 (§4) | NEW (decision with reason) |
| 5 W-3: three item 4c mutants retargeted, one removed | ALREADY RECORDED (s54x W-3). NEW as test change |
| 6 N-6: `|| true` on the incomplete-copy `.ready` removal | ALREADY RECORDED (s54x N-6; chapters 4 and 12 say non-fatal). NEW as code |
| Found by the suites in this build: the first W-1a check read `${TFM_RIG_SET_ID//…}` under `set -u` (§4) | NEW (fixed before the final run) |
| B-2 (two runs, one ramdisk folder) | ALREADY RECORDED (s43r `:188`, s54x B-2). Not built (owner 13:04); to-do line text in §7 |
| Anything that changes a ruling | None |

**4. Not searched:** the host beyond the three ruling files and read-only listings of the main tree's `optuna_studies/`,
`full_scoring_results/`, `scorer_trial_results/`; rigs and Proxmox hosts (no ssh); ser8 archives; the private repository; project
files not in the repository (session handoffs); `docs/drafts/` beyond the files named.

## 0. Result

| # | Item | Where (this worktree) | Gate (red without the fix) |
|---|---|---|---|
| 1 | B-1 allow-list + no inherited cache | `ramdisk_preload.sh:146-163`; `run_step3_full_scoring.sh:128-130`, `:398-408`, `:496`, `:498`; `run_scorer_meta_optimizer.sh:122-124`, `:256-260`, `:276`, `:298`, `:337`; `scripts_coordinator.py:212-214`, `:555-576`; `coordinator.py:2564-2602` | `tests/test_s57f_step23_fixup.py` B-1 tests + 6 mutants; s54x reproducer rerun |
| 2 | W-2 survivors hash at Step 2 collection | `run_scorer_meta_optimizer.sh:344-349`, `:361-363`, `:395-399` | c1 `K-SURV-MISMATCH`, `K-SURV-MISSING` (off and pin), mutants MS16, MS17 |
| 3 | `LD_LIBRARY_PATH` | `run_scorer_meta_optimizer.sh:15-21` | s57f `test_ld_*` (bare env) + mutant |
| 4a | `config` + set id refused | `run_step3_full_scoring.sh:61-68`; `run_scorer_meta_optimizer.sh:94-100`; `ramdisk_preload.sh:25-31` | s57f W-1a tests + 3 mutants |
| 4b | WATCHER | V2 unchanged | (reason §4) |
| 5 | W-3 mutants | `tests/test_item4c_history_binding.py:2124-2143` | item 4c: 61/61 killed, each retargeted one by its named G0.b1 gate |
| 6 | N-6 | `ramdisk_preload.sh:246-250` | s57f `test_n6_*` + mutant |

**Suites:** all 13 lanes plus the s54x reproducer green, each in its own clone, in the user's normal environment (§8). Group 1
(starts `scripts_coordinator.py`) **13:22:44 - 13:48:03**; group 2 **13:48:11 - 13:49:44**. Two earlier group-1 attempts were
stopped and are listed with their reasons (§8).

## 1. B-1: Steps 2-3 reach only nodes verified in this run

### 1.1 What changed
- **The preload gives the allow-list.** `ramdisk_verified_only NODE…` (`ramdisk_preload.sh:151-163`) prints only the nodes in this
  run's `_RAMDISK_VERIFIED_NODES`. A node in neither the verified nor the down list gets
  `WARNING: ramdisk copies on <node> were not checked by this run's preload (neither verified nor down); no jobs, push or pull go to <node>`
  on stderr. A down node was already named by the preload's own WARNING.
- **Step 3 (off):** `REMOTE_NODES=$(ramdisk_verified_only $REMOTE_NODES)` (`run_step3_full_scoring.sh:406-408`), before Phase 2.
  So the chunk push and control ssh (Phase 2), and the pull (Phase 4, `PULL_NODES="$REMOTE_NODES"`), only use verified nodes.
  The coordinator gets `TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES"` on its command line (`:496`, `:498`). Its argv is
  unchanged.
- **Step 2:** `PUSH_NODES=$(ramdisk_verified_only $PUSH_NODES)` (`run_scorer_meta_optimizer.sh:260`). The coordinator line
  (`:276`) and the collection block (`:298`) get the same variable. Collection passes
  `only_hosts=os.environ['TFM_STEP23_VERIFIED_NODES'].split()` (`:337`) to `MultiGPUCoordinator.collect_scorer_results`.
  - New optional argument `only_hosts` (`coordinator.py:2566`, `:2594-2601`). When given, a node not in the list is not
    contacted, and a WARNING names it. `None` (every other caller) behaves as before.
  - The variable is read with `os.environ[...]`, so a missing variable is a `KeyError` stop, not "no filter".
- **The coordinator enforces it on the addresses it actually resolved.** `ScriptsCoordinator.load_config`
  (`scripts_coordinator.py:555-576`), after the set re-point, drops every node whose final hostname is not in
  `TFM_STEP23_VERIFIED_NODES`, with `WARNING: [s57f] <endpoint> (<config name>): ramdisk copies not verified in this run's preload;
  no jobs go to it`.
  - If a configured localhost is not in the list, it raises `LocalTreeError`, rc 2: localhost runs every retried job.
  - Unset variable (every other caller): no filter, as before.
  - This is the check that closes the gap between the shell's map read and the coordinator's own map read.
- **Option 3 too.** Both launch shells run `unset _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY` before sourcing the
  preload (`run_step3_full_scoring.sh:128-130`, `run_scorer_meta_optimizer.sh:122-124`). The preload's node list is therefore
  always resolved for this run. The C1 same-key cache is still used by anyone who sources the preload directly (s50c gate
  `test_c1_same_key_cache_still_reused`, green).

### 1.2 Gates (`tests/test_s57f_step23_fixup.py`, s42t namespace harness imported from `tests/test_step23_auto_proof.py`)

Real Step 2 / Step 3 shells in `unshare -r -m -n`, map default `proxmox`. The fake ssh runs the preload's sha256 probe on the
private `/dev/shm`.

| Test | Case | Shows |
|---|---|---|
| `test_b1_s54x_stale_samekey_reaches_only_checked_nodes[s3,s2]` (`:268`) | s54x's case: inherited cache `proxmox\|` with `.122`, map edited `.122`→`.123` | the preload probed `.123`; `.122` is reached by nothing; every address used (push, dispatch, collect, control) was probed in this run; Step 3 rc 0, Step 2 reached collection |
| `test_b1_endpoint_edited_after_the_check_gets_nothing[s3,s2]` (`:275`) | the fake ssh edits the map `.122`→`.123` while the preload probes `.164`, i.e. after the check and before the shell and coordinator resolve theirs | `.123` reached by nothing (no ssh, scp or socket); a WARNING names `.123`; everything used was probed |
| `test_b1_verified_only_names_unchecked_nodes` (`:355`) | unit: verified `localhost a`, down `b`, input `a b c` | prints `a`; one WARNING, naming `c` |
| `test_mutant_turns_red` (`:286`) | `m_s3_no_allow` (Step 3 filter line made `:`), `m_s2_no_allow` (Step 2 push filter removed), `m_s3_coord_no_allow` (coordinator `_verified = None`), `m_s2_collect_no_allow` (`only_hosts` dropped), `m_s3_no_unset`, `m_s2_no_unset` | each red on its check: the edited-in `.123` is reached (first four), or the preload reuses the inherited list and `.122` is reached (last two) |

**The s54x cases, measured with s54x's own reproducer** (`evidence_s54x/s54x_repro.py ns`, unchanged, run in its own clone,
13:22:44-13:22:55; result `evidence_s57f/s54x_repro_rerun_results/ns.json`, sha256 `f0690896…68df`):

| Case | s54x on the s50c build | This build |
|---|---|---|
| `s3_stale_samekey` | ramdisk `.122 .156 .164`; push, dispatch and collect `.123 .156 .164`; `.123` never checked | rc 0; every path `.123 .156 .164`, ramdisk (the probe) included; `.122` never reached |
| `s2_stale_samekey` | the same split | the same as Step 3 (exit 1 after "Collected …", the stub limit s54x records) |
| `s3_down156` / `s2_down156` | `.156` still received the Phase 2 chunk push and control ssh (Step 3), and the code push and a collection connect (Step 2) (s54x N-1) | `.156`: ramdisk probe only; push, control, dispatch and collect `.122 .164` |
| `s3_optout_setid` / `s2_optout_setid` | ssh/scp to `.120 .154 .162` before rc 2 | rc 2, no network call at all |

### 1.3 Alpha call (for Beta): Step 3 `--step2-apply on` is not filtered by the preload's list
On-path jobs read no default-name ramdisk copy:
- Their history arguments are rewritten into the on-only directory (`utils/step2_config.on_history_layout`; item 4c fix 3).
- The worker checks those bytes by hash on every node, and checks the chunks by `--chunk-sha256` (item 4b).
- A node that did not take the chunks or the histories is already left out (item 4b fix 1, item 4c).

s43r made the same call ("On path unchanged", s43r READY §2.3). In the first build of this fix-up the filter applied to on as
well. Two item 4c on-path gates then went red, `G1.history_transfer_fail_drops_node` and
`G1.remote_stale_history_refused_retry_rescores` (`logs/s57f/aborted_run2/lane_i4c.log`). Their stub rigs answer no probe, so they
were left out before the on-path checks those gates measure could run. The filter, and the coordinator variable on that line, are
therefore off-only (`run_step3_full_scoring.sh:398-408`; `:492` has no variable). If the owner reads "lets check the rigs" as
covering the on path as well, the change is to drop the `if` and the item 4c on-path fixtures then need a stub rig that answers
the probe.

## 2. W-2: Step 2 collection refuses a trial scored on other survivor bytes

In the collection block, a result already bound by trial number and params now needs
`result.get('survivors_sha256') == input_identity['artifact_sha256']`. That value is the NPZ identity bound at the start
(`INPUT_IDENTITY`, `run_scorer_meta_optimizer.sh:85`).
- **Mismatch or missing value:** the result is refused. It is not accepted and not told to Optuna (`:361-363`). The run then
  stops with `ERROR: STEP2 SURVIVORS HASH MISMATCH: N trial results scored a survivor file other than this run's NPZ
  (artifact_sha256 …); (trial, host, recorded survivors_sha256; None = not recorded): […]` and the existing collection exit 4
  (`:395-399`).
- **All modes:** the check sits before the `--step2-config-mode` split, so it applies in every mode.
- **Old workers:** a result from an old worker (no trace) is refused the same way.

Gates (`tests/test_step2_launcher_c1.py`):
- `K-SURV-MISMATCH` (`:600`): trial 1 records `f…f`; off and pin both give rc 4, the named error naming trial 1, and no config
  and no pin.
- `K-SURV-MISSING`: trial 1 has no `survivors_sha256`; same result.
- MS16 (the check made `if False`) is killed by `K-SURV-MISMATCH`. MS17 (a missing value accepted) is killed by `K-SURV-MISSING`
  (`:639-643`).
- The c1 stub coordinator now writes the worker's trace field, `sha256` of `bidirectional_survivors_binary.npz` in the fixture,
  so every other c1 case still passes.

## 3. `LD_LIBRARY_PATH`

`run_scorer_meta_optimizer.sh:15-21`: `set -euo pipefail`, then `set +u`, `source …/activate`, `set -u`, with a comment citing
the owner's 12:14 "YES". The other shells in the batch were checked:
- `run_step3_full_scoring.sh` runs `set -e` only (`:59`) and does not source `activate`.
- `ramdisk_preload.sh` sources nothing.
- No batch test harness sources `activate`.

So nothing else needed the change. The c1 harness's `env.setdefault("LD_LIBRARY_PATH", "")` (`tests/test_step2_launcher_c1.py:199-203`, `:549`)
is now unneeded and was left in place.

Gate (the one bare-environment gate, `env -i HOME=… PATH=/usr/bin:/bin`): `test_ld_step2_first_lines_run_with_ld_library_path_unset`
(`:425`) runs the script's lines through `set -u` plus a marker, giving rc 0 and `LD` set by `activate`. Mutant
`test_ld_mutant_without_set_plus_u_turns_red` (`:431`) removes the `set +u` and gets rc 1, "unbound variable".

## 4. W-1: `config` with a handed-down set id

**(a) Built.** The check is `[[ TFM_RIG_PROFILE == config && set id non-blank ]]`, with exit 2 and the coordinator's message word
for word: `ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed down by WATCHER; the --config
addresses are not WATCHER's set. Refused.`
- `run_step3_full_scoring.sh:61-68` is right after `set -e`, so it runs before the item 4c binding-record `rm`.
- `run_scorer_meta_optimizer.sh:94-100` is after the local input check and before the pin block.
- `ramdisk_preload.sh:25-31` runs at source time, before any ssh, scp or rm. It ends with `return 2` (sourced) or `exit 2`.

**Found by the suites, fixed:** my first version read `${TFM_RIG_SET_ID//[[:space:]]/}` directly. Under Step 2's `set -u`, every
`TFM_RIG_PROFILE=config` run without an id then died, "TFM_RIG_SET_ID: unbound variable" (c1, auto, b17 red,
`logs/s57f/aborted_run1/`). It now copies `${TFM_RIG_SET_ID:-}` first (`_S57F_SET_ID`, `_RAMDISK_SET_ID`).

Gates:
- `test_w1a_optout_with_set_id_refused_before_any_ssh_scp_rm[s3,s2]` (`:298`): rc 2, the message, no ssh, scp or socket at all,
  and Step 3 (`--step2-apply on`) leaves `survivors_with_scores.step2_binding.json` in place.
- `test_w1a_optout_without_set_id_still_runs_under_set_u[s3,s2]` (`:303`): the plain opt-out runs and is not refused.
- `test_w1a_preload_refuses_at_source_time` (`:345`): preload sourced under `set -e` gives rc 2, the message, no ssh/scp, no
  ramdisk written.

Mutants:
- `m_s3_no_refuse` (Step 3 check off): red, because the binding record is removed before the preload's refusal.
- `m_s2_no_refuse` (Step 2 and preload checks off): red, because the config addresses are reached.
- `test_w1a_mutant_preload_without_refusal_turns_red`: red.
- `m_s2_unset_id_unsafe` and `m_s2_preload_unset_id_unsafe` (the faulty `${TFM_RIG_SET_ID//…}` form put back): red.

Limit: the Step 2 shell check alone is a second layer. With only it removed, the preload refuses with the same rc and message,
so no gate can tell them apart, and no mutant is counted for it.

**(b) WATCHER: V2 kept, no V3.** `_hand_down_rig_profile` returns at "no frozen set" before it drops an inherited id
(`agents/watcher_agent.py:3120-3123`, V2). After 4(a), the inherited pair s54x measured (`config` + a stale id) reaches the child
and is **refused there**: the shells and preload for `config`, and `step23_endpoints.resolve_for_steps23` for any other profile
with an id of another set (s45f). Rc 2, nothing reached; gated above with exactly that env.
- Dropping the id in WATCHER would make that case worse: the child would then run as a plain `config` opt-out and reach the config
  addresses without a refusal.
- So `WATCHER_HANDDOWN_V2_20261202.patch` is delivered unchanged (sha256 `17da80f2…d3acc`). Against `d6b4235` it gives a file
  `cmp`-identical to this worktree's.
- For Beta: V2's docstring line "never pass on a stale inherited id" holds only when a set is frozen.

## 5. W-3: the re-aimed item 4c mutants

`tests/test_item4c_history_binding.py:2124-2143`. Each scenario below is: a good on run, then an off run whose preload skips a
reload (85% headroom) or gets an incomplete remote copy (WATCHER-managed).

| Mutant | Was (s43r) | Now | Why |
|---|---|---|---|
| `CM_ready_rm_local_back_headroom` | duplicate of `…_local_back_stale` | **retargeted**: `G0.b1_local_headroom_full_off_equals_base` | its named scenario. With the localhost removal back, the skipped localhost no longer verifies and the off run stops (killed: "off rc 1") |
| `CM_ready_rm_remote_back_watcher` | duplicate of `…_remote_back_fail` | **retargeted**: `G0.b1_watcher_partial_remote_off_reads_defaults` | its named scenario. stubnode's `.ready` is gone, the WATCHER-managed copy fails, stubnode is left out (killed) |
| `CM_ready_rm_both_back_headroom` | no scenario of its own (s54x) | **retargeted**: `G0.b1_remote_headroom_off_reads_defaults` | the remote headroom case; stubnode left out (killed) |
| `CM_ready_rm_local_back_watcher` | duplicate of `…_local_back_partial` | **removed from the list and the count** | no WATCHER-partial scenario exists for localhost: an incomplete localhost copy stops the preload whatever `.ready` says (`ramdisk_preload.sh` "INCOMPLETE" + `return 1`), and its old target duplicated `…_local_back_partial` |
| `CM_ready_rm_both_back_noskip` | adds no scenario (s54x) | unchanged | noskip has no observable outcome for a reinstated removal (the content check reloads). Left as s43r had it; noted for Beta |

Item 4c mutant count goes from 62 to **61**, all killed (§8).

## 6. N-6: a rig that dies mid-copy

`ramdisk_preload.sh:247`: `ssh "$NODE" "rm -f $RAMDISK_SENTINEL" 2>/dev/null || true` in the INCOMPLETE branch.
`_ramdisk_mark` then runs as before. `.ready` was removed before the copy (`:228`), so the node fails verification and goes to
`_RAMDISK_DOWN_NODES`, with the WARNING "… no jobs go to <node>". The step continues, as the comment and chapters 4/12 say.

Gate `test_n6_node_dies_mid_copy_goes_down_step_continues` (`:396`). The caller runs `set -e`, with nodes `localhost` and `rigx`.
rigx answers until its scp, which kills it, and every later ssh returns 255.
- Result: rc 0, "PRELOADED" printed, `DOWN` holds rigx, `VERIFIED= localhost`, and the WARNING names rigx.
- Mutant `test_n6_mutant_without_or_true_turns_red` (`|| true` removed): the step stops (rc ≠ 0).

## 7. Not built: B-2 (two runs sharing `/dev/shm/prng/stepN`)

Owner 13:04: a to-do line now, the fix after the Step 0-6 run. Not built here. I did not edit `docs/TODO_CONSOLIDATED.md`: it is
shared with other open builds, and the landing check reads it. Line text for Alpha to add, ready to paste:

> `| — / after the Step 0-6 run | B-2 (attack s54x): two Step 2 or Step 3 runs on one host share /dev/shm/prng/stepN; run B's reload replaces run A's verified copies before A's jobs read them (measured, s54x evidence_s54x/results/race.json). Fix after the Step 0-6 run: a per-run or per-tree ramdisk subfolder, or an off-path byte check in the worker | NOT BUILT (owner 2026-12-02 13:04, OWNER_RULING_b17_ramdisk_same_batch_20261202.txt) |`

## 8. Suites

**Lanes.** Each lane is its own `git clone --shared` of this worktree at `d6b4235`, under `/mnt/scratch/s57f_lanes/<lane>`, with
`STEP23_BATCH_V2_20261202.patch` then `WATCHER_HANDDOWN_V2_20261202.patch` applied. Every changed file was `cmp`-identical to
this worktree, except the V2 patch file itself, which is not inside the batch patch (`logs/s57f/mklanes.sh`).
- **Environment:** the user's normal one, not `env -i`. No `TFM_*` or `_RAMDISK_*` variable was set (checked). The torch venv was
  first on `PATH`, and `CUDA_VISIBLE_DEVICES=""` was the only variable the runner set (`logs/s57f/run_lane.sh`).
- **Logs:** `logs/s57f/lane_<lane>.log` (git-ignored).

| Lane | Suite | Result | Start - end | Log sha256 (16) |
|---|---|---|---|---|
| i4 | `tests/test_item4_step2_reach.py --out logs/s57f_i4` | **80/80 gates**, 369 s | 13:22:44 - 13:28:55 | `ae65a297f0d34eec` |
| i4b | `tests/test_item4b_input_binding.py --out logs/s57f_i4b` | **gates 34/34, mutants 30/30**, 476 s | 13:22:44 - 13:30:41 | `4c8c0c3ec0f51258` |
| i4c | `tests/test_item4c_history_binding.py --out logs/s57f_i4c --baseline-rev d1dfa3f` | **gates 68/68, red-on-base 41/41, mutants 61/61**, 1517 s; `G0.shell_full_off_identical`, all `G0.b1_*`, `Z.worktree_unchanged`, `Z.dev_shm_prng_unchanged` PASS | 13:22:44 - 13:48:03 | `bacea309979d9991` |
| c1 | `tests/test_step2_launcher_c1.py` | **22/22 cases, 18/18 mutants KILLED** (adds K-SURV-*, MS16, MS17) | 13:22:44 - 13:25:17 | `8bee9c8295c17750` |
| build | `tests/test_step23_runtree_endpoints_build.py` | **73 passed** | 13:22:44 - 13:23:09 | `b298b02dccc2a4a6` |
| proof | `tests/test_step23_runtree_endpoints_proof.py` | **19 passed** | 13:22:44 - 13:22:57 | `534c6438e2df23f8` |
| auto | `tests/test_step23_auto_proof.py` | **21 passed** | 13:22:44 - 13:22:58 | `ba5f88f5ec2fb78f` |
| b17 | `tests/test_step2_b17_results_tree.py` | **16 passed** | 13:22:44 - 13:23:17 | `1c41e1d53ca8bb5b` |
| s57f | `tests/test_s57f_step23_fixup.py` (new) | **25 passed**: 15 gates + 10 mutant tests red as named | 13:22:44 - 13:23:00 | `b153a40c548152d1` |
| repro | `s54x_repro.py ns` (s54x's, unchanged) | 6 runs, §1.2 table | 13:22:44 - 13:22:55 | `a283149229b877b6` |
| c2 | `tests/test_step2_worker_c2.py` | **10/10 gates, 10/10 mutants**, GPU modules loaded: none | 13:48:11 - 13:48:12 | `8747929f551ef389` |
| prof | `tests/test_s43r_ramdisk_dispatch_profile.py` | **2 passed** | 13:48:11 - 13:48:13 | `69a5ba78a8ede85a` |
| s50c | `tests/test_s50c_c5_c1.py` | **8 passed** | 13:48:11 - 13:48:13 | `a12a44f98a435e19` |
| selftest | `scripts/diagnostics/e2e_step3_selftest.py` | **18/18 gates**, 93.2 s, W "no writes outside" PASS | 13:48:11 - 13:49:44 | `bd8f07b6fd7e9509` |

**Order.**
- Group 1 is every suite that starts a process named `scripts_coordinator.py` (the real one through the Step 2/3 shells, or c1's
  stub), plus the reproducer. It ran first and together: **13:22:44 - 13:48:03**.
- Group 2 ran after it: **13:48:11 - 13:49:44**.
- No coordinator process was left running afterwards (`pgrep`).

**Suite changes needed to pass (all made, all in the patch):**
- `tests/test_step2_launcher_c1.py`:
  - The stub preload exports `_RAMDISK_VERIFIED_NODES=" localhost"` and defines `ramdisk_verified_only`, as the real preload does.
  - The stub coordinator writes `survivors_sha256`.
  - New scenarios, cases and mutants (§2).
- `tests/test_item4b_input_binding.py` `PRELOAD_STUB`: the stub skips the preload, so it declares every node of the run tree's
  config verified and defines `ramdisk_verified_only` as identity. Item 4b's own node drops (chunk transfer) stay its subject.
- `tests/test_step2_b17_results_tree.py` `_run_pin`: it runs the shell's collection block without the shell, so it now passes
  `TFM_STEP23_VERIFIED_NODES=localhost` (a localhost-only fleet), as the shell would.
- `tests/test_item4c_history_binding.py`: W-3 only (§5).

**Repeat runs, all listed.**
- **Attempt 1 (13:16:21 - about 13:17, stopped):** c1, auto and b17 were red on the `set -u` fault in my W-1a check (§4); build,
  proof, s57f and repro were green. Logs: `logs/s57f/aborted_run1/`.
- **Attempt 2 (13:18:19 - about 13:21, stopped):** two separate problems:
  - b17 red on the missing variable in its block harness (fixed above; one b17 rerun at 13:20:33, 16 passed).
  - i4c red on the two on-path gates (§1.3).
  
  Logs: `logs/s57f/aborted_run2/`.
- After each fix, every lane clone was made again from the regenerated patch, and group 1 was rerun once. The table is attempt 3,
  the only complete run.
- During development `tests/test_s57f_step23_fixup.py` also ran three times in this worktree (21, then 25, then 25 passed).

**Guards.** `logs/s57f/guard_before.txt` and `guard_after.txt` hold `ls -la` of the main tree's `optuna_studies/`,
`full_scoring_results/` and `scorer_trial_results/`, of `/dev/shm/prng` (absent both times) and of `~/miner_staging`, plus this
worktree's `git status`. The one difference is the mtime of `/home/michael` itself (the `..` line of the `~/miner_staging`
listing). At 13:44 `~/tfm_inbox` and `~/.claude.json` were written, by other processes on the box, not by these lanes.

## FOR BETA (carries s50c's list forward; s50c items 1-8 stand as written there, with these updates)

Review class: coordinator code (`scripts_coordinator.py`, `coordinator.py`), the Step 2 and Step 3 launch paths and
`ramdisk_preload.sh`: Beta before commit.

1. (s50c 1) s43r's two redefined item 4c gates: unchanged.
2. (s50c 2) s43r's five re-aimed mutants: **changed here** (§5). Three retargeted to the G0.b1 scenarios they name, one removed
   (`CM_ready_rm_local_back_watcher`, reason given), `CM_ready_rm_both_back_noskip` left as is. 61 mutants.
3. (s50c 3) s43r Alpha calls: unchanged. The on path is still not filtered by the preload's list. This build makes that
   explicit and gives the reason (§1.3).
4. (s50c 4) s43b: pin exit 5 on a localhost `worker_sha256` mismatch, rig hashes only recorded. Unchanged. Note that every
   result's `survivors_sha256` is now enforced (§2).
5. (s50c 5) `config` + set id: **now refused in the shells and the preload too** (§4a). WATCHER V2 kept (§4b).
6. (s50c 6) s42a W5b refusal: unchanged.
7. (s50c 7) s50c's clash resolution, C5, C1: unchanged. Option 3 makes C1's same-key cache unused by the two launch shells (§1.1).
8. (s50c 8) Attack on the combined build: done (s54x). **This fix-up has had no attack agent.** CLAUDE.md asks for one before Beta.
9. New: the coordinator-side allow-list (`TFM_STEP23_VERIFIED_NODES`, `scripts_coordinator.py:555-576`): the env name, the
   localhost rule (`LocalTreeError`, rc 2), and "unset = no filter" for other callers.
10. New: `collect_scorer_results(only_hosts=…)` (`coordinator.py:2594-2601`). Step 2 always passes it; other callers do not.
11. New: W-2 refuses on any mismatch (stop, exit 4). It does not drop the trial and continue under `--min-collected`.
12. New: the Step 2 shell's W-1a check is a second layer behind the preload's (no distinguishing gate, §4).

## What changes for a default run

Default run: no variable, map default followed, every node verified.
- **Same nodes, same argv:** push, dispatch and pull reach the same nodes as before. The coordinator argv is unchanged; it gets one
  more environment variable, which drops nothing.
- **Step 2 collection** contacts the same nodes. It now also requires each result's `survivors_sha256` to equal the run's NPZ
  `artifact_sha256`. A verified ramdisk copy has the same bytes, so the real worker's trace matches.
  - **Visible difference:** a rig still running a worker older than s43b writes no trace. By s43b §4 its result lands flat, the
    job fails its file check and is retried on localhost by this tree's worker. If such a result reached collection anyway, the
    run would now stop with exit 4.
- **A node whose preload verification fails** (down) now also gets no Phase 2 chunk push, no control ssh, no code push and no
  collection connect. It still gets the preload's own ssh.
- **Step 2 with `LD_LIBRARY_PATH` unset** (ssh host cmd, `su - michael -c`, cron) no longer exits 1 at its first lines.
- **`TFM_RIG_PROFILE=config` with `TFM_RIG_SET_ID`** stops at rc 2 before anything is reached.

## What is not proven on a real rig

All UNVERIFIED without the fleet (no ssh, no rig, no GPU here):
- real ssh/scp to `.122/.156/.164`, and the real `sha256sum` probe and its cost;
- the real worker's `survivors_sha256` on a CT's ramdisk copy (by reading `scorer_trial_worker.py:660-665`, it hashes the
  `survivors_file` it was given, the ramdisk path);
- real paramiko collection with `only_hosts`;
- a real rig dying mid-copy (the gate uses a stub that returns 255);
- a real WATCHER Step 2/3 run with V2;
- the coordinator's ROCm path for a re-pointed node after the allow-list filter.

The mid-run map edit is simulated by the fake ssh. Whether any rig's `/dev/shm/prng` holds stale copies today is unknown.

## Deliverables (this folder, `docs/drafts/step06_v1/`)

- `STEP23_BATCH_V2_20261202.patch`: complete, against `d6b4235`, every change except `agents/watcher_agent.py`. It **replaces**
  s50c's `STEP23_BATCH_COMBINED_20261202.patch`: apply it alone, then the WATCHER patch. sha256, `diff --git` count and the
  fresh-clone check are in the closing lines below.
- `WATCHER_HANDDOWN_V2_20261202.patch`: s45f's, unchanged, sha256 `17da80f28f9adabbf48698cd59867ebcd536bd89ed3d42d7c4f2d480129d3acc`.
- `READY_STEP23_BATCH_V2_20261202.md`: this file.
- In the patch: copies of `READY_STEP23_BATCH_20261202.md` (s50c) and `ATTACK_STEP23_BATCH_20261202.md` with `evidence_s54x/`
  (s54x; its `SHA256SUMS` checks OK), and `evidence_s57f/` (the reproducer rerun, `SHA256SUMS`).
- Scratch outside the repo: `/mnt/scratch/s57f_lanes/` (14 clones, deletable). Runners, guards and lane logs are in the git-ignored
  `logs/s57f/` of this worktree.

## Landing list (owner by hand)

**Tracked files:**
- product: `scripts_coordinator.py`, `coordinator.py`, `scorer_trial_worker.py`, `run_step3_full_scoring.sh`,
  `run_scorer_meta_optimizer.sh`, `ramdisk_preload.sh`;
- tests and tools: `scripts/diagnostics/e2e_step3_selftest.py`, `tests/test_item4_step2_reach.py`,
  `tests/test_item4b_input_binding.py`, `tests/test_item4c_history_binding.py`, `tests/test_step2_launcher_c1.py`;
- `agents/watcher_agent.py`: **owner by hand, V2 patch only**.

**New files:**
- `step23_endpoints.py`. It lands with the coordinator and the shells, and with or before WATCHER V2.
- Tests: `tests/test_step23_runtree_endpoints_build.py` (needs V2), `tests/test_step23_runtree_endpoints_proof.py`,
  `tests/test_step23_auto_proof.py`, `tests/test_s43r_ramdisk_dispatch_profile.py`, `tests/test_step2_b17_results_tree.py`,
  `tests/test_s50c_c5_c1.py`, `tests/test_s57f_step23_fixup.py`. The last one imports `tests/test_step23_auto_proof.py`, so the
  two land together.
- The drafts in `docs/drafts/step06_v1/`.

**Overlap:** s47h also edits `tests/test_item4_step2_reach.py` and `tests/test_item4c_history_binding.py` (s50c READY). Whichever
lands second needs a re-apply check.

## Patch check (after the last edit)

- `STEP23_BATCH_V2_20261202.patch`, sha256 `22523545e49d956eca6f620d401fa083469a7734a7cb07426a55d6dbff7c4a20`, 37 `diff --git`
  sections against `d6b4235` (the s50c set plus `tests/test_s57f_step23_fixup.py`, the copies of the s50c report and the s54x
  attack with `evidence_s54x/`, and `evidence_s57f/`). Not in it: `agents/watcher_agent.py`, this report, the V2 patch, the patch
  itself.
- Fresh `git clone --shared` at `d6b4235`: the batch patch and then V2 both applied (one whitespace warning, as before).
  - Every changed or new file is `cmp`-identical to this worktree.
  - Every non-doc file is `cmp`-identical to the bytes the lanes ran (item 4c clone). The patch changed after the lanes only in
    `docs/` (the evidence copy).
  - The three shells keep `-rwxrwxr-x`.
