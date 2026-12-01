# ATTACK · item 4c fix 3 (s12v, 2026-11-30) · target s12u, landing folder `_land_item4c_v3`

**BREAK count: 0.** Notes: 7 (N-A new; N-1..N-5 from s12t re-measured on fix 3, unchanged; N-B new). Test gaps: 4.

s12t B-1 is closed on every path I tried: two on runs in a row, a SIGKILL during the local or remote on copy, a failed remote on-dir mkdir, and headroom skips on localhost and remote. In each case the off run read the default bytes, and its full aggregate equalled d1dfa3f's (40 rows, 0 differ). With no on run before it, the off path matches d1dfa3f in rc, stdout, stderr, file listing, jobs and ssh/scp calls.

## Prior record

**Searches run.** All read only, in the main tree `/home/michael/distributed_prng_analysis`, using `/bin/grep` so `.json` is not skipped. Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command | Hits read |
|---|---|---|
| S1 | `/bin/grep -rlniE "step2_on_history\|on-only (history\|dir)" S` | none |
| S2 | `/bin/grep -rlniE "s12u\|s12v\|fix 3" S` | 7 files. Each "fix 3" hit belongs to another subject (Ch4 audit, other proposals, X-LANDING-STALL, X-GRADING-LINK). None is about 4c |
| S3 | `/bin/grep -rlniE "X-ITEM4C" S` | `from_beta/X-ITEM4C_R1_BETA_REVIEW.md`, `to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md`, `LEDGER.md`, the X-ITEM6-PLAN R1-R3 reviews, the X-OUTCOME-K125 R1 pair |
| S4 | `/bin/grep -niE "4c" docs/TODO_CONSOLIDATED.md` | `:39` (item 4 row: 4c not landed), `:40` (strict compare), `:41`, `:47` (item 7) |
| S5 | `ls logs/e2e_session/ \| grep -iE "4c\|land_auth"` | `OWNER_RULING_item4c_and_offon_20261129.txt`, `OWNER_RULING_item4c_compare_failure_20261130.txt`, `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt`, `OWNER_RULING_grading_land_auth_20261130.txt`, `relay_item4c_R1_20261130.log` |
| S6 | `/bin/grep -rlniE "Already loaded\|forced reload\|\.ready" S` | `PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md`, `CHAPTER_4_FULL_SCORING.md`, `CHAPTER_9_ADDENDUM_v2_2_0.md`, `X-RIG-GPU-FAULT_R1` (another subject), `X-ITEM4C_R1` (Q4 `:39`, finding 3 `:53`), the R1 request, `exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md` |
| S7 | Read in full: the READY report (`…/20261130-115851-s12u_4cfix3/docs/drafts/item4_v1/READY_ITEM4C_FIX3_20261130.md`) and the s12t attack (`…/20261130-111910-s12t_4cfix2attack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX2_20261130.md`) | B-1; N-1..N-6; test gaps 1-4; READY §2-§7 |

**Documents that already decide or record the subject**
- Beta X-ITEM4C R1, Q4 `:39`, which asks that `.ready` be invalidated before any on history change, and finding 3 `:53`. These are fix 2's basis.
- Attack s12t B-1 and its shape (a), which fix 3 builds.
- READY fix 3 §2: the `.ready` removal is "now unnecessary, kept anyway (as the brief asks)". §7 records the open choices (no cleanup, no headroom check).
- `OWNER_RULING_item4c_compare_failure_20261130.txt:1-2`: compare stays strict under on.
- `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:2`: the advance landing authorization names fix 2 (`_land_item4c_v2`). Whether it covers fix 3 is for the lead and the owner, as READY §0 also says.

**Labels**

| Item | Label |
|---|---|
| B-1 closed (two on runs in a row, kill during the copies, mkdir fail, skips) | NEW as a measurement. The subject is ALREADY RECORDED (s12t B-1) |
| N-A: after an on run, the off run's preload always reloads. Under WATCHER with a failing reload, off stops with rc 1 where d1dfa3f gives rc 0 | ALREADY RECORDED in kind: READY fix 3 §2 says the removal is kept and no longer needed. The rc-1 case is NEW as a measured fact |
| N-1..N-5 | ALREADY RECORDED (s12t; READY §6). Re-measured here, unchanged |
| N-B: `on_history_layout` does not check the root of the job path | NEW |
| Nothing here changes a ruling | — |

**Not searched:** the host outside the repo, the ser8 archives, the private repository, project files outside the repo, and the rigs (no ssh, by rule).

## Setup

- Own clone: `/home/michael/agent_lanes_20261130/s12v_4cfix3attack/clone`. It is a clone of the main tree, checked out at `d1dfa3f`, with the 8 files from `_land_item4c_v3/FILES.txt` copied in.
  - FILES.txt holds no hashes, so I checked each file against READY §8. All 8 sha256 values match. Examples: `run_step3_full_scoring.sh` `1c9d2417…1f4d`, `utils/step2_config.py` `1855fce6…a5266`.
  - `meta_prediction_optimizer_anti_overfit.py` and `full_scoring_worker.py` are byte-identical to fix 2 (`cmp`).
- CPU only (`CUDA_VISIBLE_DEVICES=""`). TMPDIR and all output are under the lane dir. No ssh. `/dev/shm` is empty after the runs.
- The probe imports the fix-3 suite's helpers. These are its trees, which run the real shell and the real `ramdisk_preload.sh` with RAMDISK_BASE redirected. They use `SSH_DF_STUB`/`SCP_EXEC_STUB`/`DF_STUB` and `COORD_RETRY`, a coordinator stub that runs the real worker, with each remote reading its own stand-in cache.
- Every case with a comparison also runs on the d1dfa3f files (`base_overrides("d1dfa3f")`).
- At most 2 probe processes ran at once. Free memory was at least 13 GB available before each start.
- Probe: `docs/drafts/item4_v1/attack_s12v/probe_4cfix3.py.txt`. The s12t probe was re-run unchanged for `pubcrash` and `errlast`.
- Data: suite fixtures only (synthetic). I printed no draw values.

## F3 / B-1 · on bytes and the off cache

**Code read**
- Every new write sits under `if [[ "$STEP2_APPLY" == "on" ]]` (`run_step3_full_scoring.sh:292`, `:364`):
  - localhost `rm -f .ready` (`:304`);
  - the on-only subdir from `on_history_layout` (`:313-324`);
  - `mkdir -p` + `cp` into `$RAMDISK_DIR/$STEP2_HIST_SUB` (`:326-331`);
  - remote `mkdir -p …/$STEP2_HIST_SUB` (`:378`), `rm -f .ready` (`:383`), and `scp` into the subdir (`:387`).
- No line under on writes a default name in the cache. The preload (`:96-100`) is the same as at d1dfa3f.
- `utils/step2_config.py:772-778`: `bind_history` rewrites only on jobs. The off generator path is untouched (`generate_step3_scoring_jobs.py:437-448` sits inside the on branch).
- `ramdisk_preload.sh:114,136`: the standalone wipe is `rm -rf …/*`, so the subdir goes with it. No other code lists or globs the step3 dir (`/bin/grep -rln "dev/shm/prng\|RAMDISK_BASE"` over `*.py *.sh`; the only readers by name are the preload and the generator).
- The worker reads only bytes that hash to the job's values (`full_scoring_worker.py:658-677,716-735`). An on job that reads a wrong, stale or partial on-only file therefore fails closed.

**Probes** (fix 3 against d1dfa3f; the off run is a full run unless marked)

| Case | Fix 3 result | Evidence |
|---|---|---|
| `twoon_local`: warm cache, then on (alt), then on (alt2), then off with localhost `/dev/shm` at 85% | on rc 0/0. Off: `ABORT: /dev/shm at 85%`, rc 0, train and holdout **default**. Off aggregate = d1dfa3f (40 rows, 0 differ). Only the alt2 on-only dir remains: the second on run's preload wiped the first, because `.ready` was gone | `twoon_local.txt` |
| `twoon_remote`: same, stubnode at 85% | stubnode reads **default**/**default**. Off ran jobs on localhost **and** stubnode, 0 retries. Aggregate = d1dfa3f | `twoon_remote.txt` |
| `mkdirfail`: the remote `mkdir -p …/step2_on_history` fails | `WARNING … history transfer to stubnode failed … left out`. Dispatch nodes `[localhost]`, excluded `[stubnode]`; on workers ran only on localhost (a remote left out gets no work). Stubnode's default names are unchanged. A later off run with stubnode skipped reads defaults, rc 0 | `mkdirfail.txt` |
| `kill_local`: SIGKILL the Step 3 shell after the train copy, during the holdout `cp` into the on-only dir | Shell rc -9. The cache's default names are unchanged; the on-only dir holds train (alt) only; no `.ready`. An off run with a skip reads defaults, aggregate = d1dfa3f. The next on run gives rc 0 and the dir completes | `kill_local.txt` |
| `kill_remote`: SIGKILL during the remote `scp` into the on-only dir | Same as `kill_local` on stubnode. The next on run gives rc 0, with stubnode working and 0 retries | `kill_remote.txt` |
| `offonly_full` / `offonly_dry`: off with no on run before it | rc 0/0. stdout, stderr, the tree listing, `scoring_jobs.json` and the ssh/scp call log are all **equal** to d1dfa3f | `offonly_full.txt`, `offonly_dry.txt` |
| `offafter`: warm cache, on (alt), then off with no skip | Off rc 0, reads defaults, aggregate = d1dfa3f. The only stdout difference is `Preloaded (4 files)` against `Already loaded (verified)` (see N-A) | `offafter.txt` |
| `offafter_watcher_ro`: as `offafter`, but `WATCHER_MANAGED_RAMDISK=1` and the cache's `holdout_history.json` read-only | Fix 3: the off preload prints `INCOMPLETE: Only 3/4 files copied` and returns 1, and the off run **stops with rc 1 before Phase 1**. d1dfa3f: `Already loaded`, rc 0. See N-A. (The JSON's `off_train: alt` line is a probe artifact: it reads the on run's leftover `scoring_jobs.json`, because the off run stopped before writing its own) | `offafter_watcher_ro.txt`, `offafter_watcher_ro_{fix3,base}_shell_off.txt` |

Also covered by the suite, and PASS in the READY log (`R_item4c_history_binding.txt`, sha256 `6c4c9023…c6cff`, which matches READY §5):
- the four `G0.b1_*` cases, which are s12t's own four B-1 cases;
- `G2.on_jobs_read_on_only_dir`;
- `G1.on_layout_refuses_other_dirs` (jobs that disagree, or that name the default or another hash dir);
- `G1.localhost_copy_fail_stops` (read-only on-only dir);
- `G1.remote_stale_history_refused_retry_rescores`;
- `G1.remote_invalidation_fail_skips_node`.

I did not re-run them.

**Result:** no case found in which an on run changes the bytes that a later off run reads, locally or remotely.

## F2 · publish after Phase 6 (code identical to fix 2 by diff: `run_step3_full_scoring.sh` changes only at `:50-53,286-387`)

| Attack | Fix 3 result | Evidence |
|---|---|---|
| On Phase 6 fails after an earlier good on run | rc 1, `VALIDATION FAILED: Only 14 features`. No record and no `.pending`. Step 5 on: rc 1, no model | `f2_onfail_p6.txt` |
| SIGKILL between Phase 5 (`.pending` written) and the publish, after an earlier good on run | rc -9. The earlier record is gone (pre-scan `:88-89`) and `.pending` stays. I planted a `.…tmp.99999` holding a "validated" record. Step 5 on: rc 1, "binding record … is missing", so it read neither the stale `.pending` nor the tmp file. The next on run gives rc 0, publishes, and removes `.pending`. The planted tmp file stays (N-5) | `f2_kill_after_p5.txt` |
| The publish process dies after the rename (s12t `pubcrash`) | Shell rc 1, the record is `validated`, Step 5 on rc 0 and wrote the model meta. **N-1, unchanged** | `pubcrash.txt` |
| An error row in the last position (s12t `errlast`) | Phase 6 PASSED; record validated; Step 5 on rc 0 on 40 rows, with feature counts {14, 91}. **N-2, unchanged** | `errlast.txt` |
| Scored file + record copied from run A (default CLI) into run B (alt CLI) | Step 5 on rc 0, trained. The record names run A's path (`<T>/f2copy_a/…`). **N-3, unchanged** | `f2_copied.txt` |
| A good on run, then an off Step 3 that stops early (`--survivors missing.npz`, rc 1), then Step 5 on separately | The record is still present; Step 5 on rc 0. **N-4, unchanged** (fix-1 design: the pre-scan is on only) | `f2_older_pair.txt` |

## Fix 1 and the port

- These files are byte-identical to fix 2: `meta_prediction_optimizer_anti_overfit.py` (B2: `:312-313` `--step3-binding`, `:319-320` `--record-training-input`, from `:3555`) and `full_scoring_worker.py`. The shell pre-scan `:62-90` is unchanged from fix 2.
- The READY log shows these PASS, and their mutants KILLED:
  - `G1.preload_missing_source_leaves_no_record`;
  - `G1.preload_readonly_ramdisk_leaves_no_record`;
  - `G1.python_local_fail_leaves_no_record`;
  - `G2.compare_children_get_step3_binding`;
  - `G2.compare_refused_child_fails_parent`;
  - `G0.compare_off_child_fail_rc_unchanged`.
- `f2_kill_after_p5` re-confirms B1 live: a stopped on run leaves no record.
- Strict compare under on (owner ruling) is unchanged.
- I did not re-run the suites. I touched none, and the rule is that an attack agent runs only what it touched.

## Notes (not BREAKs)

- **N-A. After an on run, the next off run always reloads the cache.** This is fix 2's `.ready` removal, which fix 3 keeps (`run_step3_full_scoring.sh:304`, `:383`).
  - Normal case: the off bytes are the same, but the preload line changes (`offafter`).
  - With `WATCHER_MANAGED_RAMDISK` and a localhost reload that fails (a read-only cache file in this probe; a tmpfs ENOSPC below 80% would act the same, UNVERIFIED), the off run stops with **rc 1** where d1dfa3f gives rc 0 (`offafter_watcher_ro`).
  - Why this is not a BREAK:
    - the off code path is unchanged: d1dfa3f, given the same no-`.ready` cache, also stops with rc 1;
    - it fails closed;
    - it was asked for by Beta X-ITEM4C R1 Q4 (`:39`) and kept by the lead's brief (READY §2).
  - A second effect: if the cwd default history changed after the last preload, d1dfa3f's off run reads the stale cached bytes ("Already loaded" trusts by name). An off run after an on run on fix 3 reads the fresh cwd bytes instead. That is a difference in off input, though toward the file the run names.
  - With fix 3, the removal no longer protects anything (READY §2 says so). Whether to drop it is the lead's or owner's call.
  - Hit-rate framing: none of this changes which history an off arm reads in the item 7 paired walk-forward, provided cwd and cache agree. The measurement would be one serial on → off pair per node, checking the bytes at the job paths.
- **N-B. `on_history_layout` checks only the last two dirs of each job path.** These are `<key>` and `step2_on_history` (`utils/step2_config.py:737-740`), not the ramdisk root.
  - The shell copies to `$RAMDISK_DIR/<sub>`, and its localhost check reads that dir (`:332-349`), not the job path.
  - A job file that names `/elsewhere/step2_on_history/<key>/…` would pass the layout check and read elsewhere. The worker's hash check (`full_scoring_worker.py:669-672`) still refuses any other bytes, so this fails closed.
  - Only a hand-edited jobs file reaches this. The generator always writes `/dev/shm/prng/step3/<sub>/…`.
- **N-1..N-5** (s12t) all stand unchanged on fix 3; see the F2 table. N-6 is unchanged by reading.
- **Cleanup and size.** In WATCHER mode the on-only dirs are never wiped (READY §7). Each one holds the two history files: about 125 KB at today's main-tree sizes (`ls -l` train 99,566 B, holdout 24,902 B; I read no values). They are far too small to push a node toward the 80% headroom limit.

## Test gaps

1. N-A: an off run after an on run under WATCHER with a failing reload (rc 1 against d1dfa3f's 0). No gate pins this choice either way.
2. A real SIGKILL during the on history copies, locally and remotely, followed by an off run with a skip. Probed here (`kill_local`, `kill_remote`), but not in the suite.
3. Two on runs with different histories, then an off run with a skip (`twoon_*`), and the remote on-only `mkdir` failure (`mkdirfail`). Probed here, but not in the suite.
4. s12t gaps 2-4 (N-1 publish dies after the rename, N-2 an error row not first, a SIGKILL at each publish step) are still open. `f2_kill_after_p5` covers one SIGKILL point, here only.

## Evidence

`docs/drafts/item4_v1/attack_s12v/`. Lane clone and raw trees: `/home/michael/agent_lanes_20261130/s12v_4cfix3attack/` (`out_a`..`out_e/t/*`, each with `shell_*.txt`).

```
14d07f7580dcd3b2352beb0bb2fe2e1ce958a1682577c1a876fd6d80f5500e21  errlast.txt
19554abdfefa4163e01fd40d7e41d57115ae24a5243620b33241adebc06b350e  f2_copied.txt
68876a680f86bb7c0483ea23fa95d74fe974d0c2d19686f89ef9b036072ad6e1  f2_kill_after_p5.txt
5bae6f38721e0a5380e723bef0a6ad5d1c68bb2ee53321ae2bc998ac4a528b9f  f2_older_pair.txt
445da4816d39b07543a49578e2d1df4823090e8fe4cf74061eff92268960c0c6  f2_onfail_p6.txt
d7033616b72bc13628f8fd66c1a504f7265faa03581490cd16baecb2c23fb47f  kill_local.txt
dd9d1127ad2492693b646e98f7f60b574121ca2d56ff6dcd816a513f15b140fb  kill_remote.txt
e754ce5be85937312ad1830a6f9bc53063b9acd99afd8899c86681aa88b754fd  mkdirfail.txt
9ad3273c4c290859f56179896917297aaa9efb02832dfa518601b52c057f36db  offafter.txt
29e2b0c25118e3aec91fe8af987a818869fe8f8cb6591c3afff8edb34bf041b7  offafter_watcher_ro_base_shell_off.txt
befa90f366acd72f4ae2d33ba95686bc4c98bce3bc7f8dfc7af3bdd42f82949a  offafter_watcher_ro_fix3_shell_off.txt
2f28c192d1d6eaca02f7ab42da18e0b1f27fbe575f27b776c0de75e8e7e2def8  offafter_watcher_ro.txt
ab6b9ce9584bd0b01590ec54f034ca76d49a69950b261033d34809b0fc6eca61  offonly_dry.txt
19417def34f24bf822f6945173aa1ed715e057848666580974c2164685a53e84  offonly_full.txt
ea0b0c847f703d5d8960030f993d68a0e1fe9911bca15390b06b2791c6f366ea  probe_4cfix3.py.txt
bd229b3e73fd1591c6c8d087a780f75ec2eae70ec73699a39ce4dcb77128800a  pubcrash.txt
4006238b6eb043e36e998dcf1c50755d48b86b06037afdaae64849e8ef93e8bd  run_a_log.txt
1457844676b01c834b73fca445f1b08054ab00993a70e32613e3043fd1c786b4  run_b_log.txt
7c1e11d79373c714b078b91f864aa5af18e915bbddcc609c35f37b8faf97b3d5  run_c_log.txt
1aec831978f6a2c48d7ab9ecbde166ca58ecc9cf3e6ec63508eeb2dd101b252c  run_d_log.txt
2cde66e7401fa7728812d8c0fd9d415f9951aafc761313e797c37080139790b8  run_e_log.txt
d582fd76966f5d26e82bd8a9a9300a7facfffbd136917c66150eb4eca1c0d1cc  twoon_local.txt
dd07b5e34b27f615437d447d52c52a09f24e64f625a1bda07f0918ded3785613  twoon_remote.txt
```

To re-run (torch venv, lane dir): `CUDA_VISIBLE_DEVICES="" python3 -B -u probe_4cfix3.py clone <out> twoon_local twoon_remote mkdirfail kill_local kill_remote offafter offafter_watcher_ro offonly_full offonly_dry f2_kill_after_p5 f2_copied f2_older_pair f2_onfail_p6`. `pubcrash` and `errlast` come from the s12t probe, unchanged.

**Yardstick:** these are plumbing checks. They show that the off arm reads what it read at d1dfa3f and that the on arm reads only its CLI bytes. Whether on beats off is a hit-rate question against `k/1000` on unseen draws, for item 7's paired walk-forward. Nothing here measures it.

**Hygiene**
- Nothing was committed or pushed. No pipeline, WATCHER, relay, GPU or ssh. No write to the main tree or to any other worktree; the landing, s12u and s12t folders were only read.
- Nothing was written under `/dev/shm`: every cache is a stand-in under the lane dir, and `/dev/shm` is empty after the runs.
- This worktree has no `data/` dir, so there are no `.py` files under `data/`. The probe is kept as `.py.txt`.
