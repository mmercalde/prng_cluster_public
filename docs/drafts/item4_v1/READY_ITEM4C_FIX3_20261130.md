# READY · item 4c fix 3 (s12u, 2026-11-30) · closes attack s12t B-1 (shape a)

## Prior record

**Searches run.** All read only, in the main tree `/home/michael/distributed_prng_analysis`, using `/bin/grep` so `.json` is not skipped. Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command | Hits read |
|---|---|---|
| S1 | `/bin/grep -rniE "step2_on_history\|on-only (history\|dir)\|on-only location" S` | none |
| S2 | `/bin/grep -rniE "s12t\b\|s12t " S` | none (the attack report is not in the main tree yet) |
| S3 | `/bin/grep -rlniE "X-ITEM4C" S` | `exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md`, `exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md`, `exchange/LEDGER.md`, `exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md`, `…_R2_BETA_REVIEW.md` |
| S4 | `/bin/grep -niE "4c" docs/TODO_CONSOLIDATED.md` | `:39` (item 4 row, 4c), `:40` (compare-child failure), `:41` (grading link), `:47` (item 7) |
| S5 | `ls logs/e2e_session/ \| grep -iE "4c\|fix3\|land_auth"` | `OWNER_RULING_item4c_and_offon_20261129.txt`, `OWNER_RULING_item4c_compare_failure_20261130.txt`, `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt`, `OWNER_RULING_grading_land_auth_20261130.txt`, `relay_item4c_R1_20261130.log` |
| S6 | `/bin/grep -rniE "WATCHER_MANAGED_RAMDISK" docs/PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md docs/CHAPTER_4_FULL_SCORING.md` | `PROPOSAL_Unified_Ramdisk…:286,315,362,471` (the preload design), `CHAPTER_4_FULL_SCORING.md:406` (standalone vs WATCHER-managed). Neither covers on bytes left in the cache for an off run. |
| S7 | Read in full: the s12t attack report (`/home/michael/tfm_worktrees/sub/20261130-111910-s12t_4cfix2attack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX2_20261130.md`) and the fix-2 READY report (`…/20261130-100421-s12s_4cfix2/docs/drafts/item4_v1/READY_ITEM4C_FIX2_20261130.md`) | B-1, N-1..N-6, test gaps 1-4; fix 2 §2-§8 |

**Documents that already decide or record the subject**
- Attack s12t B-1 and its shape (a) (attack report §F3, "Possible shapes"). The lead chose shape (a) in the task brief.
- Beta X-ITEM4C R1 Q4 and finding 3 (`docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md`): the off cache must not be trusted after an on copy. Fix 2 answered it for failed copies; B-1 is the same class for successful copies.
- `logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:2`: the advance landing authorization names **fix 2** (`~/tfm_worktrees/_land_item4c_v2`) and requires no BREAK from its attack agent. s12t found one, so fix 2 does not land under it. Whether that authorization covers fix 3 is for the lead and the owner. I do not assume it does.

**Labels**

| Item | Label |
|---|---|
| On-only history dir; on jobs point there; default names never written under on | ALREADY RECORDED (attack s12t B-1, shape a; lead brief). This is its build |
| The four B-1 gates and the on-location gate | ALREADY RECORDED as test gap 1 (attack report "Test gaps"). Built here |
| Harness fault: a `utils/`-only mutant does not reach a generator that the shell runs from a symlink (§4) | NEW |
| N-1..N-6, test gaps 2-4 | ALREADY RECORDED (attack report). Not built here (§6) |
| The open choices in §7 (dir name, no cleanup, no headroom check) | NEW, for the lead or owner |
| Nothing here changes a ruling | — |

**Not searched:** the host outside the repo, the ser8 archives, the private repository, project files outside the repo, and the rigs (no ssh, by rule).

## 1. What was copied first

The 8 files listed in `/home/michael/tfm_worktrees/_land_item4c_v2/FILES.txt`, copied byte for byte onto `d1dfa3f` (this worktree). All 8 sha256 values matched that folder (for example `run_step3_full_scoring.sh` `cf98031d6a9ab041…`, `utils/step2_config.py` `4ed803d563ee5707…`). Fix 2 (with fix 1 and the port) is the base for fix 3.

## 2. The change

**Under `--step2-apply on`, the CLI histories go only to an on-only dir of the Step 3 ramdisk:**
`<ramdisk>/step2_on_history/<train sha256>_<holdout sha256>/<basename>`.
This happens on localhost and on each remote. The on jobs name that dir. Nothing an off run reads is written.

- `utils/step2_config.py:708-722`: `ON_HISTORY_DIR = "step2_on_history"` and `on_history_subdir(shas)`.
- `utils/step2_config.py:725-749`: `on_history_layout(jobs)`. This is the shell-side check. Every job must name both files inside the on-only dir keyed by its own history hashes, and all jobs must agree. It returns the subdir.
- `utils/step2_config.py:753-778`: `bind_history` (generator, on only) now moves each job's `--train-history` / `--holdout-history` from `<ramdisk>/<basename>` to `<ramdisk>/<subdir>/<basename>` (`:772-778`). Off jobs are built by `generate_jobs` and never pass through here, so they are byte-identical (gate `G0.gen_off_identical`, 4b and 4c suites).
- `generate_step3_scoring_jobs.py:437,445-448`: imports `on_history_subdir` and prints one more line under on (`Step 2 history dir (on only, …)`).
- `run_step3_full_scoring.sh` (localhost block):
  - `:301-307`: the fix-2 `.ready` removal is kept, first, unchanged.
  - `:308-324`: `STEP2_HIST_SUB` comes from `on_history_layout` on `scoring_jobs.json`. If the jobs do not name the on-only dir, the run exits 3 before dispatch.
  - `:325-331`: `mkdir -p` the dir, then copy both CLI files into it. Any failure exits 3, with the same error text as before.
  - `:332-349`: the existing hash check (job 0's hashes against the bytes) now reads the on-only dir.
- `run_step3_full_scoring.sh` (remote loop):
  - `:376-378`: `ssh mkdir -p ${RAMDISK_DIR}/${STEP2_HIST_SUB}`.
  - `:379-386`: the fix-2 `.ready` removal is kept, unchanged, before any history copy. If it fails, the node is left out.
  - `:387`: the history `scp` targets `${RAMDISK_DIR}/${STEP2_HIST_SUB}/`. If it fails, the node is left out, as before.
- `run_step3_full_scoring.sh:50-53,286-291`: comments.
- `ramdisk_preload.sh`, the off job paths and the off shell path are not changed. The on block runs only under `STEP2_APPLY == on` (`:292`). Gates `G0.shell_full_off_identical`, `G0.gen_off_identical` and `G0.shell_dry_run_off_identical` are PASS. Mutant `CM_shell_reload_off_too` is KILLED.

**Fix 1 and fix 2 kept:**
- Fix 1: the record removal at the top, the B2 compare children, and strict compare.
- Fix 2 F2: the record is published after Phase 6, temp file plus rename, with `step3_result`.
- Fix 2 F3: `.ready` is removed before any history change, on localhost and on each remote.

**Fix-2 step now unnecessary, kept anyway (as the brief asks):** the `.ready` removal.
- An on run no longer writes any file that the preload or an off job names. So a kept `.ready` can no longer hide changed bytes.
- Removing it now only makes the next preload reload the same default bytes.
- It breaks nothing; every suite is green.
- The measured effect: mutant `CM_remote_sentinel_after_copy` (the fix-1 order) first **SURVIVED** its byte gate (run 1, §5). The off bytes are now right either way. The gate `G1.remote_history_fail_then_off_gets_defaults` now also requires that stubnode has no `.ready` after the on run, which pins the kept step. With that, the mutant is KILLED.

**Shell-side check (`on_history_layout`), why:** the shell must copy to the same dir the jobs read. It takes that dir from the jobs, after checking that the dir matches the jobs' own hashes. It does not rebuild the dir name in bash. A job file that names any other dir stops the run (exit 3). Gate: `G1.on_layout_refuses_other_dirs`.

## 3. Gates (red on fix 2, green now)

All 4c gates are in `tests/test_item4c_history_binding.py`. The new options are `--fix2-src DIR` (`:1456`) and the `P3.` check (`:1544`); the `F2.` rows run `sc_b1` and `sc_onloc` on DIR's five files.

**B-1 gates** (`sc_b1`, `:949-1039`; stubs ported from the attack probe `probe_4cfix2.py.txt:38-49`):
- Setup: warm caches with the default bytes and `.ready`. Then a **good** on run (rc 0) with alt CLI bytes under the default basenames. Then an off run in which the preload skips the node.
- Each gate needs four things:
  - the skip line appears in the off stdout;
  - the bytes at the off job paths, on the node that runs them, equal the defaults;
  - off rc 0;
  - for full off runs, the off aggregate (`strip_ts`) equals the aggregate from the same sequence on d1dfa3f's five files. For remote cases, stubnode must also run an off job with no retry, so the remote cache really was read.
- The coordinator stub is `COORD_RETRY`: a remote reads its own `stubroot/<host>/_ramdisk`.

| Gate | Case (attack s12t) | Fix 3 | Fix 2 (`F2.` row) |
|---|---|---|---|
| `G0.b1_remote_headroom_off_reads_defaults` | stubnode `/dev/shm` at 85%, full off run | PASS: defaults; aggregate = d1dfa3f (40 rows, 0 differ); stubnode ran a job, 0 retries | red: train **alt**, holdout **alt**; 35 of 40 rows differ |
| `G0.b1_local_headroom_dryrun_off_reads_defaults` | localhost at 85%, off `--dry-run` | PASS | red: alt, alt |
| `G0.b1_local_headroom_full_off_equals_base` | localhost at 85%, full off run | PASS: aggregate = d1dfa3f (0 differ) | red: alt, alt; 40 of 40 rows differ |
| `G0.b1_watcher_partial_remote_off_reads_defaults` | `WATCHER_MANAGED_RAMDISK=1`, the off preload scp of train to stubnode fails (`INCOMPLETE: Only 3/4`) | PASS: aggregate = d1dfa3f | red: train **alt**, holdout default; 35 of 40 differ |

These gates are named `G0.` because they are off-parity gates: at d1dfa3f they hold by definition (an on run there never wrote the cache). For the same reason they get no `B.` row, which is the same treatment `sc_off` gets.

**On-location gates** (`sc_onloc`, `:1041-1118`, in `SCEN`, so they also get `B.` rows):

| Gate | What it checks | Fix 3 | Fix 2 | d1dfa3f |
|---|---|---|---|---|
| `G2.on_jobs_read_on_only_dir` | Remote node, warm default caches on both hosts, alt CLI, real on run. Every job names `/dev/shm/prng/step3/step2_on_history/<sha(alt train)>_<sha(alt holdout)>/<name>`. On localhost **and** stubnode, the files there hash (sha256) to the CLI values. The default names on both hosts still hold the default bytes. Both hosts ran a job, rc 0, with no retry: the default names hold other bytes, so a worker reading them would refuse. Rows and the record carry the CLI hashes | PASS | red (paths not in the on-only dir; default names hold alt) | red |
| `G1.on_layout_refuses_other_dirs` | Unit test: `on_history_layout` accepts a good job list. It refuses a job that names the default dir, a dir keyed by another hash, and two jobs that disagree | PASS | red (function absent) | red |

**Existing gates whose setup changed with the layout** (the intent is the same; the details are in the log):
- `G1.stale_default_ramdisk_reloaded` is renamed `G1.stale_default_ramdisk_not_read` (`:532-569`). The on run now reads the CLI bytes from the on-only dir and leaves the stale default names alone, with `.ready` gone. Before, it replaced them. Its mutant `CM_shell_no_reload` is KILLED.
- `G1.localhost_copy_fail_stops` (`:570-588`): the on-only dir is also made read-only. `lock_ramdisk` now changes files only, not the subdir (`:296-304`).
- `G1.partial_local_copy_then_off_gets_defaults` (`:883-898`): the on-only dir's holdout file is also made read-only, so train lands and holdout fails, in both layouts.
- `G1.remote_stale_history_refused_retry_rescores` (`:623-637`): the stale train is planted at the on-only path on stubnode too. Without it, a missing file would be refused, and `CM_worker_train_unchecked_remote` would survive.
- `G1.remote_history_fail_then_off_gets_defaults`: it also requires that stubnode has no `.ready` after the on run (§2).
- Test stubs:
  - `SCP_EXEC_STUB` keeps the sub-path under the ramdisk. It fails, like real scp, when the target dir is missing.
  - The coordinator stubs drop t4b's new flat-fold line (`COORD_RUN_NOFLAT`, `:216-231`), so job paths map onto the real stand-in.
  - `tests/test_item4b_input_binding.py:75-79,312,823` and `tests/test_item4_step2_reach.py:477-479`: these suites map job paths onto a flat run tree that holds the CLI files under their basenames. They now fold the on-only dir back first.

## 4. Mutants

All in the 4c suite's `MUT` list (`:1737-1772`). Final run: see §5.

| Mutant | One change | Killed by |
|---|---|---|
| `CM_on_local_also_default_names` | localhost also copies both CLI files over the default names | `G0.b1_local_headroom_full_off_equals_base` |
| `CM_on_local_also_default_names_dry` | localhost also copies train over the default name | `G0.b1_local_headroom_dryrun_off_reads_defaults` |
| `CM_on_remote_also_default_names_headroom` | remote scp also into the cache root | `G0.b1_remote_headroom_off_reads_defaults` |
| `CM_on_remote_also_default_names_watcher` | same | `G0.b1_watcher_partial_remote_off_reads_defaults` |
| `CM_gen_no_on_subdir` | `bind_history` leaves the default paths | `G2.on_jobs_read_on_only_dir` (shell rc 3 at the layout check) |
| `CM_remote_hist_to_cache_root` | remote scp into the cache root only | `G2.on_jobs_read_on_only_dir` (stubnode's on-only dir missing, so its job is refused and retried) |
| `CM_layout_dir_unchecked` | `on_history_layout` skips the dir check | `G1.on_layout_refuses_other_dirs` |

**Harness fault found (NEW, pre-existing):** `build_tree` symlinks unchanged files. Python resolves the script's symlink for `sys.path[0]`, so a generator the shell runs from a symlink imports `utils/` from the lane clone, not from the tree. A `utils/`-only mutant therefore never reaches the generator in a shell run.
- In run 1, `CM_gen_no_on_subdir` **SURVIVED** for this reason. I reproduced it: the tree's `utils/step2_config.py:778` was mutated, but the jobs still named the on-only dir.
- The mutant now also puts the generator into the tree as a real file. It is then KILLED.
- Older `utils/` mutants that reach the generator only through the shell may have the same blind spot. I did not audit them. UNVERIFIED.

## 5. Runs

Each lane is a fresh clone of main at d1dfa3f with the 8 files copied in. CPU only. TMPDIR is on the big disk. The 4b and 4c suites each ran in their own clone, at most 2 suites at once. Lane script: `/home/michael/agent_lanes_20261130/s12u/lane.sh`. Log headers carry HEAD and the 8 sha256 values.

| Suite | Lane | Result | Log (`docs/drafts/item4_v1/item4c_fix3_logs/`) |
|---|---|---|---|
| `tests/test_item4c_history_binding.py --baseline-rev d1dfa3f --prefix-src …/20261129-200945-s12m_item4c --fix1-src …/_land_item4c_v1 --fix2-src …/_land_item4c_v2` | R_4c2 (own fresh clone) | **gates 75/75; red rows 55/55 (37 `B.` at d1dfa3f, 5 `R.` before fix 1, 7 `F.` on fix 1, 6 `F2.` on fix 2); mutants 50/50; RC 0**; 1411 s; `Z.no_py_under_data`, `Z.dev_shm_prng_unchanged` PASS | `R_item4c_history_binding.txt`, `R_item4c_results_json.txt` |
| `tests/test_item4b_input_binding.py` | R_4b (own fresh clone) | gates 34/34, mutants 30/30, RC 0; `Z.no_py_under_data` PASS | `R_item4b_input_binding.txt` |
| `tests/test_item4_step2_reach.py` | R_C | 80/80, RC 0 | `R_C_test_item4_step2_reach.txt` |
| `tests/test_step2_worker_c2.py` | R_C | 10/10 gates, 10/10 mutants, RC 0 | `R_C_test_step2_worker_c2.txt` |
| `tests/test_step2_launcher_c1.py` | R_C | 18/18 cases, 14/14 mutants, RC 0 | `R_C_test_step2_launcher_c1.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | R_C | 18/18, RC 0 | `R_C_e2e_step3_selftest.txt` |
| `tests/test_grading_link.py` | R_D | 62 passed, 0 failed, RC 0 | `R_D_test_grading_link.txt` |

**7 of 7 suites green.**

**Provenance note:** the six suites other than 4c ran once, with 7 of the 8 files at their final bytes. The 8th file, `tests/test_item4c_history_binding.py`, was at its run-1 bytes (`1739a20526400b6a…` in their headers). None of those suites reads that file (`grep -rl test_item4c_history_binding tests/ scripts/` finds only the file itself), so their results stand for the final code. The final 4c run's header has all 8 final sha256 values.

**Red along the way:**
- **Run 1 of the 4c suite: RC 1.** Gates 75/75, red rows 55/55, mutants **48/50**. Two mutants SURVIVED (log `run1_R_item4c_history_binding_MUT2SURVIVED.txt`):
  - `CM_remote_sentinel_after_copy`: fix 3 makes the remote `.ready` order invisible in the bytes. Fixed by also pinning the kept fix-2 step (§2).
  - `CM_gen_no_on_subdir`: the harness symlink fault (§4).

  These were test faults, not code faults. Only the 4c test file changed after run 1; the final run is the rerun.
- The smoke runs before the proofs showed the six new gates red on fix 2 and green on fix 3, and the revised gates green (`smoke1_new_gates_fix3.txt`, `smoke2_new_gates_fix2_and_revised.txt`).

Log sha256:

```
ca47fbeebf5439a2a73a302de6a4f5a16db9a353b7977270bb65e4f94dbba239  R_C_e2e_step3_selftest.txt
36c4a893fb82d9c9eadb61b3e49750d7ba1b7714bba67dc13f507501556613d7  R_C_test_item4_step2_reach.txt
cf9590d342656f85f4fd879fca009103f093c869bda0fe5780fc7d26808e8363  R_C_test_step2_launcher_c1.txt
07d2b66259ae700c5739b2ebbe2202961141c6d15169b6551ceb7d25045bcb66  R_C_test_step2_worker_c2.txt
fce06cd732862e53bc702ea697590716ede14ed3a348015fd611a1d80b2ea6e3  R_D_test_grading_link.txt
1c5f9fdb07402db7ce0a80c92aa691953fce41d884f25a9bb04c51232b846b17  R_item4b_input_binding.txt
6c4c90235bcf8777b13fa3dba9a98e9f2512b4f7fbfb2101df467421ef2c6cff  R_item4c_history_binding.txt
999c69c95358b6bf0be809ebd160aeff490521b8fc3a0e092cd0666163cc854d  R_item4c_results_json.txt
733fd1cf3045046f0796d0fecb9dc7909dc1b60db5632e348bdf469825db31e5  run1_R_item4c_history_binding_MUT2SURVIVED.txt
5510e7f37aca9d98fa0b013db64f7290ce7a80fa91cfa7f75f47a3ffe31821e2  run1_R_item4c_results_json.txt
bf7d0c097a2ae8f491d638dba1412764a60cd033f3a7b16bcb9f8e5daedccc5a  smoke1_new_gates_fix3.txt
4d06c0dffa498636dca780bc7491b01d26b943e45152a5d865b69951abc256b5  smoke2_new_gates_fix2_and_revised.txt
```

Not run: the walk-forward (by the brief), and `tests/test_e2e_vote_harness.py` (it imports no changed file; fix 2 READY §5).

## 6. Attack notes and gaps not fixed here (not BREAKs; the brief says to fix only BREAKs)

- **N-1:** the publish process dies after the rename. Result: rc 1 with a validated record. The suggested one-line `rm -f` of the record in the failure branch is not built.
- **N-2:** Phase 6 checks only the first row, so an error row elsewhere is published as validated. This is older than fix 2. Not built.
- **N-3:** Step 5 does not compare the `step3_result` paths with the paths it actually reads, and a hand-written record is accepted. Not built.
- **N-4:** an older on pair survives a failed off Step 3. This is by design of fix 1; item 7's frozen run scope is the place for it.
- **N-5:** a leftover `.<record>.tmp.<pid>` after a SIGKILL. Not built.
- **N-6:** a Phase 5 log line changed (on only). Nothing to do.
- **Test gaps 2-4** (publish dies after the rename; an error row in another position; real SIGKILL at each step) are not built. Gap 1 is built (§3).

## 7. Open choices for the lead or owner (shape a does not settle them; I did not choose beyond the brief's example)

- **Name and key.** I used the brief's example as written: a subdir of the cache keyed by the history sha256. Concretely, `step2_on_history/<train sha256>_<holdout sha256>/` (`utils/step2_config.py:714,722`). The string is one constant.
- **Cleanup of old on-only dirs: none added.**
  - In standalone mode, the next preload that reloads a node wipes `RAMDISK_DIR/*` (`ramdisk_preload.sh:114,136`). The on-only dir goes with it, and since fix 2 the on run always removes `.ready`.
  - Under `WATCHER_MANAGED_RAMDISK` there is no wipe, so one dir per distinct train and holdout pair stays in `/dev/shm` until a `clear_ramdisk` (`:158-170`).
  - Size per dir is the two history files (KB, by reading the fixtures; the real file sizes are UNVERIFIED).
- **Headroom:** the on copy does not call `check_ramdisk_headroom`. This is the same as fix 1 and fix 2. A full `/dev/shm` makes the copy fail, which is fail closed: exit 3 on localhost, node left out on a remote.
- **Concurrent Step 3 runs on one ramdisk:** a standalone preload in another run can wipe the on-only dir between copy and dispatch. Then the workers refuse (missing file), which is fail closed. This was already unsafe before fix 3.
- **Landing authority:** see the Prior record. The owner's advance authorization names fix 2.

**Yardstick:** these are plumbing gates. They make sure the off arm reads exactly what it read at d1dfa3f, and the on arm reads exactly its CLI bytes. Whether on beats off is a hit-rate question against `k/1000` on unseen draws, measured in item 7's paired walk-forward. Nothing here measures it.

## 8. Landing list (vs d1dfa3f)

| File | vs d1dfa3f | vs fix 2 (`_land_item4c_v2`) | sha256 |
|---|---|---|---|
| `full_scoring_worker.py` | modified | same | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | **changed** | `d04b818152283583473d8e384530930c1e25baca225e5348e725314e8afc0da9` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | same | `e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70` |
| `run_step3_full_scoring.sh` | modified | **changed** | `1c9d2417377778d37370750fdeaea1403019a7edbd51f6d216a3a0ca61902f4d` |
| `tests/test_item4b_input_binding.py` | modified | **changed** | `8293f0ff590da7b9611c567ce0666b74545d2858540c76fe8ef4b87a455e7e17` |
| `tests/test_item4c_history_binding.py` | new | **changed** | `82d3f78107259f25f255b50ea14ad08b24aba9661916a498886041877f545afb` |
| `tests/test_item4_step2_reach.py` | modified | **changed** | `4d46e851842ae11ea8a720256b3a04580f151f0d74ec90be77e55cbfd8116e51` |
| `utils/step2_config.py` | modified | **changed** | `1855fce69ad280cc18f236bdb93dfe67cd015093320d71a01b422f7a78d5a266` |

Plus this report and `docs/drafts/item4_v1/item4c_fix3_logs/` (12 .txt files, sha256 in §5). None of the files is in the owner-by-hand set.

FILES.txt-style list:

```
./run_step3_full_scoring.sh
./tests/test_item4b_input_binding.py
./tests/test_item4_step2_reach.py
./tests/test_item4c_history_binding.py
./full_scoring_worker.py
./generate_step3_scoring_jobs.py
./meta_prediction_optimizer_anti_overfit.py
./utils/step2_config.py
./docs/drafts/item4_v1/READY_ITEM4C_FIX3_20261130.md
./docs/drafts/item4_v1/item4c_fix3_logs/
```

**Hygiene**
- Nothing was committed or pushed. No pipeline, WATCHER, relay, GPU or ssh. Nothing was written to the main tree or to another worktree; the fix-2, s12m and s12t folders were only read.
- Nothing was written under `/dev/shm`: `Z.dev_shm_prng_unchanged` PASS, and every cache is a private stand-in under the lane's `logs/`.
- The lane clones' `data/` dirs (selftest and grading-link outputs, 0 `.py` files) were moved to `/home/michael/agent_lanes_20261130/s12u/data_moved/`. This worktree has no `data/`.
- Lane clones, raw logs and the smoke drivers stay under `/home/michael/agent_lanes_20261130/s12u/`.
- Before every lane start: free memory was at least 12 GB available, and `/` had 463 GB free and `/mnt/scratch` 204 GB.
