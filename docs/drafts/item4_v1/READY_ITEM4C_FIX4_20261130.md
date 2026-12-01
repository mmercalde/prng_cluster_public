# READY · item 4c fix 4 (s12w, 2026-11-30) · closes Beta X-ITEM4C R3 finding 2 (drop the default-cache sentinel removals)

## Prior record

**Searches run.** All were read only, in the main tree `/home/michael/distributed_prng_analysis`. I used `/bin/grep` so that `.json` files are not skipped. Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| # | Command | Hits read |
|---|---|---|
| S1 | `/bin/grep -rlniE "X-ITEM4C_R3\|ITEM4C R3\|item 4c fix 4\|_land_item4c_v4" S` | `exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md` (read in full), `exchange/to_beta/X-ITEM4C_R3_ALPHA_REVIEW_REQUEST_code.md` |
| S2 | `/bin/grep -rlniE "mixed.generation\|stale cache\|Already loaded \(verified\)" S` | the R3 and R1 Beta reviews; `CHAPTER_9_ADDENDUM_v2_2_0.md:96,106,123` (preload v2.1 sentinel design); `X-GCVM-LOCATED_R2_ALPHA_REPLY.md:170` (another subject: GPU page tables) |
| S3 | `/bin/grep -rniE "\.ready" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` | none |
| S4 | `ls logs/e2e_session/ \| grep -iE "4c\|fix4\|land_auth"` | `OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt` (read), `…_land_auth_4c_outcomeK_…`, `…_item4c_and_offon_…`, `…_item4c_compare_failure_…`, relay logs R1-R3 |
| S5 | `/bin/grep -niE "4c" docs/TODO_CONSOLIDATED.md` | `:39` (item 4 row), `:40`, `:41`, `:42`, `:53` (item 7) |
| S6 | Read in full: fix-3 READY (`…/20261130-115851-s12u_4cfix3/docs/drafts/item4_v1/READY_ITEM4C_FIX3_20261130.md`) and fix-3 attack (`…/20261130-131530-s12v_4cfix3attack/docs/drafts/item4_v1/ATTACK_ITEM4C_FIX3_20261130.md`, N-A) | §2 and §7 of the fix-3 READY; attack N-A lines 117-126 and test gap 1 |

**Documents that already decide or record the subject**
- Beta X-ITEM4C R3, Q3 and finding 2 (`docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md`). They record the defect, the measured split and the regression Beta asked for ("serial on → refresh default histories → off … compare the aggregate with base").
- Fix-3 READY §2. It says the fix-2 `.ready` removal is no longer needed and was kept only because the brief asked for it.
- Fix-3 attack N-A (`ATTACK_ITEM4C_FIX3_20261130.md:117-126`). It records the reload and the change in off input after the cwd defaults change.
- `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:53`. It records that the preload accepts cached files by name. This is the pre-existing stale-cache behaviour; Beta R3's Prior record cites it.
- `logs/e2e_session/OWNER_RULING_land_auth_4c_fix4_and_batching_20261130.txt:1`. The owner's advance landing authorization covers fix 4 at `~/tfm_worktrees/_land_item4c_v4`. Its conditions are: the attack finds no BREAK, the lead's fresh-copy proof passes, and Beta has no LIVE objection. `:3` says a tracked TODO line is needed at landing (CLAUDE.md rule 8). That line is the lead's.

**Labels**

| Item | Label |
|---|---|
| Drop both `.ready` removals (localhost and remote) | ALREADY RECORDED (Beta R3 Q3 and finding 2; fix-3 READY §2; attack N-A). This is its build |
| Gates `G0.refresh_*` (on → refresh defaults → off, compared with base) | ALREADY RECORDED (Beta R3 finding 2 and Q4 ask for this regression). Built here |
| Sentinel-unchanged checks in 3 existing gates; 2 gates and 4 mutants retired; 8 re-aimed or new mutants | NEW (test changes that follow from the fix) |
| `G0.b1_watcher_partial_remote_off_reads_defaults` now also accepts "Already loaded" as its skip line (§3) | NEW |
| Stale off cache after the defaults change (base behaviour) | ALREADY RECORDED (`X-E2E-GRADE_R1_BETA_REVIEW.md:53`; attack N-A). Pre-existing, not 4c's (§5) |
| On-only dirs kept in both modes now that the sentinel stays (Beta R3 Q2) | ALREADY RECORDED (Beta R3 Q2 "budget for retained copies in both modes"). Not built (§6) |
| Nothing here changes a ruling | — |

**Not searched:** the host outside the repo, the ser8 archives, the private repository, project files outside the repo, and the rigs (no ssh, by rule).

## 1. What was copied first

I copied the 8 files listed in `/home/michael/tfm_worktrees/_land_item4c_v3/FILES.txt`, byte for byte, onto this worktree at main `2eb65de`. That FILES.txt holds names only, so I checked each file against the sha256 values in fix-3 READY §8. All 8 match, and all 8 `cmp` equal to the v3 folder.

## 2. The change (one file of code)

**`run_step3_full_scoring.sh`**
- `:298-306` (localhost on block). The fix-2 `rm -f "$RAMDISK_DIR/.ready"` and its exit-3 branch are removed. A comment states why (Beta R3 finding 2; `window_optimizer.py:1272-1278` rewrites the defaults; `ramdisk_preload.sh:106` headroom skip; `:136`/`:148-150` WATCHER-managed incomplete copy).
- `:378` (remote loop). The `ssh … "rm -f ${RAMDISK_DIR}/.ready"` and its exclude-node branch are removed and replaced by a one-line comment. Nothing else in the loop changes: the on-only `mkdir` and `scp` into the on-only dir, and "a failed copy excludes the node", stay as in fix 3.
- `:47-56`, `:290-292`: comments.

**Kept as it was:** all of fix 1 (record removal at the top, B2 compare), fix 2 (Phase-6-gated publish with `step3_result`) and fix 3 (the on-only dir `step2_on_history/<train sha>_<holdout sha>/`, `on_history_layout`, the localhost hash check, workers checking both hashes). The other 7 files are byte-identical to v3.

**Effect.** An on run now writes only into the on-only dir. It never touches the default names or `.ready`, on any node. So the next off preload sees each cache exactly as base `2eb65de` would leave it.

**Off parity.** Both removed blocks ran only under `STEP2_APPLY == on`. The off path is unchanged, and `G0.shell_full_off_identical`, `G0.gen_off_identical`, `G0.shell_dry_run_off_identical`, `G0.step5_off_identical` and the other G0 gates pass against `2eb65de`.

## 3. Gates

All gates are in `tests/test_item4c_history_binding.py`.
- New option: `--fix3-src DIR` (`:1552`). Its check `P4.fix3_src_is_fix3_without_fix4` is at `:1662`; it requires both removals to be present in DIR.
- `F3.` rows run the gates below on DIR's five files.

**New gates** (`REFRESH_CASES` `:1057`, `refresh_run` `:1074`, `sc_refresh` `:1107`). Each runs this sequence:
1. Warm caches (old default bytes + `.ready`) on localhost and on stubnode.
2. A good on run with alt CLI files.
3. Rewrite `train_history.json` and `holdout_history.json` in the run dir with NEW bytes, as Step 1 does.
4. A full off run.

Each gate requires, against the same sequence at `2eb65de`:
- the bytes at the off job paths are equal on each node;
- both nodes hold one generation;
- off rc is equal, and is 0;
- the off aggregate is equal (`strip_ts`);
- stubnode ran an off job with 0 retries (its cache was really read);
- for (a), the skip line appears.

| Gate | Case | Fix 4 | v3 (`F3.` row) | Mutant (reinstates a removal) |
|---|---|---|---|---|
| (a) `G0.refresh_remote_headroom_off_equals_base` | stubnode `/dev/shm` at 85% in the off preload | PASS: both nodes old/old = base; 0 of 40 rows differ | red: localhost **new/new**, stubnode old/old; 35 of 40 rows differ | `CM_ready_rm_local_back_headroom` KILLED; `CM_ready_rm_both_back_headroom` KILLED |
| (b) `G0.refresh_watcher_partial_remote_off_equals_base` | `WATCHER_MANAGED_RAMDISK=1` on both runs; the off preload's scp of `holdout_history.json` to stubnode fails | PASS: old/old on both = base; 0 differ | red: localhost new/new, stubnode **new train / old holdout** (`INCOMPLETE: Only 3/4`); 40 of 40 differ; off rc 0 | `CM_ready_rm_local_back_watcher` KILLED (localhost new, stubnode old); `CM_ready_rm_remote_back_watcher` KILLED (stubnode new/old) |
| `G0.refresh_noskip_off_equals_base` (extra control) | no skip | PASS: old/old on both = base | red: new/new on both (consistent, but not base); 40 of 40 differ | `CM_ready_rm_both_back_noskip` KILLED |

These are named `G0.` because they are off-parity gates, the same as `sc_b1`. They get no `B.` row, because at base they hold by definition.

**Gates changed to "sentinel UNCHANGED after an on run"** (`sentinel_state` `:544` compares exists, `mtime_ns` and bytes before and after the on run):

| Gate | Before (fix 3) | Now | v3 (`F3.` row) | Mutant |
|---|---|---|---|---|
| `G1.remote_history_fail_then_off_gets_defaults` | required no `.ready` on stubnode after the on run | requires stubnode `.ready` unchanged | red (`.ready` gone) | `CM_ready_rm_remote_back_fail` KILLED (re-aims `CM_remote_sentinel_after_copy`) |
| `G1.partial_local_copy_then_off_gets_defaults` | required the off preload NOT to say "Already loaded" | requires `.ready` unchanged and the off preload "Already loaded" (as at base) | red | `CM_ready_rm_local_back_partial` KILLED (re-aims `CM_local_sentinel_after_copy`) |
| `G1.stale_default_ramdisk_not_read` | required `.ready` gone | requires `.ready` unchanged | red | `CM_ready_rm_local_back_stale` KILLED (new); `CM_shell_no_reload` still KILLED |

**Retired with the removal (they tested a step that no longer exists):**
- gate `G1.sentinel_not_removable_stops` and mutant `CM_shell_sentinel_kept`;
- gate `G1.remote_invalidation_fail_skips_node` and mutant `CM_remote_inval_fail_ignored`;
- mutants `CM_local_sentinel_after_copy` and `CM_remote_sentinel_after_copy`, replaced by the re-aimed mutants above.

Each of the 8 new mutants is one inserted line, taken from v3: `rm -f "$RAMDISK_DIR/.ready"` (`RM_LOCAL`, `:1696`), `ssh … "rm -f ${RAMDISK_DIR}/.ready" || true` (`RM_REMOTE`, `:1698`), or both.

**(c) B-1 gates from fix 3 still pass.** All four `G0.b1_*` pass, each with aggregate = base, 0 differ. One gate was changed:
- `G0.b1_watcher_partial_remote_off_reads_defaults` required the line `INCOMPLETE: Only 3/4 files copied to stubnode` in the off stdout.
- That line came from the reload, which only the removed sentinel caused. On fix 4 the off preload keeps stubnode's cache ("Already loaded", as at base) and never reaches the failing copy. The smoke run showed this gate red on fix 4 for that reason only: bytes default, aggregate = base, stubnode ran a job (`smoke1_fix4_vs_v3.txt`).
- It now accepts either line (`:971-976`, `B1_CASES`).
- Limit: "already loaded (verified)" is also printed for localhost, so that clause is weak on its own. What carries the gate are the byte, aggregate and stubnode-job checks. Its mutant `CM_on_remote_also_default_names_watcher` is still KILLED, and `F2.` is still red on fix 2.

## 4. Suite results

Every lane is a fresh clone of the main tree at `2eb65de` with the 8 files copied in (`lane.sh.txt`). Runs were CPU only (`CUDA_VISIBLE_DEVICES=""`), with TMPDIR under `/home/michael/agent_lanes_20261130/s12w_4cfix4/`. At most 2 suite processes ran at once. `free -g` showed at least 17 GB available before each start. Log headers carry HEAD and the 8 sha256 values. Logs are in `docs/drafts/item4_v1/item4c_fix4_logs/`.

| Suite | Lane | Result |
|---|---|---|
| `tests/test_item4c_history_binding.py --baseline-rev 2eb65de --prefix-src …/20261129-200945-s12m_item4c --fix1-src …/_land_item4c_v1 --fix2-src …/_land_item4c_v2 --fix3-src …/_land_item4c_v3` | R_4c (own fresh clone) | **gates 82/82; red rows 58/58** (35 `B.` at 2eb65de, 5 `R.`, 6 `F.`, 6 `F2.`, 6 `F3.`); **mutants 54/54**; RC 0; 1459 s. `Z.worktree_unchanged`, `Z.dev_shm_prng_unchanged`, `Z.no_py_under_data` PASS |
| `tests/test_item4b_input_binding.py` | R_4b (own fresh clone) | gates 34/34, mutants 30/30, RC 0 |
| `tests/test_item4_step2_reach.py` | R_C | 80/80, RC 0 |
| `tests/test_step2_worker_c2.py` | R_C | 10/10 gates, 10/10 mutants, RC 0 |
| `tests/test_step2_launcher_c1.py` | R_C | 18/18 cases, 14/14 mutants, RC 0 |
| `scripts/diagnostics/e2e_step3_selftest.py` | R_C | 18/18, RC 0 |
| `tests/test_grading_link.py` | R_C | 62 passed, 0 failed, RC 0 |

**7 of 7 suites green.**

**Counts compared with fix 3** (75 gates, 55 red rows, 50 mutants):
- Gates: 75 − 2 retired gates − 1 retired `F.` row (`remote_invalidation`, 7 → 6) + 3 refresh + 1 P4 + 6 F3 = 82, which matches the suite's count.
- Red rows: 55 − 2 `B.` rows of the retired gates (37 → 35) − 1 `F.` row + 6 `F3.` = 58.
- Mutants: 50 − 4 retired + 8 new = 54.

**Provenance.**
- The 4b suite ran with the 4c test file at an earlier byte state (`f7d91bf6…`, before the `B1_CASES` change in §3). The 4b suite does not read that file (fix-3 READY §5, by `grep`). Its other 7 files are at their final bytes.
- Every other log header shows all 8 final sha256 values.

Log sha256:
```
cdc9e3919a7056f1780fa3c92862bc212f3abc6677a191ce49f575388405e51e  R_C_e2e_step3_selftest.txt
f93619d83b377aa36f9a0cf62051042bc48c42fff7b2cca1f04158db7cf520c5  R_C_test_grading_link.txt
219713dbc715cdd34ec2c3ed5e464e348ecefe8804b3b9a85ce8808fa50eaf5d  R_C_test_item4_step2_reach.txt
d32434c60b5ca9b1a7a170fec48c82359b3dc5e10d2a1f80eec636b12864a9d5  R_C_test_step2_launcher_c1.txt
96400e4ce03b46b8dd74bba95461bf9fb39e1d40930b35527930e937ee1805ba  R_C_test_step2_worker_c2.txt
e86ed218de60eba83f45644e3f59a95ec41fb01c5a59084a1d42717def12d588  R_item4b_input_binding.txt
b02888f8d3c0b3e1c41f629abfee48948be013c020246cee01293b83f0070da6  R_item4c_history_binding.txt
3caf35885ed20a47f7e267beb3af569db0a941c9a207a1b0d35f5762e430bc1c  R_item4c_results_json.txt
149194d5e8482e13b50cca222ba7ece0d808ddbe50b5b2071f3e63ae559b38c6  smoke1_fix4_vs_v3.txt
9610c15a5f3d3e2777e86f320d0fb35e5df4564a12b5e2665e16ed960c1e55bb  smoke_driver.py.txt
455e1b27011e85a48176bb4f0c37e525a8f39e31f73c0667e667a47d2c794794  lane.sh.txt
```

Not run: the walk-forward and `tests/test_e2e_vote_harness.py`. Neither was in the brief.

## 5. What base does in these sequences (stale but consistent; pre-existing)

This was measured in the suite's base runs: `rfbase_*` trees, and the detail of each `G0.refresh_*` row.
- At `2eb65de` an on run leaves `.ready`. After Step 1 rewrites the default histories, the next off preload prints `✓ Already loaded (verified)` on every node it checks. It trusts the cache by name and sentinel (`ramdisk_preload.sh:110-112,132-134`). So both nodes score with the OLD histories:
  - (a) old/old on both; the headroom skip changes nothing;
  - (b) old/old on both; the failing copy is never attempted;
  - no skip: old/old on both.
- That is stale (the off run does not read the bytes its cwd names), but **every node holds the same generation**.
- The stale-cache question is **pre-existing and not 4c's**. It comes from the preload's name-only check (`X-E2E-GRADE_R1_BETA_REVIEW.md:53`; fix-3 attack N-A). Fix 4 restores base behaviour; it does not fix the stale cache.
- Fix 3 (with the removals) turned that into either a fresh read (no skip) or a **mixed** read (one node new, another old) whenever one node's reload was skipped or incomplete.

**Yardstick.** These are plumbing gates. They show that the off arm reads, on every node, what it reads at base. Whether a stale or a mixed holdout changes how often pools hit is a hit-rate question:
- measure pool hits against `k/1000` on draws the sieve never saw;
- use the actual distinct pool sizes;
- compare off runs whose caches match their cwd with runs whose caches do not.

That is item 7's paired walk-forward. Nothing here measures it.

## 6. Notes for the lead (not built; nothing here is a BREAK I know of)

- **Retained on-only dirs.** Before, standalone mode wiped `RAMDISK_DIR/*` when the reload ran. With the sentinel kept, that wipe runs only when a preload actually reloads (`ramdisk_preload.sh:114,136`). So `step2_on_history/<key>/` dirs now stay in both modes, one per distinct train and holdout pair, until a reload or `clear_ramdisk` (`:158-170`). This is Beta R3 Q2's "budget for retained copies in both modes". Each dir is the two history files: KB in the fixtures, real size UNVERIFIED. The measurement is the dir count and size under `/dev/shm/prng/step3/step2_on_history` after repeated origins.
- **Fix 2's reason for the removal no longer applies.** Fix 2 removed `.ready` so that a half-done copy over the default names could not be trusted. Since fix 3, an on run never writes the default names. The remaining failure modes (a failed local or remote copy into the on-only dir) are covered by `G1.partial_local_copy_then_off_gets_defaults` and `G1.remote_history_fail_then_off_gets_defaults`: defaults intact, sentinel intact. `G2.on_jobs_read_on_only_dir` covers successful copies. Workers check both hashes on every node.
- Fix-3 attack N-A (off rc 1 under WATCHER after a failing reload) goes away. After an on run the off preload keeps the cache, as at base. I did not re-probe that exact case; inferred from the code (UNVERIFIED).
- N-B and N-1..N-5 are unchanged (Beta R3 Q4: keep as recorded follow-ups).

## 7. Landing list (vs `2eb65de`)

Folder: `/home/michael/tfm_worktrees/_land_item4c_v4/` (8 files + `FILES.txt`, same format as v3; created only after all 7 suites were green).

| File | vs 2eb65de | vs fix 3 (`_land_item4c_v3`) | sha256 |
|---|---|---|---|
| `run_step3_full_scoring.sh` | modified | **changed** | `744c179f994320615346eb96b4200b2aa0a7d2d391c33e80d8ba581b5695d2d3` |
| `tests/test_item4b_input_binding.py` | modified | same | `8293f0ff590da7b9611c567ce0666b74545d2858540c76fe8ef4b87a455e7e17` |
| `tests/test_item4_step2_reach.py` | modified | same | `4d46e851842ae11ea8a720256b3a04580f151f0d74ec90be77e55cbfd8116e51` |
| `tests/test_item4c_history_binding.py` | new | **changed** | `ecb9a1c503d769d088c0570d1f1c5a984e1eb272a4501e94fa64fc6c26023d02` |
| `full_scoring_worker.py` | modified | same | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | same | `d04b818152283583473d8e384530930c1e25baca225e5348e725314e8afc0da9` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | same | `e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70` |
| `utils/step2_config.py` | modified | same | `1855fce69ad280cc18f236bdb93dfe67cd015093320d71a01b422f7a78d5a266` |

Plus this report and `docs/drafts/item4_v1/item4c_fix4_logs/` (11 files; sha256 in §4). None of the files is in the owner-by-hand set.

**Hygiene**
- Nothing was committed or pushed. No pipeline, WATCHER, relay, GPU, ssh or network was used.
- Nothing was written to the main tree or to another worktree. The v1, v2 and v3 folders, s12m, s12u and s12v were only read.
- Nothing was written under `/dev/shm`: `Z.dev_shm_prng_unchanged` PASS, and every cache was a private stand-in.
- No `.py` files are under `data/`: the R_C clone's `data/` holds 0 `.py`, and this worktree has no `data/`.
- Lane clones and raw output stay under `/home/michael/agent_lanes_20261130/s12w_4cfix4/`.
- Synthetic draws only. No draw values were printed.
