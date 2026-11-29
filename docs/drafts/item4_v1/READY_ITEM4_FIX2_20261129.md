# READY — item 4 fix 2: the reach suite no longer writes /dev/shm/prng (2026-11-29)

Team Alpha task agent s12f. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-040946-s12f_item4fix2`,
main `435a46b` plus the landing set `~/tfm_worktrees/_land_item4_v1` (FILES.txt). No commit, no push,
no pipeline, no relay, no GPU (`CUDA_VISIBLE_DEVICES=""`), no rig, no ssh. Synthetic data only.
Nothing was written under /dev/shm by this session (section 5 gives the evidence and its limits).

## Prior record

1. **Searches run** (worktree at 435a46b, read only; `/bin/grep` so .json is not skipped):
   - `/bin/grep -rlnE 'dev/shm|ramdisk_preload' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   - `/bin/grep -nE 'shm|ramdisk' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (no hits)
   - `/bin/grep -n -i 'shm|ramdisk' docs/PROJECT_FILE_CATALOG.md`
   - main tree, read only: `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` (finding 2)
   - `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:169-183`
   - in-tree suites: `grep -n 'shm|ramdisk|run_step3|bash'` over the reach suite, C1, C2, both e2e selftests.
2. **Documents found that decide or record the subject:**
   - Beta X-ITEM4-STEP2 R1 finding 2 (main tree `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md:41`):
     the reach suite's shell cases can write the shared ramdisk; redirect or stub preload and rerun.
   - `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:183`: the host-wide `/dev/shm/prng/step3` "cannot be
     isolated"; the e2e harness avoids it (`scripts/diagnostics/e2e_step3_harness.py:26-27`).
   - `docs/PROPOSAL_Unified_Ramdisk_Steps_3_and_5_v1_1.md` (catalog `docs/PROJECT_FILE_CATALOG.md:610`):
     the design of the shared per-step ramdisk. Not changed here.
   - Prior watch on the same path: `scripts/diagnostics/e2e_step3_selftest.py:66-68` (WATCHED includes
     `/dev/shm/prng`).
   - Hits in the TB_RULING_REQUEST, PROPOSAL, CHAPTER and audit files are about the production ramdisk
     (design, rigs, Steps 3/5). None governs a test writing it. Read at the hit lines only.
3. **Labels:**
   - Preload written by the reach suite's shell cases: `ALREADY RECORDED` (Beta R1 finding 2). This is the fix.
   - Test-owned preload redirect plus the /dev/shm snapshot gate: `NEW` (test code only).
   - A different session (`s11i_gradefix4`) wrote /dev/shm/prng/step3 at 04:43:52 with an unfixed copy of
     the suite (section 5): `NEW`, a status for the lead. Same cause as finding 2.
   - No production change, so no ruling is changed.
4. **Not searched:** the host outside this box, ser8 archives, the private repository, project files not in the
   repository, other agents' sessions (only their on-disk `logs/test_item4_step2_reach/run` dirs were read).

## 1. The cause, as measured

- `run_step3_full_scoring.sh:40-47` sources `ramdisk_preload.sh` and calls `preload_ramdisk` before the
  argument loop (`:124-126` sets `DRY_RUN`, `:211-215` stops). So `--dry-run` still stages files.
- `ramdisk_preload.sh:20-23`: `RAMDISK_BASE="/dev/shm/prng"`, dir `step3`; `:104-129` (localhost) does
  `mkdir -p`, `rm -rf` the dir's contents when no WATCHER flag is set, copies the 4 files and touches `.ready`.
- Old suite: `run_shell` ran the real shell in a run tree whose `ramdisk_preload.sh` is a symlink to the real
  one (`build_tree`, `tests/test_item4_step2_reach.py:311-336`). Every shell case therefore wrote the host-wide
  dir. The mutant in section 3 reproduces exactly what was found on 11-28: the 4 fixtures plus `.ready`.

## 2. The fix (test code only; `tests/test_item4_step2_reach.py`)

No production file changed. Every production file has the same sha256 as the landing set (section 7).

- `redirect_preload` (`:382-401`): before each shell case, replace the run tree's `ramdisk_preload.sh`
  symlink with a copy of that tree's own preload, with only the line `RAMDISK_BASE="/dev/shm/prng"` (`:109`,
  `ramdisk_preload.sh:20`) changed to `<run>/_ramdisk/prng`. The preload logic still runs as real code. It
  refuses if the line is not found exactly once, or if `/dev/shm/prng` still appears after the change.
  The unlink removes the link, not its target.
- `shm_refuse` (`:374-379`): refuses any preload base at or under `/dev/shm` (realpath).
- `run_shell` (`:408-417`): always redirects, and drops `_RAMDISK_NODES_CACHED`, `_RAMDISK_CLUSTER_NODES`
  and `WATCHER_MANAGED_RAMDISK` from the child env. The preload reads these (`ramdisk_preload.sh:26-40,86`),
  and an inherited node list could otherwise add ssh nodes. `distributed_config.json` in each run tree is
  localhost only (`:348-350`, as before).
- Every shell call goes through `run_shell`. Callers: `:900-901`, `:924`, `:1185` (mutant), and the CM_shell mutants at `:1275,1280` in
  `run_code_mutant`.
- `shm_snapshot` / `shm_diff` / `g_shm_unchanged` (`:420-451`): names, mode, size and mtime_ns of every
  entry under `/dev/shm/prng`, root included, read only.

New gates:
- `G0.preload_redirected (baseline shell)` / `(new shell)` (`:903-904`): positive control. The preload ran
  and staged its 4 files plus `.ready` in `<run>/_ramdisk/prng/step3`, and the link was replaced.
- `G0.shm_unchanged_after_first_shells` (`:905`).
- `Z.shm_unchanged` (`:1238`): snapshot taken at the very start of `main` (`:852`), compared at the end
  after all shell cases, mutants and the C1/C2 children.

Other suites checked for the same write (by reading):
- `tests/test_step2_launcher_c1.py:77-91,145`: already writes a stub preload into its fixture
  (`<fixture>/ramdisk/step2`, no ssh, no /dev/shm). The Step 2 launcher sources it via `$(dirname "$0")`
  (`run_scorer_meta_optimizer.sh:90`). No change.
- `tests/test_step2_worker_c2.py`: runs no shell (only `git` subprocess calls, `:80,88,351`). No change.
- `scripts/diagnostics/e2e_step3_selftest.py`: reads the launcher text only (`:201`) and already watches
  `/dev/shm/prng` (`:66-68`). No change.
- `scripts/diagnostics/e2e_walk_forward_selftest.py`: runs the runH wrapper scripts with `taskset` stubbed
  (`:466-472`). The driver lists `/dev/shm` as FORBIDDEN (`scripts/diagnostics/e2e_walk_forward.py:108`),
  and none of the 4 wrappers names ramdisk, run_step3 or shm (grep, no hits). No change.
- `scripts/diagnostics/e2e_step3_harness.py:26-27`: never calls the shell or the preload.
- These four are covered by reading plus the before/after listing in section 5, not by a gate of mine.

## 3. Mutants (new, both in the reach suite)

- `RM_preload_hostwide` (`:1177-1189`): the old behaviour, with preload staged in the shared host-wide base
  instead of the run's own dir. A stand-in dir under `--out`, laid out like today's `/dev/shm/prng` (`prng/`
  plus an empty `step3/`), plays the host-wide base. The real /dev/shm is never the target (`shm_refuse`).
  The same `g_shm_unchanged` check runs on it.
  **KILLED**: shell rc 0; `+step3/.ready`, the 4 fixture files, and the step3 mtime changed
  (`fix2_logs/reach_full.txt`).
- `RM_shm_mtime_only` (`:1191-1201`): the same names and sizes with one mtime moved by 1 s, which is what
  rewriting the same bytes looks like. **KILLED.**
- The 24 earlier mutants all still read KILLED. In total, 26 of 26 are KILLED.

## 4. Runs (all CPU, sequential, `TMPDIR=/mnt/scratch/tmp_item4fix2`)

| suite | result | rc | log |
|---|---|---|---|
| tests/test_item4_step2_reach.py (all gates, all mutants, includes G9 C1/C2) | 80/80 gates pass, 26/26 mutants KILLED, 224 s | 0 | `fix2_logs/reach_full.txt` |
| tests/test_step2_launcher_c1.py | RESULT: PASS | 0 | `fix2_logs/c1.txt` |
| tests/test_step2_worker_c2.py | RESULT: PASS | 0 | `fix2_logs/c2.txt` |
| scripts/diagnostics/e2e_step3_selftest.py | 18/18 gates | 0 | `fix2_logs/e2e_step3.txt` |
| scripts/diagnostics/e2e_walk_forward_selftest.py | 108/108 gates, 4045 s | 0 | `fix2_logs/e2e_wf.txt` |

- The reach suite had 74 gates in FIX1 (`fix1_logs/reach_full.txt`). The 6 new ones are 3 G0 gates,
  Z.shm_unchanged and the 2 mutant rows.
- The first WF run was stopped by my tool's 10-minute limit, not by a failure. Its log is kept as
  `fix2_logs/e2e_wf_killed_at_10min.txt`, and it was rerun alone.
- The WF selftest writes pinned `.py` copies under `data/`, as it did in FIX1. `data/` was moved out at the
  end to `/mnt/scratch/tmp_item4fix2/data_moved/data/`. No `.py` is left under `data/`.

## 5. /dev/shm/prng check

- Reach suite, 04:12-04:16: `Z.shm_unchanged` PASS. `/dev/shm/prng` had 2 entries (`.`, `step3`, empty),
  and names, sizes and mtimes were the same at the end. `G0.shm_unchanged_after_first_shells` also passed.
- e2e_step3 selftest, 04:17-04:18: its own WATCHED gate on `/dev/shm/prng` passed (18/18).
- **Whole session, 04:12 vs 05:34: CHANGED.** At 04:43:52 five entries appeared in `/dev/shm/prng/step3`:
  `.ready` plus the 4 Step 3 files (`fix2_logs/shm_check.txt`). The 3 data files are byte-identical to the
  reach suite's deterministic synthetic fixture, and the config matches the repo fixture's sha256 `cd782b43…`.
- **Attribution, inferred from timing (not observed):** worktree `20261129-041025-s11i_gradefix4` ran an
  unfixed copy of the reach suite. It has 74 gates and no "fix 2" text in its suite. Its `fx/` dir is dated
  04:43:51.37 and its results 04:48:09. The /dev/shm files are dated 04:43:52.205-.213, one second after that
  fixture was made, which is when its first shell cases run.
- At 04:43 this session was running the WF selftest, which runs no Step 3 shell (section 2).
  `20261129-041051-s12g_item4b` also ran an unfixed copy, 04:35-04:39; its write, if any, was replaced at 04:43.
- I did not remove the files. This session never writes under /dev/shm. They are synthetic, and
  quarantining them is the lead's call, as on 11-28.
- Until this fix lands, any session that runs the reach suite from the FIX1 set will write there again.

## 6. Limits

- The snapshot gate sees changes to names, mode, size and mtime. A write that restores the old mtime would
  not be seen. No code here does that.
- Another session writing /dev/shm/prng while the suite runs would turn `Z.shm_unchanged` red. That is a
  false red on this suite's code, but a true report that the shared dir changed.
- The headroom check (`ramdisk_preload.sh:42-60`) still reads `df /dev/shm`, which is read only. At 80% or
  more it skips the copy, and `G0.preload_redirected` would go red.
- Nothing here measures hit rate. This is test hygiene. The item-4 measurement is still walk-forward,
  `step2_apply` off vs on (FIX1 section 7).

## 7. Landing file list (sha256; full set; * = changed in this pass)

Tracked, changed vs 435a46b (all unchanged from the FIX1 set):

    83dbb17d08457ad8c724fe9579ff5006c7d7ce17e301d6a919846f0450de8bba   full_scoring_worker.py
    083f106ceeb79929b3c250540a256e2b98c602a96b3357abf95738a72ecb9602   generate_step3_scoring_jobs.py
    34fc44c1fee396d8fdf7e84584a70d4efcb0ba200cbc2104febb82da519eea2b   meta_prediction_optimizer_anti_overfit.py
    021a2e34126b7dd87e3ae97e414d253ff1eb3ff5aa91d3163f1835b888d15f5a   run_scorer_meta_optimizer.sh
    8a4b2aa02e257c6bc5cdf9196f5a0b7820f97d99be419d9f54454afc20632328   run_step3_full_scoring.sh
    eb6148e2610a04574af0f90dff6a5fa8d03c30a566677d87f788620bc8cfbecf   scorer_trial_worker.py
    abae66acf5235cf287f41f881172d56246e14eaaedd35629ed9026cb0c096097   scripts/diagnostics/e2e_step3_harness.py

New (untracked):

    e8d5287ac85b955d239acbed485d8e9f7b1cc9644840abfc17850bfbbb230078   utils/step2_config.py
    05c7f121aa77d6372431bfdbbf8d464aaf0f6d46011eaae19f2a75f15f40930e   utils/step2_input_check.py
    456312aad838fa83d3eaf210653c1ec693a3e6a8fbb214f824e6eef891a331d3   tests/test_step2_launcher_c1.py
    1ed7ba67101d628ac6425fe8b69927c564bbf6f75045ab2466f85d439f53e2fa   tests/test_step2_worker_c2.py
    593c18fedd5a074c900f14e877119038bc3ac6bbfc2ebe297ff1af35fe328f7a * tests/test_item4_step2_reach.py
    cd782b43e235cabee200e39321034f888c6e9c91dd5f5764f6f6ae6b22999e23   tests/fixtures/item4_step2_config_nondefault.json.txt
    8f4672983105520b7e042a9d2f49d336bcbce7e7b9314f1d5c5c6da7c263ef25   docs/drafts/item4_v1/READY_ITEM4_CODE_20261128.md
    f94848552421a3718e99d3ea9d440b1ae248968f5ea8f08d90ec544368f78e31   docs/drafts/item4_v1/READY_ITEM4_TESTS_20261128.md
    db116ffb4c0c6458d72363b40521850bb296a2fc80d82702c5e3ec22339cc75e   docs/drafts/item4_v1/READY_ITEM4_SYNC_20261128.md
    fcf4c18160c7591e37c43647421c3b6e8b451fe6d83af8ac1c246c2573ae9860   docs/drafts/item4_v1/READY_ITEM4_FIX1_20261128.md
    (this file)                                                        * docs/drafts/item4_v1/READY_ITEM4_FIX2_20261129.md

Evidence `docs/drafts/item4_v1/fix2_logs/` (new):

    e9628283ca54a99fa67dee84d504c551ce4cc13af760033144cfe17dff89176e  c1.txt
    59e8a786e5ec8ccbfec211d5d9e4e8f4d67c1a2a7de29b765e3922f453c0f6ae  c2.txt
    961966ffb5d20d84a2126911a42b3f02541395e413cf97256a8dac84df0c97f3  e2e_step3.txt
    0383d801fe8a36cd61e4ca14321d5e5a5867b07b0586aba0a917a931014e0602  e2e_wf.txt
    be7d44bba94272a18a17cbb3c741cb4a58e0fd771d48f081bab2e334ef899c3a  e2e_wf_killed_at_10min.txt
    88df55b115e1e6869c7c07b86dba3b5af176e163a8bef6463bde1df2e2ada73d  reach_full.txt
    e0bb2215ec03c169c76518fd193998b764ce4339157e04b987818092decfe129  shm_check.txt

Evidence `fix1_logs/` and `sync_logs/`: unchanged from the landing set. Their sha256 are the same as the
copies in `~/tfm_worktrees/_land_item4_v1`; the fix1_logs list is in `READY_ITEM4_FIX1_20261128.md` section 8.
Scratch under `logs/test_item4_step2_reach/run` is git-ignored.
