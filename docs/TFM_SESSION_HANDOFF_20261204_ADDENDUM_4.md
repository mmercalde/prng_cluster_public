# TFM session handoff 2026-12-04, addendum 4 (written 12:52 PST, new chat)

Read after addendum 3. Newer; wins where they differ. Main still `549b73a` (checked 12:49 on VM101).

## State found by the new chat at 12:45-12:49 (checked on VM101)

- Ruling file: the 12:09 and 12:37 owner lines are both in it (read back). Nothing to append.
- Agents: `s95e` done, `s96b` done. `20261204-123841-s95f-boundary-fix3` still RUNNING at 12:49 in `~/tfm_worktrees/s95a`.
  Not read yet. A check-in is scheduled in this chat for about 13:05.
- Main tree: `M docs/exchange/LEDGER.md`, untracked X-DISCOVERY-BOUNDARY R1 request and review. Neither landing has
  been run yet.
- Auto-save dry run with the three new roots: finished 12:39, `size=1.2G copy1=ok copy2=ok`, 223 s, 10 files skipped
  (one over 95 MB, nine by the secret scan; copy 1 only). It did not balloon; the `.bak` was not restored.
  The 1.2 GB is far below the 16.93 GB only-copy figure, so the auto-save's own filters leave most of it out
  (UNVERIFIED which). The rsync copy below is what protects the full set.
- Only-copy rsync: copy 1 RUNNING, 3.9 GB of 16.93 GB at 12:47. No `RSYNC1_RC` line yet. The 282 GB image is untouched.
- Disks: `/` 396 GB free; `/mnt/scratch` 28 GB free (93%).

## Landing order check (lead read `scripts/owner_land.py` on main)

`check_dirty` (`scripts/owner_land.py:438-442`) refuses a worktree landing while `git status` shows paths outside the
plan, so the exchange must land first. A worktree landing copies bytes from the folder (`:252-268`); the exchange
landing does not touch `docs/TODO_CONSOLIDATED.md`, so `land-s96` stays valid after it.

## Branch work: 40 of the 53 differing files read by the lead

Method, and its limit: for each file, the lines that are on the branch and not in main's file
(`_read/s91/small_diffs.txt`, `_read/s91/mid_diffs.txt`), each checked against main `549b73a` by search. This is a
line-level read, not a full side-by-side read of each file.

- 29 files with 20 or fewer branch-only lines (two with zero): nothing left to port. Main holds each in a later form.
  Examples: `survivor_scorer.py` (branch `BATCH_METADATA_FIELDS` = main `METADATA_MERGE_FIELDS`, `survivor_scorer.py:60-67`,
  with the `fallback_metadata_merge` setting); `utils/nn_feature_scaler.py` (main is 1.1.0, `:36`); LEADS L-8 and L-9
  (main `docs/LEADS.md:658`, `:754`); the e2e and ch14 test files (branch lines are worktree paths and the old base
  `41ad509`; main uses repo paths and `7f4505a`).
- 11 files with 21-45 branch-only lines: 10 have nothing left to port (LL-3 exclusions, `record_event`, scale guard,
  `write_practice`, stale-report and skip rules are all on main in later forms).
- 1 real item: `s173_pre_split_backup:persistent/pwc_worker_service.py`. The S173 first-fault hooks (`ActiveJobState`,
  `write_gpu_bus_map`, `on_chunk_start/end`) are not in main's file; `persistent/active_job_state.py` is on main with
  no importer. This is TODO row A9 (known, PWC, non-certifying). Still to decide: re-apply or retire with a record.
- 13 files still to read, all heavy, and these are the port work: `step2-repair` 6 (`full_scoring_worker.py`,
  `generate_step3_scoring_jobs.py`, `meta_prediction_optimizer_anti_overfit.py`, `prediction_generator.py`,
  `run_step3_full_scoring.sh`, `utils/step2_config.py`); `selfplay-nn` 6 (`chapter_13_acceptance.py`,
  `inner_episode_trainer.py`, `selfplay_fold_worker.py`, `selfplay_orchestrator.py`, `tests/test_selfplay_nn.py`, the
  X-SELFPLAY-NN R1 request); `s173_pre_split_backup:persistent_worker_coordinator.py`.
- This record is not on main yet. Put it into `BRANCH_FILE_LINEAGE_20261204.md` with the next landing today.

## Branch-only files (83) against the documents landing

34 documents are in `land-s96`. Not in it, by design: the code and test files (rows A3-A6 and others; they need a port
and a test run), `PM_RECORD_INDEX` (held by the owner), the `s173_pre_split_backup` backups and launch scripts
(row C14), `DOCUMENTATION_RECONCILIATION_20260713` (row A11 says do not adopt), `tests/mutate_practice_streams.py`.

## Waiting on the owner

1. Run the two landings (exchange, then documents).
2. His yes for one short Beta round 2 on fix pass 3's two fixes.
3. Later: the survivor-cap one-off and the GPU go per arm for screen trial 1.
