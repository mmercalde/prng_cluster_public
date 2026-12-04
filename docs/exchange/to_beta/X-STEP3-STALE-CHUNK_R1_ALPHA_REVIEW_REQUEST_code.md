# X-STEP3-STALE-CHUNK R1 - Team Alpha pre-commit code review request

2026-12-03 PST. Round 1 of a new thread. Written by Alpha (lead).

Review class: **BEFORE COMMIT**. Step 3 shell, job generator, worker and the Step 2/3 binding helpers: the
coordinator and worker path, and the records of runs that count (CLAUDE.md "Beta reviews").

Base: main `e67ea98`. Nothing of this is committed.

Candidate: one patch, `/mnt/scratch/s85_combined/step3_stale_chunk_fix_final_v5.patch`, sha256
`36a1fbc6dae7f0f60eea5b31eeced58cfc0095f1bd364927079f3a13c1deb94f` (172,163 bytes, 15 files, +2138 -133).
It is applied, uncommitted, in `/mnt/scratch/s85_combined/final` (a clone at `e67ea98`).
**All file:line anchors below are in that tree.** Read there; do not write there.

| sha256 after apply | file |
|---|---|
| cb9aa3f02759bf2e80348000b5fe088208f76165e580cdc1597d4d9caa30bcbe | run_step3_full_scoring.sh |
| 41e6a43d300787fab51c56bcc5cd0da88d35e286ae05316599045055c01bcebb | full_scoring_worker.py |
| 8d7e29f7292d9cbe1deb9f6c97406c0ac5b47635a16aaed37ec814c04691de5b | generate_step3_scoring_jobs.py |
| 4e53536d0710d202a1e2f7aebeb176c27b3832a0c3991004ff4a002b681d4e2c | utils/step2_config.py |
| 8c4c14a770b4a1d4e4659e953f947dd28b5d78c478efbf750900839c3ca97c4e | scripts/diagnostics/e2e_step3_selftest.py |
| d3d812b32035a3147231c7218fc4ddedf769f34bbbf80230f0a61bc90e1cf418 | tests/test_s81b_stale_chunk_off.py (new) |
| 543f08d4c631c5dfd4bb031c124ef6a43a1631b918589eefa483f1e1c6ccd9d4 | tests/test_step3_stale_chunk_repro.py (new) |
| c7b48a6c1844938d9c669b8dad726bae43af28fa20106e8ff2892190f6081b81 | tests/test_item4b_input_binding.py |
| 56cabdbf3cab971486d672fa7efb3b85993c8d561de8a5eb1bbaf6473f5043ac | tests/test_item4c_history_binding.py |
| d55b4ae61e4b8d3a32139b5b3b9d729cad2e1e604e220868703c038fbe2d947d | tests/test_item4_step2_reach.py |
| 4158b359104ddcb4a7c12de03850c033dc9b769aed85b5e7f14ab4cfac735a18 | tests/test_s50c_c5_c1.py |
| dd6fd2340ca33c9e36fe6aabc406a7f981e10f80c065bb5e5d7949147a404479 | docs/TODO_CONSOLIDATED.md |
| 1d35f2e4e7f36727f1b025f0bfe9adf659f45070ea35466a1cdeecae7056ecaa | CLAUDE.md |
| 37f8f311dc454b3d52ba55cb8fd5e17cb11dda9789313d9fd09715fff5384756 | AGENTS.md |
| b6a18ab533a520ec08ecba0d372a49c39931ef943f4bd1e9e2f334016b6bfffc | docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md (new) |

No file is in the owner-by-hand set (`agents/watcher_agent.py`, `agent_manifests/`, `miner/`,
`gate12_launch.sh`). `scripts_coordinator.py` is not changed.

## Prior record

**Searches.** By the build and attack agents on `e67ea98`, 2026-12-03, scope `docs/PROJECT_FILE_CATALOG.md
docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, for "stale chunk", "scoring_chunks",
"step2-apply", "chunk sha256", "retry on localhost", "e2e_step3_selftest". The commands and hit lists are in
the design note in the patch (its section 1) and in the two attack reports named below. The lead did not
re-run them.

**What already decides or records this subject.**
- `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md` Q2, Q4: Beta recorded the mechanism and asked, for
  the on arm, that a job be bound to its chunk bytes and that a failed transfer stop dispatch for that copy.
  `X-ITEM4-STEP2_R2_BETA_REVIEW.md`: NO OBJECTION to the on-arm fix (item 4b). Off was left unchanged then.
- `docs/TODO_CONSOLIDATED.md:74` (main, `e67ea98`): the fault row, OPEN, "coordinator-path code, Beta before
  commit".
- `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` section 3, and
  `REPORT_STEP0_6_READINESS_CHECK_20261203.md` row 4: the fault, confirmed by reading.
- The file-hash policy (`docs/TODO_CONSOLIDATED.md:67`; thread X-HASH-POLICY).
- Owner, 2026-12-03, verbatim, in `~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt`:
  11:29 "have the stale-chunk fix in before run 1 as well"; 12:04, on error rows being merged, "this needs
  fixed this round."; 12:07 "You are lead developer. If you feel this addresses the issue we will follow your
  implementation" (lead decision: the merge refuses on any error row, no tolerance); 12:22 "Before we run you
  post the code OR update the rigs(once they are up)."; 17:06 "send the fix to Beta."

**Labels.** The fault and the on-arm fix: ALREADY RECORDED. Extending the three guards to the off arm, the
error-row refusal, the non-integer seed refusal, the worker's exit 1 on an error row, the removal of an
earlier output on a refused merge: NEW. CHANGES A RULING: none. Off parity ("off unchanged") was Beta's R2
Q3 position on item 4b; this patch changes off on purpose, by the owner's 11:29 ruling.

**Not searched.** The rigs and CTs (no ssh; all three rigs are powered down today), ser8 archives, the
private repository.

## What the patch does (off = `--step2-apply off`, the default)

1. **A failed chunk copy drops the node (off).** `run_step3_full_scoring.sh:453-457` keeps the scp error and
   prints one WARNING; `:468-503` builds the dispatch config without the node (the on arm's builder, reused);
   `:519` dispatches with it; `:552` pulls only from nodes that took the chunks.
2. **Every off job is bound to its chunk bytes.** `generate_step3_scoring_jobs.py:451-460` adds
   `--chunk-sha256` (`utils/step2_config.py:527` `bind_off_chunks`); the worker verifies the bytes it reads and
   parses those same bytes (`full_scoring_worker.py:652` on; `utils/step2_config.py:540`). A mismatch is exit
   1 with a named error; the coordinator's existing retry on localhost then scores the fresh local chunk.
3. **The merge refuses wrong rows.** Off: the sorted seed list of the scored rows must equal the NPZ's
   (`run_step3_full_scoring.sh:767-788`). Both arms: a seed that is not an int is refused, never coerced
   (`:755-764`); ANY row with an `error` key is refused (`:709` on).
4. **A worker that produced an error row fails.** It removes its output file, prints one status-error line
   and exits 1 (`full_scoring_worker.py:836-858`), so the coordinator retries the chunk and the strict merge
   in 3 does not stop the whole step for a retryable failure.
5. **A refused merge leaves no output.** An earlier `survivors_with_scores.json` is removed at the start of
   Phase 5 (`run_step3_full_scoring.sh:614-619`).
6. Docs: `docs/TODO_CONSOLIDATED.md:74` moved to "before run 1"; new rows `:75-77`; two lines in `CLAUDE.md`
   (`:346-347`) and one in `AGENTS.md` (`:116-117`).

## Evidence (all CPU only, stubbed ssh/scp, synthetic seeds; no rig, no GPU)

- Independent reproducer written before any fix existed (agent s82r): on `e67ea98`, 5 of 15 gates (the fault
  shown end to end); on v5, 15 of 15. `tests/test_step3_stale_chunk_repro.py`.
- Seven suites on fresh clones at `e67ea98` + v5, finished 16:23, logs and `SUMMARY.txt` in
  `/mnt/scratch/s85_combined/logs_v5/`: `tests/test_s81b_stale_chunk_off.py` 29/29 gates, 19/19 mutants;
  `tests/test_step3_stale_chunk_repro.py` 15/15; `tests/test_item4_step2_reach.py` 80/80;
  `tests/test_s50c_c5_c1.py` 8 passed; `scripts/diagnostics/e2e_step3_selftest.py --workers 3` 18/18;
  `tests/test_item4b_input_binding.py` 34/34, 32/32 mutants; `tests/test_item4c_history_binding.py` 68/68,
  61/61 mutants.
- Two attack passes by agents that did not write the code:
  `~/.local/state/api-agents/worktrees/20261203-123435-s84x_stalechunkattack/docs/drafts/item7_v1/ATTACK_STEP3_STALE_CHUNK_FIX_20261203.md`
  (on the first patch) and
  `~/.local/state/api-agents/worktrees/20261203-152847-s88x_attackv4/docs/drafts/item7_v1/ATTACK2_STEP3_STALE_CHUNK_FIX_V4_20261203.md`
  (on v4). Neither got another run's rows into the output with exit 0. Findings fixed in v5: attack 1 rows 1,
  2, 6, 7, 8, 9, 11; attack 2 rows 1, 2, 3.

## Known and deferred (say if you disagree with deferring any of them)

- Attack 1 rows 3, 5: the off merge compares seeds, not whole rows, and reads the NPZ again by name. The
  worker's hash check is the guard against a stale chunk. To-do row `:75`, after the Step 0-6 run.
- Attack 1 row 4: after a localhost retry the coordinator deletes the failed result
  (`scripts_coordinator.py:1326-1328`), so no line names a node that failed every job. Pre-existing. To-do row
  `:76`. The pre-run guard is the rig deploy plus hash check (runbook P01b, P02b).
- Attack 1 row 12: old Step 3 producers lack the fix. To-do row `:77`.
- Attack 2 rows 4, 5 (MINOR): seedless error rows and extra result files under off are ignored, not counted;
  an unreadable result file is refused only through the seed comparison. Not fixed. **Their to-do row is not
  written yet**; it will be added before the landing.

## UNVERIFIED

- Everything on a real rig: scp failure text, dispatch and pull exclusion on the fleet, a CT worker refusing a
  real stale chunk, the retry completing.
- The coordinator retrying a chunk after the worker's new exit 1 on an error row was not run end to end with
  an error-row worker. Gate G11 covers the same retry path for the stale-chunk exit 1.
- No third attack pass was run on the last change (attack 2 rows 1-3); the lead read it and the seven suites
  passed.
- The fix changes `full_scoring_worker.py` and `utils/step2_config.py`, which run on the rigs. Step 3 pushes
  no code. What the CTs hold today is not known.

## Questions

Please keep to cases that can happen on this system as it runs today, and read only the sections and line
ranges you need. Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL`) / `SUGGESTION` /
`NEEDS EVIDENCE`.

- **Q1.** Failed chunk copy, off (`run_step3_full_scoring.sh:453-457`, `:468-503`, `:519`, `:552`): is a node
  whose copy fails left out of dispatch and pull, and is a healthy off run's dispatch unchanged?
- **Q2.** Off chunk binding (`generate_step3_scoring_jobs.py:451-460`; `utils/step2_config.py:527`, `:540`;
  `full_scoring_worker.py:652` on): can an off job score chunk bytes other than the ones the generator wrote
  for this run?
- **Q3.** The merge checks (`run_step3_full_scoring.sh:709` on, `:755-764`, `:767-788`): do they refuse what
  they claim, and can they refuse a good run?
- **Q4.** The worker's exit 1 on an error row (`full_scoring_worker.py:836-858`) with the coordinator's retry
  (`scripts_coordinator.py:1285`, `:1300-1340`): is this right, given the strict merge?
- **Q5.** Removing an earlier `survivors_with_scores.json` at the start of Phase 5
  (`run_step3_full_scoring.sh:614-619`): any run where this loses something that is needed?
- **Q6.** The on arm: is its behaviour unchanged?
- **Q7.** The edits to the five older suites (`tests/test_item4b_input_binding.py`,
  `tests/test_item4c_history_binding.py`, `tests/test_item4_step2_reach.py`, `tests/test_s50c_c5_c1.py`,
  `scripts/diagnostics/e2e_step3_selftest.py`): did any edit weaken a gate that mattered?
- **Q8.** The deferred items above: may they wait until after the Step 0-6 run?
- **Q9.** The rig deploy: besides `full_scoring_worker.py` and `utils/step2_config.py`, does a CT need any
  other file of this patch for a Step 3 job to run?
