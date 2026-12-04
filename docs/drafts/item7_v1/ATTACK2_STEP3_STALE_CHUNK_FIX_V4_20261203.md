# ATTACK 2 (s88x): Step 3 stale-chunk fix, final patch v4 (2026-12-03)

Attack agent s88x. I did not write this code. No commit, push, pipeline, GPU job, ssh or scp. CPU only.
Patch: `/mnt/scratch/s85_combined/step3_stale_chunk_fix_final_v4.patch`,
sha256 `9c41e9782561e64f06734731fc20f1f702e7187c610730847972bead8214ed64`, applied cleanly to `e67ea98`
in this worktree (15 files). s84x's findings were not repeated. Its #3, #5 and #6-#9 (per-chunk row check, NPZ re-read by
name, surviving mutants, weakened tests) are not addressed by anything I saw in the v4 production diff. That is status, not new.
Scripts: `tests/attack_s88x/` (run from the worktree root, torch venv, `CUDA_VISIBLE_DEVICES=`). `agg_lib.py` is
s84x's harness, copied: it runs the patched `AGGREGATE_EOF` heredoc in a temp folder.

## Findings, worst first

| # | class | file:line (patched) | how shown | what happened | smallest fix |
|---|---|---|---|---|---|
| 1 | **GAP** (no recovery path; behaviour change the owner ruled for) | `full_scoring_worker.py:474-528`, `:873-889`; `run_step3_full_scoring.sh:733-740` | `b3_worker_error_rows.py`: the real `score_survivors` with a stub scorer whose batch call raises (stands in for a HIP fault or OOM in `extract_ml_features_batch`) and whose per-seed call raises for odd seeds | The worker writes `{'seed', 'score': 0.0, 'features': {}, 'error': str(e)}` for each seed whose **sequential fallback also fails**. This happens only after the whole batch path raised. It reports `"status": "success"`, exit 0 (error_count only in the status line). `scripts_coordinator.py` never reads `error_count`, so the job is **not retried** on localhost. Phase 5 now stops with `STEP3 MERGE REFUSED: 2 error row(s)`, rc 1, and set -e fails Step 3. At base these rows were merged as zero-feature rows and the run finished. A sticky GPU fault (LEADS L-6/L-7 class) that persists into the per-seed path would therefore turn one bad rig chunk into a failed Step 3 run, not a localhost retry | Worker: exit non-zero (status "error", rows still written for forensics, or not written) when `error_count > 0`, so the coordinator's existing retry reruns the chunk on localhost. The strict merge refusal stays as the backstop |
| 2 | **GAP** (asymmetric) | `run_step3_full_scoring.sh:752-762` (off only); `utils/step2_config.py:644` (`int(r["seed"])`) | `b1_error_rows_and_seeds.py` O6-O8 | Arm on: seeds `11.0`, `"11"`, `11.9` pass `check_aggregate` (it coerces with `int()`) and are **written** to `survivors_with_scores.json` as given (rc 0). Arm off refuses all three (S1, S5, S6). The real worker writes int seeds on both arms, so this needs a non-worker writer | Move the `type(seed) is int` check above the `_step2_summary is None` branch so it runs on both arms, or add it to `check_aggregate` |
| 3 | **GAP** (widened, existed before) | `run_step3_full_scoring.sh:621`; on-arm cleanup only at `:107-110` | `b5_stale_aggregate_left.py` | After either new off refusal (error row, seed mismatch), rc 1 and "survivors_with_scores.json is NOT written", but **an earlier run's `survivors_with_scores.json` stays at that name, unchanged**. On has a guard: the sidecar is removed at start, so Step 5 on refuses the old file. Off has none, so a manual `--start-step 4` after a refused Step 3 reads the earlier run's rows | `rm -f survivors_with_scores.json` at the start of Phase 5 (both arms), or rename it to `.prev` before Phase 3 |
| 4 | **MINOR** | `run_step3_full_scoring.sh:708-731` | b1 E3, E4, E7, O3 | Off: an extra row with `error` but no `seed`, an extra result file that is a dict holding an error, and an extra result file that does not parse are all ignored. Each gives rc 0 and writes the correct 4 rows. The error row is **not** merged and not counted (E3/E4 print `Errors: 0`; E7 prints `Errors: 1`). On: a seedless stamped error row passes `check_aggregate` and is likewise dropped and not counted (O3). On refuses the extra files ("no job's"). Off does not. The worker never writes a seedless error row (`:528` always sets `seed`), so no wrong row reaches the output | Count error rows before the `'seed' in` filter; under off, refuse result files no job names (the on arm's `extra` rule) |
| 5 | **MINOR** (message) | `run_step3_full_scoring.sh:768-775` | b1 E5, E6, E8 | A result file that does not parse, is a dict, or is a JSON string is refused under off, but only through the seed comparison: `scored rows (2) or their seed set differ from the NPZ (4 seeds)`. The cause is on an earlier line (`✗ chunk_0001.json: Expecting …`) or nowhere (dict, string: `✓ chunk_0001.json: 13 survivors` for a 26-char string, at base too). The run is refused; only the reason is indirect | Under off, refuse a result file that is not a list, naming it |

## What held

- **Error-row refusal, both arms** (b1 E1, E2, O1, O2): `error` present with value `None` or `""` refuses with rc 1, nothing written.
  The test is key presence (`'error' in survivor`). On, the stamped error row passes `check_aggregate`. The new merge check is what refuses it,
  as the code comment says. A dict file, or a file that does not parse, refuses on (O4, O5: `check_aggregate`) and off (E5, E6, E8: seed comparison).
- **Non-integer seed refusal (off)**: `11.0`, `True` (against an NPZ holding 1) and `NaN` refuse with "refusing to coerce" (S1, S5, S6). `11+2**32`
  and `-11` refuse on the seed comparison against the uint32 NPZ (S2, S3). A duplicated seed that replaces another refuses (S4). An NPZ that
  holds a seed twice needs two rows for it (S7 refuses one row, S8 writes two). JSON cannot carry numpy ints, so `type(...) is int` is the right test for what `json.load` gives.
- **The real conditions for an error row** (#1): only `full_scoring_worker.py:528`. The batch path (`:409-473`) must raise first, then the per-seed path
  must raise for that seed. Any exception outside that loop exits 1 with no rows (`:826-833`). A save failure does the same (`:845-852`).
- **Off dispatch with a dropped node plus ramdisk-down nodes**: the new `elif [[ -f "$STEP2_DISPATCH_CONFIG" ]]` branch still passes
  `TFM_STEP23_VERIFIED_NODES`, and `scripts_coordinator.py:556-575` drops unverified nodes whatever the config says (read, not run).
  The `step23_endpoints.py map` call now also runs under off. The profile it needs is pinned above for both arms (`:125-133`).
- **Phase 4 pull over a localhost retry** (read): a rig file pulled over a localhost retry's output came from hash-checked bytes or is
  truncated. A truncated file is now refused (#5 path), where base dropped it as a counted error and finished with missing rows.
- **s84x BREAKS #1 and #2 re-run against v4, both green** (`bash tests/attack_s88x/b4_s84x_breaks_rerun.sh <patch>`:
  a fresh `--shared` clone at `e67ea98` with v4 applied, run in sequence). `e2e_step3_selftest.py --workers 2`: **18/18, rc 0**;
  `PASS H3 parity with launcher AGGREGATE_EOF … ran=True` and `PASS M6`. The harness now copies the scored NPZ in and sets
  `SURVIVORS_FILE`; it does not skip the check. `test_item4c_history_binding.py --only-gates --rd-only`: **11/11, rc 0**;
  `G0.rd_correct_cache_off_identical_to_start` PASS (`stdout equal True`).

Evidence (copied out of `/tmp`): `docs/drafts/item7_v1/attack_s88x_evidence/` (b1, b3, b5 and the two b4 logs) with `SHA256SUMS`.

## What I could not check

- No GPU: #1's batch failure is a stub. I did not see how often a real batch failure is followed by per-seed failures on a rig.
- I did not run the full suites (`test_item4b_input_binding.py`, `test_item4c_history_binding.py`), as instructed. The lead is running them.
- I did not check whether WATCHER, Chapter 13 or a person resumes from Step 4 after a failed Step 3, which is #3's exposure.
