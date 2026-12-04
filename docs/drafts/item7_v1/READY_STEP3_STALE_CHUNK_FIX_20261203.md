# READY · s81b · Step 3 off-arm stale-chunk fix · 2026-12-03

Team Alpha task agent s81b, worktree `/home/michael/.local/state/api-agents/worktrees/20261203-113103-s81b_stalechunkfix`
at `e67ea98`. No commit, no push, no launch of any pipeline step, no GPU, no ssh, no ping, no network.
Nothing was written outside this worktree (the test lanes under `/tmp` and the RED baseline worktree are
scratch, removed after use). Synthetic data only; no draw value was read. Coordinator-path code: Beta reviews
before commit. Design: `DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md` beside this file.

## Prior record

See the design note's Prior record (same subject, same worktree): searches S1-S8, the deciding documents
(TODO row `:74`, Beta X-ITEM4-STEP2 R1 Q2/Q4 and R2 NO OBJECTION, item 4b READYs/attacks, the runbook section 3,
the readiness report row 4, the hash policy, the owner ruling 2026-12-03 11:29), the labels, and the surfaces
not searched. Nothing here changes a ruling.

## What was built (plain words)

The off arm of `run_step3_full_scoring.sh` used to swallow a failed chunk copy
(`scp ... 2>/dev/null || true`, then a success line) and send the node jobs anyway; the jobs name
`chunk_NNNN.json`, the names repeat from 0 every run, the worker checked chunk bytes only under
`--step2-apply on`, and the aggregate compared nothing with the NPZ. A rig scoring an older chunk of the
same name put wrong rows into Step 5 with no error. Fixed with the on arm's own three guards, off-only:

1. **A failed copy drops the node (off).** The off copy keeps its error text; a failed copy prints one
   WARNING naming the node and the error, the node is left out of `step3_dispatch_nodes.json` (the on arm's
   builder, reused, reason "off, s81b"), and dispatch and pull exclude it. Off with no failure is unchanged
   (`distributed_config.json`, nothing written). `run_step3_full_scoring.sh:452-461` (off copy),
   `:466` (a leftover dispatch config from an earlier run is removed, never reused), `:474-499` (the builder),
   `:514-518` (off dispatch branch), `:554-557` (off pull).
2. **Every off job carries `--chunk-sha256`** (its chunk bytes, no pin — off has no Step 2 pin;
   `utils/step2_config.bind_off_chunks`). The worker verifies the bytes it reads
   (`check_off_chunk_arg`/`verify_chunk_bytes`, the on arm's helpers) and refuses with the named error
   `off-mode chunk refused (--chunk-sha256)` before any GPU work; the existing retry-on-localhost path then
   re-runs the job on the fresh local bytes. A legacy job without the argument still scores (unchanged), and a
   pin argument without a delivery is refused (half-bound). `generate_step3_scoring_jobs.py:449-462`;
   `full_scoring_worker.py:651-666`.
3. **The off aggregate refuses wrong rows.** Phase 5 (off) compares the scored rows' sorted seeds with the
   NPZ's (row count and seed set) and refuses with a named message before `survivors_with_scores.json` is
   written; an unreadable NPZ is a refusal, not a pass. On mode is unchanged (its `check_aggregate` already
   covers it). `run_step3_full_scoring.sh:728-747`.

The on arm is unchanged (behavioural gates below). No default flag changes; no change to Step 2. Hash policy:
the chunk hash is computed with `utils/step2_config.sha256_file` (the on arm's helper); no hash is recomputed
where a recorded one exists, and the worker parses the very bytes it verified (the `read_verified_history`
pattern). The on-arm-only wording change: a half-bound job's refusal text (a defensive path, not a valid on
job) now reads `off-mode chunk refused ...` instead of `Step 2 chunk refused ... need --scorer-config-json`;
behaviour (rc 1, no rows) is unchanged and `G1.worker_refuses_half_bound` still passes.

### Files changed (line counts, `git diff --stat`)

| File | Change |
|---|---|
| `run_step3_full_scoring.sh` | 78 changed (off copy check with kept error text, dispatch builder off, off dispatch/pull branches, Phase 5 off NPZ check, stale dispatch-config removal, header) |
| `generate_step3_scoring_jobs.py` | 15 changed (off branch: `bind_off_chunks`) |
| `full_scoring_worker.py` | 33 changed (off `--chunk-sha256` verification block; comment/help text) |
| `utils/step2_config.py` | 40 changed (`bind_off_chunks`, `check_off_chunk_arg`, docstrings) |
| `tests/test_s81b_stale_chunk_off.py` | NEW, 467 lines (the s81b suite) |
| `tests/test_item4b_input_binding.py` | 217 changed (off-vs-baseline gates set the s81b change aside, checked; new off drop gates; mutants re-anchored; unused fix-1 base machinery removed) |
| `tests/test_item4c_history_binding.py` | 23 changed (G0.shell_full_off_identical and rd start-state stdout: same set-aside; dc_core sets aside `training_input`, a pre-existing red — see below) |
| `tests/test_item4_step2_reach.py` | 31 changed (g_gen_identical: same set-aside) |
| `tests/test_s50c_c5_c1.py` | 15 changed (C5 fixture gives the heredoc the run's NPZ; mutant match accepts the s81b refusal) |
| `docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md` | NEW (this note's design) |

**A pre-existing red, measured and fixed in a test (not code).** `test_item4c_history_binding.py`
`G0.step5_off_identical` compares a Step 5 sidecar at HEAD against the suite's `12751d0` baseline; the
hash-policy landing added `data_context.training_input` (`--record-training-input`, the W2 record) that the
baseline never writes, so the gate was red on clean `e67ea98` before any s81b change (measured this session:
the suite's own `sc_off` on an unmodified checkout). The fix is the same checked set-aside the hash-policy
landing already uses for `lottery_data` (`dc_core` pops `training_input` with a provenance comment). This is
a test update, not a product change.

## Tests

All CPU-only, `CUDA_VISIBLE_DEVICES=""`, torch venv, nothing set in the shell. The new suite uses the real
generator, the real worker `main()` (in a child that blanks CUDA), the real aggregate heredoc cut out of the
shell, and the real shell with stubbed ssh/scp/coordinator; synthetic NPZs A and B whose chunk 0 shares seeds
and differs in bytes, so only the byte binding can tell them apart (the item 4b acceptance-fixture pattern).

### RED on unmodified `e67ea98` (recorded; the new-behaviour gates must be red there)

Run: fresh worktree at `e67ea98` + the suite file; `python3 -B -u tests/test_s81b_stale_chunk_off.py --only-gates`
→ rc 1. Red: `G1.off_copy_fail_drops_node`, `G2.off_copy_fail_keeps_error`,
`G4.off_worker_refuses_stale_chunk`, `G6.off_worker_half_bound_refused`, `G7.off_aggregate_refuses_short`,
`G8.off_aggregate_refuses_foreign`, `G11.off_stale_node_run_completes` (7/7 new-behaviour gates). Green on base,
as expected for the unchanged-behaviour guards: `G3.off_all_copies_ok_dispatch_config`, `G4.fixture_*`,
`G5.off_worker_scores_fresh`, `G6.legacy_off_job_scores`, `G9.off_aggregate_passes_good`, `G10.*` (on arm),
`Z.worktree_unchanged`. Log: `logs/s81b_evidence/RED_on_base_s81b.log`
(sha256 `259457cc33f4089c5bcd0e41566c233eebb294078e31d965387c56183860f344`).

### GREEN after (lane clones of this worktree, `git clone --shared`; `logs/s81b_evidence/`)

| Suite | Command | Result |
|---|---|---|
| `tests/test_s81b_stale_chunk_off.py` | `python3 -B -u tests/test_s81b_stale_chunk_off.py` | **16/16 gates, 8/8 mutants killed, rc 0** (`lane_s81b_FINAL.log`, sha256 `0ec104be016cd8dd87957c5acbb676cb35349f6fc08c4a75f13d69ad78623cee`) |
| `tests/test_item4b_input_binding.py` | `python3 -B -u tests/test_item4b_input_binding.py` | **34/34 gates, 30/30 mutants killed, rc 0** (`lane_item4b_FINAL2.log`, sha256 `03892685bd2c9b45cb9b694e0368638492e1108f5684ac99de0d0cbeae5aa741`) |
| `tests/test_item4c_history_binding.py` | `python3 -B -u tests/test_item4c_history_binding.py` | **68/68 gates, 41/41 red-on-base, 61/61 mutants killed, rc 0** (`lane_item4c_FINAL2.log`, sha256 `9f1bad396e9222bc910dcbeb69b0bc4fc7137b579e4712760abb767d9f039ba7`) |
| `tests/test_item4_step2_reach.py` | `python3 -B -u tests/test_item4_step2_reach.py` | **80/80 gates, 27/27 mutants killed, rc 0** (`lane_reach_FINAL.log`, sha256 `2a1e54ad9d8afdce2423affe840504b59d1c26881909ae1b97ecab234c103a1b`) |
| `tests/test_s50c_c5_c1.py` | `CUDA_VISIBLE_DEVICES="" python3 -m pytest -q -p no:cacheprovider tests/test_s50c_c5_c1.py` | **8 passed, rc 0** (`lane_s50c_FINAL.log`, sha256 `988dcade72fe1596259c0d10da53c97540791905cf9e4bf14b109cc5ee8819db`) |

The item-4 suites' off-vs-baseline identity gates now assert "off changed exactly in the s81b ways and nothing
else" (checked set-aside: the `--chunk-sha256` pair and field equal the job's chunk bytes; the two s81b stdout
lines), instead of the old "off unchanged" — the off arm changes deliberately now.

**Other Step 3-touching suites were read, not run, and found unaffected:** `test_s57f_step23_fixup.py`,
`test_step23_auto_proof.py`, `test_step23_runtree_endpoints_proof.py` run the Step 3 shell with a stub worker
that uses `parse_known_args` (the new `--chunk-sha256` argument is ignored, not rejected), a fake ssh/scp that
exits 0 (no copy failure, so no new WARNING and no dispatch config), and grep-based assertions (extra s81b lines
do not match anything); the stub worker writes rows whose seeds are the chunk's, which equal the NPZ's, so the
off aggregate's s81b check passes. `test_s50c_c5_c1.py` was the one suite whose fixture actually needed the
NPZ (fixed and run above). The `G0.*`/`G1.*` off-identity gates in the item-4 suites are covered by the runs
above. This READY is this session's handoff record.

## What is UNVERIFIED (needs a real rig or the owner)

- **Real rigs.** Everything ran CPU-only with stubbed ssh/scp on localhost trees. A real CT: the shell's scp
  error text on a genuine failure; dispatch/pull exclusion on the fleet; the worker refusing a real stale chunk
  on a CT and the retry-on-localhost completing the run.
- **CT code version (the runbook's U-25 / P02b).** Step 3 pushes no code to the CTs; the CTs' own
  `full_scoring_worker.py` must be the new one. A CT holding the OLD worker rejects `--chunk-sha256` at argparse
  and every job there fails loudly, then retries on localhost (new code, fresh bytes) — safe-fail, not silent,
  but the fleet then scores nothing on that CT. The owner's P02b hash check covers this before the run.
- **WATCHER end to end.** The shells were run directly, not through `watcher_agent.py`; the hand-down env and
  preflight paths were not exercised (no change to them here).
- **The hash policy's own open items** (TODO `:66-72`) are untouched and stay open.

## The patch

`docs/drafts/item7_v1/step3_stale_chunk_fix.patch` — `git diff` (with intent-to-add) of the eight modified
files, the new suite `tests/test_s81b_stale_chunk_off.py` and the design note. sha256:
`d5b5e700d815e455471ddf0be288640099158a13978f78e0a5e3db53b9d3cf6b`. Checked: `git apply --check` and a full
apply on a fresh `e67ea98` clone, then byte-compare of every patched file against this worktree — all identical.
This READY is in the tree beside the patch (it names the patch's sha256, so it cannot be inside it).
