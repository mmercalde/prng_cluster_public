# READY: hash-policy R2 fix (Beta X-HASH-POLICY R1: Finding 2/Q10, Finding 3/Q17, Q13, Q14)

Task s64f, 2026-12-02. Team Alpha build. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261202-194453-s64f_hashr2fix`, HEAD moved to
`d6b4235` (as the task's SETUP says), then the four patches applied in order, then this fix on top.

## Prior record

### 1. Searches run

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "hash polic|HASH_POLICY|step5_identity|checkpoint_sha256|B6|upstream_config|retired_after_refusal" $SC
/bin/grep -n -i -E "hash" docs/TODO_CONSOLIDATED.md
/bin/grep -n -E "C4|re-read|second read" docs/TODO_CONSOLIDATED.md
ls ~/distributed_prng_analysis/logs/e2e_session/ | /bin/grep -i -E "hash|step23"        # read only
/bin/grep -rn "inputs" tests/test_grading_link.py tests/test_grading_code_gates.py \
     tests/test_ll6_inference_bundle.py tests/test_selfplay_nn.py | /bin/grep -i "hash_policy\|drop_appended"
```

Read in full: the Beta review `docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md`; the request
`docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md`; s58h
`READY_HASH_POLICY_COMBINED_20261202.md`; `OWNER_RULING_step23_faults_first_20261201.txt` (main tree,
read only; this work's ruling: "lets fix the two known step 2-3 faults- first."); CLAUDE.md; AGENTS.md §1-4.
Also read in this worktree (d6b4235 + the four patches): `prediction_generator.py` (the from_json,
B5/B6, main and loader paths), `models/model_factory.py:263-374`, `models/wrappers/lightgbm_wrapper.py:415-432`,
`models/inference_bundle.py:156-166`, `window_optimizer.py:748-779,966`, `selfplay_orchestrator.py:1461-1489`,
`tests/ll6_step6_runner.py`, and the five suites named below.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Hashes are policy; B5 in every mode; Step 6 named refusal for a missing recorded model; the signal-gate skip exemption | `OWNER_RULING_file_hash_policy_20261202.txt` (via the request, read only); `prediction_generator.py` B5/W3/W4 comments |
| Finding 2 (Q10, LIVE): a truncated recorded checkpoint tracebacks before retirement | Beta review `from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md` Finding 2, Q10 |
| Finding 3 (Q17): B6 omits the config files; owner chose option a (record them) | same review, Finding 3; the task statement |
| Q13 (P2-1) and Q14 (P2-2): the two test coverage gaps | same review, Q13/Q14; s60x Part 2 P2-1/P2-2 (via the request) |
| C4 second reads in Step 6: OPEN, not to be closed here | `docs/TODO_CONSOLIDATED.md:51` |
| W4 retirement of the earlier canonical file | s53f/s58h records; `prediction_generator.py:1082-1096` |

### 3. Labels

| Item | Label |
|---|---|
| The checkpoint-boundary check before the loader (Finding 2) | NEW as code; the refusal, retirement and exit code are ALREADY RECORDED (B5/W4, owner 11:20/11:56). The move of the digest comparison to before the load is NEW |
| B6 records the two config files from_json parsed (Finding 3, option a) | NEW as code; the B6 record itself and the config reads are ALREADY RECORDED (`prediction_generator.py:147-177`, B6 in the combined patch) |
| W2 removed-after-freeze case (Q13) | NEW as a test; the pre-dispatch refusal behavior is ALREADY RECORDED (W2, s58h §1.1) |
| B9_SOURCE_KINDS live-writer FIFO case (Q14) | NEW as a test; null-for-non-regular-file is ALREADY RECORDED (s58h §1.2, s56y G1/G2) |
| Re-anchored mutants (MB5_nocheck, MX2_sealonly, MB5_scoredonly, MZ1_B5_PREFIX as two-site mutants) | NEW (the boundary check made the post-load check alone no longer reachable for a mismatch; each mutant now weakens both sites) |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; rigs and Proxmox hosts; project
files outside the repository; live run state. `docs/drafts/` only for the named documents.

---

## 0. Scope, deliverables, rules kept

- Nothing committed or pushed. No pipeline, GPU, rig, relay or coordinator. Nothing written in the main
  tree. All runs CPU-only (`CUDA_VISIBLE_DEVICES=""`), one suite at a time per tree, in per-lane clones.
- Deliverables in `docs/drafts/hash_policy_v1/r2fix/`: `HASH_R2_FIX_20261202.patch` (a diff on top of the
  four setup patches) and this report. Final patch sha256
  `288094103b947c2fddf72576a2c812b29825d27c4e9418564279c986272e4abc`, 717 lines, 5 files, 38 hunks. The
  patch applies with `git apply` on a fresh clone at `d6b4235` + the four patches: proved twice — the four
  lane clones were built that way (each edited file `cmp`-equal to this worktree at launch), and a final
  `proofclone` was built from the final patch with all five files `cmp`-equal to this worktree. Two
  comment-only edits (the `_CheckpointIdentityRefusal` docstring and one comment in main()'s new except
  branch) landed after the lanes launched; they change no behavior, and the proofclone covers them.
- These are plumbing changes. Nothing here measures TFM's hit rate.

## 1. FIX 1 — Beta Finding 2 / Q10: the checkpoint boundary check (product)

`prediction_generator.py`:

- `_CheckpointIdentityRefusal` (class, `prediction_generator.py:274-279`): raised at the checkpoint
  boundary when the checkpoint bytes are not the ones the sidecar records.
- `PredictionGenerator.__init__`, after the signal-gate return and the `checkpoint_path is None` check,
  before `load_model_from_sidecar` (`prediction_generator.py:392-413`): when the sidecar records
  `step5_identity.checkpoint_sha256`, resolve the checkpoint path with the factory's own rule
  (`models/inference_bundle.resolve_checkpoint_path`), read the bytes once and hash them
  (`utils.training_input.file_sha256`); a mismatch raises `_CheckpointIdentityRefusal` BEFORE the loader
  reads the file. This is the "checkpoint boundary" check Beta asked for; it runs in every
  survivor_source mode (both construct the generator). The signal-gate skip returns earlier and never
  reaches it (Beta Q15 kept). A missing checkpoint is not hashed here; the loader's FileNotFoundError and
  the W3 "no model was loaded" refusal are unchanged.
- `_checkpoint_boundary_refusal` (`prediction_generator.py:1142-1150`): the same refusal and retirement
  as a B5 digest mismatch — `_retire_canonical_prediction` first, then one `STEP 6 REFUSED:` line, exit 1.
- `main()` catches `_CheckpointIdentityRefusal` right before the NNNormalisationError handler
  (`prediction_generator.py:1726-1729`) and returns that refusal.

Why the refusal happens before the load and not in the loader's except path: measured on this box, a
truncated LightGBM checkpoint makes `lgb.Booster` segfault on the OpenCL backend (rc -11, no Python
exception), so a check that waits for the loader to raise cannot protect a truncated checkpoint. The
post-load B5 check is kept unchanged (it is the second line, and W3's no-model-loaded branch lives there).

Measured change: a truncated or wrong-format checkpoint with an earlier canonical file in place now
exits 1 with one named `STEP 6 REFUSED:` line (no traceback), nothing is written and the earlier file is
moved to `predictions/history/retired_after_refusal_*`, in intersection and scored modes (gate W4).
A loadable foreign checkpoint is refused by the same boundary check, same exit and message shape
(gate B5). The C4 second-read issue (TODO line 51) is not touched: the post-load `_loaded_checkpoint_sha256`
still re-reads the file.

## 2. FIX 2 — Beta Finding 3 / Q17: B6 records the config files (product)

`prediction_generator.py`:

- `PredictionConfig.from_json` (`prediction_generator.py:148-170`): the main config and the upstream
  config (the one that can supply `prng_type`/`mod`) are now read with `_read_json_hashed` — one read,
  the same bytes are hashed and parsed. On success each yields a `(role, path, sha256)` entry carried on
  the instance as `_config_hash_inputs` (`prediction_generator.py:213`). Roles:
  `step6_config` (--config, or its default path) and `upstream_config`. A missing or unparseable upstream
  config keeps the exact previous behavior (silently skipped, no entry). Both reads go through the one
  helper, so the ENC parity gate covers them.
- `main()` (`prediction_generator.py:1710-1713`): the config entries are prepended to the B6 input list
  (read order), then the existing entries follow. So `agent_metadata.inputs` is now: the two legacy
  entries, then `step6_config`, [`upstream_config`], survivors, [survivors_reverse], lottery_history,
  model_sidecar, model_checkpoint — each `{file, hash, required: true, role}` with the sha256 of the
  bytes actually parsed.

Gated (B6): changing `k` in the config changes the recorded hash and the vote count (new B6 case,
`tests/test_hash_policy_b1_b6.py` b6_k). The ENC gate now counts the two config reads (helper at 9
sites; the two base text-mode reads are in `ENC_BASE_READS`).

## 3. TEST 3 — Beta Q13 / s60x P2-1: removed-after-freeze (test)

`tests/test_hash_policy_b1_b6.py`:

- `S1_CHILD` gained a `change == "rm"` branch (`tests/test_hash_policy_b1_b6.py:310-313`): the frozen
  dataset file is removed right after the freeze, before the run.
- `test_W2_frozen_then_changed` gained the removed case (`tests/test_hash_policy_b1_b6.py:472-490`):
  exit non-zero, `FileNotFoundError`, no `coordinator_constructed.marker`, no `search_dispatched.marker`,
  no `optimal_window_config.json`, earlier histories untouched — anchored to the pre-dispatch boundary,
  as Beta's probe described. Mutant `MW2_unreadable` (the frozen-and-unreadable `raise` removed) is red:
  the split then reads the missing file after the search wrote its markers.

## 4. TEST 4 — Beta Q14 / s60x P2-2: live-writer FIFO (test)

`tests/test_hash_fields_b7_b9_b10_b11.py`:

- `b9k_child` gained the `fifo_writer` kind (`tests/test_hash_fields_b7_b9_b10_b11.py:756-801`): a FIFO
  with a live writer holding a small known payload whose bytes match the expected digest; the check must
  record null and the bytes must stay queued (a held read end lets the writer complete its open first;
  the read-back end is opened before the holder closes, because closing the last read end discards the
  FIFO's buffered bytes).
- `gate_b9_source_kinds` gained the case (`tests/test_hash_fields_b7_b9_b10_b11.py:849-871`):
  `fifo_writer=null+queued`. Mutant `MQ5_DRAIN` (the check reads the source to decide and returns null)
  is killed — the queued bytes are drained — and `MG2_NO_REGCHECK` (the regular-file test removed, the
  check hashes the FIFO) is killed on it as well.

## 5. Set-asides updated to the new exact B6 roles

- `tests/test_grading_link.py` `G19_ROLES` (`:1449-1454`): vote and skip lists gain `step6_config` and
  `upstream_config` first (the G19 run folder carries both files).
- `tests/test_grading_code_gates.py` `s1_defaults` (`:462-465`): the same two roles first (the code-gates
  fixture writes `optimal_window_config.json`).
- `tests/test_ll6_inference_bundle.py` `HASH_POLICY_ROLES`: unchanged — its Step 6 runs pass
  `--config <cwd>/no_config.json` (`tests/ll6_step6_runner.py:71`), a file that never exists, so no
  config is loaded and no config entry is recorded (verified by the suite run below).
- `tests/test_selfplay_nn.py` `gate_step6_same`: unchanged, same reason (its Step 6 runs use the same
  ll6 runner with the missing config).
- `tests/test_hash_policy_b1_b6.py`: `s6_dir` now also copies `optimal_window_config.json`, so every
  Step 6 run there records both config entries; the B6 gate's exact role lists, the W3(b)
  `drop_appended` roles and the entry counts (intersection 9, scored 8) were updated accordingly.

## 6. Test results (CPU only, per-lane clones; one suite at a time per tree)

Lanes: A = this worktree; B/C/D/E = fresh `git clone --shared` at `d6b4235` + the four setup patches
+ `HASH_R2_FIX_20261202.patch` (each edited file `cmp`-equal to this worktree — the apply proof).
Logs under `/mnt/scratch/s64f_lanes/logs/`; copies of the cited logs are kept in this worktree's
git-ignored `logs/s64f_lanes/` with the same sha256.

| Lane | Suite | Result | Log sha256 |
|---|---|---|---|
| A | `test_hash_policy_b1_b6.py --jobs 6` | **11/11 gates PASS; 44/44 mutants red** | `781dab29…b13a4` |
| B | `test_hash_fields_b7_b9_b10_b11.py --out` | **7/7 gates PASS; 40/40 mutants killed** | `e58fb1bf…94a6b` |
| C | `test_grading_link.py` | **62 passed, 0 failed** (G19 PASS with the new roles) | `eb35a8ae…c36616` |
| C | `test_grading_link.py --mutants` | **85 KILLED, 0 survived** | `093861a9…97472fe` |
| B | `test_ll6_inference_bundle.py --out data/ll6_selftest_s64f` | **14/14 gates pass; 13/13 mutants killed** | `e2e00302f…46680` |
| D | `test_selfplay_nn.py all --parallel 2` | **46/46 gates; 59/59 mutants killed, 0 not killed** | `f962158d…17026` |
| E | `test_grading_code_gates.py --out` | **13/13 gates PASS; 13/13 mutants killed** | `7f77cbc3…c3fdf` |
| E | `test_1b_step6_nn_refusal.py` | **8/8 gates, 9/9 mutants killed** | `20e799a3…8d8d7` |
| E | `test_e2e_vote_harness.py` | **15/15 gates, 17/17 mutants killed** | `114137f6…9bef` |

(The first ll6 launch in lane D used a `--out` outside the tree's `data/` and was refused before
running anything — `D_ll6.log` `a1c5b63c…2f570` is that refused start; the run of record is the lane-B
row above. No suite was run twice; the refused start ran no tests.)

## 7. FOR BETA

1. **The digest comparison moved to the checkpoint boundary.** `PredictionGenerator.__init__` now hashes
   the checkpoint bytes and compares them with the sidecar's `step5_identity.checkpoint_sha256` BEFORE
   the loader reads the file (`prediction_generator.py:392-413`), and a mismatch refuses by name with the
   existing retirement, exit 1, in every mode. The post-load B5 check is kept as the second line. Reason:
   a truncated LightGBM checkpoint makes `lgb.Booster` segfault on the OpenCL backend on this box (rc
   -11), so a check that waits for the loader's exception cannot protect it. The refusal message for a
   loadable foreign checkpoint is now the boundary check's wording
   ("STEP 6 REFUSED: the model checkpoint (<path>, sha256 <12 hex>...) is not the one Step 5 recorded
   (...); the model file and its sidecar are from different generations") — the B5 gate's expected
   prefix was updated from "the model checkpoint loaded" to "the model checkpoint".
2. **Four B5 mutants became two-site mutants.** Because the boundary check refuses first, a mutant that
   weakens only the post-load check no longer goes red. `MB5_nocheck`, `MX2_sealonly`,
   `MB5_scoredonly` and `MZ1_B5_PREFIX` now weaken BOTH the boundary and the post-load comparison (the
   table format already supported ordered replacements; MW2_late precedent). Their reasons are unchanged.
3. **New mutants.** W4: `MT1_preload_hash`, `MT2_preload_compare`, `MT3_no_retire`. B6:
   `MB6_config_missing`, `MB6_upstream_missing`. W2: `MW2_unreadable`. B9_SOURCE_KINDS: `MQ5_DRAIN`.
4. **B6 role lists.** The record now starts with `step6_config` and `upstream_config` (when the upstream
   file loads), hashed from the one read of the bytes actually parsed; changing `k` in the config
   changes the recorded hash (B6 gate case b6_k). The G19 and s1_defaults set-asides were updated. The
   ll6 and selfplay set-asides are unchanged: their Step 6 runs pass a config that never exists
   (`tests/ll6_step6_runner.py:71`), so no config entry is recorded there.
5. **The signal-gate skip is kept** (Beta Q15): the boundary check sits after the gate's early return,
   and the W3 gate's gate-blocked-with-identity case still exits 3 with no refusal.
6. **C4 is not touched** (TODO line 51): the post-load `_loaded_checkpoint_sha256` still re-reads the
   checkpoint, and the factory still re-reads the sidecar.
7. **The suite's `run_cli` now decodes child output with `errors="replace"`**
   (`tests/test_hash_policy_b1_b6.py:306-308`): LightGBM prints raw bytes from a truncated model file to
   stdout, which broke strict text capture. Test-only.
8. **B5 message prefix change**: `tests/test_hash_policy_b1_b6.py` B5 gate and the near-miss check now
   expect `"STEP 6 REFUSED: the model checkpoint"` (covers both the boundary and the post-load wording).

Landing list: `prediction_generator.py`, `tests/test_hash_policy_b1_b6.py`,
`tests/test_hash_fields_b7_b9_b10_b11.py`, `tests/test_grading_link.py`,
`tests/test_grading_code_gates.py`. Nothing in the owner-by-hand set, no forbidden files touched.

Owed by the lead: nothing in this task changes the open items; the hash-policy TODO rows remain owed
(owner 11:16, one line per open item).
