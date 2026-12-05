# ATTACK: the two file-hash fix-ups, B1-B6 V2 (s53f) and B7/B9/B10/B11 V3 (s54f). Task s56y

## Prior record

### 1. Searches run (this worktree, `d6b4235` + the s53f V2 patch applied)

```
P='Step1DatasetHashMismatch|split_read_hash|_b5_checkpoint_refusal|_sha_if_source_holds_read_bytes|retire_canonical|incremental save|exhaustive_progress|certified_coverage|MULTI_MODEL_AVAILABLE|process substitution|mkfifo|_input_path_for_record'
/bin/grep -l -i -E "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
     docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
/bin/grep -rl -i -E "$P" docs/exchange
/bin/grep -n -i -E "hash" docs/TODO_CONSOLIDATED.md
/bin/grep -n -i -E "after.*(link|credit).*(fail|refus)|fail.*after.*credit" docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md
ls /home/michael/distributed_prng_analysis/logs/e2e_session/ | grep -i -E "hash|step23"        # read only
```

Hits, each read at the hit:
- `docs/PROJECT_FILE_CATALOG.md:711`, `:949`; `docs/CHAPTER_1_AUDIT_v1.md:198`; `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1091`:
  `exhaustive_progress` is deauthorized as coverage authority. Not about these fix-ups.
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:143`: `certified_coverage` is the history of swept intervals.
  Nothing there covers a Step 1 that refuses after its chunk is linked.
- `docs/exchange/to_beta/X-STEP1-SEARCH_R1_…`, `X-PWC-STAGE4_R1_…`, `from_beta/X-STEP1-SEARCH_R1_BETA_REVIEW.md:73`:
  `certified_coverage` columns. Not about these fix-ups.
- `docs/TODO_CONSOLIDATED.md`: no line for the hash-policy items yet. C4 is at `:51` (s53f READY, the s50x attack).

Read in full: `CLAUDE.md`; `AGENTS.md` §1 and "Our vision" (first 80 lines); s53f
`READY_HASH_B1_B6_V2_20261202.md`; the s50x attack `ATTACK_HASH_B1_B6_20261202.md`; s54f
`READY_HASH_B7_B9_B10_B11_V3_20261202.md`; the s52x attack `ATTACK_HASH_B7_B9_B10_B11_V2_20261202.md` (§0-§2 V5);
the product diffs of both patches; `tests/test_hash_policy_b1_b6.py:1-720` and the V3
`tests/test_hash_fields_b7_b9_b10_b11.py:560-880`. Owner ruling files: names listed only. The file named for this
work, `OWNER_RULING_step23_faults_first_20261201.txt`, is quoted in the task. I did not open any of them in this
session.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Hash policy; B5 in every mode (11:20); Step 1 fails on a dataset change, Step 6 refuses a missing recorded model (11:56); "by hash, never by name, size or date" (07:55) | `OWNER_RULING_file_hash_policy_20261202.txt` (main tree, as quoted by s53f/s54f; not opened here) |
| C4: Step 6 hashes on separate reads | `docs/TODO_CONSOLIDATED.md:51` |
| Mean-fallback vote on a missing checkpoint | `docs/CHAPTER_7_AUDIT.md:200-212` (B2), as cited by s53f |
| W2 placement after the window search; "what the sieve wrote before the stop is UNVERIFIED" | s53f READY §1 item 3 "Limit", FOR BETA 3 |
| A site that calls the helper and then reparses is not covered by ENC | s53f READY FOR BETA 4 |
| B9 null when the source no longer holds the bytes read (drift) | s54f READY §1 "Effect", "Limits" |
| FIFO as `survivors_source` | s54f READY §1 "Limits" (declared for the inner route only) |

### 3. Labels

| # | Item | Label |
|---|---|---|
| F1 | W2 refuses after the search has certified coverage and linked the chunk | NEW |
| F2 | What a W2 refusal leaves on disk in a real study (config with `status: complete`, the earlier run's histories) | NEW as a measurement. s53f marked it UNVERIFIED |
| F3 | Four B1-B6 V2 mutants survive the gates | NEW. MZ4 is the case s53f declared (FOR BETA 4), measured here |
| F4 | W9 records the same file as relative or absolute depending on a symlink spelling | NEW (nit) |
| G1 | V3 emit hangs on a FIFO or device `survivors_source` in the outer route | NEW. s54f declared the FIFO for the inner route only |
| G2 | V3 records null for a correct read through process substitution (`/dev/fd/N`) | NEW |
| G3 | Three V3 mutants survive B9_PATHS | NEW |
| P3 | The two patches combined: no reject, no shared hunk; the combined suites pass | NEW (a no-break result) |
| — | The C4 second reads, the drift null, `_trse_carry` re-reading the context | ALREADY RECORDED (`TODO_CONSOLIDATED.md:51`; s54f READY §1; s50x table (1)). These are statuses |
| — | Changes a ruling | none |

### 4. Not searched

The host (VM101 live files) beyond the `realpath`, `ls` and `git status` reads named below. ser8 archives. The
private repository. Rigs. Project files outside the repository. `docs/drafts/` only for the four documents named
above. The owner ruling files were not opened (see §1).

---

## 0. Setup and rules kept

- Date 2026-12-02. Team Alpha attack agent s56y. I did not write either fix-up.
- This worktree: HEAD `d6b4235`, with s53f's `HASH_B1_B6_V2_20261202.patch` applied by `git apply`, as the task
  said. sha256 `1b929668…fb209`, the same as the READY. The product files here are the patch's, not edits of mine.
- Part 2 clone: `logs/s56y/v3`, `git clone --shared` + `d6b4235` + s54f's patch, sha256 `40944042…af7a`, the same
  as the READY. Part 3 clones: `logs/s56y/both`, `logs/s56y/rev`, `logs/s56y/both2`.
- No product code or test file was written. Nothing was committed or pushed. No pipeline, GPU, rig, relay or
  coordinator. `CUDA_VISIBLE_DEVICES` was empty in every run. Each reproducer ran once.
- Checks on the main tree:
  - `~/distributed_prng_analysis/optuna_studies` listing: 125 entries before and after; `diff` of the two listings
    was empty (`logs/s56y/optuna_{before,after}.txt`).
  - `git -C ~/distributed_prng_analysis status --short`: empty at the end.
- These are plumbing findings. None is a verdict about TFM or hit rate.
- Evidence: `docs/drafts/hash_policy_v1/evidence_s56y/`, with scripts at the top level, results under `results/`
  and checksums in `SHA256SUMS`. Work folders are under `logs/s56y/` (git-ignored).

**Result: 0 BREAK, 7 WEAK (F1-F4, G1-G3).**
- I found no correct WATCHER-style run that the fix-ups now stop.
- I found no wrong model that still votes, and no hash recorded for bytes that were not read.
- Every way in that I found needs one of three things: a file that changes during the run, an input that is not
  an ordinary file, or a mutant the gates do not see.

---

## PART 1: B1-B6 V2 (s53f)

### (a) B5 in every mode. No break found

- `_b5_checkpoint_refusal` takes no mode or seal input (`prediction_generator.py:1135-1158`).
- It is called once, with no condition, after the generator is built (`:1643-1655`). So scored, intersection,
  sealed and unsealed runs reach the same decision on the same inputs.
- s50x R1 measured that decision as passing for lightgbm, xgboost (the compare-models winner, and the archived
  children), neural_net and catboost. Those results carry over by reading, so I did not rerun them.
- Signal-gate skip: it returns `None` before the model test (`:1146-1147`), so exit 3 stays.
  - Step 5 writes a gate-blocked sidecar only from `_save_degenerate_sidecar`
    (`meta_prediction_optimizer_anti_overfit.py:3195`), after the early exit (`:1705`).
  - That writer has no `step5_identity` line. The only writers of `step5_identity` are `:1441` and `:3169`.
  - So the exemption cannot be reached from Step 5 today. That is also why mutant MZ2 below survives.
- A wrong model that still votes: none found beyond W1 (a swap after load, C4) and W8 (no binding id), both
  ALREADY RECORDED in s50x.

### (b) The missing-model refusal. No break found; one hole tried and refuted

- **Sidecar without `step5_identity`.** `_b5_checkpoint_refusal` returns `None` at `:1144-1145` before it reads
  anything else. The rest of the path is s47h's B6 bookkeeping. s53f's W3 part (b) compares this case with `75dc413`.
- **Hole tried: R-W3 (`p1_w3_import_hole.py`).** If `from models.model_factory import …` failed,
  `MULTI_MODEL_AVAILABLE` would be False (`:68-73`). The sidecar would then never be read (`:318`), and W3 could not
  fire.
  - Measured: every case exits 1 with a traceback at import. No vote, no file.
  - Why: `models/__init__.py:10` imports `model_factory`, and `prediction_generator.py:76` imports
    `models.global_state_tracker` with no guard. So that ImportError takes all of Step 6 down.
  - The control case (D, no blocker, a foreign identity) gives the named B5 refusal.
  - The hole cannot be reached. `results/p1_w3_import_hole.json`.
- **A present model reported missing.** W3 fires only when `generator.model is None` after a `FileNotFoundError`
  from the load (`:422-423`). The factory raises that only for the sidecar or the checkpoint
  (`models/model_factory.py:293`, `:327`). I found no wrapper `load()` that raises it for another file. The
  lightgbm wrapper catches its own at `lightgbm_wrapper.py:63`.

### (c) Step 1 dataset mismatch

**No normal frozen run fails** (by reading):
- `main()` replaces `args.lottery_file` with `frozen.path` (`window_optimizer.py:2193`).
- The digest lookup compares `os.path.abspath(dataset_path)` with `frozen.path` (`miner/dataset_authority.py:671`).
  So the split and the freeze use the same string for every spelling.
- A symlinked dataset: both the freeze (`sha256_file(abs_path)`, `miner/dataset_authority.py:540` and in case 3 `FrozenDataset(sha256=sha256_file(abs_path))`) and the split read follow the link.
- A version file is checked against its name at the freeze (`miner/dataset_authority.py:540-547`).
- Resume and retry are new processes and freeze again (one freeze per process, `:594-623`). A retry after a real
  mismatch freezes the changed file and passes. That is by design.

#### F1. WEAK (NEW). The refusal comes after the search has certified coverage and linked the chunk

- **Fact (by reading; the coordinator was not run, by rule).** The Step 1 search records certified coverage
  under the frozen digest and links the chunk to the open search (`record_link_pending`, `record_chunk_link`)
  inside `optimize_window` (`window_optimizer_integration_final.py:4034-4067`).
  - That method is called at `window_optimizer.py:1044` and returns before the W2 check at `:1224-1239`.
  - The comment at `:4053-4055` says the search's cursor counts linked chunks.
  - WATCHER schedules Step 1 from the open search's first gap (`agents/watcher_agent.py:2383-2392`, comment).
- **Consequence.** After a W2 refusal, WATCHER sees exit 1 (`agents/watcher_agent.py:2683-2690`). The chunk still
  counts as swept, and the next Step 1 starts past it. That chunk's generation then has no Step 1 config and no
  history files.
- **Limit.** It needs the frozen dataset file to change during a run. Version files are immutable by contract, so
  this is rare.
- **Hit-rate relevance.** A swept interval whose survivors never reach Steps 2-6 can never contribute a pool.
- **Measurement.** One Step 1 run on the coordinator with the file changed mid-run, then read the search cursor.
  The owner's call; it needs a coordinator run.

#### F2. WEAK (NEW as a measurement). A real refusal leaves a config marked complete and the earlier run's histories

- **Reproducer: `p1_w2_leftovers.py`.** This is the W2 gate's own child, with one change. The fake
  `optimize_window` runs the real study-body writers on a 1-trial Optuna study:
  `create_incremental_save_callback` (`window_optimizer_bayesian.py:173-224`) and `finalize_incremental_output`
  (`:345-361`; called at `:902`). Earlier-run history files were planted first.
- **Result** (`results/p1_w2_leftovers.json`):
  - rc 1, `Step1DatasetHashMismatchError`.
  - `optimal_window_config.json` exists with `status: "complete"`, no `agent_metadata` and no `run_id`.
  - `train_history.json` and `holdout_history.json` are the earlier run's, byte for byte.
- s53f's W2 gate asserts "no `optimal_window_config.json`". That holds only because its fake coordinator writes
  nothing.
- WATCHER does not use these files after a non-zero exit (`watcher_agent.py:2683-2690`). The risk is a manual
  Step 2, or anything that reads the files by name or `status`.
- **Cheapest close.** Check the dataset before dispatch (s53f FOR BETA 3 discusses this). Or, on refusal, move
  the incremental config aside the way Step 6 retires its canonical file. Owner's call.

### (d) Retire on refusal. No wrong move found

- Where the file is written and where it is retired are the same cwd-relative `predictions/` folder
  (`_save_predictions` `:1025-1027`; `_retire_canonical_prediction` `:1085`).
- `--output-dir` only sets `config.predictions_dir` (`:1517`), and no writer reads it (the only uses are `:129`,
  `:197`, `:1517`). So a run with `--output-dir` elsewhere still writes, and retires, in the cwd.
  - s53f READY item 4 and FOR BETA 7 describe this as "not retired". In fact both happen in the same place, so no
    mismatch arises.
- **Concurrent Step 6 runs in one cwd.** There is no lock. A refusing run can move another run's fresh canonical
  file. This is by reading, not run. WATCHER runs the steps one at a time, and the [1b] refusal already behaves
  this way.
- **History name clash.** The stamp has microseconds (`:1090`), and `Path.replace` would overwrite a clash
  silently (`:1092`). Not reproduced. It would need two refusals in the same microsecond.

### (e) The text-mode helper at its 7 sites

- Each site uses its helper's parse:
  - `prediction_generator.py`: `:327`, `:1574`, `:1581`, `:1585`;
  - `window_optimizer.py`: `:1224`, `:1307`;
  - `meta_prediction_optimizer_anti_overfit.py`: `:3596`.
- Reparses that exist are all ALREADY RECORDED:
  - `_trse_carry` (s50x);
  - the factory's sidecar read and the W2 scored/sidecar hashes (C4).
- One more separate read, before these fix-ups and not changed by them: `_trse_ds_ident(lottery_file)`
  (`window_optimizer.py:1321` → `trse_context_io.py:79-84`) re-reads the dataset for the TRSE entry's `dataset`
  identity. `dataset_identity_from_bytes` (`trse_context_io.py:89`) could take `_lottery_raw` instead.
- A site that calls the helper and then reparses: mutant MZ4 below.

### (f) The stricter set-aside, and the test_1b anchor. No break found

- **The set-aside.** `drop_hash_policy_inputs` (V2 `tests/test_grading_link.py:1431`;
  `tests/test_grading_code_gates.py:429`) drops the tail only when it has exactly the right length, roles, keys
  and sha256 format. Read; s53f's in-process check stands.
- On the combined tree (Part 3), G19 and `s1_defaults` both PASS.
- G19 itself was not run against a mutant here.
- **The anchor.** The M7 anchor `"\n        _retire_canonical_prediction(logger)\n"` occurs once. The plain
  8-space string occurs twice:
  - `:1652` (W4, 12 spaces) contains it;
  - the leading `\n` excludes that site and keeps `:1674` ([1b]).
  - Counted with `str.count`.

#### F4. WEAK, nit (NEW) (g). The same file is recorded relative or absolute depending on the path's spelling

- **Fact.** `_input_path_for_record` (`:1110-1120`) compares `abspath` strings with `os.getcwd()`, which is the
  physical path. On this box `/home/michael/tfm_worktrees` is a symlink to `/mnt/scratch/tfm_worktrees`.
- **Reproducer (`p1_w9_symlink_spelling.py`).** The same file, spelled through the symlink, is recorded as an
  absolute `/home/michael/…` path from either cwd spelling. Spelled through the real path, it is recorded as
  `prediction_generator.py`. `results/p1_w9_symlink_spelling.txt`.
- **Scope.**
  - `/home/michael/distributed_prng_analysis` is not a symlink (`realpath`), so the main tree is not affected.
  - The relative paths are relative to Step 6's cwd, which the record does not store. The schema says "relative
    to the shared output directory" (`schemas/results_schema_v1.json:649`).
  - I found no reader of `agent_metadata.inputs[*].file` in non-test code: the grep hits were other records'
    `inputs` keys.
- **Cheapest close.** Compare `os.path.realpath` of both sides.

#### F3. WEAK (NEW). (h) Four mutants survive the 10 gates

`p1_mutants.py` uses s53f's own mechanism. The 4 mutants ran side by side, once each. Results are in
`results/p1_mutant_*.json`.

| Mutant | Change | Gates run | Result |
|---|---|---|---|
| MZ1_B5_PREFIX | B5 compares only the first 12 hex digits of the two sha256 values | B5 | GREEN (survives). The gate's foreign value is 64 zeros, so a prefix test gives the same answer |
| MZ2_GATE_REFUSED | the signal-gate exemption is removed, so a skip with `step5_identity` would exit 1, not 3 | B5, W3, W4 | GREEN in all three. Cannot be reached from Step 5 today ((a)) |
| MZ3_RETIRE_ALWAYS | every Step 6 run, not only a refusal, moves the earlier canonical file to `history/retired_after_refusal_*` | W4, B5, B6 | GREEN in all three. On a real skip (exit 3) this removes the earlier file. G19 and `s1_defaults` were not run against it (UNVERIFIED whether they kill it) |
| MZ4_FWD_REPARSE | the forward site calls the helper (count stays 4), then reparses the bytes with `json.loads` | ENC | GREEN. The BOM end-to-end case covers only `--lottery-history`. s53f declared this (FOR BETA 4) |

**Cheapest kills (tests only):**
- B5: a foreign value that agrees with the real sha256 on its first 12 hex digits.
- W3: one gate-blocked sidecar that carries `step5_identity` and expects exit 3.
- B5/B6: a success case with an earlier canonical file in place, which must not be retired.
- ENC: the BOM end-to-end case also on `--survivors-forward`, `--survivors-reverse` and the sidecar.

---

## PART 2: B7/B9/B10/B11 V3 (s54f), `_sha_if_source_holds_read_bytes`

**A hash recorded for bytes the episode did not read: none found** (by reading):
- The value recorded is always `read[1]` (`selfplay_orchestrator.py:1476`).
- `read[1]` is the sha256 of the bytes parsed at `:1441-1443`, stored at `:1456`.
- `_survivors_read` is cleared at the start of every inner episode (`:962`).
- `_emit_candidate` is called only from `run()` (`:783`), for the episode just run.
- An error or mock result never emits (`:776-779`).
- The legacy `_load_survivors` (`:1601`) also sets it, but I found no caller in non-test code.

**Changes while being hashed:** the hashes differ, so the result is null. That is the safe direction.

**Huge source:** a 300 MB file was hashed at emit in 0.73 s, one run (`results/p2_b9_blocking_source.json`).

**Drift:** the result is null when the source now holds other bytes. ALREADY RECORDED (s54f READY §1).

### G1. WEAK (NEW). The emit check never returns when `survivors_source` is a FIFO or a device

- **Fact.** `survivors_source` is always `config.survivors_input` (`:1663`). In the outer-episode route the file
  read is the path the coordinator printed (`:832-835`, `:926-928`), so the emit opens a file the load never
  touched.
- **Reproducer (`p2_b9_blocking_source.py`).** The real static method, in a child, with a 20 s limit:
  - FIFO with no writer: killed after 20 s;
  - `/dev/zero`: killed after 20 s, hashing without end.
- V2's `os.stat` returned at once in both cases.
- s54f's "Limits" names the FIFO only for the inner route, where the load blocks first.
- **Limit.** It needs a config that names a FIFO or device, and the outer route. `use_coordinator` is false in
  `configs/selfplay_config.json:8`.
- **Cheapest close.** Skip anything that is not a regular file (`stat.S_ISREG` on the opened descriptor). This
  keeps "by hash".

### G2. WEAK (NEW). A correct read through process substitution records null

- **Reproducer (`p2_b9_procsubst.sh`).** Run with `--survivors <(cat f)`, the path is `/dev/fd/63`.
  - `_load_survivors_raw` reads one row, and its sha equals the file's (`909a2817…`).
  - At emit the same path names the drained pipe, and the result is `None`.
  - `results/p2_b9_procsubst.txt`.
- s48h (path-string compare) recorded the sha for this input, by reading the s52x attack's MA2 description.
- **Cheapest close.** The same as G1: only re-read regular files; for any other kind of file, record null with a
  reason, or record the read sha. Owner's call.

### G3. WEAK (NEW). Three mutants survive B9_PATHS

`p2_b9_mutants.py`, run in the V3 clone with the suite's own `one()` and `GATES["B9_PATHS"]`, all three side by side.
Results: `results/p2_b9_mutants.json`.

| Mutant | Change | Result | What it would do |
|---|---|---|---|
| MQ1_PREFIX | compare a 12-hex prefix | SURVIVED | — |
| MQ2_FIRST_MIB | hash only the first MiB of the source | SURVIVED | Every correct read over 1 MiB records null: case L, a 2 MiB identical file, gives V3 = sha and MQ2 = null. The live S111-scale files are hundreds of MB |
| MQ3_NO_GUARD | drop the str/bytes/PathLike guard | SURVIVED | An int `survivors_input` would open and then close that descriptor |

- All 15 B9_PATHS fixtures are smaller than 1 MiB, so MQ2 cannot be seen.
- The demo's case S (`mq2_demo.S_…`) is not a valid MQ2 case. With padding, the source's first MiB is not the bytes
  read. Disregard it. A wrong sha under MQ2 needs a read of exactly 1 MiB.

**Cheapest kills:**
- one B9_PATHS case with a survivors file over 1 MiB;
- one case whose `other` bytes share the read sha's first 12 hex digits (not constructible by hand), or a direct
  unit test of the comparison;
- one case with `survivors_input` an int.

---

## PART 3: both patches on one clean clone

- **V2 then V3** on `d6b4235` (`logs/s56y/both`): both `git apply` clean, rc 0, no reject, no fuzz message.
- **V3 then V2** (`logs/s56y/rev`): both clean. Both shared test files are `cmp`-equal to the V2-then-V3 result.
- **Files in both patches:** `tests/test_grading_link.py` and `tests/test_grading_code_gates.py`. No hunk overlaps.
  - `test_grading_code_gates.py`: V3 adds `import hashlib` (module top) and the S5 set-aside in `s5_ch13_legacy`.
    V2 adds `drop_hash_policy_inputs` and the `s1_defaults` set-aside.
  - `test_grading_link.py`: V3 adds the G17 set-aside (`hashlib` is already imported, `:48`). V2 adds
    `drop_hash_policy_inputs`, `G19_ROLES`, the G19 call and the G61 pop.
  - No name is defined twice.
- **No product file is in both patches.** So each mutant table's anchors meet the same product text as in its own
  run.
- **Combined suites,** run once each, side by side in two separate clones (`p3_run_lanes.sh`):
  - `tests/test_grading_link.py`: 62 passed, 0 failed. G17, G19 and G61 PASS (`results/p3_combined_grading_link_summary.txt`).
  - `tests/test_grading_code_gates.py --out logs/gcg`: 13/13 gates PASS, `RESULT: ALL PASS, ALL MUTANTS KILLED`
    (`results/p3_combined_grading_code_gates_tail.txt`).
- **What a combined patch needs: nothing beyond concatenation.**
  - `results/p3_combined_V2_V3.patch` is the `git diff d6b4235` of the combined tree, with both new test files
    added `-N`: 2970 lines, sha256 `bf30a92b…6bcf7`. It applied clean to a third clone (`both2`), and its files are
    `cmp`-equal to `both`.
  - Still owed to the lead's fresh-copy proof, not run here (not touched, or by rule):
    - each patch's own new suite on the combined tree;
    - `test_selfplay_nn.py`;
    - s53f's owed list (item4, item4c, ch14 single and compare, step0 switches, walk-forward).

---

## Suggestions for the fix-ups (tests first; the owner decides product changes)

1. Add the kills for F3 (MZ1-MZ4) and G3 (MQ1-MQ3). These are tests only.
2. F1/F2: decide whether the W2 check moves before dispatch, or whether a refusal also clears the incremental
   config and holds back the chunk link. That is a Step 1 search-ledger decision.
3. G1/G2: re-read only regular files at emit.
4. F4: realpath in `_input_path_for_record`.
