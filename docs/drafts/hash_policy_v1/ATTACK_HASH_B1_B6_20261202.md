# ATTACK: file hashes B1-B6 (s47h build), task s50x

Date: 2026-12-02. Team Alpha attack agent s50x. I did not write this build. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261202-111657-s50x_hashattack1`, HEAD `d6b4235` (docs only, on top of
`75dc413`; the task said `d8b4235`, which I take to be a typo). I applied s47h's patch
`HASH_B1_B6_20261202.patch` (sha256 `b732a0a6…a8ed4a8`, the same value the report gives) cleanly with
`git apply`. I read the READY report (`READY_HASH_B1_B6_20261202.md`, sha256 `ec5d590c…bd92e9`) in full.

Nothing was committed or pushed. I launched no pipeline, started no GPU or rig job, and wrote nothing
to the main tree, `/dev/shm/prng` or `~/miner_staging`. The `~/distributed_prng_analysis/optuna_studies/`
and `~/miner_staging` listings were the same before and after (`logs/s50x/optuna_{before,after}.txt`).
`git -C ~/distributed_prng_analysis status --short` was empty afterwards. Every run was on CPU
(`CUDA_VISIBLE_DEVICES=` empty) and ran once.

These are plumbing findings. None of them is a verdict about TFM.

**Result: 0 BREAK, 9 WEAK.** I found no realistic sequential run in which a wrong model loads without
a stop, and no correct run that now stops.
- A real Step 5 identity passed B5 for all four model families, for a compare-models winner and for
  relative checkpoint paths (R1).
- B5 also stops a wrong model that loaded silently before the patch (R7).
- Every way I found for a wrong model to pass B5 needs either a file that changes during the run or a
  non-default switch.
- Three mutants survive s47h's gates.

---

## Prior record

### 1. Searches run (this worktree, `75dc413` + patch)

```
P='hash polic|file_hash_policy|output_hashes|context_file_sha256|lottery_data.*sha|step5_identity|checkpoint_sha256|re-read|second read|utf-8-sig|BOM|retire_canonical|fallback_mean|no-require-schema'
/bin/grep -l -i -E "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
     docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
/bin/grep -rl -i -E "$P" docs/exchange
/bin/grep -n -i -E "hash|C4|re-read" docs/TODO_CONSOLIDATED.md
# then one search per subject, same scope:
#   'utf-8-sig|\bBOM\b'   'retire_canonical'   'fallback_mean|mean fallback|no-require-schema|require_feature_schema'
#   'hash polic|file_hash_policy|HASH_B1|SURVEY_FILE_HASH'   'run_frozen_dataset_sha256|frozen digest'
grep -n -i -E "C4|BOM|utf|frozen|retire|intersection|duplicate|abspath|absolute" \
     <s44h worktree>/docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md
```

The broad pattern matched many chapters and exchange files on `checkpoint_sha256` or `re-read`. I read
only the hits that bear on these subjects (table below). Read in full: `CLAUDE.md`, `AGENTS.md` (§1),
the s47h READY report, and the owner rulings `OWNER_RULING_file_hash_policy_20261202.txt` (including the
11:16 and 11:20 lines added during this task) and `OWNER_RULING_step23_faults_first_20261201.txt`. Both
rulings are in the main tree, which I only read.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Hash policy, build B1-B6, no rewrite | `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt` (main tree, git-ignored) |
| Owner 11:20: Step 6 also refuses a mismatched checkpoint in intersection mode, built in the fix-up after this attack | same file, line dated 2026-12-02 11:20 |
| Owner 10:57 Q3: an output that does not match its recorded hash at acceptance fails the step | same file |
| Step 6 hashes the scored file and sidecar on a different read from the one it uses (C4) | `docs/TODO_CONSOLIDATED.md:51` (RECORDED, OPEN); survey C4 (`SURVEY_FILE_HASH_20261202.md:333`) |
| A missing checkpoint gives a `fallback_mean` vote with exit 0 | `docs/CHAPTER_7_AUDIT.md:200-212` (finding B2) |
| Checkpoint fallback by basename | survey item 14, C7 (`SURVEY_FILE_HASH_20261202.md:365`) |
| The frozen digest is the dataset authority | `docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md:42` |
| s47h's own list of what it did not do: C4, intersection, B2 frozen case not compared | READY report, "Same bytes or not" and "What is not done" |

Searches for `BOM`/`utf-8-sig` and for `retire_canonical` found nothing in the governed scope.

### 3. Labels

| Item | Label |
|---|---|
| W1 B5 second read: a file swapped after load decides B5 (R9) | ALREADY RECORDED (`TODO_CONSOLIDATED.md:51`, C4; s47h report) |
| W2 B2 records the frozen digest, not the hash of the bytes the split read (R5) | ALREADY RECORDED by the s47h report only ("not compared"); measured here. NEW as a measurement |
| W3 B5 does not cover a recorded checkpoint that is missing (R2, R2b) | ALREADY RECORDED for the fallback (`CHAPTER_7_AUDIT.md` B2); NEW that B5 skips it while holding the record |
| W4 B5 refusal leaves the previous run's canonical prediction file in place (R3) | NEW |
| W5 Reading bytes instead of text changes exit codes for BOM and UTF-16 input (R4) | NEW |
| W6 Mutants s47h's gates do not kill: MX1 duplicate inputs, MX2 refusal only when sealed, MX3 wrong reverse hash (R8) | NEW |
| W7 The G19 and `s1_defaults` set-aside allows a change that failed before | NEW (the same root as MX1) |
| W8 B5 acts only when Step 5 ran with a binding id | NEW as a written fact (WATCHER passes one) |
| W9 B6 writes absolute paths, against the schema's relative-path convention | NEW (nit) |
| B5 not applied in intersection mode | ALREADY RECORDED (s47h "What is not done"; owner ruling 11:20). A status, not a finding |
| No consumer reads the new fields | ALREADY RECORDED (s47h "What is not done") |
| Changes a ruling | none |

### 4. Not searched

The host (VM101 live state beyond the `stat`, the row count and the `ls` listings quoted below), ser8
archives, the private repository, rigs, Proxmox hosts, and project files outside the repository.
`docs/drafts/` was not searched, apart from the s44h survey and the s47h report.

---

## What I ran (reproducers, `docs/drafts/hash_policy_v1/evidence_s50x/`)

Every script reuses s47h's own fixture (`tests/test_hash_policy_b1_b6.fixture` →
`tests/test_e2e_vote_harness.build_fixture`), so each differs from s47h's gates only in what it
attacks. Work directories are under `logs/s50x/` (git-ignored). The result JSONs and two logs are
copied to `evidence_s50x/results/`, and checksums are in `evidence_s50x/SHA256SUMS`.

| Script | What it does | Result file |
|---|---|---|
| `r1_b5_real_step5_to_step6.py A\|B\|C\|D` | Real Step 5 CLI as WATCHER calls it (`--enable-diagnostics --diagnostics-level full --binding-run-id`, default `--output-dir`, so the checkpoint path is relative), then Step 6 scored and sealed. A lightgbm, B `--compare-models`, C neural_net, D catboost `--device cpu` | `r1_result_{A,B,C,D}.json` |
| `r1c_nn_inprocess.py` | Step 6 on part C's NN, in-process with `GPU_AVAILABLE=False` | `r1c_result.json` |
| `r2_r3_b5_edges.py` | R2 missing checkpoint; R3 stale canonical file; R7 relative path resolving to foreign bytes | `r2_r3_r7_result.json` |
| `r2b_r7base.py` | R2 with `--no-require-schema`; R7 run with the BASE `75dc413` Step 6 | `r2b_r7b_result.json` |
| `r4_bom_text_vs_bytes.py` | Text read compared with bytes read; Step 6 base vs patched on a BOM history | `r4_result.json` |
| `r5_b2_frozen_then_changed.py` | Freeze, rewrite the dataset, then run Step 1 | `r5_result.json` |
| `r6_cost.py` | Hash and parse timing on a 300 MB scored file | `r6_result.json` |
| `r8_surviving_mutants.py` | Three new mutants against s47h's B5 and B6 gates | `r8_result.json` |
| `r9_b5_swap_after_load.py` | The checkpoint swapped between the factory's load and B5's hash | `r9_result.json` |

---

## (2) B5: the one new check. Must refuse a wrong model and must not refuse a correct one

### Correct runs: none refused (R1, measured)

The checkpoint and the hash of the file are the same in every run below, so B5 did not refuse any of
them.

| Run | Family | `checkpoint_path` | `step5_identity.checkpoint_sha256` | Step 6 rc | `w2_input.checkpoint_sha256` |
|---|---|---|---|---|---|
| A | lightgbm | `models/reinforcement/best_model.txt` (relative) | `f2072b3c…` | 0 | `f2072b3c…` |
| B winner | xgboost (compare-models) | `models/reinforcement/best_model.json` | `cb1a0710…` | 0 | `cb1a0710…` |
| B archived lightgbm | lightgbm, `--models-dir compare_models/<run>/lightgbm` | relative | `ea17ca05…` | 0 | `ea17ca05…` |
| B archived xgboost | xgboost, archived dir | relative | `cb1a0710…` | 0 | `cb1a0710…` |
| C | neural_net (`train_single_trial.py`, W3 NN pair) | `models/reinforcement/best_model.pth` | `b450445d…` | 0 (in-process, R1c) | `b450445d…` |
| D | catboost | `models/reinforcement/best_model.cbm` | `5424ad22…` | 0 | `5424ad22…` |

Facts from these runs:
- In part B, the neural_net and catboost children exited 1 for environment reasons that predate the
  patch, so those two families were run separately as C and D.
  - neural_net: `train_single_trial.py` is found by a cwd-relative name.
  - catboost: `--device cuda:0` with the GPUs hidden.
  - Log: `results/r1_B_step5_compare.log`.
- Part C's Step 6 CLI failed in `PredictionGenerator.__init__` with `No CUDA GPUs are available`. That
  happens before B5: `GPU_AVAILABLE` comes from the cupy import (`prediction_generator.py:52`). R1c
  reran it in-process on CPU.
- The archived `catboost` folder of part B holds the xgboost sidecar, because the catboost child failed
  and the archive copies whatever is in `models/reinforcement`
  (`meta_prediction_optimizer_anti_overfit.py:347-350`). This predates the patch and is outside this
  task (UNVERIFIED whether it is recorded).
- B4 wrote `data_context.lottery_data.file_sha256` = sha256 of `dataset.json` (`ccb4b308…`) for all four
  families, including the compare-models winner (checked with a one-line script over the four
  sidecars).

### Relative path resolving to another file (R7, R7b): a wrong load that now stops

R7 setup: the sidecar's `checkpoint_path` is relative (as Step 5 writes it by default,
`meta_prediction_optimizer_anti_overfit.py:1404`), and the cwd holds other bytes at that relative path.

- The factory loads the cwd file (`models/model_factory.py:318-330`).
- The base `75dc413` Step 6 loaded it and sealed with rc 0. Log line:
  `Loaded lightgbm from models/reinforcement/best_model.txt`, sha `f2072b3c…` against a recorded
  `b3658090…`.
- The patched Step 6 refuses it with rc 1.
- `_loaded_checkpoint_sha256` resolves the path by the same rule (`models/inference_bundle.py:156-165`),
  so B5 sees the file that was loaded.

### W1. WEAK. B5 hashes a second read of the checkpoint, after the load (R9)

- **Fact.** The model is loaded in `PredictionGenerator.__init__` (`prediction_generator.py:382`).
  B5 hashes the file after that, on its own read (`:1601`, `_loaded_checkpoint_sha256` `:1108-1117`).
- **Reproducer** (`r9_b5_swap_after_load.py`). The factory is wrapped so that, right after it loads
  foreign bytes `f2072b3c…`, the recorded bytes `b3658090…` are copied over that path. Result: rc 0, one
  sealed record, `w2_input.checkpoint_sha256 = b3658090…`. The vote was made by the foreign model and
  the record names the other file.
- **The reverse case.** A swap that puts foreign bytes in place after a correct load refuses a correct
  run. I did not run this case; it follows from the same lines.
- **A second gap of the same kind.** B5 resolves the path from Step 6's own sidecar parse (`:329`). The
  factory re-reads the sidecar (`models/model_factory.py:299`). A sidecar swapped between those two reads
  is not caught. Found by reading the code; not run.
- **Limit.** Every case needs a writer running at the same time as Step 6. WATCHER runs the steps one
  after another. The s47h report declares this ("B5 checkpoint: no: a separate read"), and C4 is
  recorded at `TODO_CONSOLIDATED.md:51`.
- **Hit-rate relevance.** A pool voted by another model is sealed under this model's identity, so
  graded hit rates would be credited to the wrong model.
- **Measurement that settles it.** Hash the bytes the wrapper loads (the factory and four wrappers). s47h
  declined that as not a few lines.

### W3. WEAK. A recorded checkpoint that is missing is not a B5 stop (R2, R2b)

Setup: the sidecar holds the correct `step5_identity.checkpoint_sha256` and the checkpoint file is gone.
The factory raises `FileNotFoundError`. `__init__` catches it and logs `Model not found`
(`prediction_generator.py:422-423`), so `self.model` is None. B5 then skips, because its condition
requires `generator.model is not None` (`:1609`).

- **Default switches (R2).** rc 1 with a traceback (`ValueError: Feature schema required in sidecar`,
  `:871`), not a named refusal. Nothing is written. Stderr: `results/r2_default_switches_stderr.txt`.
- **`--no-require-schema` (R2b).** rc 0, `No model loaded - using mean fallback` (`:947`). A 20-vote pool
  is sealed with `abstain false` and `w2_input.checkpoint_sha256 null`. B6 lists no `model_checkpoint`
  entry, because entries with no hash are dropped (`:1054`).

`docs/CHAPTER_7_AUDIT.md:200-212` (B2) already records the fallback. What is new is that B5 now holds a
recorded checkpoint hash and still lets a run vote with no model.

Two more facts:
- The audit says the fallback "exits 0". Under the default switches it now exits 1 with a traceback
  instead (R2).
- WATCHER's Step 6 uses neither `--no-require-schema` nor scored mode by default. In
  `agent_manifests/prediction.json:185-190`, `survivor_source` and `seal_pool_ledger` are null; I found
  no use of `no_require_schema` under `agents/` or in `watcher_agent.py`.

Hit-rate relevance: a sealed pool that is not model-based but is not labelled as such.

### W4. WEAK. B5's refusal leaves the earlier canonical prediction file in place (R3)

- **Fact.** A good run is followed by a B5 mismatch in the same folder. Result: rc 1, no ledger
  line, and the earlier `predictions/next_draw_prediction.json` is still in place, byte for byte.
- **Comparison.** The [1b] NN refusal moves that file to `predictions/history/` first
  (`_retire_canonical_prediction`, `prediction_generator.py:1084`, called at `:1635`). Its comment says
  this is because "WATCHER's freshness check goes by file times".
- **Same as before.** B5 returns 1 directly (`:1616`), as the W2 refusals already did (`:1527`, `:1588`).
  This is the existing pattern, not a regression.
- **Measurement.** Does any WATCHER path read the canonical file after a Step 6 rc 1? I did not check
  this (UNVERIFIED).

### W8. WEAK (fact). B5 acts only when Step 5 ran with a binding id

`step5_identity` is written only when Step 5 has a W3 request:
- tree families: `meta_prediction_optimizer_anti_overfit.py:1434-1444`, which needs the staged report
  (`:3080-3081`);
- NN: `:2868-2874`, which needs `--enable-diagnostics`.

A direct CLI Step 5 with the default switches writes no `step5_identity`, so B5 records the hash and
checks nothing. WATCHER does pass a binding id:
- `agents/watcher_agent.py:2219-2227` makes one per Step 5 dispatch;
- the manifest sets `enable_diagnostics true` and `diagnostics_level full`
  (`agent_manifests/reinforcement.json:188,197,202`).

So the check is live under WATCHER.

**Status, not a finding:** B5 is not applied in intersection mode, which is WATCHER's default for Step 6
(`prediction_generator.py:139`; manifest `survivor_source null`). The owner ruled at 11:20 to extend it
in the fix-up.

---

## (1) Is each recorded hash the hash of the bytes used?

| Hash | Attack | Result |
|---|---|---|
| B1 histories | Written once from one byte string, hashed from it (`window_optimizer.py:1221-1226`). Searched for any later writer in Step 1: none in production code (`/bin/grep -rn "(train\|holdout)_history\.json"` over non-test `.py`) | Same bytes. One change in when they are written: before the config and before the TRSE block (declared) |
| B2 dataset, frozen | **W2**, below | Not the bytes read when the file changed after the freeze |
| B2 dataset, unfrozen | Hash of `_lottery_raw`, the bytes the split parsed (`:1208-1209`, `:1238`) | Same bytes |
| B3 context | One read (`:1280-1282`), hashed at `:1305` | Same bytes. `_trse_carry` re-reads the context only to carry entries (`:1310`) |
| B4 `--lottery-data` | One read, parse and hash (`meta_prediction_optimizer_anti_overfit.py:3585-3589`, `:3628-3631`) | Same bytes. Correct in all four families and the compare winner (R1) |
| B5 checkpoint | **W1** (R9) | A second read |
| B6 forward/reverse/history | One read each (`_read_json_hashed`, `prediction_generator.py:1101-1105`) | Same bytes |
| B6 scored file | A separate read (`:1532`), a third hash of the same file (W2 binding `:1160`; seal `:1316`) | Declared (C4). Nothing compares the three |
| B6 sidecar | Step 6's `__init__` read (`:326-329`); W2 (`:1231`) and the factory (`model_factory.py:299`) read it again | Declared (C4) |

### W2. WEAK. B2 records the frozen digest, not the hash of the bytes the split read (R5)

- **Fact** (`r5_b2_frozen_then_changed.py`). Freeze the dataset (`4edcc13d…`), change its last draw on
  disk, then run Step 1. Recorded: `hash = sha256:4edcc13d…`, `hash_source run_freeze`. The file the
  split read hashes to `506dea1f…`, and `holdout_history.json` ends in the changed draw (980; the
  original was 979). The recorded hash is not the hash of the bytes Step 1 used.
- **Scope.**
  - Production Step 1 always freezes (`window_optimizer.py:2124`), so this branch is the one every real
    run takes.
  - The frozen digest is the project's dataset authority
    (`X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md:42`), and version files are immutable by contract. In the
    normal case the two hashes agree.
  - s47h declared that "the two are not compared".
- **Cheapest close.** `_lottery_raw` is already in memory at `:1209`. Either record its sha256 as well
  (no decision changes), or compare it with the frozen digest and fail. Failing is a decision; owner
  ruling 10:57 Q3 ("Fail") is about outputs, so the owner would choose.
- **Hit-rate relevance.** A Step 1 record whose dataset hash names draws other than the ones the
  holdout split came from.

---

## (3) Changes to existing keys, values, exit codes and output files with the default switches

**Step 1** (`window_optimizer.py`):
- Added keys:
  - `agent_metadata.inputs[0].hash` and `.hash_source`;
  - `agent_metadata.output_hashes`;
  - `context_file_sha256` in each new TRSE history entry.
- `inputs[0].file` and `.required` are unchanged.
- The order of writes changed (declared): the histories are now written before the config and the TRSE
  block. The two split messages now print before `✅ Optimal configuration saved` and before the TRSE
  lines (`:1207-1228` vs `:1261`).
- Bytes of the history files: the same, per s47h's B1 gate (`json.dumps(indent=2)` against `json.dump`).
  I found nothing to contradict it.

**Step 5:** adds `data_context.lottery_data`. `fingerprint_hash` is unchanged: the key is added after
`compute_data_context`, at `:3628`.

**Step 6:**
- `agent_metadata.inputs` gets appended entries; the two legacy entries are unchanged.
- The sealed record's `w2_input` gains `checkpoint_sha256`. This changes the sealed Step 6 route, and the
  report declares it under B5.
- A new exit 1 for a mismatch (declared).

**Certified records:**
- The W3 code (`training_diagnostics.py`, the `[W3]` blocks) is not in the patch. `step5_identity` is
  written exactly as before (R1: it equals the staged and public checkpoint in all four families).
- The Step 1 generation record (miner NPZ, generation digest) is not touched. The patch changes only
  `window_optimizer.py`, `meta_prediction_optimizer_anti_overfit.py` and `prediction_generator.py`
  (`git diff --stat`).

### W5. WEAK. Reading bytes instead of text changes which inputs parse, and so the exit code (R4)

- **Old and new reads.** The old reads were text mode, `json.load(open(p,'r'))`. The new reads are
  `json.loads(open(p,'rb').read())`:
  - Step 1 split, `window_optimizer.py:1208`;
  - Step 5 `--lottery-data`, `:3585`;
  - Step 6 forward/reverse/history and the sidecar, `prediction_generator.py:1101-1105`, `:326`.
- **Part 1.** A UTF-8 file with a BOM fails the old read (`JSONDecodeError: Unexpected UTF-8 BOM`) and
  parses with the new one. A UTF-16 file fails the old read (`UnicodeDecodeError`) and parses with the
  new one.
- **Part 2.** Step 6 intersection with a BOM-prefixed `--lottery-history`, same folder and same
  arguments: base `75dc413` rc 1 (traceback), patched rc 0 and a canonical file written.
- **What this means.** An input that made the step fail now passes, for unusual encodings only. The
  hash recorded is of the BOM-prefixed bytes, so it is still the hash of the file.
- **What would settle it.** Whether any published dataset or survivors file can carry a BOM. If not,
  this is cosmetic. The behaviour is not declared in the report.

### W9. WEAK (nit). B6 paths are absolute

B6 writes `os.path.abspath(...)` (`prediction_generator.py:1053`). The schema's `agent_metadata` says
"All file paths should be RELATIVE" (`schemas/results_schema_v1.json:649`). No reader enforces this
(below). An absolute path ties the record to one host or worktree. The trade-off is the owner's.

---

## (4) The five older suites s47h edited

All edits only set keys aside. For each, I asked whether it was needed and whether it lets a real change
pass that failed before. I read each change; I did not rerun these suites (see "Suites").

| Suite, edit | Needed? | Can a real change now pass that failed before? |
|---|---|---|
| `test_ch14_diag_land_defaults.py:431-433` pop `data_context.lottery_data` | Yes. BASE_REV never writes it, and every whole-sidecar comparison would go red | Only a change to `lottery_data` itself, which B4 gates (single model, lightgbm). A wrong value in a compare-models child is not gated, but R1-B measured it as correct today |
| `test_item4_step2_reach.py:674-676` same pop in `dc_core` | Yes, same reason | Same |
| `test_item4c_history_binding.py:1461-1463` same pop | Yes, same reason | Same |
| `test_grading_link.py:3275-3277` (G61) pop on `new` only | Yes | No. M83 (loses `survivor_source`) targets a key that is not popped (`:477`) |
| `test_grading_link.py:1421-1435`, `:1663` (G19) and `test_grading_code_gates.py:419-433`, `:453` (`s1_defaults`): `drop_hash_policy_inputs` | Yes. Appended inputs break the canonical-file identity | **Yes, narrowly (W7).** Any number of 4-key entries with a known role are dropped, anywhere in the list. Before the patch, any extra `inputs` entry failed G19. Now duplicate or extra hashed entries pass G19 and `s1_defaults`, and the B6 gate keys entries by role (`entries_ok`: `got = {e.get("role"): e …}`), so it misses them too. Demonstrated by MX1 below |

Do the old mutants still die? I did not rerun them. By reading:
- G19's M19 sets top-level `seal` and M20 writes a ledger (`test_grading_link.py:1659-1662`). Neither
  touches `inputs`, so the set-aside cannot hide them.
- s47h ran the mutants for `test_grading_code_gates.py` (all killed), item4c (54/54) and ch14 (9/9,
  2/2). It did not run `test_grading_link.py`'s mutant table (s47h report, "What is not done").

### W6. WEAK. Three mutants survive s47h's gates (R8)

Each was run once, in-process, with s47h's own mutant mechanism (a mutated `.src` copy):

| Mutant | Change | Gate | Result |
|---|---|---|---|
| MX1_dup | `] + _read,` → `] + _read + _read,` (every hashed input listed twice) | B6 | **GREEN** (10 entries where 6 are expected; passes) |
| MX2_sealonly | the B5 refusal also requires `args.seal_pool_ledger is not None` | B5 | **GREEN**: every B5 case seals, so an unsealed scored run with a foreign checkpoint is never tested |
| MX3_reverse | the `survivors_reverse` entry carries the forward file's hash | B6 | **GREEN**: no gate passes `--survivors-reverse` |

Fixes, test only, no product change:
- B6: assert the exact entry count and order.
- B5: add one unsealed scored case.
- B6: add one intersection case with a reverse file.

---

## (5) Readers of the changed records

Searched for readers of `agent_metadata.inputs`, `output_hashes`, `w2_input`, `data_context` and the
TRSE history entries in non-test code.

| Reader | Effect of the new keys |
|---|---|
| `integration/metadata_writer._normalize_inputs` (`:196-225`) | Passes dicts through, adds `required` if missing; no rejection of `hash_source` or `role` |
| WATCHER input checks (`agents/watcher_agent.py:934-995`, `watcher_agent.py:388-443`) | Read the step manifest, not `agent_metadata.inputs`. Not affected |
| `agents/watcher_loop.py:782` and readback `:1636-1641` | Copies `w2_input` whole and compares only `training_input_binding.scored_file_sha256` and `sidecar_sha256`. The new `checkpoint_sha256` is read by no one. Declared by s47h |
| `agents/watcher_loop.py:855-873` `checkpoint_from_step5` | Reads only `data_context.training_input`. Picks "the model" as the first file in `MODEL_FILES` by name (`:819`, `:861-862`). This predates the patch and is unrelated to B5, but it is a selection by name next to B5's selection by sidecar (survey C7) |
| Fingerprint readers (`agents/step_runner/metrics_extractor.py:264`) | Read `fingerprint_hash` only. Unchanged |
| TRSE history (`trse_context_io.py:319`, `:513`) | No key-set validation. `context_file_sha256` is carried as is |
| `diagnostics_analysis_schema.py` `extra="forbid"` | Applies to the Chapter 14 LLM analysis schema only, not to these records |
| Schema validation of `agent_metadata` | None enforced in code. Searched for `additionalProperties` and `extra=forbid` under `schemas/`, `agent_manifests/` and non-test `.py` |

No reader rejects or mishandles the new keys. I did not run the Chapter 13 and e2e graders directly.
s47h's `test_e2e_vote_harness.py` and `test_grading_link.py` gates, which read sealed records end to
end, passed (s47h report).

---

## (6) Cost (R6, one run each, this box)

Synthetic scored file: 50,000 rows at about 6 KB a row, 300 MB.

Why this size:
- The live `survivors_with_scores.json` is 635,553 bytes for 84 rows, about 7.6 KB a row (stat and
  row count, read only).
- The S111 run had 49,882 survivors (`docs/CHAPTER_14_AUDIT.md:336`).

| Measurement | Value |
|---|---|
| `utils.training_input.file_sha256` | 0.94 s (318 MB/s) |
| Old intersection read `json.load(open(p,'r'))` | 6.19 s |
| New `_read_json_hashed` (bytes read, `json.loads`, sha256) | 5.65 s (no added cost; the difference is noise in a single run) |

What each step adds:
- **Step 6 scored:** one extra full hash of the scored file (`prediction_generator.py:1532`), about
  1 s per 300 MB, on top of the existing W2 hash (`:1160`) and one seal hash per k (`:1316`). The W2
  binding already holds this value (`scored_file_sha256`), so B6 could reuse it at no cost.
- **Step 6 checkpoint:** a second read of a file of a few hundred KB (live models are 38-356 KB,
  `ls -la models/reinforcement/`). Negligible.
- **Steps 1 and 5:** no extra read. The dataset (1.4 MB live) and `--lottery-data` are hashed from bytes
  already in memory; in the frozen case no hash is computed. Negligible.

---

## Suites

- **Run:** no full suite. I called s47h's `test_hash_policy_b1_b6.py` gate functions B5 and B6 once per
  new mutant (R8), and its fixture builder in every reproducer.
- **Not run, by rule:** `test_item4_step2_reach.py` imports `scripts_coordinator` (`:979`), and
  `test_item4c_history_binding.py` runs the real coordinator (`REAL_COORD`, `:280`).
- **Not run, untouched by me:** `test_grading_link.py`, `test_grading_code_gates.py`,
  `test_ch14_diag_land_defaults.py` (about 45 min per part), and the full
  `test_hash_policy_b1_b6.py`. s47h's results for these are in its report. My view of their edits is
  from reading (section 4).

## For the fix-up (suggestions; the owner decides)

1. Add the three tests from W6. Make G19 and `s1_defaults` drop only the expected appended entries, in
   the expected count (W7).
2. W2: record `sha256(_lottery_raw)` next to the frozen digest. Whether to fail on a mismatch is the
   owner's call.
3. W3: with `step5_identity` recorded and no model loaded, give a named refusal instead of the traceback
   or the mean-fallback vote. That changes a decision (`CHAPTER_7_AUDIT` B2 is open).
4. W4: retire the canonical file on a B5 refusal, as the NN refusal does.
5. B6 scored: reuse the W2 binding's `scored_file_sha256` rather than hashing a third time.
6. The owner's intersection extension (11:20) needs the same unsealed and sealed test cases as MX2.
