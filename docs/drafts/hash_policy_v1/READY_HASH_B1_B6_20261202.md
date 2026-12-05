# READY: file hashes on the Step 0-6 path, survey items B1-B6 (task s47h)

Date: 2026-12-02. Team Alpha build agent s47h. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261202-094824-s47h_hashfields`, clean HEAD `75dc413`.
Nothing is committed or pushed. No pipeline, GPU or rig job was started. Every suite ran CPU only
(`CUDA_VISIBLE_DEVICES=` empty).

Patch: `docs/drafts/hash_policy_v1/HASH_B1_B6_20261202.patch`, against clean `75dc413`, sha256
`b732a0a62931d3b4574dc4b4513f411dedb0421922abaad873658297a19ed4a8`, 933 lines. Checked with
`git apply --check` and `git apply` on a clean `git archive 75dc413` export. All 9 files `cmp`-equal to
this worktree afterwards.

This is plumbing. It gives no verdict about TFM.

---

## Prior record

### 1. Searches run (at `75dc413`, in this worktree)

```
P='output_hashes|context_file_sha256|lottery_data_sha256|checkpoint_sha256|hash polic|file_hash_policy|agent_metadata.inputs|create_input_entry'
/bin/grep -l -i -E "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
     docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
#   hits: docs/CHAPTER_7_AUDIT.md, docs/CHAPTER_7_PREDICTION_GENERATOR.md
/bin/grep -rl -i -E "$P" docs/exchange        # 4 files: X-W3-BINDING R1/R2, X-W2-HOOK R1/R2 requests
/bin/grep -n -i -E "$P|re-read|C4" docs/TODO_CONSOLIDATED.md
/bin/grep -rn "step5_off_identical" docs/ --include=*.md      # for the item4c result below
```

Also read in full: the survey `SURVEY_FILE_HASH_20261202.md` (s44h worktree, my prior-record start),
`CLAUDE.md`, `AGENTS.md`, and the owner rulings `OWNER_RULING_file_hash_policy_20261202.txt` and
`OWNER_RULING_step23_faults_first_20261201.txt` (main tree, read only).

### 2. Documents found that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| File hashes are policy, with no rewrite ("i dont want a complete rewrite of the entire code to implment it"; "yes, if your plan fixes the major issues do it") | `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt` (main tree, git-ignored). No tracked document carries it yet. |
| Items B1-B6, their smallest change and the gates to keep green | survey §3 Group B, rows B1-B6 (`SURVEY_FILE_HASH_20261202.md:310-315`) |
| Step 6 writes `survivors_with_scores.json` into `agent_metadata.inputs` but never opens that file | `docs/CHAPTER_7_AUDIT.md:188-189` |
| Re-read gap: Step 6 re-reads the scored file and sidecar after the W2 check | `docs/TODO_CONSOLIDATED.md:51` (RECORDED, OPEN) |
| W3 checkpoint identity (`step5_identity.checkpoint_sha256`) | `docs/exchange/to_beta/X-W3-BINDING_R2_*` (landed; owner decisions 2026-11-27) |
| Item 4c G0 off-parity proven against base `2eb65de` | `docs/drafts/item4_v1/READY_ITEM4C_FIX4_20261130.md:52` |

### 3. Labels

| Item | Label |
|---|---|
| B1-B6 (fields added) | NEW: survey items, built under the owner ruling of 2026-12-02. Landing needs the owner's yes. |
| B5's refusal (the one new decision) | NEW. The task allowed it ("no change to any decision except the one check in B5"). |
| Step 6 lists a bare survivors name in `inputs` | ALREADY RECORDED (`CHAPTER_7_AUDIT.md:189`). B6 appends the real paths and keeps the legacy entry unchanged. |
| A hash taken on a separate read from the bytes used (sidecar via factory, checkpoint, scored file) | ALREADY RECORDED (survey C4; `TODO_CONSOLIDATED.md:51`). Not fixed here. |
| item4c `G0.step5_off_identical` red against its default base `12751d0` | NEW as a written record, but it is not caused by this patch (see Tests). |
| Changes a ruling | none |

### 4. Not searched

The host (VM101 live files), ser8 archives, the private repository, rigs, Proxmox hosts and project
files outside the repository. `docs/drafts/` was searched only for `step5_off_identical`. The four
`docs/exchange` hits were matched on `checkpoint_sha256` (the W3 identity) and not read in full.

---

## What changed (file:line in the patched tree)

### B1: `window_optimizer.py` (Step 1)
- The train/holdout split moved ahead of the config write: `window_optimizer.py:1204-1228`. The dataset is
  read once as bytes (`:1207-1209`). Each history is serialised once (`json.dumps(indent=2)`, the
  same text `json.dump(indent=2)` wrote), written with `open('wb')`, and hashed from those bytes
  (`:1222-1226`). The test checks the files are byte-identical to the old `json.dump` output.
- `agent_metadata.output_hashes = {"train_history.json": "sha256:…", "holdout_history.json": "sha256:…"}`
  (`:1255-1256`). This uses the `sha256:` form of the schema's declared `hash` field
  (`schemas/results_schema_v1.json:671`).

### B2: `window_optimizer.py`
- The dataset input entry keeps `{"file": lottery_file, "required": True}` unchanged and adds `"hash"`
  and `"hash_source"` (`:1230-1239`, passed in at `:1245`). The hash is the run's frozen digest from
  `miner.dataset_authority.run_frozen_dataset_sha256(lottery_file)` (`miner/dataset_authority.py:659-674`),
  with no re-read, and `hash_source` is then `run_freeze`. With no freeze in the process (a direct
  call or a harness), the hash is of the bytes the split read, and `hash_source` is `split_read`.
- `create_input_entry()` was **not** used: it stores the basename (`integration/metadata_writer.py:330`),
  which would change the existing `file` value, and it re-reads the file to hash it.

### B3: `window_optimizer.py`
- `trse_context.json` is read once as bytes, then parsed and hashed (`:1280-1282`).
  `context_file_sha256` goes into the confirmed-window entry beside `context_dataset_sha256` (`:1305`).
  The context is still only read, never written.

### B4: `meta_prediction_optimizer_anti_overfit.py` (Step 5)
- `--lottery-data` is read once as bytes, then parsed and hashed (`:3585-3589`). The parse is the same
  as before.
- `data_context['lottery_data'] = {"file": <name>, "file_sha256": <sha256>}` (`:3628-3631`) is added
  after the `training_input` line, so after `compute_data_context`. `fingerprint_hash` is unchanged:
  G61 compares it with main's sidecar, and the item4c, item4-reach and ch14 base comparisons also pass.

### B5: `prediction_generator.py` (Step 6)
- `_loaded_checkpoint_sha256` (`:1108-1117`) finds the checkpoint by the factory's own rule
  (`models/inference_bundle.resolve_checkpoint_path`, `models/inference_bundle.py:156-165`, which
  mirrors `models/model_factory.py:321-324`) and hashes it.
- After `PredictionGenerator(...)` loads the model and before the vote (`:1596-1616`): with
  `survivor_source scored`, `w2_input.checkpoint_sha256` is set (`:1606`). When the sidecar holds
  `step5_identity.checkpoint_sha256` and a model was loaded, a different hash is refused with exit 1
  (`:1607-1616`):
  `STEP 6 REFUSED: the model checkpoint loaded (…) is not the one Step 5 recorded (sidecar step5_identity.checkpoint_sha256 …)`.
  Nothing is written: no canonical file and no ledger.
- `settings` is untouched, so `config_id_for(settings)` does not move. The test checks there is no
  checkpoint key in `settings`.

### B6: `prediction_generator.py`
- Sidecar: read once as bytes in `__init__`, then parsed and hashed (`:326-329`).
- Survivors forward, survivors reverse and lottery history: read once and hashed from the parsed bytes
  through `_read_json_hashed` (`:1101-1105`; used at `:1536-1552`).
- The scored file is hashed on a separate read (`:1528-1534`; C4, see below).
- `_save_predictions` appends `{file: <absolute path>, hash: "sha256:…", required: true, role}` for each
  file read: `scored_survivors` or `survivors_forward` (+ `survivors_reverse`), `lottery_history`,
  `model_sidecar`, `model_checkpoint`. They go after the two legacy entries, which are unchanged
  (`:1051-1060`). The list is set in `main()` (`:1617-1620`). An in-process caller (the vote
  harness) adds nothing.

### Lines added per file (`git diff --numstat 75dc413`)

| File | + | − | Note |
|---|---|---|---|
| `window_optimizer.py` | 45 | 24 | 21 of the − lines are the split block, moved, not removed |
| `meta_prediction_optimizer_anti_overfit.py` | 8 | 3 | |
| `prediction_generator.py` | 73 | 15 | the B5 check is 21 lines; `_read_json_hashed` replaces three `open/json.load` blocks |
| `tests/test_hash_policy_b1_b6.py` | 507 | 0 | new |
| `tests/test_grading_link.py` | 22 | 1 | G19 and G61 set-asides |
| `tests/test_grading_code_gates.py` | 18 | 1 | `s1_defaults` set-aside |
| `tests/test_ch14_diag_land_defaults.py`, `tests/test_item4_step2_reach.py`, `tests/test_item4c_history_binding.py` | 3 each | 0 | `lottery_data` set-aside |

Production code: 126 lines added, 42 removed, in 3 files. No new module, registry or framework.

### Identity suites: what was set aside, and why
Adding keys makes every suite that compares the whole output with an older revision go red. Each one
already had the same carve-out for `data_context.training_input` (grading fix 6). I extended it by
name only:
- `data_context.lottery_data` in `test_grading_link.py` G61, `test_ch14_diag_land_defaults.py:_drop_training_input`,
  `test_item4_step2_reach.py:dc_core`, `test_item4c_history_binding.py:dc_core`.
- In `agent_metadata.inputs`, the entries with exactly `{file, hash, required, role}` and a known role
  (`drop_hash_policy_inputs`): `test_grading_link.py` G19 and `test_grading_code_gates.py:s1_defaults`.
  The two legacy entries and everything else are still compared byte for byte.

Every added key is checked for content in `tests/test_hash_policy_b1_b6.py`. **Owner call:** this is the
same pattern as fix 6. If you would rather the identity suites not change at all, B4 and B6 would have
to sit behind a default-off switch, which would leave the default path unhashed.

---

## Tests

### New suite: `tests/test_hash_policy_b1_b6.py` (real code paths, CPU)

| Gate | Real path | Result |
|---|---|---|
| B1 | live `run_bayesian_optimization`, coordinator faked | PASS: both histories' sha256 equal the files; bytes equal the old `json.dump(indent=2)` |
| B2 | same, unfrozen and frozen (`resolve_dataset_path` + `freeze_run_dataset`) | PASS: `split_read` / `run_freeze`; the hash equals the dataset sha and the frozen digest |
| B3 | same, with a `trse_context.json` | PASS: `context_file_sha256` = sha256 of the context |
| B4 | Step 5 CLI, lightgbm, 1 trial | PASS: `lottery_data` = {name, sha256}; `training_input` unchanged |
| B5 | Step 6 CLI, scored, sealed: no `step5_identity` / matching / mismatching | PASS: recorded / ran / refused (exit 1, text, no files) |
| B6 | Step 6 CLI, intersection and scored | PASS: 4 roles each, every hash = the file's sha256, legacy entries unchanged |

| Mutant (one text change, `.src` copy) | Target | Result |
|---|---|---|
| MB1_wrong: history hash of the dataset bytes | B1 | RED |
| MB1_missing: no `output_hashes` | B1 | RED |
| MB2_wrong: dataset hash of the holdout bytes | B2 | RED |
| MB2_reread: frozen digest ignored | B2 | RED (`hash_source split_read != run_freeze`) |
| MB3_wrong: context hash of the dataset file | B3 | RED |
| MB3_missing: no `context_file_sha256` | B3 | RED |
| MB4_wrong: `lottery_data` hash of `--survivors` | B4 | RED |
| MB4_missing: no `lottery_data` | B4 | RED |
| MB5_nocheck: check removed | B5 | RED (mismatching sidecar: rc 0, want 1) |
| MB5_wrong: checkpoint hash of the sidecar | B5 | RED |
| MB6_missing: read files not listed | B6 | RED |
| MB6_wrong: history entry carries the survivors hash | B6 | RED |

6/6 gates, 12/12 mutants red.

### Suites touched or pinning output identity: one run each, 15 lanes, each in its own `git clone --shared` at `75dc413` + the patch, two waves side by side

| Suite | Result | Seconds |
|---|---|---|
| `test_hash_policy_b1_b6.py` (gates + mutants) | 6/6, 12/12 red | 207 |
| `test_grading_link.py` (gates; G19, G59, G61 included) | 62 passed, 0 failed | 349 |
| `test_grading_code_gates.py` | ALL PASS, ALL MUTANTS KILLED | 42 |
| `test_chapter1_p0_corrections.py` (Step 1 metadata) | 12/12 (6 gates + 6 mutants) | 28 |
| `test_step0_trse_repair.py` (Step 1 write-back) | 44/44 | 396 |
| `test_step0_switches_item6c.py` | 16/16 | 152 |
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 mutants | 62 |
| `test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants | 160 |
| `test_item4_step2_reach.py --skip-c1c2` | 78/78 | 237 |
| `test_step5_old_vmap_guard.py` (pytest) | 33 passed | 201 |
| `test_flag_model_binding.py` (pytest) | 60 passed | 71 |
| `test_item4c_history_binding.py` (default base `12751d0`) | **54/55**; red-on-base 35/35; mutants 54/54 | 1448 |
| `test_item4c_history_binding.py --only-gates --baseline-rev 2eb65de` | 55/55 | 450 |
| `test_ch14_diag_land_defaults.py --part single` | **85/86**, mutants 9/9 | 2423 |
| `test_ch14_diag_land_defaults.py --part compare` | **28/29**, mutants 2/2 | 2702 |

The three reds, as facts:
1. **item4c `G0.step5_off_identical` against `12751d0`: not from this patch.** I reproduced its
   comparison: the same Step 5 argv and the suite's own `dc_core`, on 12751d0, clean 75dc413 and the
   patch, with the same survivors file. Clean 75dc413 already differs from 12751d0 in
   `data_context.training_input`, and only there. 12751d0 predates grading fix 6's default-on
   record, and this `dc_core` does not set it aside. With the patch and the new `lottery_data`
   set-aside, the difference is the same single key. Against `2eb65de`, the base the fix-4 proof used
   (`READY_ITEM4C_FIX4_20261130.md:52`), the gate passes 55/55. Sidecars:
   `logs/s47h_lanes/repro_item4c_sidecar_{12751d0,75dc413,patched}.json`. The suite's default base
   may need moving forward, or a `training_input` set-aside. That is outside this task, and I did not
   change it.
2. **ch14 `BOUNDARY.negative_control_has_a_sibling_file`, both parts: environment.** The gate needs an
   existing non-empty file, older than 120 s, under `data/` outside `--out`
   (`tests/test_ch14_diag_land_defaults.py:236-248`). A fresh clone's `data/` holds only `--out`. Every
   content, identity and boundary gate other than that control passed. I did not rerun (about 45 min
   per part). In the lead's fresh-copy proof, put one old file under `data/` first.

Side effects: the listing of `~/distributed_prng_analysis/optuna_studies/` and of `~/miner_staging` is
unchanged before and after. Nothing was written to the main tree.

Evidence (git-ignored, with `SHA256SUMS`): `logs/s47h_lanes/` in this worktree. It holds every lane
log, `.rc` file, the lane runner and the three repro sidecars. Selected sha256: `hash.log`
`5d0d0a3a…`, `grading_link.log` `e82c3d65…`, `item4c.log` `0e8eefe4…`, `item4c_2eb65de.log`
`8b9a5e99…`, `ch14_single.log` `275a93b9…`, `ch14_compare.log` `335d4286…`.

---

## Same bytes or not (survey C4)

| Hash | Same bytes as used? |
|---|---|
| B1 histories | yes: hashed from the bytes written |
| B2 dataset | frozen case: the run's frozen digest; the split re-reads the file, and the two are not compared. Unfrozen case: the bytes the split parsed. |
| B3 context | yes |
| B4 `--lottery-data` | yes |
| B5 checkpoint | **no**: a separate read of the file the factory loads. The factory opens the file itself (`models/model_factory.py:321-324` and the wrappers). Hashing the bytes it loads would mean changing the factory and each wrapper, which is not a few lines. The path is found by the same rule. |
| B6 sidecar | yes for Step 6's own parse (`__init__`). The factory re-reads the sidecar (`models/model_factory.py:299`), and W2 reads it again (`prediction_generator.py:1231`). Both are existing C4 reads. |
| B6 survivors forward/reverse, history | yes |
| B6 scored file | **no**: a separate read. `_load_scored_rows` opens it itself. W2 already hashes it on another read (C4, `TODO_CONSOLIDATED.md:51`). |

## What is not done

- **C4** (hash and use from one read) for the checkpoint, the scored file and the factory's sidecar
  read: recorded and open (`TODO_CONSOLIDATED.md:51`).
- **B5 checks only `survivor_source scored`** (the W2 path, which WATCHER uses per the survey). In
  `intersection` mode the checkpoint hash is recorded in `agent_metadata.inputs` (B6) but not
  compared with `step5_identity`. Extending the refusal there is a further decision change. Owner call.
- **B2 frozen case**: the split's bytes are not compared with the frozen digest. A comparison would be a
  new decision. Not done.
- **No consumer reads the new fields yet.** WATCHER acceptance by hash is survey C1-C3, which is
  governed and needs a design.
- `create_input_entry()` and the schema helper are unused (reason under B2).
- B7-B15 and C1-C8: out of scope.
- The `test_grading_link.py` mutant table was not run (I added no mutant to it). Its gates were run.
- The walk-forward self-test was not run. It drives Step 6 in-process through the vote harness, and
  `test_e2e_vote_harness.py` was run instead.
- `tests/test_hash_policy_b1_b6.py` is intent-to-add (`git add -N`) in this worktree so the patch
  carries it. Nothing is staged otherwise.
- A failure path moved: if the dataset cannot be parsed in the split, Step 1 now fails before writing
  `optimal_window_config.json`. Before, it failed just after. The successful path is unchanged apart
  from the added keys.
