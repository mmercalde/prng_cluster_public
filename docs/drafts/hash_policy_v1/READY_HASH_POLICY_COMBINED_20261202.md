# READY: file hashes B1-B7, B9-B11 as one patch, after attack s56y (task s58h)

## Prior record

### 1. Searches run (this worktree, `d6b4235` + the s53f V2 and s54f V3 patches, then this work)

```
P='Step1DatasetHashMismatch|split_read_hash|_step1_dataset_precheck|_sha_if_source_holds_read_bytes|O_NONBLOCK|S_ISREG|_input_path_for_record|retired_after_refusal|hash polic|file_hash_policy|HASH_B1|HASH_B7|survivors_sha256'
/bin/grep -l -i -E "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
     docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md      # 0 hits
/bin/grep -rl -i -E "$P" docs/exchange             # 1 hit: to_beta/X-1B-STEP6-NN_R1_ALPHA_CLOSING_NOTE.md
/bin/grep -n -i -E "hash" docs/TODO_CONSOLIDATED.md
/bin/grep -n -E "\bC4\b|re-read|second read" docs/TODO_CONSOLIDATED.md
/bin/grep -n -i -E "B2|fallback_mean|mean fallback" docs/CHAPTER_7_AUDIT.md
ls ~/distributed_prng_analysis/logs/e2e_session/ | grep -i -E "hash|step23"                    # read only
ls /mnt/scratch/tfm_worktrees/sub/20261202-*/docs/drafts/hash_policy_v1/ATTACK_*               # the attack reports
```

Hits, read at the hit:
- `docs/exchange/to_beta/X-1B-STEP6-NN_R1_ALPHA_CLOSING_NOTE.md:10`: the [1b] refusal moves the canonical file to
  `predictions/history/retired_after_refusal_*`. B5/W3 reuse that function.
- `docs/TODO_CONSOLIDATED.md:51`: C4, Step 6 re-reads the scored file and sidecar after W2 (RECORDED, OPEN).
- `docs/CHAPTER_7_AUDIT.md:200-212`: B2, a missing checkpoint gives a mean-fallback vote (OPEN).
- `TODO_CONSOLIDATED.md` has no line yet for the hash-policy items (the owner's 11:16 "agreed" asks for one per
  open item; that is the lead's, see Landing).

Read in full: `CLAUDE.md`; `AGENTS.md` lines 1-120; s53f `READY_HASH_B1_B6_V2_20261202.md`; s54f
`READY_HASH_B7_B9_B10_B11_V3_20261202.md`; s56y `ATTACK_HASH_FIXUPS_20261202.md` and every script in its
`evidence_s56y/`; the owner rulings `OWNER_RULING_file_hash_policy_20261202.txt` and
`OWNER_RULING_step23_faults_first_20261201.txt` (main tree, read only). The summary and findings sections (not
every line) of the three earlier attacks: s49x `ATTACK_HASH_B7_B9_B10_B11_20261202.md` §1, s50x
`ATTACK_HASH_B1_B6_20261202.md` W1-W9 and "For the fix-up", s52x `ATTACK_HASH_B7_B9_B10_B11_V2_20261202.md` §1.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Hashes are policy; "by hash, never by name, size or date"; no rewrite | `OWNER_RULING_file_hash_policy_20261202.txt` 07:48, 07:55 |
| Build B1-B6 (09:47); B5 in every mode (11:20); Step 1 fails on a dataset change, Step 6 named refusal for a missing recorded model (11:56); output not matching its hash fails (10:57 Q3); the two s48h test exceptions G17/S5, DEF-KEYS (10:59); one TODO line per open item (11:16) | same file |
| Step 2-3 faults first (the ruling named for this work) | `OWNER_RULING_step23_faults_first_20261201.txt` |
| C4 second reads in Step 6 | `docs/TODO_CONSOLIDATED.md:51` |
| Mean-fallback vote | `docs/CHAPTER_7_AUDIT.md:200-212` (B2) |
| F1-F4, G1-G3, P3 | s56y attack §3 |

### 3. Labels

| Item | Label |
|---|---|
| 1. Step 1 dataset check before dispatch (s56y F1, F2) | ALREADY RECORDED as findings (s56y F1/F2). The move is NEW; it applies the owner's 11:56 "yes" at an earlier point. It does not change a ruling |
| 1b. TRSE identity from the same bytes (s56y (e)) | ALREADY RECORDED as a finding (s56y (e)); the change is NEW |
| 2. B9 emit re-reads only a regular file (s56y G1, G2) | ALREADY RECORDED as findings; the fix is NEW |
| 3. B6 paths compared as real paths (s56y F4) | ALREADY RECORDED (nit); the fix is NEW |
| 4. Kills for MZ1-MZ4, MQ1-MQ3 (s56y F3, G3) | ALREADY RECORDED; the tests are NEW |
| 5. G-STEP6-SAME set-aside in `test_selfplay_nn.py` | NEW (found by this combination run; see §3) |
| C4 second read of the checkpoint; `agents/watcher_agent.py`; `agent_manifests/` | not changed, by task |
| Changes a ruling | none |

### 4. Not searched

The host beyond the main-tree reads named here (`git status`, the `optuna_studies/` listing, the ruling files).
ser8 archives. The private repository. Rigs. Project files outside the repository. `docs/drafts/` only for the
documents named above. Only four hash attack reports exist in the `hash_policy_v1` folders (s49x, s50x, s52x,
s56y); the task says five. I found no fifth and list the four.

---

## 0. Scope, deliverables, rules kept

- 2026-12-02, Team Alpha build agent s58h. Worktree `/mnt/scratch/tfm_worktrees/sub/20261202-131235-s58h_hashcombine`,
  HEAD `d6b4235`. Start: s53f V2 patch (sha256 `1b929668…fb209`) then s54f V3 patch (`40944042…af7a`), both
  `git apply` clean.
- Nothing committed or pushed. No pipeline, GPU, rig, relay or coordinator. Nothing written in the main tree:
  `git -C ~/distributed_prng_analysis status --short` empty at the end; `optuna_studies/` listing identical before
  and after (`logs/s58h/optuna_before.txt`, `optuna_after.txt`).
- These are plumbing changes. They say nothing about TFM or hit rate.

Deliverables in `docs/drafts/hash_policy_v1/`:
- `HASH_POLICY_COMBINED_20261202.patch`: against `d6b4235`, 16 files, 3392 lines, sha256
  `3c9dacca69d6602ab88fbf2d468218054943ab76fd66cbfb2c416e92c76eedcf`. **It replaces every earlier hash patch**
  (s47h, s48h, s51f V2, s53f V2, s54f V3). Checked: `git apply` on a clean `git archive d6b4235` export, all 16
  files `cmp`-equal to this worktree (`logs/s58h/chk2`).
- this report;
- `evidence_s58h/`: the two lane runners, both lane summaries, the tail of every suite log, `SHA256SUMS`.

`git diff --numstat d6b4235`: `window_optimizer.py` +109 −26; `prediction_generator.py` +113 −15;
`meta_prediction_optimizer_anti_overfit.py` +17 −3; `selfplay_orchestrator.py` +51 −2;
`adaptive_meta_optimizer.py` +44 −9; `chapter_13_diagnostics.py` +61 −27; `draw_ingestion_daemon.py` +28 −9;
tests: `test_hash_policy_b1_b6.py` (new, 1100 lines), `test_hash_fields_b7_b9_b10_b11.py` (new, 1026),
`test_grading_link.py` +41, `test_grading_code_gates.py` +35 −2, `test_selfplay_nn.py` +25,
`test_1b_step6_nn_refusal.py` +3 −1, `test_ch14_diag_land_defaults.py`, `test_item4_step2_reach.py`,
`test_item4c_history_binding.py` +3 each.

---

## 1. What this task changed (on top of V2 + V3)

### 1.1 Step 1 checks the dataset before the window search is dispatched (s56y F1, F2)

- `_step1_dataset_precheck(lottery_file, output_config)`, `window_optimizer.py:748-779`:
  - looks up the run's frozen digest (`run_frozen_dataset_sha256`, `:758-762`);
  - reads the dataset bytes once (`:763-765`) and hashes them (`:770`);
  - frozen and different: `raise Step1DatasetHashMismatchError` (`:771-777`), text `STEP1_DATASET_HASH_MISMATCH:
    the dataset bytes Step 1 read before dispatching the window search (<path>, sha256 <a>) are not the run's frozen
    dataset (sha256 <b>); … Refused before the window search, its coverage record and chunk link, <output_config>,
    train_history.json and holdout_history.json are written`.
- Called at `:966`, in `run_bayesian_optimization`, after the S145 wall and the route guards and **before**
  `COORDINATOR_AVAILABLE`, the coordinator constructor and `optimize_window` (`:1044` region). So a refusal
  writes no search, no certified coverage and no chunk link (those are inside `optimize_window`,
  `window_optimizer_integration_final.py:4034-4067`), no incremental config, no history file.
- `main()` does not catch it, so the process exits 1 with the class name, as before.
- **Same bytes afterwards.** The split parses those bytes (`_parse_json_bytes(_lottery_raw)`, `:1274`); no
  second read. `split_read_hash` (`:1302`) is the hash taken at `:770`, of the bytes checked and split.
- **TRSE identity.** `_trse_ds_ident_b(_lottery_raw, lottery_file)` (`:1358`), i.e.
  `trse_context_io.dataset_identity_from_bytes` on the same bytes, replaces `dataset_identity(lottery_file)`, which
  read the file again (`trse_context_io.py:79-84`). Same function body, so the same identity for the same bytes.
- **Harness case kept.** Not frozen and the file cannot be opened (several suites fake the coordinator with
  `/nonexistent.json`, e.g. `tests/test_pwc_backup_stage3.py:278`, `tests/test_miner_skip_switch.py:444`): the
  precheck returns `(None, None, None)` (`:766-769`) and the split reads the file where it always did
  (`:1270-1272`). Frozen and unreadable: the `OSError` is raised before dispatch (`:767-768`).
- `_read_json_bytes` now parses through `_parse_json_bytes` (`:732-745`); text-mode parity unchanged (ENC).

**Still not caught, by reading (the file changing after the precheck):**
- Step 1's own code (the split, the record, the TRSE identity) no longer reads the dataset after the check. That
  part is confirmed by gate W2R (§2).
- The **window search itself** reads the dataset again, per trial, and those reads are not compared with the
  frozen digest:
  - RANGE-MINER coordinator residues: `_miner_residues_for_config` → `miner.range_miner_worker.load_residue_window`
    (`window_optimizer_integration_final.py:273-296`, called at `:2129`; the open is `range_miner_worker.py:894`);
  - PWC/ZMQ residues: `_get_residues_for_config` (`window_optimizer_integration_final.py:249-270`, called at
    `:2284`, `:2356`).
  These are many reads deep in the search, not a few lines. Not changed. The anchor-domain and screen reads pass
  the frozen digest as `expected_sha256` (`:3720`, `:3731`), and `_checkpoint_dataset_identity` uses the frozen
  identity when frozen (`:939-940`); those are checked already. The workers read their own provisioned copies,
  verified at run start (`miner/dataset_authority.py:1235` `run_start_dataset_gate`).
- The freeze in `main()` (`window_optimizer.py:2213`) reads the file and writes its run-provenance record before
  this check; that is the freeze itself.
- The `--config-file` route (`run_with_config`, `window_optimizer.py:1368`; split `:1659-1680`) is a separate path
  with its own text-mode split and no hash. Unchanged before and after these patches (not in B1-B3's scope).

### 1.2 B9: the emit check re-reads only a regular file (s56y G1, G2)

- `SelfplayOrchestrator._sha_if_source_holds_read_bytes`, `selfplay_orchestrator.py:1461-1489`: opens `source`
  with `os.O_RDONLY | O_NONBLOCK` (`:1475`), and returns `None` unless `stat.S_ISREG(os.fstat(fd))` (`:1480`);
  only then hashes it in 1 MiB chunks; the descriptor is closed in `finally`. `import stat` at `:106`.
- Effect: a FIFO with no writer, `/dev/zero`, a process-substitution pipe (`/dev/fd/N`), a directory or a socket
  records `null` at once. Never blocks. The decision for a regular file is unchanged (by hash).
- A correct read through process substitution records `null` (G2); the task asked for null for anything that is
  not a regular file. Recording the read sha there would need the path actually read (s54f §6), not done.

### 1.3 B6: real paths (s56y F4)

- `_input_path_for_record`, `prediction_generator.py:1110-1121`: both sides `os.path.realpath` (`:1115-1116`),
  so one file gets one spelling (relative when under the working directory, else its absolute real path).
- A file that is itself a symlink is recorded by its target's real path.

### 1.4 Tests only

`tests/test_hash_policy_b1_b6.py`:
- W2 now runs the real study-body writers (`create_incremental_save_callback`, `finalize_incremental_output`
  on a 1-trial Optuna study, as s56y `p1_w2_leftovers.py`) inside the fake `optimize_window`, and plants an earlier
  run's history files. After the refusal: no `coordinator_constructed.marker`, no `search_dispatched.marker`, no
  `optimal_window_config.json`, earlier histories byte-equal.
- New gate W2R: frozen; the fake search rewrites the dataset while it "runs"; Step 1 completes; histories = split
  of the checked bytes; `hash == split_read_hash == frozen`; TRSE entry `dataset.sha256 == frozen`.
- B5: a near-miss value (63 of 64 hex digits equal) is refused (MZ1); matching runs with an earlier canonical
  file in place retire nothing (MZ3).
- W3: a signal-gate-blocked sidecar carrying `step5_identity` keeps exit 3 and no refusal (MZ2).
- B6: `--models-dir` spelled through a symlink to the run folder is recorded relative (F4).
- ENC: BOM end to end on `--survivors-forward`, `--survivors-reverse` and the sidecar as well as the history;
  `_parse_json_bytes` cut with its helper and its two call sites counted; a static check that each module has
  exactly `75dc413`'s `json.load/json.loads` calls minus the reads replaced plus the helper's one (MZ4: a BOM
  input cannot show a reparse, because the helper raises before it runs; first lane run, §3).
- Mutant anchors moved to the new text (MB2_wrong, MB2_reread, MW2_nofail, MW5_wo); `src_text` takes an ordered
  set of replacements. New mutants: MW2_late, MW2_reread_split, MW2_trse_reread, MW9_spelling, MZ1-MZ4.

`tests/test_hash_fields_b7_b9_b10_b11.py`:
- B9_PATHS: `big_2mib` (sha), `fifo_source` and `dev_zero_source` (outer route, `--survivors` a FIFO or
  `/dev/zero`: null, the run completes).
- New gate B9_SOURCE_KINDS: the real emit check in a child with a 60 s limit (regular, 2 MiB, 12-hex prefix,
  FIFO, `/dev/zero`, directory, int descriptor left open), process substitution after the real
  `_load_survivors_raw`, and end to end `--survivors <(cat survivors.json)` (inner route: rc 0, source `/dev/fd/N`,
  null in the candidate and the policy_history copy).
- `_SP_CMP` anchor updated (MP2, MP3, MV4 and the `_sp_identity` mutants still apply). New mutants MQ1_PREFIX,
  MQ2_FIRST_MIB, MQ3_NO_GUARD, MG1_BLOCKING_OPEN (the V3 body), MG2_NO_REGCHECK.

`tests/test_selfplay_nn.py`: G-STEP6-SAME set-aside (§3).

---

## 2. Every item, B1-B7 and B9-B11 (file:line in this worktree, combined patch applied)

| Item | What it records or checks | Where | Gate (suite) |
|---|---|---|---|
| B1 | `agent_metadata.output_hashes` = sha256 of `train_history.json` and `holdout_history.json` as written | `window_optimizer.py:1285-1290`, `:1319` | B1 (b1_b6) |
| B2 | `inputs[0].hash` (frozen digest, else sha of the bytes read), `hash_source`; with a freeze `split_read_hash`; **W2** refusal before dispatch | precheck `window_optimizer.py:748-779`, call `:966`, split `:1270-1274`, record `:1294-1302` | B2, W2, W2R (b1_b6) |
| B3 | TRSE confirmed-window entry `context_file_sha256`; entry `dataset` from the checked bytes | `window_optimizer.py:1343`, `:1358`, `:1367` | B3, W2R (b1_b6) |
| B4 | Step 5 sidecar `data_context.lottery_data = {file, file_sha256}` | `meta_prediction_optimizer_anti_overfit.py:3347-3356`, `:3596`, `:3639-3640` | B4 (b1_b6) |
| B5 | Step 6 refuses a checkpoint whose sha ≠ `step5_identity.checkpoint_sha256`, every mode; **W3** named refusal when it is missing; signal-gate skip exempt; **W4** retires the earlier canonical file; scored mode records `w2_input.checkpoint_sha256` | `prediction_generator.py:1136-1158`, `:1649-1655`; retire `:1082-1096`, `:1653`; checkpoint hash `:1124-1133` (C4 second read, unchanged) | B5, W3, W4 (b1_b6) |
| B6 | Step 6 `agent_metadata.inputs` appends `{file, hash, required, role}` per file read; scored entry = W2 binding's `scored_file_sha256`; real-path relative/absolute | `prediction_generator.py:1051`, `:1099-1121`, `:327`, `:1573-1587`, `:1630` | B6, ENC (b1_b6) |
| B7 | `meta_optimization_results.json` `input_sha256` (config, window results, history, feedback) | `adaptive_meta_optimizer.py:188`, `:241`, `:339`, `:504`, `:641`, `:1104` | B7, ENC (hash_fields) |
| B9 | selfplay candidate and policy_history `survivors_sha256` = sha of the bytes read, when `survivors_source` is a regular file holding those bytes at emit | `selfplay_orchestrator.py:963`, `:1441-1457`, `:1461-1489`, `:1690` | B9, B9_PATHS, B9_SOURCE_KINDS, ENC (hash_fields); DEF-KEYS (selfplay_nn) |
| B10 | Chapter 13 diagnostics `input_sha256`, eight roles, path and sha | `chapter_13_diagnostics.py:88-127`, `:1121` | B10_ALL8ROLES, ENC (hash_fields); G17 (grading_link); S5 (grading_code_gates) |
| B11 | `new_draw.flag` `history_path`, `history_sha256` of the history written | `draw_ingestion_daemon.py:249-266`, `:278-293`, `:402` | B11 (hash_fields) |

(B8, the Step 2-3 binding under WATCHER, is not in this patch: owner plan 09:47, after the Step 0-6 run.)

---

## 3. Tests (12 suites, each in its own `git clone --shared` at `d6b4235` + this patch, side by side)

Runner `evidence_s58h/run_lanes.sh` (12 lanes, `xargs -P 12`): activates the venv, unsets only `TFM_*` /
`*_RAMDISK_*` (none were set), exports nothing. Every clone's 16 files `cmp`-equal to this worktree (no SETUP
line). Two suites needed a change after run 1; both were changed and run once more in fresh clones
(`run_lanes2.sh`, `xargs -P 2`).

| Suite | Result of record | Mutants | Wall |
|---|---|---|---|
| `test_hash_policy_b1_b6.py --jobs 6` | run 2: **11/11 gates PASS** | **38/38 red** | 359 s |
| `test_hash_fields_b7_b9_b10_b11.py --out` | **7/7 gates PASS** | **39/39 killed** | 195 s |
| `test_grading_link.py` | **62 passed, 0 failed** (G17, G19, G61 PASS) | (its mutants are not in the default run) | 661 s |
| `test_grading_code_gates.py --out` | **13/13 gates PASS** (S1 `s1_defaults`, S5 PASS) | **13/13 killed** | 122 s |
| `test_selfplay_nn.py all --parallel 4` | run 2: **46/46 gates** | **59/59 killed** | 504 s |
| `test_1b_step6_nn_refusal.py` | **8/8 gates** | **9/9 killed** | 169 s |
| `test_e2e_vote_harness.py` | **15/15 gates** | **17/17 killed** | 294 s |
| `test_chapter1_p0_corrections.py` | **12/12** (6 gates + 6 mutants) | — | 86 s |
| `test_step0_trse_repair.py` | **44/44** (HYGIENE: repo and main tree unchanged) | — | 606 s |
| `test_step0_switches_item6c.py` | **16/16** | — | 234 s |
| `test_flag_model_binding.py` (pytest) | **60 passed** | — | 163 s |
| `test_step5_old_vmap_guard.py` (pytest) | **33 passed** | (inside the 33) | 194 s |

**Run 1 failures and what was changed (logs kept: `evidence_s58h/tail_*_run1.txt`, `lanes_run1_summary.txt`):**
1. `test_hash_policy_b1_b6.py`: 11/11 gates, mutants 37/38. **MZ4_FWD_REPARSE survived** the new BOM end-to-end
   cases: the helper raises on the BOM before the mutant's reparse runs, so no BOM input can show it. Added the
   static parse-count check in ENC (§1.4). Run 2: MZ4 red (`prediction_generator.py: 7 json.load/json.loads
   calls, want 6`). No product change.
2. `test_selfplay_nn.py`: 45/46 gates, **G-STEP6-SAME red** (`S6-GOOD … another pool/scores: ['agent_metadata']`),
   and its mutant M-NO-INVERSE-WRAPPER NOT_CREDITABLE. Cause: B6 appends hashed input entries to Step 6's
   `agent_metadata.inputs`; the two runs load different checkpoints, so the hashes differ. s54f ran this suite
   without B1-B6 and s53f did not run it, so the combination first met here. Change
   (`tests/test_selfplay_nn.py`, `gate_step6_same`): for the two runs of the current Step 6, check the four
   appended entries (roles `survivors_forward, lottery_history, model_sidecar, model_checkpoint` in order, keys
   exactly `{file, hash, required, role}`, hash = sha256 of each file), then set them aside before the existing
   comparison. Run 2: 46/46, 59/59. No product change.
3. `test_step5_old_vmap_guard.py`: my runner first called it with `python3`, which ran nothing (rc 0, empty log,
   kept as `lanes/step5_vmap_noop_python3.log`). It is a pytest suite; the run of record is the pytest run above,
   in the same clone.

Development checks before the lanes (not of record): B1, B2, W2, W2R, B3 once; mutants MW2_late,
MW2_reread_split, MW2_trse_reread, MB2_wrong, MB2_reread, MW2_nofail once (MW2_late first errored on a tuple shape
in the mutant table, fixed); B9_SOURCE_KINDS and the three new B9_PATHS cases once.

**Owed to the fresh-copy proof (not run here, by rule):** `test_item4_step2_reach.py` and
`test_item4c_history_binding.py` (start `scripts_coordinator.py`; their one-line `lottery_data` set-asides,
s47h's, are unchanged); `test_ch14_diag_land_defaults.py --part single` and `--part compare` (ch14; s47h's
set-aside unchanged); the walk-forward self-test. Also, because `run_bayesian_optimization` changed and these were
not in my list: `test_pwc_backup_stage3.py`, `test_miner_skip_switch.py`, `test_s172_miner_seed_start.py`,
`test_step1_search_record_stage1.py`, `test_seed_domain_cursor_amendment.py`, `test_window_anchor_brief2.py`,
`test_step1_screen.py`, `test_prove_unchanged_outside.py`, `test_s172_phase6_p05_dataset_authority.py`. They drive
it with a fake coordinator and `/nonexistent.json` (unfrozen): by reading, the precheck returns `(None, None,
None)` for them and nothing else changes before `optimize_window` (UNVERIFIED by a run). Memory note: S172 suites
must run sequentially.

---

## 4. What changes for a default WATCHER run (exit codes and outputs)

| Run | Before (`d6b4235`) | With this patch |
|---|---|---|
| Step 1, frozen dataset (every WATCHER run), normal | exit 0 | exit 0; `inputs[0]` gains `hash`, `hash_source`, `split_read_hash`; `agent_metadata.output_hashes`; TRSE entry `context_file_sha256` |
| Step 1, frozen, the file changed after the freeze | exit 0, recorded run on other bytes | **exit 1, `Step1DatasetHashMismatchError` before the coordinator exists**: no search, no coverage, no chunk link, no config, no history. Run provenance from the freeze already exists |
| Step 1, the file changed during the search | exit 0; split and record from the changed file | exit 0; split, record and TRSE identity from the bytes checked before dispatch. The search's own residue reads are unchecked (§1.1) |
| Step 5 | — | sidecar `data_context.lottery_data` added |
| Step 6 intersection (WATCHER default), `step5_identity` present, foreign checkpoint | exit 0, vote | exit 1, `STEP 6 REFUSED: the model checkpoint loaded …`, nothing written, earlier canonical file moved to `predictions/history/retired_after_refusal_*` |
| Step 6, `step5_identity` present, checkpoint missing | exit 1 traceback (default) / exit 0 mean fallback (`--no-require-schema`) | exit 1, `STEP 6 REFUSED: no model was loaded …`, no traceback, nothing written, earlier file retired |
| Step 6, signal-gate skip | exit 3 | exit 3 (also with `step5_identity`, gate W3) |
| Step 6, no `step5_identity` | — | as `75dc413` (W3 (b)) apart from the appended `inputs` entries |
| Step 6 BOM / UTF-16 input | exit as `75dc413` | unchanged (ENC) |
| Step 6 normal | — | `agent_metadata.inputs` gains one entry per file read, relative real path when under cwd; sealed scored record gains `w2_input.checkpoint_sha256` |
| Chapter 13 diagnostics | — | `input_sha256` (8 roles) added |
| `ml_meta` (`adaptive_meta_optimizer.py`) | — | `input_sha256` added |
| Ingestion flag | — | `history_path`, `history_sha256` added |
| Selfplay (not a WATCHER step; `use_coordinator false`) | — | `survivors_sha256` in candidate and policy history; null for any `survivors_source` that is not a regular file holding the bytes read; never blocks |

No exit code changes for a run whose files do not change and whose model matches its sidecar. That is
measured for Step 6 by G19 and `s1_defaults` (default switches, current run vs `75dc413`, appended entries set
aside), for Step 1 by B1/B2/B3, and for selfplay by DEF-KEYS.

---

## FOR BETA

### Changes to Beta-reviewed tests and records

1. **G17** (`tests/test_grading_link.py`, `test_G17_c13_legacy_unchanged`): checks `input_sha256.lottery_history`
   = sha of the history bytes, then drops `input_sha256` before the legacy comparison (s48h; owner yes 10:59).
2. **S5** (`tests/test_grading_code_gates.py`, `s5_ch13_legacy`): the same check and set-aside; also drops it from
   a baseline that already carries B10 (s48h, owner 10:59).
3. **G19** (`test_grading_link.py`, `test_G19_step6_default_unchanged`) and **`s1_defaults`**
   (`test_grading_code_gates.py`): `drop_hash_policy_inputs(obj, roles)` sets aside the appended Step 6 entries only
   when they are exactly the expected roles, in order and count, each `{file, hash, required, role}` with a
   `sha256:`+64-hex hash; anything else stays and fails the comparison (s53f W7). Roles: G19 `vote` 4, `skip` 3;
   `s1_defaults` 4.
4. **G61** (`test_grading_link.py`, `test_G61_default_sidecar_equals_main`): pops `data_context.lottery_data`
   (B4) from the new sidecar before the comparison. Same one-line set-aside in `test_ch14_diag_land_defaults.py`,
   `test_item4_step2_reach.py`, `test_item4c_history_binding.py` (s47h; not run here, §3).
5. **DEF-KEYS** (`tests/test_selfplay_nn.py`, `gate_default`): checks `survivors_sha256` = sha of `survivors.json`
   in the candidate and every policy_history file, then discards that one key before the `33f21ea` key comparison
   (s48h; owner yes 10:59).
6. **G-STEP6-SAME** (`test_selfplay_nn.py`, `gate_step6_same`), **new in this task**: checks and sets aside the four
   appended Step 6 entries before the pool/score comparison (§3). Question: is a checked set-aside the right form
   here, as in G19, or should the gate compare only `predictions` and scores?
7. **`test_1b_step6_nn_refusal.py` M7 anchor**: starts with `\n` so it matches the [1b] retire call only, not the
   B5 one (s53f).
8. **The sealed Step 6 record**: scored mode adds `w2_input.checkpoint_sha256` (`prediction_generator.py:1649`).
   Settings block and `config_id` inputs unchanged (B5 gate). No reader uses the new field yet (s50x §5).

### Questions carried from the fix-ups

- B5/W3 refusals are exit 1, the same as W2's; [1b] uses its own code 4. Is 1 right for WATCHER's escalation?
  (s53f FOR BETA 1.)
- W3 also retires the earlier canonical file (s53f FOR BETA 2).
- Step 1's check is now before dispatch. Is a refusal before the coordinator exists the right place, given that
  the freeze's provenance record is already written?
- B9 records null for a correct read through process substitution (by the task's rule). Acceptable, or record the
  read sha with the path actually read (s54f §6)?

### Open items from the attack reports (s49x, s50x, s52x, s56y)

| Source | Item | Status |
|---|---|---|
| s50x W1 / C4 | B5 hashes a second read of the checkpoint; the factory re-reads the sidecar; Step 6 re-reads the scored file | OPEN, RECORDED `TODO_CONSOLIDATED.md:51`; not changed by task |
| s50x W3 / audit B2 | Missing checkpoint **without** `step5_identity`: traceback or mean-fallback vote | OPEN, `CHAPTER_7_AUDIT.md:200-212` |
| s50x W8 | B5 checks only when Step 5 ran with a binding id (WATCHER does) | OPEN (fact) |
| s50x §5 | No reader consumes the new fields (`w2_input.checkpoint_sha256`, `output_hashes`, `inputs[*].hash`) | OPEN |
| s49x A3 | Chapter 13 acceptance ignores `survivors_sha256`; the promoted `learned_policy_active.json` does not carry it | OPEN |
| s49x A4 | `synthetic_draw_injector.py` writes `new_draw.flag` without `history_path`/`history_sha256` | OPEN |
| s52x V7 | Loaders keep `raw` while parsing: peak memory + file size | OPEN (low), not changed by task |
| s54f §6 | B9 outer route: the record does not name the path actually read | OPEN |
| s56y F1/F2 | Step 1 refused after the search | CLOSED here (§1.1); the search's own residue reads stay unchecked (§1.1) |
| s56y F3, G3 | Seven surviving mutants | CLOSED here (all red/killed) |
| s56y F4 | Path spelling | CLOSED here |
| s56y G1, G2 | Emit hangs on FIFO/device; null for process substitution | G1 CLOSED; G2: null by rule (question above) |
| s56y (d) | Concurrent Step 6 runs in one cwd: a refusing run can retire another run's fresh file (no lock) | OPEN (by reading; WATCHER is sequential) |
| s56y (e) | `_trse_ds_ident` re-read | CLOSED here |
| s49x A1, A2, A5; s50x W2, W4, W5, W6, W7, W9; s52x V1-V6 | | CLOSED by s51f, s53f, s54f; their gates pass in this run |

---

## Landing list (nothing lands without the owner's yes)

Product (7): `window_optimizer.py`, `prediction_generator.py`, `meta_prediction_optimizer_anti_overfit.py`,
`selfplay_orchestrator.py`, `adaptive_meta_optimizer.py`, `chapter_13_diagnostics.py`, `draw_ingestion_daemon.py`.

Tests (9): `tests/test_hash_policy_b1_b6.py` (new), `tests/test_hash_fields_b7_b9_b10_b11.py` (new),
`tests/test_grading_link.py`, `tests/test_grading_code_gates.py`, `tests/test_selfplay_nn.py`,
`tests/test_1b_step6_nn_refusal.py`, `tests/test_ch14_diag_land_defaults.py`, `tests/test_item4_step2_reach.py`,
`tests/test_item4c_history_binding.py`.

Records (optional): this report, the patch, `evidence_s58h/` (`.txt` and `.sh` only; nothing ignored by `.gitignore`
`*.log`).

Not in the patch, as instructed: `agents/watcher_agent.py`, `agent_manifests/`, the C4 checkpoint read. None of
the files is in the owner-by-hand set (`watcher_agent.py`, `agent_manifests/`, `miner/`, `gate12_launch.sh`).

Owed by the lead: the fresh-copy proof list in §3; one `TODO_CONSOLIDATED.md` line per open item above (owner
11:16); the CLAUDE.md/AGENTS.md policy wording (owner's yes at landing); the CLAUDE.md "attack agent before any
Beta round" for this combined patch (s56y attacked V2 and V3; nothing attacked the changes in §1).
