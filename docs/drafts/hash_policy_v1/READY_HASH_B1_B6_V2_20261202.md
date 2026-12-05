# READY v2: file hashes B1-B6, fix-up after attack s50x (task s53f)

## Prior record

### 1. Searches run (this worktree, `d6b4235` + the s47h patch applied)

```
P='split_read_hash|Step1DatasetHashMismatch|retire_canonical|step5_identity.checkpoint_sha256|hash polic|file_hash_policy|HASH_B1|TextIOWrapper|utf-8-sig|fallback_mean|mean fallback'
/bin/grep -l -i -E "$P" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
     docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
#   hits: docs/CHAPTER_7_AUDIT.md, docs/CHAPTER_7_PREDICTION_GENERATOR.md
/bin/grep -rl -i -E "$P" docs/exchange
#   hit: docs/exchange/to_beta/X-1B-STEP6-NN_R1_ALPHA_REVIEW_REQUEST_step6_nn_refusal.md (the [1b] retire)
/bin/grep -n -i -E "hash|C4|re-read" docs/TODO_CONSOLIDATED.md
/bin/grep -n -i -E "fallback_mean|mean fallback|exits 0" docs/CHAPTER_7_AUDIT.md
```

Read in full: `CLAUDE.md`, `AGENTS.md`, the s47h READY report, the s50x attack report and its
`evidence_s50x/` scripts (r2/r3, r5, r8 used as models for the new gates), s51f's READY v2 §0-§1
(the A1 method and its ENC gate, `tests/test_hash_fields_b7_b9_b10_b11.py:320-470` in the s51f
worktree), and the owner rulings `OWNER_RULING_file_hash_policy_20261202.txt` and
`OWNER_RULING_step23_faults_first_20261201.txt` (main tree, read only).

### 2. Documents found that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Hash policy; build B1-B6; no rewrite | `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt` (main tree, git-ignored), 07:48-09:47 |
| B5 also in intersection mode: "YES" | same file, 11:20 |
| Step 1 fails when the dataset bytes differ from the frozen hash: "yes"; Step 6 named refusal when the model file Step 5 recorded is missing: "yes" | same file, 11:56 |
| An output not matching its recorded hash fails the step (Q3, outputs) | same file, 10:57 |
| Missing checkpoint gives a mean-fallback vote (audit B2: "make a missing checkpoint ... a non-zero exit with a named reason, or record a governed decision") | `docs/CHAPTER_7_AUDIT.md:200-212` |
| Step 6 re-reads the scored file and sidecar after W2 (C4) | `docs/TODO_CONSOLIDATED.md:51` (RECORDED, OPEN) |
| [1b] refusal retires the earlier canonical file | `docs/exchange/to_beta/X-1B-STEP6-NN_R1_ALPHA_REVIEW_REQUEST_step6_nn_refusal.md`; code `prediction_generator.py:1082-1096` |
| Text-mode-equivalent bytes parse (A1 method) | s51f READY v2 §1 A1 (draft, not landed) |

### 3. Labels

| Item | Label |
|---|---|
| 1. B5 in every survivor_source mode | ALREADY RECORDED as an owner decision (ruling 11:20); built here |
| 2. W3 named refusal for a missing recorded checkpoint | ALREADY RECORDED (`CHAPTER_7_AUDIT.md` B2; owner 11:56); built here for the case where the sidecar holds `step5_identity`. The fallback with no `step5_identity` is unchanged and stays OPEN under audit B2 |
| 3. W2 Step 1 records and checks the bytes the split read | ALREADY RECORDED (owner 11:56); built here |
| 4. W4 retire on a B5 refusal | NEW in s50x; built here |
| 5. W5 text-mode parity | NEW in s50x; built with the s51f A1 method |
| 6. W6/W7 tests | NEW in s50x; built here |
| 7. B6 scored reuses the W2 hash | NEW (s50x §6 suggestion 5) |
| 8. W9 relative paths | NEW (s50x nit); follows `schemas/results_schema_v1.json:649` |
| C4 second read of the checkpoint | ALREADY RECORDED (`TODO_CONSOLIDATED.md:51`); not changed, as instructed |
| Changes a ruling | none |

### 4. Not searched

The host (VM101 live files), ser8 archives, the private repository, rigs, Proxmox hosts, project files outside
the repository. `docs/drafts/` only for the s44h/s47h/s50x/s51f documents named above.

---

## 0. Scope and deliverables

Date 2026-12-02. Team Alpha build agent s53f. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261202-115658-s53f_hashfix1`, HEAD `d6b4235`. Nothing committed or pushed;
nothing lands without the owner's yes. No pipeline, GPU or rig job; every suite ran on CPU (each suite hides the
GPUs itself; nothing was exported in the lane shell). No suite that starts `scripts_coordinator.py`; no ch14
suite; no Beta or Gemini relay. Nothing was written in the main tree (`git -C ~/distributed_prng_analysis status
--short` empty before and after; the `optuna_studies/` listing is identical before and after,
`logs/s53f/optuna_{before,after}.txt`). This is plumbing; it gives no verdict about TFM.

- `HASH_B1_B6_V2_20261202.patch`: complete, against `d6b4235`, replaces the s47h patch. 10 files, 1473 lines,
  sha256 `1b9296688c2c52face81500bc9f3d13289b5de1df63f90d7ebf18c3a820fb209`. Checked with `git apply --check` and
  `git apply` on a clean `git archive d6b4235` export; all 10 files `cmp`-equal to this worktree.
- this report.

`git diff --numstat d6b4235`: `prediction_generator.py` +112 −15; `window_optimizer.py` +70 −24;
`meta_prediction_optimizer_anti_overfit.py` +17 −3; `tests/test_hash_policy_b1_b6.py` +919 (new);
`tests/test_grading_link.py` +33; `tests/test_grading_code_gates.py` +27 −1; `tests/test_1b_step6_nn_refusal.py`
+3 −1; `tests/test_ch14_diag_land_defaults.py`, `tests/test_item4_step2_reach.py`,
`tests/test_item4c_history_binding.py` +3 each (s47h's, unchanged).

---

## 1. The eight items (file:line in this worktree = the V2 patch applied)

### 1. B5 in every survivor_source mode (owner 11:20)
- The check is now one function, `_b5_checkpoint_refusal(generator, ck_path, ck_sha)`,
  `prediction_generator.py:1135-1158`, called once after the model is loaded and before the vote, with no
  survivor_source or seal condition: `:1649-1655`.
- Scored mode still writes `w2_input.checkpoint_sha256` (`:1647-1648`).
- Refused: exit 1, `STEP 6 REFUSED: the model checkpoint loaded (<path>, sha256 …) is not the one Step 5
  recorded (sidecar step5_identity.checkpoint_sha256 …); the model file and its sidecar are from different
  generations` (`:1153-1157`). Same function, same text, same exit in all modes.
- Gate B5 (`tests/test_hash_policy_b1_b6.py:507`): scored sealed, scored unsealed, intersection unsealed,
  intersection sealed with a foreign `step5_identity`: each exit 1, exactly one refusal line, no canonical file,
  no ledger, and the four lines are identical with the run folder replaced. Matching identity runs in scored
  sealed and intersection unsealed. Mutants MB5_scoredonly (refusal only in scored) and MX2_sealonly: RED.

### 2. W3: recorded checkpoint missing (owner 11:56)
- `_b5_checkpoint_refusal` returns a refusal when the sidecar holds `step5_identity.checkpoint_sha256`, the
  signal gate did not block, and no model was loaded (`:1148-1152`): `STEP 6 REFUSED: no model was loaded, but the
  sidecar records the checkpoint Step 5 wrote (step5_identity.checkpoint_sha256 …, checkpoint_path …); the model
  file is missing, so Step 6 will not vote without it`. Exit 1, nothing written.
- No `step5_identity` → `None` at `:1144-1145`, before anything else: today's behaviour. A signal-gate skip
  (`_signal_gate_blocked`) is not refused (`:1146-1147`); it keeps exit 3.
- Gate W3 (`:551`): scored sealed and intersection, with and without `--no-require-schema`: exit 1, the named line,
  no traceback, no prediction file, no ledger. With no `step5_identity` and the checkpoint missing, run on
  `75dc413`'s `prediction_generator.py` and on the patched one: exit code, canonical file (after checking and
  removing the appended entries, `drop_appended` `:607`) and ledger equal. Observed: default switches exit 1 on both
  (the traceback of audit B2's sequel), `--no-require-schema` exit 0 with the mean fallback on both.
  Mutants MW3_skip, MW3_all: RED.

### 3. W2: Step 1 dataset bytes vs the frozen digest (owner 11:56)
- `_read_json_bytes` (`window_optimizer.py:731-740`) reads the dataset once; `_split_read_sha` = sha256 of those
  bytes (`:1224-1225`). The frozen digest is looked up before anything is written (`:1229-1233`), and compared at `:1234`.
- When frozen and different: `raise Step1DatasetHashMismatchError` (class `:726-728`; raise `:1234-1239`) with
  `STEP1_DATASET_HASH_MISMATCH: the dataset bytes Step 1 read for the train/holdout split (<path>, sha256 <a>) are
  not the run's frozen dataset (sha256 <b>); the file changed after the freeze. Refused before train_history.json,
  holdout_history.json and <output_config> are written`. `main()` does not catch it (`:2178`, read), so the process
  exits 1 with the class name in the traceback, the same pattern as `Step1RouteStartUnsupportedError`.
- Frozen and equal: `inputs[0].split_read_hash = "sha256:<a>"` next to `hash` (= the frozen digest) (`:1265-1266`).
  Unfrozen: no `split_read_hash` key; `hash` and `hash_source split_read` as before (`:1263-1264`).
- Gates: B2 (`:346`) checks the key set in both cases; W2 (`:370`) freezes, changes the last draw, runs: exit 1,
  `Step1DatasetHashMismatchError`, both digests in stderr, and no `optimal_window_config.json`,
  `train_history.json` or `holdout_history.json`. Mutants MW2_nofail, MW2_norecord, MW2_always: RED.
- Limit: the check runs where the split runs, after the window search (s47h placement). The search has already run
  on the coordinator by then. The test fakes the coordinator, so what the sieve itself wrote before the stop is
  UNVERIFIED here.

### 4. W4: retire the earlier canonical file on any B5 refusal
- `_retire_canonical_prediction(logger)` before the refusal returns (`prediction_generator.py:1651-1652`), for the
  foreign and the missing cases alike.
- Gate W4 (`:615`): an earlier `predictions/next_draw_prediction.json` planted; foreign and missing, intersection
  and scored: exit 1, the canonical file gone, exactly one `predictions/history/retired_after_refusal_*` file with
  the earlier bytes. Mutant MW4_noretire: RED.
- `_retire_canonical_prediction` uses the cwd-relative `predictions/` (`:1086`), as the [1b] refusal does; a run
  whose `--output-dir` is elsewhere is not retired by either. Pre-existing, unchanged.

### 5. W5: bytes reads parse exactly as `75dc413`'s text-mode reads
- One helper per module, the s51f A1 method (`json.loads(io.TextIOWrapper(io.BytesIO(raw)).read())`, hash or bytes
  from the same `raw`):
  - `prediction_generator._read_json_hashed` (`:1099-1107`), used at the sidecar (`:327`), forward (`:1574`),
    reverse (`:1581`), history (`:1585`);
  - `window_optimizer._read_json_bytes` (`:731-740`), used at the split (`:1224`) and the TRSE context (`:1307`);
  - `meta_prediction_optimizer_anti_overfit._read_json_bytes` (`:3347-3356`), used at `--lottery-data` (`:3596`).
- Gate ENC (`:792`): checks that `75dc413` had the 7 text-mode reads (`ENC_BASE_READS` `:716`), that each current
  module calls its helper at exactly 4/2/1 sites, then runs each helper (cut from the module by AST) and the base
  read `with open(p) as f: json.load(f)` in one child per locale on 14 inputs: 84 cells, class and value equal, and
  the returned hash/bytes are of the raw file. Locales: default (UTF-8) and `LC_ALL=C PYTHONUTF8=0
  PYTHONCOERCECLOCALE=0` (ANSI_X3.4-1968). Plus Step 6 end to end with a BOM-prefixed `--lottery-history`:
  `75dc413` and patched both exit 1, no canonical file (s50x R4 had patched exit 0). Table:
  `logs/s53f/lanes/enc_table.md`.
- Mutants MW5_pg (the s47h `json.loads(raw)`), MW5_wo, MW5_mpo, MW5_pg_utf8 (always UTF-8; 2 cells differ, both in
  the ASCII locale), MW5_site (one site bypasses the helper): RED.

### 6. W6, W7: tests
- B6 (`:659`): `entries_ok` (`:641`) now asserts the appended roles as an ordered list (count and order) and every
  entry's four keys. Cases: intersection with `--survivors-reverse` (a reverse file with other bytes; 7 entries),
  scored (6), models folder outside the working directory. MX1_dup and MX3_reverse: RED.
- B5: the unsealed scored case (item 1). MX2_sealonly: RED.
- `drop_hash_policy_inputs(obj, roles)` in `tests/test_grading_link.py:1431` and
  `tests/test_grading_code_gates.py:429`: sets aside the appended entries only when they are exactly `roles`, in that
  order and count, right after the two legacy entries, each `{file, hash, required, role}` with a `sha256:` + 64 hex
  hash; anything else is left in place and fails the comparison. Applied to the current run only. Roles per case:
  G19 `G19_ROLES` (`test_grading_link.py:1445`; `vote` 4 roles, `skip` 3, no checkpoint is loaded under the signal
  gate); `s1_defaults` 4 roles (`test_grading_code_gates.py:459-460`).
  In-process check of both functions (`logs/s53f/w7_drop_check.txt`): the expected tail is dropped; MX1's duplicate
  tail, an extra entry, a swapped order, a missing entry and a non-sha256 hash are all left in place. G19 itself was
  not run against MX1 (UNVERIFIED by a run; follows from the check above).

### 7. B6 scored reuses the W2 hash
- Scored mode no longer hashes the scored file for B6 (`_hash_inputs = []`, `:1572`); after `_w2_input_identity`,
  the entry takes `args._w2_identity["training_input_binding"]["scored_file_sha256"]` (`:1627-1629`), set in both
  binding kinds (`:1217`, `:1238`). Gate B6 checks the entry equals the sealed record's
  `w2_input.training_input_binding.scored_file_sha256` and the file's sha256. Mutant MB6_scored: RED.
- That value is itself a read separate from `_load_scored_rows` (C4, recorded, unchanged).

### 8. W9: paths relative to the working directory when under it
- `_input_path_for_record` (`:1110-1120`), used at `:1051`: `os.path.relpath` when `commonpath([abspath, cwd]) ==
  cwd`, else the absolute path. The two legacy entries are unchanged.
- Gate B6 outside case: inputs under the run folder are relative (`survivors_with_scores.json`, `dataset.json`,
  `models/best_model.meta.json`, …); the models folder outside it gives absolute paths. Mutants MW9_abs, MW9_rel
  (`../` for an outside file): RED.

### Not changed (as instructed)
The C4 second read of the checkpoint (`_loaded_checkpoint_sha256`, `:1123-1132`), `agents/watcher_agent.py`,
`agent_manifests/`.

---

## 2. Tests (one run each, 8 lanes side by side, each in its own `git clone --shared` at `d6b4235` + the V2 patch)

Lane runner `logs/s53f/run_lane.sh` (activates the venv, exports nothing else). Logs, `.rc` files and the ENC table
in `logs/s53f/lanes/`, checksums in `logs/s53f/SHA256SUMS`.

| Suite | Result | Seconds |
|---|---|---|
| `test_hash_policy_b1_b6.py` (gates + mutants, `--jobs 8`) | 10/10 gates, 30/30 mutants RED | 276 |
| `test_grading_link.py` (gates) | 62 passed, 0 failed (G19, G61 PASS) | 384 |
| `test_grading_code_gates.py --out logs/gcg` | ALL PASS, ALL MUTANTS KILLED (S1 = `s1_defaults` PASS) | 40 |
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 mutants (second run, see below) | 45 |
| `test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants | 154 |
| `test_chapter1_p0_corrections.py` | 12/12 (6 gates + 6 mutants) | 25 |
| `test_step0_trse_repair.py` | 44/44 (HYGIENE: repo and main tree unchanged) | 418 |
| `test_flag_model_binding.py` (pytest) | 60 passed | 63 |

**A suite that needed a change.** `test_1b_step6_nn_refusal.py`, first run: 8/8 gates, mutants 8/9; M7 "NOT
APPLIED: 2 matches for `'        _retire_canonical_prediction(logger)\n'`" (log kept:
`logs/s53f/nn1b_run1_M7_anchor.log`). The W4 call has a 12-space indent, which contains the 8-space anchor. The
anchor now starts with `\n` (`tests/test_1b_step6_nn_refusal.py:478-480`), which matches the [1b] call only; second
run 9/9. No product change for it. A scan of every string constant (≥ 20 chars) in `tests/test_*.py` whose count in
the three product files differs between `d6b4235` and this patch found no other mutation anchor, only file and key
names.

**Owed to the fresh-copy proof (not run here, by rule or not touched by me):** `test_item4_step2_reach.py` and
`test_item4c_history_binding.py` (start `scripts_coordinator.py`; s47h's one-line set-asides there are unchanged),
`test_ch14_diag_land_defaults.py --part single` and `--part compare` (45 min each; s47h's set-aside unchanged; its
`BOUNDARY.negative_control_has_a_sibling_file` needs an old file under `data/`, s47h report), and, for coverage of
Steps 1/5/6 beyond these: `test_step0_switches_item6c.py`, `test_step5_old_vmap_guard.py`, the walk-forward self-test.
s47h's item4c note stands: its default base `12751d0` reds `G0.step5_off_identical` on clean `75dc413` already.

---

## 3. What changes for a default run (exit codes and output)

| Run | Before (`d6b4235` + s47h) | Now |
|---|---|---|
| Step 6 intersection (WATCHER default), `step5_identity` present, foreign checkpoint | exit 0, vote written | exit 1, `STEP 6 REFUSED: the model checkpoint loaded …`, nothing written, an earlier canonical file retired |
| Step 6 any mode, `step5_identity` present, checkpoint missing, default switches | exit 1, traceback (`ValueError: Feature schema required`) | exit 1, `STEP 6 REFUSED: no model was loaded …`, no traceback |
| same, `--no-require-schema` | exit 0, `fallback_mean` pool written (and sealed when asked) | exit 1, named refusal, nothing written |
| Step 6 scored, B5 mismatch, earlier canonical file present | exit 1, earlier file left in place | exit 1, earlier file moved to `predictions/history/` |
| Step 6 BOM or UTF-16 input (s47h made these parse) | exit 0 | exit 1 / the `75dc413` error, as on `75dc413` |
| Step 1 frozen (every production run), dataset changed after the freeze | exit 0, recorded hash ≠ bytes used | exit 1, `Step1DatasetHashMismatchError`, no config or history files |
| Step 1 frozen, normal | `inputs[0]` = file, required, hash, hash_source | + `split_read_hash` (equal to `hash`) |
| Step 6 appended `inputs` entries | absolute paths | relative when under the working directory |
| Step 6 without `step5_identity`; Step 1 unfrozen; signal-gate skip | — | unchanged (W3 gate vs `75dc413`; B2 key set; G19 `skip`) |

---

## FOR BETA

1. **B5 now covers intersection mode,** WATCHER's default Step 6 (`agent_manifests/prediction.json` leaves
   `survivor_source` null, per s50x). Under WATCHER, `step5_identity` is written (binding id passed, s50x W8), so
   this check is live on the default route. Every refusal is exit 1, the same code as the W2 refusals. Is exit 1
   right for WATCHER's retry/escalation logic, or should it be its own code (as [1b] uses `EXIT_NN_NORMALISATION_REFUSED`)?
   I kept 1 because the task asked for "the same exit code … as the scored case".
2. **W3 retires the earlier canonical file too.** The task said "nothing written". No new file is written; an
   earlier file is moved, as item 4 asks for any B5 refusal. Gate W3 runs with no earlier file. Is retiring on the
   missing-model refusal what you want?
3. **W2 check placement:** at the split, after the window search. A dataset that changes mid-run is caught after
   the sieve has spent its time. Moving the check earlier would need a second read before dispatch, which is the
   freeze itself. Not done.
4. **W5 method** is s51f's (TextIOWrapper over the same bytes). The ENC gate compares the helper text cut from the
   module, not the inline site, and separately counts the call sites. A site that parses inline without the helper
   reds on the count (MW5_site). A site that calls the helper but then reparses is not covered.
5. **W7 strictness:** the set-aside now encodes the expected roles per case. A future Step 6 change that appends
   another role will red G19 and `s1_defaults` until those lists are updated. That is intended.
6. **C4 unchanged:** the checkpoint is still hashed on a second read (s50x W1, R9), and the scored entry's hash is
   W2's read, not `_load_scored_rows`'s. Recorded at `TODO_CONSOLIDATED.md:51`.
7. **Retire path:** `_retire_canonical_prediction` uses the cwd-relative `predictions/`, not
   `config.predictions_dir`. Pre-existing in [1b], inherited here.

Not done: the mean fallback with no `step5_identity` (audit B2 stays open); no consumer reads the new fields yet
(s47h); the tracked TODO line per open hash item (owner 11:16) is the lead's.
