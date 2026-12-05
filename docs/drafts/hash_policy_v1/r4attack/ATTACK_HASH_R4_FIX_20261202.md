# ATTACK: hash-policy R4 fix (s69f) on R3 (s67f) and R2 (s64f) — agent s70x

2026-12-03. Team Alpha attack agent. I did not write the code. No fix patches. These are plumbing
faults. Nothing here measures TFM's hit rate. The yardstick is not invoked.

## Prior record

### 1. Searches run

In this worktree (d6b4235 + the seven patches) and, read only, in the main tree at 71fc169:

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "HASH_R4|_boundary_checkpoint_sha256|SyntaxError.*inference_bundle|surrogate|parent_noexec|fifo_writer|MS5_import|MC1_fifo|MC2_fnf" $SC   # worktree: no hits
/bin/grep -rli -E "HASH_R4|_boundary_checkpoint_sha256|SyntaxError.*inference_bundle|surrogate|parent_noexec|MS5_import|MC1_fifo|MC2_fnf" $SC                # main tree: no hits
sed -n 51p docs/TODO_CONSOLIDATED.md                                                                                                                         # both trees: C4 row
```

No hit on any search term. TODO line 51 (C4, Step 6 re-reads after the check) was read in both trees.

Read in full: s69f `READY_HASH_R4_FIX_20261202.md` and `HASH_R4_FIX_20261202.patch` (sha256
efdd628727128884…, checked); s67f R3 READY and patch (54a2e734bc2beca3…, checked); s64f R2 READY
and patch (288094103b947c2f…, checked); s68x `ATTACK_HASH_R3_FIX_20261202.md` and its repro/out
listing; s66x `ATTACK_HASH_R2_FIX_20261202.md`; the Beta review
`docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md` (main tree, read only);
`logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree, read only);
CLAUDE.md.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Finding 2 / Q10 (truncated checkpoint), Q14 (MQ4 live-writer FIFO), Q15 (keep signal-gate skip), Q17 / Finding 3 (B6 configs) | Beta review, main tree |
| C4: Step 6 re-reads after the check; open | `docs/TODO_CONSOLIDATED.md:51` (both trees) |
| A1-A7 on R2 | s66x report |
| S1-S6 on R3 | s68x report |
| The R4 fix under attack, and its FOR BETA list | s69f READY §1-§8 |
| This attack-and-fix chain; landing if verified | `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` |

### 3. Labels

| Item | Label |
|---|---|
| H1 a non-ImportError failure importing `models.inference_bundle` still tracebacks and keeps the earlier pool; R2 refused it | NEW (residual of s68x S1; R3 and R4 both have it) |
| H2 a non-UTF-8 checkpoint file name passes the boundary and tracebacks in the loader | NEW as a record; pre-existing (same on pre-R2, R2, R3) |
| H3 a killed parent_noexec case leaves a mode-000 folder that makes every later W4 run ERROR | NEW (test hygiene) |
| H4 the fifo_writer case spins forever if the writer thread dies | NEW (test hygiene, by reading) |
| S5 FIFO as a config hangs Step 6 | ALREADY RECORDED (s68x S5, R4 FOR BETA 6); re-measured, unchanged |
| A4 / C4 swap between boundary hash and load | ALREADY RECORDED (TODO :51, R4 FOR BETA 7); re-measured, unchanged |
| Non-path `checkpoint_path` (int) tracebacks | ALREADY RECORDED (s68x S3 table, R4 §2 and FOR BETA 2); re-measured, unchanged |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. No GPU/OpenCL run (CPU only).

---

## 0. Setup

- `git checkout d6b4235` (detached). Patch sha256 prefixes checked and applied with `git apply` in
  order: 22523545, 17da80f2, 3c9dacca, 19528ea4, 28809410, 54a2e734, efdd6287. One whitespace
  warning on the first. All applied.
- `prediction_generator.py`, the three edited test files and `models/inference_bundle.py` are
  `cmp`-equal to s69f's worktree.
- Comparison copies in `out/`: `prediction_generator.R3.src` (R4's PG hunks reverse-applied with
  `patch -R`; `cmp`-equal to s67f's worktree file; sha256 aa80d3ef9db707c6), and s68x's
  `prediction_generator.R2.src` (e1552cb67757fe8b) and `prediction_generator.preR2.src`
  (f909c7405b6b5cb4).
- CPU only (`CUDA_VISIBLE_DEVICES=""`; the suite env adds `S88_FORCE_LGBM_CPU=1`). My reproducers
  each set their own `T.WORK` under `logs/s70x_work/`, so they never share the suite's `live`
  fixture folder. s68x's q1, q2, q7 (which use `live`) ran one after another, after the suite.

| File | sha256 (16) |
|---|---|
| repro/r1_boundary_shapes.py | ebab6e4272b03eee |
| repro/r2_mutant_anchors.py | a865189e4189f2bc |
| repro/r3_w4_fifo_writer_loop.py | 6acfffbe579397d1 |
| repro/r4_locked_leftover.py | 437e73772f4bd157 |
| repro/q1_boundary_residual.py, q2_import_branch.py, q4_b6_config_cases.py, q7_s66x_r4_toctou_swap_verbatim.py (s68x copies, unchanged) | aaa25e934d84c1d8, 863dead9c495f314, a66a86852324a3c1, 2b03a960f80987fd |
| out/r1.out | 2a9a8e9eb7c212f1 |
| out/r2.out | 2b65b37891786c9d |
| out/r3.out | d58ee97b2a18291b |
| out/r4.out | e515db961eac3c49 |
| out/suite_W3_W4_B5_B5POST_B6.out | 65401f959816b7aa |
| out/q1_on_R4.out / q2_on_R4.out / q4_on_R4.out / q7_on_R4.out | cf21a3f96935eee1 / e91234dd944df1d7 / b7f130ef8f73259f / aead86d71bb2e596 |

In s68x's q1/q2/q4 output the label "R3" means "the current file". Here the current file is R4.

Suite run (only to confirm findings): `tests/test_hash_policy_b1_b6.py --only W3,W4,B5,B5POST,B6
--jobs 8`. Not the whole suite. The fields and e2e suites were not run: R4 changed only a reason
string and a mutant label in them (patch lines 387-423).

---

## Findings, ranked

### H1 — A non-ImportError failure while importing models.inference_bundle still tracebacks and leaves the earlier pool. R2 refused it by name (NEW; residual of s68x S1)

Code. The R4 import try catches only `ImportError` (`prediction_generator.py:451-456`). The next
try's handlers are `_CheckpointIdentityRefusal`, `(BundleError, FileNotFoundError)` and `OSError`
(`:460-472`), and they do not wrap the import. `main()` catches only `_CheckpointIdentityRefusal`
and `NNNormalisationError` (`:1786`, `:1791`). So a `SyntaxError`, or any other exception raised
while the module body runs, escapes `__init__`.

R2 wrapped the boundary in `except Exception` (s66x A1). The loader does not import
`models.inference_bundle` (no hit in `models/model_factory.py` or `models/wrappers/lightgbm_wrapper.py`).
So on R2 the model loads, the post-load hash fails, `_ck_sha` is None (`:1756-1758`), and B5 refuses
by name with the "not computed" wording (`:1267-1271`).

Reproducer `repro/r1_boundary_shapes.py`, cases `import_syntax` and `import_runtime`. A child runs
Step 6's `main()` after removing `models.inference_bundle` from `sys.modules` and adding a
meta-path finder whose `exec_module` raises `SyntaxError` ("partial deploy") or `RuntimeError`.
Sidecar identity matches. Earlier canonical file planted. Output `out/r1.out`:

| Code | Mode | rc | Named refusal | Last exception | Earlier pool |
|---|---|---|---|---|---|
| R4 | intersection, scored (both cases) | 1 | none | `SyntaxError: simulated partial deploy…` / `RuntimeError: …` | **left in place** |
| R3 | both | 1 | none | `UnboundLocalError: local variable 'BundleError'…` | left in place |
| R2 | both | 1 | yes, "the model checkpoint loaded (None, sha256 not computed…)" | none | retired |
| pre-R2 | both | 1 | yes, same | none | retired |

So R4 fixes S1 only for the `ImportError` shape (W4 import cases, `tests/test_hash_policy_b1_b6.py:1168-1196`).
A module that is present but fails while loading is still the Finding 2 shape (failed step, no named
refusal, old pool at the canonical path), and R2 did not have it. By reading, the e2e harness has
it too: its constructor catch names only `NNNormalisationError` and `_CheckpointIdentityRefusal`
(`scripts/diagnostics/e2e_vote_harness.py:707-713`). The trigger is contrived (a broken install).
Low, but it is the same class s68x ranked first. Settled by: an import case that raises something
other than ImportError.

### H2 — A non-UTF-8 checkpoint file name passes the boundary, then the loader tracebacks (NEW as a record; pre-existing)

The boundary opens the path through the OS layer (`os.open`, `prediction_generator.py:293`), which
encodes a lone surrogate back to the raw byte (surrogateescape). LightGBM encodes the same `str`
strictly as UTF-8 (`lightgbm/basic.py` `_c_str`: `string.encode("utf-8")`, read this session),
called from `models/wrappers/lightgbm_wrapper.py:430`. So the boundary hashes the right file and
passes it, and the loader cannot open that spelling.

Reproducer `repro/r1_boundary_shapes.py`, case `surrogate_path`: the checkpoint is renamed to
`best_model_\xff.txt`; the sidecar's `checkpoint_path` is the `os.fsdecode` spelling
(`…best_model_\udcff.txt`); the identity is the real sha256. Output `out/r1.out`: R4, R3, R2 and
pre-R2, both modes: rc 1, no named refusal, `UnicodeEncodeError: 'utf-8' codec can't encode
character '\udcff'`, earlier pool left in place. Frames (R4, `logs/s70x_work/r1/live/surrogate_path_R4_intersection/cli_prediction_generator.txt`):
`prediction_generator.py:481` → `models/model_factory.py:373` → `lightgbm_wrapper.py:430` →
`lightgbm/basic.py` `_c_str`.

This is the one place I found where the boundary and the loader read the same `str` differently.
It is not a wrong-bytes case (the identity matches); it is a traceback with the earlier pool left in
place. Same on every version. Contrived. Low.

### H3 — A killed parent_noexec run leaves a mode-000 folder; every later W4 run then ERRORs at fresh() (NEW; test hygiene)

The case does `locked.chmod(0)` and restores it in a `finally` (`tests/test_hash_policy_b1_b6.py:1127-1137`).
A SIGKILL or a timeout kill of the gate process between those lines skips the `finally`. The next
run calls `s6_dir` → `fresh()` on the same name, and `fresh()` does `shutil.rmtree(d)`
(`:415-419`).

Reproducer `repro/r4_locked_leftover.py` builds that leftover under its own WORK and calls the
suite's `fresh()`. Output `out/r4.out`: `PermissionError: [Errno 13] Permission denied: 'locked'`,
both names. In the suite, `run_gates` turns that into `ERROR` (`:1542-1551`), so W4 is red, not
falsely green, until someone restores the mode by hand. The same holds for the per-mutant folders
(`WORK/<mutant>/…`). Low.

### H4 — The fifo_writer case waits without a limit for the writer thread (NEW; by reading, not run)

`while wrote["n"] < len(payload): time.sleep(0.005)` (`tests/test_hash_policy_b1_b6.py:1065`) has no
deadline. If the writer's `os.open` or `os.write` raises (`:1054-1061`), the thread dies and the
gate spins forever. The live gate has no outer timeout; a mutant child has the runner's 3600 s
(`:1556`). With the held read end opened first (`:1051`) I could not make the open fail, so this
is environmental only. Nit.

---

## Checks that found nothing

**(1) The boundary.**
- Path = loader path. `resolve_checkpoint_path` (`models/inference_bundle.py:156-164`) and the
  loader (`models/model_factory.py:320-331`) apply the same rule to the same `models_dir` and cwd,
  and every wrapper loads exactly that path (`lightgbm_wrapper.py:430`, `xgboost_wrapper.py:278`,
  `catboost_wrapper.py:324`, `random_forest_wrapper.py:46`, `neural_net_wrapper.py:402`). Both
  survivor_source modes build the generator at one site (`prediction_generator.py:1750`). H2 is the
  only exception I found.
- `checkpoint_path ""`: `Path("").exists()` is true (it is "."), `os.open("")` raises
  FileNotFoundError, the boundary passes it through, and the loader ends in the W3 named refusal.
  `out/r1.out` `empty_path`: R4, R3, R2, pre-R2, both modes: rc 1, "no model was loaded" refusal,
  earlier pool retired. No hole.
- s68x q1 on R4 (`out/q1_on_R4.out`), both modes: `proc_mem` → named "could not be hashed"
  refusal, no traceback, earlier pool retired; `parent_noexec` → named refusal, retired; `nul_path`
  → W3 refusal, retired; `nonpath_int` → `TypeError` traceback, pool in place (recorded residual,
  unchanged; also `out/r1.out` on all four versions).
- Swap between boundary hash and load (C4, recorded): s66x r4 run unchanged on R4
  (`out/q7_on_R4.out`, intersection): truncated swap rc -11, no refusal, earlier pool in place;
  loadable foreign swap refused with the post-load wording, pool retired. Same as R2/R3.
- R4 widens refusals only from "traceback" to "named refusal". I found no input where R2/R3 voted
  and R4 refuses.

**(2) B6 config entries.** R4 did not touch `from_json`, `_read_json_hashed` or the B6 record
(R3→R4 diff of `prediction_generator.py`: only lines 288-312 and 440-472). s68x q4 run unchanged on
R4: `out/q4_on_R4.out` is **byte-identical** to s68x's R3 output (sha256 b7f130ef8f73259f both).
In every case each recorded config hash equals the sha256 of the file's bytes; one read feeds parse
and hash (`prediction_generator.py:1212-1220`, `:156-169`). Role order and count are the same run to
run (baseline vs baseline_again, both modes). Empty main config → warning, k=10, no config entries;
empty upstream → `step6_config` only; upstream `{}` → both entries, k=20; symlinked upstream →
recorded by its target name; default present → `prediction_generator_config.json` recorded;
default absent → no entries, k=10; `--config sub/…` → recorded as given. Missing, unparseable and a
bad upstream are s66x R7 rows (A6, recorded). The FIFO config cases still time out at 30 s on R4
and pre-R2 (S5, recorded). Suite B6 gate PASS; MB6_missing, MB6_wrong, MX1_dup, MX3_reverse,
MB6_scored, MW9_abs, MW9_spelling, MW9_rel, MB6_config_missing, MB6_upstream_missing all red for
their own reason (`out/suite_W3_W4_B5_B5POST_B6.out`).

**(3) Signal-gate skip and W3.** Untouched. The gate returns at `prediction_generator.py:422`;
R4's hunks start at `:440`. The loader's FileNotFoundError → W3 path (`:521`) and
`_b5_checkpoint_refusal` (`:1249-1272`) are not in the R3→R4 diff. Suite: W3 PASS including
`gate_blocked_with_identity: exit 3`; MW3_skip, MW3_all, MZ2_GATE_REFUSED red for their reasons.

**(4) Re-anchored two-site mutants.** `repro/r2_mutant_anchors.py` (`out/r2.out`): every anchor of
every mutant occurs exactly once in R4 and none is a no-op. A count other than 1 would make the
suite raise and score the mutant GREEN (ERROR is not red, `:1554-1559`, `:1592`), so a stale
anchor cannot pass as a kill. MB5_nocheck, MX2_sealonly, MB5_scoredonly and MZ1_B5_PREFIX anchor on
`_B5_PRE_CMP` (`:473` in PG), which R4 did not change. Each is red for its own reason in my run:
"mismatch scored_sealed: rc 0", "scored_unsealed: rc 0", "intersection_unsealed: rc 0", "near-miss
… rc 0". MT1 is red on "truncated_intersection: rc -11". None passes vacuously.

**(5) W2 removed-file and the live-writer FIFO tests.**
- W2 removed-after-freeze: R4 did not touch it. s66x and s68x read it as deterministic. Not re-run.
- New W4 fifo_writer case: `repro/r3_w4_fifo_writer_loop.py` copies the case body with each check
  recorded. 12 runs per mode, 6 side by side under load average about 25 (with the suite running):
  **24/24 pass** (`out/r3.out`). Under MC1 and MT6 (the suite's own mutant text) it fails for the
  right reason in both modes: traceback `TypeError: object supporting the buffer API required`,
  payload drained (0 of 37 bytes queued). Under MT4 it passes, as expected: with a writer present
  the blocking open returns at once, and the plain fifo case is what kills MT4.

**(6) s68x findings marked FIXED, both modes.**
- S1: fixed for `ImportError` (W4 import cases PASS both modes; s68x q2 on R4, `out/q2_on_R4.out`:
  all four rows rc 1, named refusal, no traceback). Not fixed for other import-time errors: H1.
- S2: fixed. W4 fifo and directory cases check their own wording (`tests/test_hash_policy_b1_b6.py:1001-1004`,
  `:1030-1032`); the fifo_writer case checks wording and read-back. MC1 red.
- S3: fixed (W4 proc_mem and parent_noexec PASS both modes; q1 on R4 above). MS6, MS7 red.
- S4: fixed. W4 vanished cases PASS both modes; MC2 red ("vanished_intersection: … rc 1").
- S6: fixed. MT3/MT5/MT6 reasons match the kills in my run (MT3: "foreign_intersection: rc 1:" with
  no refusal line; MT5: unreadable refused with the verify wording; MT6: directory refused with the
  hash wording). MQ4 reason matches s68x's measured kill (not re-run). The e2e CPU mutant is now
  M27 (`tests/test_e2e_vote_harness.py:1414-1424`); `M26` appears once, at `:837`.

**(7) New W4 cases and mutants.** Suite W4 PASS with all 26 cases, both modes
(`out/suite_W3_W4_B5_B5POST_B6.out`). Each new mutant is red on its own case and reason:
MS5 → `import_none_intersection` traceback; MS6 → `proc_mem_intersection` wording; MS7 →
`parent_noexec_intersection` PermissionError traceback; MC1 → `fifo_intersection` wording; MC2 →
`vanished_intersection` rc 1. All 32 mutants of W3, W4, B5, B5POST, B6 red. Deterministic cases:
import, vanished, proc_mem, parent_noexec (no threads, no timing). Racy: none found (fifo_writer
above). Shared-fixture collision: the suite gives each mutant its own `WORK/<mutant>/fixture`
(`:716`), and `build_fixture` writes only under its root. The collision s69f saw needs two separate
processes on the same `WORK/live`; none of my parallel runs collided, because each used its own WORK.
Test hygiene: H3, H4.

**(8) Anything else R4 changed at the boundary or in W3.** The R3→R4 diff of
`prediction_generator.py` is 30 changed lines: the helper (`:288-312`) and the boundary block
(`:440-472`). Nothing in W3, the signal gate, B5 post-load, B6 or `main()`.

---

## Not done

- No GPU/OpenCL run. No whole-suite run. The fields and e2e suites were not run (R4 changed only a
  reason string and a mutant label there). G6CK not re-run.
- H1 in the e2e harness and H4 are by reading.
- C4 re-measured in intersection mode only (s66x's reproducer has no scored mode).
- Nothing committed, pushed or written outside this worktree. No relay, ssh, GPU, rig or pipeline.
  Work folders: this worktree's git-ignored `logs/` (`s70x_work/`, `s68x_q4/`,
  `test_hash_policy_b1_b6/`).
