# ATTACK: hash-policy R3 fix (s67f) on the R2 fix (s64f) — agent s68x

2026-12-02. Team Alpha attack agent. I did not write the code. No fix patches. These are plumbing
faults. Nothing here measures TFM's hit rate.

## Prior record

### 1. Searches run

In this worktree (d6b4235 + the six patches) and, read only, in the main tree at 71fc169:

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "_boundary_checkpoint_sha256|_CheckpointIdentityRefusal|BundleError|UnboundLocal|HASH_R3|B5POST|G6CK|MQ4" $SC   # worktree, then main tree
/bin/grep -n -i -E "C4|hash.polic" docs/TODO_CONSOLIDATED.md                                                                   # main tree
/bin/grep -n "MQ4" docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md                                         # main tree
```

The hits outside the exchange request were read. They are about other code: `UnboundLocalError` in
the NPZ path (catalog :138) and the Step 3 scorer (`CHAPTER_3_ALIGNMENT_AUDIT.md` F5), and
`Step1PinBundleError` (Run 4 ruling). None is about this subject.

Read in full: the R3 READY and patch (patch sha256 54a2e734bc2beca3…, checked); the R2 READY and patch
(288094103b947c2f…, checked); the s66x attack report; the Beta review
`docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md` (main tree, read only);
`logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree, read only);
CLAUDE.md.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Finding 2 / Q10 (truncated checkpoint), Q13, Q14 (MQ4), Q15 (keep signal-gate skip), Q17 / Finding 3 (B6 configs) | Beta review, main tree |
| C4: Step 6 re-reads after the check; open | `docs/TODO_CONSOLIDATED.md:51` (main tree) |
| A1-A7 on the R2 fix | s66x `ATTACK_HASH_R2_FIX_20261202.md` |
| The fix under attack, and its own FOR BETA notes | s67f `READY_HASH_R3_FIX_20261202.md` §1-§7 |
| This attack-and-fix chain; landing if verified | `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` |
| MQ4 named | `X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md:173,257` (main tree) |

### 3. Labels

| Item | Label |
|---|---|
| S1 the ImportError branch cannot run; R3 tracebacks where R2 refused | NEW (R3 regression) |
| S2 the W4 fifo case passes with FIFOs let through the regular-file test | NEW (test gap) |
| S3 two "cannot read" shapes still traceback (mid-hash EIO; locked parent directory) | mid-hash: ALREADY RECORDED (R3 READY FOR BETA 2). Locked parent: NEW. Both same shape as pre-R2 |
| S4 the FileNotFoundError pass-through has no gate | NEW (test gap, low) |
| S5 a FIFO as `--config` or upstream config hangs Step 6 | NEW as a record; pre-existing (same on pre-R2) |
| S6 wording: MT5/MT6, MQ4, MT3 kill reasons; duplicate M26 label | NEW (nits) |
| A4 swap between boundary hash and load | ALREADY RECORDED (C4, TODO :51); re-measured, unchanged |
| A6 bad upstream drops the config | ALREADY RECORDED (s66x A6, R3 FOR BETA 5) |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. No GPU/OpenCL run (CPU only).

---

## 0. Setup

- `git checkout d6b4235` (detached). Patch sha256 prefixes checked: 22523545, 17da80f2, 3c9dacca,
  19528ea4, 28809410, 54a2e734. All six applied with `git apply` in order (one whitespace warning on
  the first).
- The five R3 files are `cmp`-equal to s67f's worktree.
- Comparison copies in `out/`: `prediction_generator.R2.src` (R3's PG hunk reverse-applied; `cmp`-equal
  to s64f's worktree file; sha256 e1552cb67757fe8b) and `prediction_generator.preR2.src` (s66x's copy;
  f909c7405b6b5cb4).
- CPU only. Reproducers use the suite fixture and env (`tests/test_hash_policy_b1_b6.py:103-104`,
  `S88_FORCE_LGBM_CPU=1`, `CUDA_VISIBLE_DEVICES=""`). Parallel runs used separate work folders.

| File | sha256 (16) |
|---|---|
| repro/q1_boundary_residual.py | aaa25e934d84c1d8 |
| repro/q2_import_branch.py | 863dead9c495f314 |
| repro/q3_w4_mutants.py | 20f6f7b3bd57a07e |
| repro/q4_b6_config_cases.py | a66a86852324a3c1 |
| repro/q5_fifo_writer_flake.py | 1474b38b6debd6e3 |
| repro/q7_s66x_r4_toctou_swap_verbatim.py | 2b03a960f80987fd (s66x r4, unchanged) |
| out/q1.out | 6217806d092ed6fc |
| out/q2.out | 7e46f32c5ced085e |
| out/q3_gate_MC1.out / q3_gate_MC2.out / q3_gate_current.out | 36541b4336a44943 / 9c7799cf909ad1e5 / d31b857f9e54965a |
| out/q3_origin.out / q3_fifo.out | a6e0f38f416bd3b6 / b24d0be375eae10e |
| out/q4.out | b7f130ef8f73259f |
| out/q5.out | f43972bf2b753622 |
| out/q6_suite_W3_B5POST.out | ffd704658e06448b |
| out/q7_r4.out | 991813d12fc53aba |
| out/q8_b9k_suite.out | 9e11be22171d59d3 |
| out/q9_suite_B5_W4.out | 54ac18637f478a0a |

Suite runs (only to confirm findings): `test_hash_policy_b1_b6.py --only W3,B5POST --jobs 4` and
`--only B5,W4 --jobs 8`; `test_hash_fields_b7_b9_b10_b11.py --only B9_SOURCE_KINDS`. Not the whole suites.

---

## Findings, ranked

### S1 — The "unimportable inference_bundle is refused by name" branch cannot run. R3 tracebacks where R2 refused (NEW; R3 regression)

Code. `from models.inference_bundle import BundleError, resolve_checkpoint_path` is inside `__init__`
(`prediction_generator.py:439`). That makes `BundleError` a local name. When the import fails,
Python tests the except clauses in order. It reaches `except (BundleError, FileNotFoundError)`
(`:444`) before `except ImportError` (`:447`). Evaluating that tuple reads the unbound local. So the
ImportError becomes `UnboundLocalError`, and the named refusal at `:448-450` never runs.
`main()` catches only `_CheckpointIdentityRefusal` and `NNNormalisationError` (`:1764`, `:1769`).

Reproducer `repro/q2_import_branch.py`. A child runs Step 6's `main()` with
`sys.modules["models.inference_bundle"]` replaced by an empty module or None, after the module has
loaded. Sidecar identity matches. Earlier canonical file planted. Output `out/q2.out`:

| Code | Mode | rc | Named refusal | Traceback | Earlier pool |
|---|---|---|---|---|---|
| R3 | intersection, scored (both stubs) | 1 | none | yes: `ImportError` / `ModuleNotFoundError`, then `UnboundLocalError: local variable 'BundleError' referenced before assignment` | **left in place** |
| R2 | both | 1 | yes, post-load wording "loaded (None, sha256 not computed…)" | no | retired |
| pre-R2 | both | 1 | yes, same | no | retired |

The READY says the opposite: "an unimportable `models.inference_bundle` is refused by name instead of
the earlier swallow" (§1) and "now refused by name … earlier and with a clearer message" (FOR BETA 2).
No gate covers the branch. The trigger is contrived (a broken or shadowed install). It is still the
Finding 2 shape (failed step, no named refusal, old pool at the canonical path), and R2 did not have it.
The e2e harness builds the generator the same way (`scripts/diagnostics/e2e_vote_harness.py:707-713`),
so it would also traceback there (by reading; not run).

### S2 — The W4 fifo case is satisfied by the digest-mismatch refusal, not the regular-file refusal (NEW; test gap)

The W4 fifo case checks rc 1, no traceback, retirement, and that the refusal line starts with
`STEP 6 REFUSED: the model checkpoint` (`tests/test_hash_policy_b1_b6.py:932`). Both the
"not a regular file" refusal (`prediction_generator.py:299-301`) and the digest mismatch
(`:452-456`) start that way.

Reproducer `repro/q3_w4_mutants.py`, mutant MC1 (not in the suite table): the boundary's regular-file
test also lets FIFOs through (Beta Q14's MQ4 shape, moved to the checkpoint).
- `out/q3_fifo.out`: current code refuses with "is not a regular file". MC1 refuses with
  "… sha256 e3b0c44298fc… is not the one …". e3b0c442 is the sha256 of zero bytes: the FIFO had no
  writer, the non-blocking read hit EOF, and the empty hash mismatched.
- `out/q3_gate_MC1.out`: **the whole W4 gate PASSES under MC1** (all 14 cases).

So the fifo case proves "does not block" (MT4 is red, `out/q9_suite_B5_W4.out`). It does not prove
"refused because it is not a regular file". MT6 is red only through the directory case. A regression
that lets FIFOs through would pass the gate. With a live writer, such a regression would drain the
FIFO at the boundary (UNVERIFIED for the checkpoint; s66x measured the B9 analogue). This is the gap
Beta Q14 closed for B9 with a live-writer case. Settled by: a live-writer fifo case, or an exact
wording check for the non-regular refusal.

### S3 — Two "cannot read" shapes still traceback and keep the earlier pool (mid-hash: ALREADY RECORDED; locked parent: NEW; same as pre-R2)

Reproducer `repro/q1_boundary_residual.py`. The sidecar records the real sha256. Earlier canonical
file planted. R3, R2, pre-R2; both modes. Output `out/q1.out`:

| Case | R3 | R2 | pre-R2 |
|---|---|---|---|
| `proc_mem`: checkpoint is a symlink to `/proc/self/mem` (S_ISREG, read gives EIO) | rc 1, traceback `OSError: [Errno 5]`, no refusal, earlier pool in place (both modes) | rc 1, `LightGBMError` traceback, pool in place | same as R2 |
| `parent_noexec`: checkpoint_path in a directory with mode 000 | rc 1, traceback `PermissionError`, pool in place (both modes) | same | same |
| `nonpath_int`: checkpoint_path is 123 | rc 1, `TypeError` traceback, pool in place | same | same |
| `nul_path`: NUL byte in checkpoint_path | rc 1, W3 named refusal, pool retired | same | same |

Where the R3 tracebacks start (from the run logs):
- `proc_mem`: `_boundary_checkpoint_sha256` read loop, `prediction_generator.py:304`. The helper wraps
  only the open (`:289-296`). The B9 check it says it copies also wraps the read
  (`selfplay_orchestrator.py:1479-1486`, `except (OSError, ValueError): return None`). R3 FOR BETA 2
  discloses the mid-hash case.
- `parent_noexec`: `resolve_checkpoint_path` → `Path(cp).exists()` (`models/inference_bundle.py:160`)
  raises `PermissionError` on Python 3.10. The call sits at `prediction_generator.py:440`, and that
  error is not in the narrowed except list (`:442-450`). FOR BETA 2 does not name this shape.

No regression: every row matches R2 and pre-R2. But A1 is "fixed" only for the two shapes s66x
named (file mode 000, directory). Contrived inputs; low.

### S4 — The FileNotFoundError pass-through has no gate (NEW; test gap, low)

`_boundary_checkpoint_sha256` re-raises `FileNotFoundError` (`prediction_generator.py:291-292`), and
`__init__` swallows it (`:444`). This runs only if the file disappears between resolve and open. A
missing file at resolve time raises `BundleError` instead. Mutant MC2 (pass-through removed, so a
missing file would be refused at the boundary): **the whole W4 gate PASSES** (`out/q3_gate_MC2.out`).
By reading, W3 cannot see it either: its missing case goes through `BundleError`. Low.

### S5 — A FIFO as `--config` or as the upstream config hangs Step 6 (NEW as a record; pre-existing)

Reproducer `repro/q4_b6_config_cases.py`, cases `main_fifo`, `upstream_fifo`. R3 and pre-R2, both
modes: all 8 runs time out at 30 s (`out/q4.out`). `_read_json_hashed` opens blocking
(`prediction_generator.py:1196-1197`). Pre-R2's `json.load(open(path))` blocked the same way. R2/R3
did not cause it. The checkpoint got the non-blocking pattern; the configs did not. Contrived; low.

### S6 — Wording nits (NEW)

1. `MT5_unhashable` and `MT6_noregcheck` reasons say "the loader tracebacks" / "tracebacks in the
   loader" (`tests/test_hash_policy_b1_b6.py:291`, `:293-294`). Measured (`out/q3_origin.out`, and
   the suite run `out/q9_suite_B5_W4.out`): the traceback comes from `_boundary_checkpoint_sha256`
   itself. MT5: `PermissionError` at `prediction_generator.py:290` (the open). MT6:
   `IsADirectoryError` at `:303` (the read). The loader is never reached.
2. `MQ4_FIFO_HASH` reason says "the check hashes the queued bytes"
   (`tests/test_hash_fields_b7_b9_b10_b11.py:1050-1052`). The kill is a crash:
   `TypeError: object supporting the buffer API required` at `h.update(chunk)` when the non-blocking
   read returns None (`out/q8_b9k_suite.out`). Killed only by fifo_writer: confirmed (the earlier cases
   pass under it). The gate is sound; a None-safe variant would return the digest and also be red.
3. `MT3_no_retire` (R2 mutant) is killed by the missing refusal line ("rc 1:" check), not by the
   retirement check its reason names (`out/q9_suite_B5_W4.out`). The mutant removes both.
4. Two mutants carry the label M26 in `tests/test_e2e_vote_harness.py`: `:837` (GPU list
   `gpu_mutants`) and `:1423` (CPU list `mutants`). They never run in the same mode, so no result is
   lost. Only the label is reused.

---

## Checks that found nothing

**(1) Boundary path = loader path.** Same rule (`models/inference_bundle.py:156-164` vs
`models/model_factory.py:320-330`), same `models_dir`, same cwd. Symlinks are followed by both.
Both modes build the generator through the same `__init__` from `main()` (`prediction_generator.py:1728`).
The sidecar is parsed with the same decoding in both (`_read_json_hashed`, `:1190-1198`, locale text
mode, matching the factory's `open`+`json.load`). A NUL in the path gives the W3 refusal in all three
versions (`out/q1.out`).
File replaced between the boundary hash and the load (C4, recorded), re-measured on R3 with s66x's r4
verbatim (`out/q7_r4.out`): truncated swap rc -11, no refusal, earlier pool left in place; loadable
foreign swap refused with the post-load wording, pool retired. Unchanged from R2.

**(2) B6 config entries.** `out/q4.out`, both modes. In every case each recorded config hash equals
the sha256 of the file's bytes (`hash_eq_bytes_now: true`). One read feeds both parse and hash
(`:1196-1198`). Role order is stable run to run (baseline vs baseline_again): `step6_config`,
`upstream_config`, then the survivor entry (`survivors_forward` or `scored_survivors`),
`lottery_history`, `model_sidecar`, `model_checkpoint`.
- empty main config: warning, code defaults (k=10), no config entries. Same as s66x A6 class.
- empty upstream: `step6_config` only, k=20 kept.
- upstream `{}` (supplies nothing): both entries, k=20. It was parsed, so it is recorded. Not a fault.
- upstream symlink: recorded by the target name `real_upstream.json` (W9 rule).
- no `--config`, default file present: `step6_config` = `prediction_generator_config.json`, k=20.
- no `--config`, default absent: no config entries, k=10.
- `--config sub/…`: recorded `sub/prediction_config.json`; the upstream name resolves from cwd, and
  its recorded hash is of that file.

**(3) Signal-gate skip and W3.** The R3 hunk begins after the gate's `return` (`:415`); no line before
it changed (patch hunk `@@ -395,19 +425,29 @@`). Suite W3 PASS, including `gate_blocked_with_identity:
exit 3`; MW3_skip, MW3_all and MZ2_GATE_REFUSED all red (`out/q6_suite_W3_B5POST.out`).

**(4) Re-anchored two-site mutants.** MB5_nocheck, MX2_sealonly, MB5_scoredonly and MZ1_B5_PREFIX
anchor on `_B5_PRE_CMP` (`tests/test_hash_policy_b1_b6.py:111`), which R3 did not change. Each is red
for its own reason in my run (`out/q9_suite_B5_W4.out`: "mismatch scored_sealed: rc 0",
"scored_unsealed: rc 0", "intersection_unsealed: rc 0", "near-miss … rc 0"). MT1 was re-anchored
on the new `_B5_PRE_SHA` (`:113`) and is red (truncated rc -11). None passes vacuously.

**(5) W2 removed-file and B9 fifo_writer.** The W2 removed case is deterministic (the unlink is in the
child, after the freeze, before the run; s66x read). Not re-run. fifo_writer: 100 runs, 8 at a time,
under load average above 20 from the other reproducers: 100 ok, 0 bad (`out/q5.out`). B9_SOURCE_KINDS
gate PASS, 6/6 mutants killed (`out/q8_b9k_suite.out`).

**(6) s66x findings marked FIXED.**
- A1 (unreadable, directory): fixed for those shapes, both modes (`out/q3_gate_current.out`, W4 PASS
  with all four new cases "refused"). Residual shapes: S3.
- A2 (FIFO hang): fixed, both modes. MT4 red ("fifo_intersection: … blocked (45 s)"). Test gap: S2.
- A3 (post-load gate): fixed. B5POST PASS; MB5_postload red: "swapped checkpoint: rc 0"
  (`out/q6_suite_W3_B5POST.out`). The gate checks the post-load wording ("… checkpoint loaded"),
  which only the post-load site prints, so it cannot pass on a boundary refusal. Deterministic
  (in-process swap). B5POST runs intersection only; by reading, scored builds the generator at the
  same line.
- A5 (harness): G6CK not re-run. By reading, the catch is at
  `scripts/diagnostics/e2e_vote_harness.py:711-713` and the gate checks rc 2, `[H6] FAIL-CLOSED`,
  the named text and no traceback (`tests/test_e2e_vote_harness.py:461-520`). M26 is killed through
  part (a) only; part (b) runs the unmutated file. Not racy. The S1 import case escapes the harness too.
- A7 (wording): MT1/MT2 now match the measured kill (rc -11, `out/q9_suite_B5_W4.out`). MQ4 added.
  New nits: S6.

**(7) FOR BETA item 2.** "Observable shape equals pre-R2" is true for a mid-hash OSError and a
non-path `checkpoint_path` (`out/q1.out`). "An unimportable `models.inference_bundle` is now refused
by name" is false (S1).

**(8) New gates.** B5POST: right reason, not racy (above). W4 unreadable/directory: right reason (MT5
and MT6 red only on their own case). W4 fifo: right "does not block" reason, wrong "not a regular
file" reason (S2). G6CK: by reading, right reason. MQ4: killed by a crash on the right case (S6.2).

---

## Not done

- No GPU/OpenCL run. No whole-suite run.
- G6CK and the W2 removed case were not re-run; judged by reading.
- The S1 harness traceback and the S2 live-writer drain at the checkpoint are by reading (UNVERIFIED).
- Nothing committed, pushed or written outside this worktree. No relay, ssh, GPU or pipeline.
  Work folders: this worktree's git-ignored `logs/` (`test_hash_policy_b1_b6/`, `s68x_q3/`,
  `s68x_q4/`, `s68x_q5/`, `s68x_b9k/`).
