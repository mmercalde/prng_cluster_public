# ATTACK: hash-policy R2 fix (s64f) — agent s66x

2026-12-02. Team Alpha attack agent. I did not write the code. No fix patches. These are plumbing
faults. Nothing here measures TFM's hit rate.

## Prior record

### 1. Searches run

In this worktree (d6b4235 + the five patches) and, read only, in the main tree at 71fc169
(the X-HASH-POLICY records landed there, not at d6b4235):

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "checkpoint_sha256|step5_identity|_CheckpointIdentityRefusal|retired_after_refusal|upstream_config|fifo_writer|HASH_R2|hash.polic" $SC     # worktree
/bin/grep -rli -E "checkpoint_sha256|step5_identity|_CheckpointIdentityRefusal|retired_after_refusal|fifo_writer|HASH_R2|X-HASH-POLICY" $SC              # main tree
/bin/grep -n -i -E "hash.polic|step5_identity|checkpoint" docs/TODO_CONSOLIDATED.md
/bin/grep -n -i "segfault\|truncated" docs/LEADS.md docs/BACKLOG.md
/bin/grep -n -i -E "unreadable|permission|directory|FIFO|truncat|harness|segfault" docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md   # main tree
```

Read in full: s64f `READY_HASH_R2_FIX_20261202.md` (sha256 abed730c…) and `HASH_R2_FIX_20261202.patch`
(sha256 288094103b947c2f…); the Beta review `docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md`
(main tree, read only); `logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt`
(main tree, read only); `docs/TODO_CONSOLIDATED.md:51` (main tree).

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Finding 2: truncated recorded checkpoint tracebacks and leaves the earlier pool | Beta review :37 (Q10), :66, :84 |
| Finding 3: B6 omits the config files | Beta review :80 (Q17), :86 |
| Q13 removed-after-freeze; Q14 live-writer FIFO, mutant MQ4 | Beta review :72, :74; R1 request (main tree) :172-176, :255-258 |
| Keep the signal-gate skip (Q15) | Beta review :76 |
| C4: Step 6 re-reads after the check; general fix OPEN | `docs/TODO_CONSOLIDATED.md:51` (main tree) |
| This attack ordered; landing authorised if verified | `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` |
| LightGBM truncated model segfaults (OpenCL) | memory note only; no tracked doc found |

### 3. Labels

| Item | Label |
|---|---|
| A1 unreadable or directory checkpoint: traceback, earlier pool kept | NEW (same shape as Finding 2; behaviour unchanged by R2) |
| A2 FIFO at the checkpoint path hangs Step 6 | NEW (pre-existing hang; R2 moves the hang site) |
| A3 the post-load comparison has no gate | NEW (test gap) |
| A4 swap between boundary hash and load: segfault | ALREADY RECORDED (C4, TODO line 51). The rc -11 measurement on R2 code is new |
| A5 e2e_vote_harness: uncaught `_CheckpointIdentityRefusal` | NEW |
| A6 a bad upstream config drops the whole config | NEW as a record; behaviour pre-existing |
| A7 READY and mutant-reason wording | NEW (nits) |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. `docs/drafts/` only for the named documents. GPU/OpenCL paths were not run (CPU only).

---

## 0. Setup

- `git checkout d6b4235` (detached). sha256 prefixes checked: 22523545, 17da80f2, 3c9dacca, 19528ea4,
  28809410. All five applied with `git apply` in order (one whitespace warning on the first).
- The five edited files are `cmp`-equal to s64f's worktree.
- A pre-R2 copy of `prediction_generator.py` was made by reverse-applying the patch's first 158 lines
  (the PG part): `out/prediction_generator.preR2.src` (sha256 f909c7405b6b5cb4…, no R2 symbols).
- CPU only. Each reproducer uses the suite's own fixture and env (`tests/test_hash_policy_b1_b6.py:103`,
  `S88_FORCE_LGBM_CPU=1`). Each runs in its own work folder under `logs/test_hash_policy_b1_b6/<name>/`.
- Reproducers in `repro/`, outputs in `out/` (this folder). sha256 prefixes:

| File | sha256 |
|---|---|
| repro/r1_boundary_unhashable.py | 62ac956a99448881 |
| repro/r3_single_site_mutants.py | 26a7049e96640c8e |
| repro/r4_toctou_swap.py | 2b03a960f80987fd |
| repro/r5_fifo_writer_case.py | e4b4a0ea60194ec6 |
| repro/r6_harness_inprocess.py | 40f9be8921f8608a |
| repro/r7_b6_config_cases.py | 254fee4a2c53fe78 |
| out/r1.out | f5cca4357902ce60 |
| out/r3_MS1…MS4 .out | 48e6db1a…, 77a8b087…, 32a9beb9…, 2c25b9e4… |
| out/r4.out | 5b3ecedeb1582a93 |
| out/r5.out | 66b64c4d3a8070ff |
| out/r6.out | f3c590402386a172 |
| out/r7.out | 07c8a423b4d0b9b1 |

No suite was run whole. Only these reproducers (they call the suites' own gate functions).

---

## Findings, ranked

### A1 — An unreadable or directory checkpoint still tracebacks and leaves the earlier pool (NEW; not fixed by R2)

Code. The boundary check wraps the resolve and the hash in `except Exception` and sets both to None
(`prediction_generator.py:404-410`). With `_pre_ck_sha` None, the comparison at `:411` is skipped and
the loader runs (`:418-419`). The loader's error is re-raised at `:469-471`. `main()` catches only
`_CheckpointIdentityRefusal` and `NNNormalisationError` (`:1724`, `:1729`). So the error escapes with a
traceback and no retirement.

Reproducer: `repro/r1_boundary_unhashable.py`. The sidecar records the real checkpoint sha256, then
the checkpoint is made unreadable (`chmod 000`) or replaced by a directory. An earlier canonical file
is planted. Output `out/r1.out`:

| Case | Mode | Current rc | Named refusal | Traceback | Earlier pool in place | pre-R2 |
|---|---|---|---|---|---|---|
| unreadable | intersection | 1 | none | yes, `LightGBMError: Could not open …` | yes | same |
| unreadable | scored | 1 | none | yes | yes | same |
| directory | intersection | 1 | none | yes, `LightGBMError: Unknown model format …` | yes | same |
| directory | scored | 1 | none | yes | yes | same |

This is the Finding 2 shape (a failed step with no named refusal, and the old file still at the
canonical path). It covers a checkpoint whose bytes cannot be read at all, not only bytes that differ.
R2 neither causes it nor fixes it. Tied to hit rate: a reader of the canonical path sees an earlier
pool as this run's output. Settled by: the same R1 cases as W4 cases.

### A2 — A FIFO at the checkpoint path hangs Step 6 (NEW; pre-existing hang, new site)

Same reproducer, case `fifo`. Current and pre-R2 both run past 45 s and are killed
(`out/r1.out`: `"rc": "TIMEOUT_45s"`, earlier pool in place, 4 of 4 runs). By reading: in current
code the block is the boundary's blocking `open(path, "rb")` (`utils/training_input.py:26`, called at
`prediction_generator.py:407`). Pre-R2 the block was in the loader. The B9 emit check avoids this with
`O_NONBLOCK` and a regular-file test (`selfplay_orchestrator.py:1475-1481`). The boundary does not.
Contrived input; low.

### A3 — The post-load B5 comparison is no longer proved by any gate (NEW; test gap)

The R2 fix re-anchored `MB5_nocheck`, `MX2_sealonly`, `MB5_scoredonly` and `MZ1_B5_PREFIX` as two-site
mutants (`tests/test_hash_policy_b1_b6.py:162-177`, `:221-223`). Each still goes red for its stated
reason (s64f log `A_b1_b6.log`: MB5_nocheck "mismatch scored_sealed: rc 0", MZ1 "near-miss … rc 0").
None passes vacuously.

But no mutant weakens the post-load comparison alone (`prediction_generator.py:1205`). Reproducer
`repro/r3_single_site_mutants.py` runs the suite's B5, W3 and W4 gates under single-site mutants.
Outputs `out/r3_*.out`:

| Mutant | B5 | W3 | W4 |
|---|---|---|---|
| MS1 post-load `if ck_sha != want` → `if False` | PASS (survives) | PASS | PASS |
| MS2 post-load compares a 12-hex prefix | PASS (survives) | PASS | PASS |
| MS3 boundary compares a 12-hex prefix only | PASS (survives; post-load catches the near-miss) | n/a* | n/a* |
| MS4 boundary comparison removed (= suite MT2, control) | PASS | PASS | FAIL (killed: `truncated_intersection: rc -11`) |

*MS3's W3/W4 reds are my mutant's own `None[:12]` TypeError on a missing file, not a gate result.

The post-load site is reachable. A4 below shows it refusing a loadable foreign file swapped in after
the boundary hash. So the READY's "second line" is live code with no gate. A mutant that deletes it
survives all three gates. Settled by: a gate case that reaches the post-load check (for example the
A4 swap, done in-process).

### A4 — Swap between the boundary hash and the load: a truncated file segfaults (ALREADY RECORDED, C4)

C4 is open and recorded (`docs/TODO_CONSOLIDATED.md:51`, main tree; READY §7.6). This only measures
it on the R2 code. Reproducer `repro/r4_toctou_swap.py` wraps `load_model_from_sidecar` in a child so
the checkpoint is overwritten after the boundary hash and before the real loader. Output `out/r4.out`:

| Swap | rc | Named refusal | Earlier pool |
|---|---|---|---|
| truncated half | **-11** (segfault) | none | left in place |
| loadable foreign (one leaf value edited) | 1 | yes, post-load wording "the model checkpoint loaded …" | retired |

The truncated swap kills the process. No Python handler can catch it. This is on the CPU-forced
suite env (`S88_FORCE_LGBM_CPU=1`, `CUDA_VISIBLE_DEVICES=""`), not only on OpenCL. The status stays
C4. The measured new fact is the crash mode.

### A5 — e2e_vote_harness now dies on an uncaught `_CheckpointIdentityRefusal` (NEW; low)

`PredictionGenerator.__init__` now raises `_CheckpointIdentityRefusal` for any in-process caller.
The harness catches only `NNNormalisationError` around the constructor
(`scripts/diagnostics/e2e_vote_harness.py:699-703`). Its entry point catches only `HarnessError` and
`NotImplementedError` (`:1446-1450`). The harness does not check `step5_identity` itself (grep: no
hit in the harness). Reproducer `repro/r6_harness_inprocess.py`, `--ranking` default (sidecar), block
250-251. Output `out/r6.out`:

- foreign identity: rc 1, traceback ending `prediction_generator._CheckpointIdentityRefusal: the model
  checkpoint (…) …`, no `[H6] FAIL-CLOSED` line (that path exits 2).
- matching identity: rc 0.

By reading, pre-R2 the harness built the generator and ranked with the foreign checkpoint. Refusing is
arguably right. The fault is the shape: a raw traceback, not the harness's named fail-closed exit.
The READY does not list this behaviour change.

### A6 — A bad upstream config silently drops the whole config (NEW as a record; pre-existing)

`from_json` catches only `FileNotFoundError` and `JSONDecodeError` for the upstream read
(`prediction_generator.py:169`). Any other error escapes `from_json`. Then `main()` prints a stdout
warning and uses code defaults (`:1559-1562`). Reproducer `repro/r7_b6_config_cases.py`, output
`out/r7.out` (fixture config k=20; code default k=10):

| Case | rc | B6 config entries | Votes | pre-R2 rc / votes |
|---|---|---|---|---|
| baseline | 0 | step6_config, upstream_config | 20 | 0 / 20 |
| upstream unparseable | 0 | step6_config only | 20 | 0 / 20 |
| upstream is a directory | 0 | none | **10** | 0 / 10 |
| upstream bad UTF-8 | 0 | none | **10** | 0 / 10 |
| upstream is a JSON list | 0 | none | **10** | 0 / 10 |
| main config unparseable | 0 | none | 10 | 0 / 10 |
| main config missing | 0 | none | 10 | 0 / 10 |

A main config that parsed is thrown away because of its upstream file. The run votes with k=10 and
exits 0. B6 is honest about this (no config entry), but in B6 such a run looks the same as one run
with no config at all (the ll6 runner's `no_config.json`). Behaviour is identical pre-R2, so R2 did
not cause it. Tied to hit rate: k changes the pool, so the run is not the configured run.

### A7 — Wording nits (NEW)

1. READY §4 says `MQ5_DRAIN` is killed by the queued-bytes check, and `MG2_NO_REGCHECK` on the
   fifo_writer case. s64f's own `B_hash_fields.log` shows otherwise. MQ5_DRAIN is killed by the
   `regular` case ("returned null, want 909a…"), because it returns null for every source. MG2 is
   killed by `dev_zero` (timeout). Neither kill needs the new case. See R5 below for what the new case
   does catch.
2. Beta Q14 named mutant MQ4 (hashes FIFOs and sockets). The mutant table has no MQ4
   (`tests/test_hash_fields_b7_b9_b10_b11.py` MUTANTS, MQ1-MQ3, MQ5, MG1, MG2). My MF2 below has
   MQ4's shape and is killed only by the new case.
3. MT1/MT2 reasons say "a truncated recorded checkpoint tracebacks"
   (`tests/test_hash_policy_b1_b6.py:244-248`). The kill is `rc -11` (s64f `A_b1_b6.log`; my MS4).
   READY §1 says the segfault is "on the OpenCL backend". It also happens on the CPU-forced env.

---

## Where I found nothing

**(1) Boundary path = loader path.** `resolve_checkpoint_path` (`models/inference_bundle.py:156-166`)
and the loader (`models/model_factory.py:320-333`) use the same rule: the written path if it exists,
else `models_dir/<name>`, both relative to the same cwd. Both modes construct the generator through
the one `__init__` (`prediction_generator.py:1688`). A symlink to truncated bytes is followed by both:
the current code refuses it by name, exit 1, earlier pool retired, both modes. Pre-R2 it segfaulted
(rc -11) (`out/r1.out`, symlink_trunc rows). The sidecar re-read by the factory (`model_factory.py:299`)
is C4, recorded.

**(2) B6 config entries.** Hashed bytes are the parsed bytes. One read in `_read_json_hashed`
(`prediction_generator.py:1150-1158`) feeds both. In every R7 case each recorded hash equals the
sha256 of the file's bytes (`hash_eq_bytes_now: true`). Role order is stable: config entries, then
the existing list (`:1710`). In scored mode the scored entry is inserted into `_hash_inputs`, not ahead
of the config. A `--config` symlink is recorded by its real target name (`real_cfg.json`), per the W9
rule (`:1161-1172`). An upstream that names the main config gives two entries for one file, same hash,
two roles: harmless. `_peek_config_survivor_source` (`:1451-1462`) is a separate text read of
`--config`. It only picks an early argparse error, and the effective source is re-checked from the
parsed config (`:1580-1586`). Nothing recorded comes from it.

**(3) Signal-gate skip and W3.** The gate returns at `prediction_generator.py:385`, before the boundary
(`:391-416`). A missing checkpoint raises inside the boundary's `try` and is swallowed. The loader's
`FileNotFoundError` then leads to the W3 refusal (`:459-460`, `:1200-1201`). The suite's W3 gate,
including the gate-blocked-with-identity exit-3 case, passed in my MS1, MS2 and MS4 runs. Those
mutants do not touch the W3 paths (`out/r3_*.out`).

**(4) Re-anchored mutants.** See A3. Each two-site mutant still proves its reason. None passes
vacuously. The gap is the missing single-site post-load mutant.

**(5a) W2 removed-after-freeze.** Deterministic (the unlink is in the child, after the freeze,
`tests/test_hash_policy_b1_b6.py:310-313`). It is anchored by the absence of the coordinator and
dispatch markers. The suite's `MW2_unreadable` goes red on exactly that ("coordinator_constructed.marker:
the search was set up or dispatched", s64f `A_b1_b6.log`). The case does not check which line raised
the `FileNotFoundError`, but the marker checks cover that. No race found.

**(5b) B9 fifo_writer.** Reproducer `repro/r5_fifo_writer_case.py`, output `out/r5.out`:
- 30 back-to-back runs of the child on current code: 30 ok, 0 bad.
- MF1 (a FIFO is drained, then null): **killed** by the new case only ("QUEUED drained (0 of 51 bytes)").
- MF2 (the regular-file test also lets FIFOs through, MQ4's shape): **killed** by the new case
  (rc 1, TypeError in the hashing loop on the non-blocking FIFO).

The holder/read-back ordering is sound. The read end is held open across the writer's close, and the
read-back end opens before the holder closes. So the payload stays buffered whatever order the writer
thread closes in. The case is not flaky in 30 runs and kills what it should. Only the READY's kill
attribution is wrong (A7.1).

---

## Not done

- No GPU/OpenCL run. The OpenCL segfault is from the memory note only.
- The A2 hang site is from reading, not a stack dump.
- No whole-suite run. The suites were run only through the gate functions the reproducers call.
- Nothing committed, pushed or written outside this worktree. No relay, ssh, GPU or pipeline.
