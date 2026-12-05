# READY: hash-policy R4 fix (attack s68x on the R3 fix: S1, S2, S3, S4, S6)

Task s69f, 2026-12-02. Team Alpha build. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261202-231024-s69f_hashr4fix`, HEAD `d6b4235`
detached, the six setup patches applied in order (sha256 prefixes 22523545, 17da80f2, 3c9dacca,
19528ea4, 28809410, 54a2e734 — all checked), then this fix on top. The five R3 files were
`cmp`-equal to s67f's worktree before this fix.

## Prior record

### 1. Searches run

In this worktree (d6b4235 + the six patches + this fix), and read only in the main tree at
71fc169:

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "UnboundLocal|BundleError|_boundary_checkpoint_sha256|HASH_R3|HASH_R4|fifo_writer|import_swallow" $SC   # worktree
/bin/grep -rli -E "UnboundLocal|_boundary_checkpoint_sha256|HASH_R4|hash_r4" $SC                                          # main tree
/bin/grep -n "C4" docs/TODO_CONSOLIDATED.md                                                               # both trees
```

The hits were read. They are about other code: `UnboundLocalError` in the NPZ path
(`docs/PROJECT_FILE_CATALOG.md:138`) and the Step 3 scorer (`CHAPTER_3_ALIGNMENT_AUDIT.md` F5),
`Step1PinBundleError` (Run 4 ruling). None is about this subject. No HASH_R4 record exists.

Read in full: the attack report s68x `ATTACK_HASH_R3_FIX_20261202.md` (sha256 checked) and its
`repro/` and `out/`; the R3 READY and patch (`54a2e734…`, checked); the R2 READY and patch
(`28809410…`, checked); the s66x attack report; the Beta review
`docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md` (main tree, read only);
`logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree, read only);
CLAUDE.md; AGENTS.md.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Finding 2 / Q10 (truncated checkpoint), Q13, Q14 (MQ4), Q15 (keep signal-gate skip), Q17 / Finding 3 (B6 configs) | Beta review, main tree |
| C4: Step 6 re-reads after the check; open | `docs/TODO_CONSOLIDATED.md:51` (both trees) |
| A1-A7 on the R2 fix | s66x `ATTACK_HASH_R2_FIX_20261202.md` |
| The R3 fix under attack, and its FOR BETA notes | s67f `READY_HASH_R3_FIX_20261202.md` §1-§7 |
| This attack-and-fix chain; landing if verified | `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree) |
| MQ4 named | `X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md:173,257` (main tree) |

### 3. Labels

| Item | Label |
|---|---|
| S1 the ImportError branch cannot run (R3 regression) | NEW as fixed; the finding and its record are s68x's (NEW there) |
| S2 the W4 fifo case passes with FIFOs let through the regular-file test | NEW as fixed (s68x NEW) |
| S3 two "cannot read" shapes still traceback (mid-hash EIO; locked parent directory) | NEW as fixed; the mid-hash shape was ALREADY RECORDED (R3 FOR BETA 2); the locked-parent shape is s68x NEW |
| S4 the FileNotFoundError pass-through has no gate | NEW as fixed (s68x NEW) |
| S5 a FIFO as `--config` or upstream config hangs Step 6 | RECORDED, not fixed (s68x NEW as a record; pre-existing) |
| S6 wording nits: MT3/MT5/MT6, MQ4 reasons; duplicate M26 label | NEW as fixed (s68x NEW) |
| A4 swap between boundary hash and load | ALREADY RECORDED (C4, TODO :51), not fixed |
| A6 a bad upstream config drops the whole config | ALREADY RECORDED (s66x A6, R3 FOR BETA 5), not fixed |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. No GPU/OpenCL run (CPU only).

---

## 0. Scope, deliverables, rules kept

- Nothing committed or pushed. No pipeline, GPU, rig, relay or coordinator. Nothing written in the
  main tree. All runs CPU-only (`CUDA_VISIBLE_DEVICES=""`), side by side in per-lane clones under
  `/mnt/scratch/s69f_lanes/` plus the s68x reproducers run in this worktree.
- Deliverables in `docs/drafts/hash_policy_v1/r4fix/`: `HASH_R4_FIX_20261202.patch` (a diff on top
  of the six setup patches; four files; sha256 `efdd6287…eea7`) and this report. The patch applies
  with `git apply` on a fresh clone at `d6b4235` + the six patches: proved by the three lanes,
  each built that way (`git clone --shared`, `git checkout d6b4235 --detach`, the six patches in
  order, then this patch) with every edited file `cmp`-equal to this worktree.
- s68x's reproducers q1, q2, q3 run verbatim against this worktree (copies under
  `docs/drafts/hash_policy_v1/r4fix/repro_s68x/`, sha256 equal to s68x's table: `aaa25e93…`,
  `863dead9…`, `20f6f7b3…`; the R2/preR2 comparison sources copied to `…/r4fix/out/` with sha256
  `e1552cb6…`, `f909c740…`). Outputs under `…/r4fix/out/`.
- These are plumbing changes. Nothing here measures TFM's hit rate. The yardstick is not invoked.

## 1. FIX S1 — an unimportable models.inference_bundle is refused by name, never UnboundLocalError

`prediction_generator.py`:

- The import sits in its own try (`prediction_generator.py:448-456`): the `except` clauses that
  name `BundleError` are only evaluated once the import succeeded, so an `ImportError` (a broken
  or shadowed install) reaches the named refusal instead of the R3 `UnboundLocalError`.
- The resolve/hash try (`:457-472`) keeps the swallow list for `(BundleError, FileNotFoundError)`
  and adds the S3 `except OSError` refusal (FIX S3, below).

Result: `sys.modules["models.inference_bundle"]` poisoned (None, or an empty module) gives rc 1,
one named `STEP 6 REFUSED:` line ("… could not be verified: models.inference_bundle is not
importable (…)"), no traceback, and the earlier canonical file retired, in both survivor_source
modes. s68x's q2, run verbatim (`out/q2.out`): all four rows refuse by name, earlier canonical not
in place. The e2e harness builds the generator the same way and already catches
`_CheckpointIdentityRefusal` into its `[H6] FAIL-CLOSED` path, so the S1 shape there is covered by
the existing G6CK gate.

Gated (W4): the import case in both modes and for both poison shapes
(`tests/test_hash_policy_b1_b6.py:1168-1196`, child `W4_IMPORT_CHILD` at `:146-159`): rc 1, the
named refusal, no traceback, the earlier canonical file retired with its bytes intact. Mutant
`MS5_import_swallow` (`:357-366`): the import refusal removed → the run tracebacks or votes
instead of the named refusal → red (import_none case).

## 2. FIX S3 — any OSError at the boundary is refused by name; only FileNotFoundError keeps W3

`prediction_generator.py`:

- `_boundary_checkpoint_sha256`: the read loop is wrapped in `except OSError` → the named refusal
  "could not be hashed" (`prediction_generator.py:300-312`). A mid-hash read error (proc_mem's
  EIO on `/proc/self/mem`) is refused by name instead of a traceback.
- `__init__`: `except OSError` → the named refusal "could not be verified" (`:466-472`) covers
  `resolve_checkpoint_path`'s `PermissionError` on a locked parent directory.
- `FileNotFoundError` is still re-raised (`:294-295`) and swallowed (`:462-465`): a checkpoint
  missing at resolve (BundleError) or at the open keeps the W3 "no model was loaded" path.

Gated (W4): the proc_mem and parent_noexec cases, both modes
(`tests/test_hash_policy_b1_b6.py:1108-1145`): rc 1, one named refusal with the site's own
wording ("could not be hashed" / "could not be verified"), no traceback, the earlier canonical
file retired with its bytes intact. Mutants `MS6_hash_read_error` (`:367-376`, the read-loop
refusal removed → proc_mem refused with the verify wording; the wording check goes red) and
`MS7_verify_oserror` (`:377-386`, the `__init__` refusal removed → parent_noexec tracebacks).
Each red for its own case only.

Not fixed (out of the task's scope, kept as a residual): a non-path `checkpoint_path` (an int)
still tracebacks (`TypeError`), exactly as on R2/R3/pre-R2. See FOR BETA.

## 3. FIX S2 — the W4 fifo case proves the non-regular-file refusal itself

`tests/test_hash_policy_b1_b6.py`:

- The unreadable/directory/fifo cases now check each refusal's own wording, not only the shared
  prefix (`:1002-1004`, `:1033-1036`): the fifo and directory cases require "is not a regular
  file", the unreadable case "could not be opened to hash". A digest-mismatch refusal (what a
  boundary that hashed the FIFO prints) can no longer satisfy the fifo case.
- A live-writer fifo case, both modes (`:1038-1105`): a writer thread holds a small known payload
  in the fifo while Step 6 runs; the run must refuse with the non-regular-file wording, and the
  payload must still be queued afterwards (read-back with a held read end, the B9 fifo_writer
  case's pattern). A mutant that lets FIFOs through the regular-file test hashes and drains the
  fifo → both the wording check and the read-back go red.
- `MC1_fifo_through` (s68x's MC1, Beta Q14's MQ4 shape at the checkpoint) added to the mutant
  table (`:344-350`), target W4. Red through the fifo cases only.

## 4. FIX S4 — the FileNotFoundError pass-through is gated (MC2 goes red)

`tests/test_hash_policy_b1_b6.py`:

- The vanished case, both modes (`:1146-1167`, child `W4_VANISH_CHILD` at `:162-181`):
  `resolve_checkpoint_path` returns a path that does not exist on its first call (the boundary);
  the loader's own rule then finds the real checkpoint and the run votes (rc 0, no refusal, the
  canonical file written). The pass-through keeps the W3 path — the loader decides.
- `MC2_fnf_refused` (s68x's MC2, the pass-through removed) added to the mutant table
  (`:351-356`), target W4: a checkpoint missing at the open is refused at the boundary → the
  vanished case goes red (rc 1 refusal instead of the vote).

## 5. FIX S6 — reason wording and the duplicate M26 label

- `tests/test_hash_policy_b1_b6.py`: `MT3_no_retire` (`:319-321`), `MT5_unhashable`
  (`:328-336`) and `MT6_noregcheck` (`:337-343`) reason strings corrected to the measured kills:
  MT3 is killed by the missing refusal line (the mutant removes both the line and the
  retirement); MT5's raw error is `PermissionError` at `_boundary_checkpoint_sha256`'s own open
  (the case is caught by the verify-wording check); MT6's raw error is `IsADirectoryError` at the
  boundary read (the case is caught by the hash-read-wording check). The loader is never reached
  in either.
- `tests/test_hash_fields_b7_b9_b10_b11.py:1050-1052`: `MQ4_FIFO_HASH` reason corrected to the
  measured kill: the fifo_writer case crashes the check (`TypeError: object supporting the buffer
  API required`, at `h.update(chunk)` on the non-blocking read's `None`) — not a digest of the
  queued bytes.
- `tests/test_e2e_vote_harness.py`: the CPU-list mutant at `:1414-1425` is now `M27` (the label
  M26 was already the GPU-list G13 mutant at `:837`). The G6CK gate and its kill are unchanged.

## 6. Test results (CPU only, per-lane clones, side by side)

Lanes: A/B/C = fresh `git clone --shared` at `d6b4235` + the six setup patches +
`HASH_R4_FIX_20261202.patch` (every edited file `cmp`-equal to this worktree — the apply proof).
Logs under `/mnt/scratch/s69f_lanes/logs/`; copies of the cited logs are kept in this worktree's
git-ignored `logs/s69f_lanes/` with the same sha256. The s68x reproducers ran in this worktree
against the same files.

| Lane | Suite | Result | Log sha256 |
|---|---|---|---|
| A | `test_hash_policy_b1_b6.py --jobs 6` | **12/12 gates PASS; 53/53 mutants red** (incl. the five new W4 mutants) | `782ecb8a…b45a` |
| B | `test_hash_fields_b7_b9_b10_b11.py --out /mnt/scratch/s69f_lanes/fields_out_s69f` | **7/7 gates PASS; 41/41 mutants KILLED** (MQ4 kill detail = the crash) | `73b73af8…0686` |
| C | `test_e2e_vote_harness.py --out-root /mnt/scratch/s69f_lanes/e2e_out_s69f` | **16/16 gates pass; 18/18 mutants killed** (M27 red) | `555a2284…99be` |
| — | s68x q1 (proc_mem, parent_noexec, nonpath_int, nul_path; R3/R2/pre-R2, both modes) | R3: proc_mem and parent_noexec refuse by name, no traceback, earlier canonical retired, both modes; nonpath_int still tracebacks (recorded); nul_path keeps the W3 refusal. R2/pre-R2 rows keep their old shapes | `37741311…0ba8` |
| — | s68x q2 (import branch; both poison shapes, both modes) | all four rows: rc 1, the named import refusal, no traceback, earlier canonical retired | `388f9f4d…baf58` |
| — | s68x q3 (gate MC1/MC2/current, origin, fifo_cases) | **gate MC1: FAIL** (fifo case refused by digest mismatch — a boundary that hashes the FIFO no longer passes); **gate MC2: FAIL** (the vanished case refused at the boundary instead of voting); **gate current: PASS** (the whole W4 gate); origin: MT5 → "could not be verified (PermissionError…)", MT6 → "could not be hashed (IsADirectoryError…)", no traceback frames; fifo_cases: current → "is not a regular file", MC1 → digest mismatch | `d2c01dba…`, `6265e11b…`, `13c57d7c…`, `15837f0d…`, `593f0c31…` |

Worktree quick checks before the lanes (targeted, not the record): the W4 gate on the current
code (`logs/s69f_quick/w4_smoke.log`, sha `c2508576…5380`), and the eight W4 mutants one at a
time (`logs/s69f_quick/mut_*.log`, sha `be30c705…`, `4d089ae8…`, `4a814b11…`, `75175e84…`,
`7d71110f…`, `f738f8bb…`, `eb623043…`, `e4da8344…`): all eight red, each for its own case.

Run notes (mechanics, not results): (1) the first q1 launch ran concurrently with q2 and crashed
at the shared fixture build (`FileExistsError` in `build_fixture`, the two reproducers share
`logs/test_hash_policy_b1_b6/live/`); q1 was rerun alone and that rerun is the cited record (sha
`37741311…0ba8`). s68x ran them at separate times, so the collision is a run-scheduling artifact
of this task, not a code fault. (2) The lane script reached this task's 10-minute background
limit right after lane A finished; the q3 parts it had just launched were killed with empty
outputs and were rerun in a second task (with a longer timeout) — the reruns are the cited
q3 records. (3) In the first rerun attempt a bash quoting slip sent four of the five part
outputs to `/` (permission denied; the MC1 gate part was unaffected and is the cited one); the
other four parts were rerun and are the cited records. All five q3 outputs are the cited
sha256s above.

## 7. s68x findings, each marked

| Finding | Status |
|---|---|
| S1 the ImportError branch cannot run; R3 tracebacks where R2 refused | FIXED (FIX S1) |
| S2 the W4 fifo case is satisfied by the digest-mismatch refusal | FIXED (FIX S2) |
| S3 two "cannot read" shapes still traceback (mid-hash EIO; locked parent) | FIXED (FIX S3) |
| S4 the FileNotFoundError pass-through has no gate | FIXED (FIX S4) |
| S5 a FIFO as `--config` or upstream config hangs Step 6 | RECORDED, not fixed (pre-existing). See FOR BETA |
| S6 wording: MT5/MT6, MQ4, MT3 kill reasons; duplicate M26 label | FIXED (FIX S6) |
| A4 swap between boundary hash and load | RECORDED, not fixed (C4, TODO :51). See FOR BETA |
| A6 bad upstream drops the config | RECORDED, not fixed (pre-existing). See FOR BETA |

## 8. FOR BETA

R4 items:

1. **An unimportable `models.inference_bundle` is refused by name** (`prediction_generator.py:448-456`):
   the import sits in its own try, so its `ImportError` can no longer become `UnboundLocalError`
   (s68x S1). rc 1, the named refusal, the earlier canonical file retired, both modes, both poison
   shapes. Gated by the W4 import case; mutant MS5. The harness already maps the refusal to its
   `[H6] FAIL-CLOSED` exit (existing G6CK gate).
2. **Every OSError at the checkpoint boundary is refused by name** (`prediction_generator.py:300-312`,
   `:466-472`): a mid-hash read error ("could not be hashed") and a locked parent directory's
   `PermissionError` from resolve ("could not be verified") get the same refusal, retirement and
   exit 1 as a digest mismatch, both modes. `FileNotFoundError` still keeps the W3 path
   (gated by the W4 vanished case: the loader's own rule loads the real file and the run votes).
   Gated by the W4 proc_mem/parent_noexec cases; mutants MS6/MS7. A non-path `checkpoint_path`
   (an int) still tracebacks with `TypeError` — unchanged from R2/R3/pre-R2, out of this task's
   scope.
3. **The W4 fifo case now proves the non-regular-file refusal itself** (`tests/test_hash_policy_b1_b6.py`):
   exact-wording checks on the fifo/directory/unreadable cases, plus a live-writer fifo case
   (both modes) whose payload must still be queued after the run. s68x's MC1 (FIFOs let through
   the regular-file test, Beta Q14's MQ4 shape at the checkpoint) is in the mutant table and red.
4. **The FileNotFoundError pass-through is gated** (the W4 vanished case, both modes): a
   checkpoint missing at the open is not refused at the boundary; the loader decides. s68x's MC2
   (pass-through removed) is in the mutant table and red.
5. **Wording corrected** (s68x S6): MT3/MT5/MT6, MQ4 mutant reasons match the measured kills
   (MT5/MT6 traceback at the boundary's own open/read, never in the loader; MQ4 crashes the check
   on the fifo_writer case; MT3 killed by the missing refusal line). The CPU-list M26 in
   `tests/test_e2e_vote_harness.py` is now M27 (M26 stays the GPU-list G13 mutant).

Recorded, not fixed (s68x + this task: do not fix):

6. **S5 is recorded, not fixed (pre-existing):** a FIFO as `--config` or as the upstream config
   hangs Step 6 (`_read_json_hashed` opens blocking, `prediction_generator.py:1212-1218`;
   s68x measured 30 s timeouts on R3 and pre-R2). The checkpoint got the non-blocking
   pattern; the configs did not. Out of scope here.
7. **A4 / C4 is open and recorded, not fixed** (TODO line 51): Step 6 re-reads the checkpoint
   after the boundary hash, and the factory re-reads the sidecar. s66x/s68x measured: a truncated
   swap between the boundary hash and the load segfaults (rc -11, no Python handler can catch
   it); a loadable foreign swap is refused by the post-load check (B5POST). Unchanged by this fix.
8. **A6 is recorded, not fixed** (pre-existing): `PredictionConfig.from_json` catches only
   `FileNotFoundError` and `JSONDecodeError` for the upstream read; any other error escapes and
   `main()` runs with code defaults, so a run whose `--config` parsed is silently voted with
   default k and exits 0. Behavior identical pre-R2.

R3 FOR BETA items still true:

9. The checkpoint boundary refuses every checkpoint it cannot hash (unreadable, a directory, a
   FIFO, any non-regular file, an OSError mid-hash or while resolving) — one named
   `STEP 6 REFUSED:` line, the earlier canonical file retired, exit 1, both modes, never opened
   blocking. A missing checkpoint keeps the W3 path exactly. The signal-gate skip is untouched.
10. The post-load B5 comparison is gated (B5POST): a loadable foreign checkpoint swapped in after
    the boundary hash is refused with the post-load wording; the single-site mutant
    `MB5_postload` is red.
11. The harness CLI exits 2 with `[H6] FAIL-CLOSED:` (not rc 1 with a traceback) when the
    sidecar's `step5_identity.checkpoint_sha256` does not match the checkpoint.
12. MQ4 is in the B9 mutant table (Beta Q14's name); only the fifo_writer case kills it
    (a crash on the non-blocking read's `None`). The R2 READY §4 kill attributions remain
    corrected: `MQ5_DRAIN` is killed by the `regular` case, `MG2_NO_REGCHECK` by `dev_zero`.
13. R3's FOR BETA item 2 ("a checkpoint read error that is not one of the named refusals … now
    propagates as a traceback") is superseded by R4 item 2: the mid-hash OSError is now refused;
    only the non-path `TypeError` shape still tracebacks.

R2 FOR BETA items still true:

14. The digest comparison sits at the checkpoint boundary, before the loader, and refuses by name
    with the existing retirement and exit 1 in every mode; the post-load B5 check is kept as the
    second line (R2 items 1, 5, 8: boundary wording, signal-gate skip kept, B5 prefix updated).
15. Four B5 mutants are two-site mutants (weaken both the boundary and the post-load
    comparison): `MB5_nocheck`, `MX2_sealonly`, `MB5_scoredonly`, `MZ1_B5_PREFIX` (R2 item 2).
16. New W4 mutants MT1/MT2/MT3 (R2 item 3, reasons corrected by R4 item 5) and B6 mutants
    `MB6_config_missing`, `MB6_upstream_missing`; the B6 record starts with `step6_config` and
    `upstream_config` hashed from the one read of the parsed bytes (R2 items 3, 4).
17. `run_cli` decodes child output with `errors="replace"` (test-only; R2 item 7).

Landing list: `prediction_generator.py`, `tests/test_hash_policy_b1_b6.py`,
`tests/test_hash_fields_b7_b9_b10_b11.py`, `tests/test_e2e_vote_harness.py`. Nothing in the
owner-by-hand set; no forbidden files touched (not `tests/test_item4_step2_reach.py`,
`tests/test_item4c_history_binding.py`, `tests/test_step23_runtree_endpoints_build.py`,
`agents/`, `agent_manifests/`, `miner/`).
