# READY: hash-policy R5 fix (attack s70x on the R4 fix: H1, H3, H4)

Task s71f, 2026-12-03. Team Alpha build. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261203-002822-s71f_hashr5fix`, HEAD `d6b4235`
detached. The seven setup patches were applied in order, sha256 prefixes checked: 22523545,
17da80f2, 3c9dacca, 19528ea4, 28809410, 54a2e734, efdd6287. One whitespace warning on the first.
Before this fix, `prediction_generator.py` and `tests/test_hash_policy_b1_b6.py` were `cmp`-equal
to s69f's worktree. This fix sits on top.

## Prior record

### 1. Searches run

In this worktree (d6b4235 + the seven patches + this fix), and read only in the main tree at
71fc169:

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "HASH_R5|HASH_R4|_unlock_tree|import_narrow|MS8_|G6CK_IMPORT|dead writer|parent_noexec|fifo_writer" $SC   # worktree: no hits
/bin/grep -rli -E "HASH_R5|HASH_R4|_unlock_tree|import_narrow|MS8_|G6CK_IMPORT|parent_noexec" $SC                           # main tree: no hits
sed -n 51p docs/TODO_CONSOLIDATED.md                                                                                         # C4 row, read
```

No hits. No R5 record exists. TODO line 51 (C4: Step 6 re-reads after the check) was read.

Read in full: s70x `ATTACK_HASH_R4_FIX_20261202.md` and its `repro/` (r1, r2, r4 used here);
s69f `READY_HASH_R4_FIX_20261202.md`; the owner ruling
`logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree, read only);
CLAUDE.md; AGENTS.md §1.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| H1-H4 and the re-measured recorded items (S5, A4/C4, non-path TypeError) | s70x attack report, "Findings" and §3 labels |
| The R4 fix and its FOR BETA list (items 1-17) | s69f READY §1-§8 |
| C4: Step 6 re-reads after the check; open | `docs/TODO_CONSOLIDATED.md:51` (both trees) |
| Finding 2 / Q10, Q14 (MQ4), Q15, Q17 / Finding 3 | Beta review `docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md` (main tree; via s69f/s70x, not re-read here) |
| This attack-and-fix chain; landing if verified | `OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree): "Yes, if you have verified the work I authorize you to land" |

### 3. Labels

| Item | Label |
|---|---|
| H1 a non-ImportError failure importing `models.inference_bundle` tracebacks and keeps the earlier pool (Step 6 and the e2e harness) | NEW as fixed (s70x NEW) |
| H3 a killed parent_noexec case leaves a mode-000 folder that makes later W4 runs ERROR | NEW as fixed (s70x NEW) |
| H4 the fifo_writer case waits with no deadline for the writer thread | NEW as fixed (s70x NEW) |
| H2 a non-UTF-8 checkpoint file name passes the boundary, then the loader tracebacks | RECORDED, not fixed (s70x NEW as a record; pre-existing) |
| S5 a FIFO as `--config` or upstream config hangs Step 6 | ALREADY RECORDED (s68x S5; R4 FOR BETA 6), not fixed |
| A4 / C4 swap between boundary hash and load | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:51`; R4 FOR BETA 7), not fixed |
| A6 a bad upstream config drops the whole config | ALREADY RECORDED (s66x A6; R4 FOR BETA 8), not fixed |
| Non-path `checkpoint_path` (an int) tracebacks with TypeError | ALREADY RECORDED (s68x S3 table; R4 FOR BETA 2), not fixed |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. No GPU/OpenCL run (CPU only).

---

## 0. Scope, deliverables, rules kept

- Nothing committed or pushed. No pipeline, GPU, rig, ssh, relay. Nothing written in the main
  tree. All runs CPU only (`CUDA_VISIBLE_DEVICES=""`), with nohup, side by side in per-lane
  clones under `/mnt/scratch/s71f_lanes/`, each lane with its own WORK folder. Waits were on PIDs.
- Deliverables in `docs/drafts/hash_policy_v1/r5fix/`:
  - `HASH_R5_FIX_20261203.patch`: a diff on top of the seven patches; three files
    (`prediction_generator.py`: one line changed, two comment lines added; `tests/test_hash_policy_b1_b6.py`,
    `tests/test_e2e_vote_harness.py`); sha256 `4b0efb0d43f865143db4f24ed32691833c6aa8bca95e9da4dec3f4a25b3ffb07`.
  - This report.
  - `repro/h4_dead_writer.py` (sha256 `f38c51a6…7cfd`) and `repro/g6ck_import_on_tree.py`
    (sha256 `998f10e4…3240`): my two proofs.
  - `repro_s70x/` (r1, r2, r4, sha256 equal to s70x's table: `ebab6e42…`, `a865189e…`,
    `437e7377…`) and `out/` (the R3/R2/preR2 comparison sources, `aa80d3ef…`, `e1552cb6…`,
    `f909c740…`) copied unchanged so r1 runs as s70x ran it.
- **Apply proof.** Lanes A, B and C were each built as `git clone --shared`, `git checkout
  d6b4235 --detach`, the seven patches in order, then this patch with `git apply`. Every edited
  file was `cmp`-equal to this worktree (`setup_A.log`, `setup_B.log`, `setup_C.log`). Lane D got
  the seven patches only (R4), as the control.
- Files touched by this patch: the three above. Not touched: `tests/test_item4_step2_reach.py`,
  `tests/test_item4c_history_binding.py`, `tests/test_step23_runtree_endpoints_build.py`,
  `agents/`, `agent_manifests/`, `miner/`, `scripts/diagnostics/e2e_vote_harness.py` (the harness
  needed no change; see FIX H1).
- These are plumbing faults. Nothing here measures TFM's hit rate. No verdict about TFM.

## 1. FIX H1 — any exception while importing models.inference_bundle is refused by name

**Step 6.** `prediction_generator.py:451-458`. The import try now catches `Exception`, not only
`ImportError`. A `SyntaxError` (a partial deploy) or a `RuntimeError` raised while the module body
runs becomes the same `_CheckpointIdentityRefusal` as R4's ImportError: wording "could not be
verified: models.inference_bundle is not importable (<type>: <msg>)". `main()` turns it into the
one `STEP 6 REFUSED:` line, retires the earlier canonical file and exits 1 (`:1788`, unchanged).
`KeyboardInterrupt` and `SystemExit` are not `Exception` and still propagate.

**E2E harness.** No harness change was needed. The harness constructor path already maps
`_CheckpointIdentityRefusal` to `[H6] FAIL-CLOSED`, exit 2
(`scripts/diagnostics/e2e_vote_harness.py:711-713`, `:1455-1460`). With the Step 6 fix, the
import failure arrives there as that refusal. Measured below on R4 and R5.

**Gates.**

- W4, both modes, two new import shapes (`tests/test_hash_policy_b1_b6.py:1229-1258`):
  `import_syntax_*` and `import_runtime_*`. The child `W4_IMPORT_CHILD` (`:147-176`) now has a
  branch (`:156-174`) that removes `models.inference_bundle` from `sys.modules` and installs a
  meta-path finder whose `exec_module` raises `SyntaxError` or `RuntimeError` (s70x's r1 shapes).
  Each case requires rc 1, the named refusal with the "not importable" wording, no traceback,
  and the earlier canonical file retired with its bytes intact. The R4 shapes `none` and `empty`
  are kept.
- Mutant `MS8_import_narrow` (`:386-395`): narrows the catch back to `ImportError`. Red on
  `import_syntax_intersection` (traceback). `MS5_import_swallow` (`:378-385`) re-anchored on the
  new `except Exception as e:` text; still red on `import_none_intersection`.
- E2E gate G6CK, new case (b2) (`tests/test_e2e_vote_harness.py:523-540`, child
  `G6CK_IMPORT_CHILD` at `:461-484`): the harness CLI runs as `__main__` with the same failing
  finder, both shapes. Requires rc 2, `[H6] FAIL-CLOSED`, "checkpoint refused by Step 6",
  "models.inference_bundle is not importable", and no traceback.
- Not vacuous: `repro/g6ck_import_on_tree.py` runs the (b2) subprocess verbatim against lane D
  (R4 code): rc 1, traceback, last line `SyntaxError: simulated partial deploy…` /
  `RuntimeError: simulated import-time failure…`, the case would fail. Against lane B (R5): rc 2,
  `[H6] FAIL-CLOSED: checkpoint refused by Step 6: … not importable (SyntaxError…)`. This also
  measures s70x's by-reading claim about the harness on R4: confirmed.

## 2. FIX H3 — fresh() unlocks a leftover locked folder before rmtree

`tests/test_hash_policy_b1_b6.py:446-468`. New `_unlock_tree(d)` (`:446-460`) gives the owner rwx
on `d` and on every directory under it before `shutil.rmtree`. It walks top-down, so each
directory is unlocked before the walk lists it. It never chmods a symlink (chmod follows links;
`os.lstat` checks each entry). `fresh()` (`:463-468`) calls it first. `import stat` added (`:93`).
This covers the live folder and every mutant folder (`WORK/<mutant>/…`), since both go through
`fresh()`.

Proof: s70x's `repro/r4_locked_leftover.py`, unchanged, run in lane C: both names
`{"fresh": "ok"}` (s70x's R4 output was `PermissionError: [Errno 13] Permission denied: 'locked'`).

## 3. FIX H4 — the fifo_writer wait has a deadline

`tests/test_hash_policy_b1_b6.py:1103-1129`. The writer thread records any exception it raises
(`:1103-1113`) instead of dying silently. The wait (`:1117-1129`) fails the case with
"the fifo writer did not queue the payload (n of 37 bytes; writer dead | alive after 30 s;
error …)" when the thread is dead or 30 s have passed. It sets `done`, joins the thread for up to
5 s and closes the held read end first.

Proof: `repro/h4_dead_writer.py` replaces the `_writer` thread target with one that raises
`OSError` before its open, then runs the suite's own W4 gate function in-process.

- Lane C (R5): `GateFail: W4: fifo_writer_intersection: the fifo writer did not queue the payload
  (0 of 37 bytes; writer dead; error None)`, 0.0 s after the writer died. ("error None": the
  stand-in target replaces the whole `_writer`, so its own recording never runs; the thread
  death is what the check caught.)
- Lane D (R4 control): the gate never returned; `timeout 900` killed it (rc 124).

## 4. Test results (CPU only, per-lane clones, side by side)

Logs under `/mnt/scratch/s71f_lanes/logs/`; copies with the same sha256 in this worktree's
git-ignored `logs/s71f_lanes/`.

| Lane | Run | Result | Log sha256 |
|---|---|---|---|
| A | `tests/test_hash_policy_b1_b6.py --jobs 8` (whole suite) | **12/12 gates PASS; 54/54 mutants red** (53 + MS8). W4 has 30 cases, all pass, incl. `import_syntax_*`, `import_runtime_*`, `fifo_writer_*`, `parent_noexec_*`. rc 0 | `9d25876f0253efc4b667029fd2c1b2d855066dcc2ef49aa2fbae6c426342525b` |
| B | `tests/test_e2e_vote_harness.py --out-root /mnt/scratch/s71f_lanes/e2e_out` | **16/16 gates pass; 18/18 mutants killed.** G6CK detail includes `subprocess, import_syntax/import_runtime: [H6] FAIL-CLOSED exit 2`. rc 0 | `7d9c1a6fa82227234493a21e0ebc17758b70a4ba9fc4f54133752707384308a3` |
| C | s70x r1, cases `import_syntax,import_runtime`, all four code versions, both modes | Current (R5; r1 labels it "R4"): all four rows rc 1, named "not importable" refusal, no traceback, earlier canonical retired (1). R3: UnboundLocalError traceback, pool in place. R2/preR2: named "not computed" refusal, retired. rc 0 | `da1bf1fba914d9c94aa091f6d90efe451d95622414626f3cb84fbcad3edc4fb8` |
| C | s70x r4 (locked leftover) | both names `fresh: ok`. rc 0 | `c13988337ea26a827b607f6604105b5dd5516a3b00432e65c6910262d6903d16` |
| C | s70x r2 (mutant anchors) | 59 anchor sites, every one count 1 in the current file, none a no-op; MS5 at line 455, MS8 at line 454. rc 0 | `f9d75dc2d46d426f65cb6e2b8590744ae2820dca09d2936376cadf19a30ef029` |
| C | `repro/h4_dead_writer.py` on R5 | GateFail, 0.0 s after writer death | `2f3ceb5ff467f6d2c77b8ce5152f7be44c98f1c726ba7647cd7ffeb5f97e22a8` |
| D | `repro/h4_dead_writer.py` on R4 (control) | hung; killed by `timeout 900` (rc 124) | `3c8a2403d6dbd735bbfd88c648d6f355ef8a2f8ea8686b77510f01cd8513363b` |
| B/D | `repro/g6ck_import_on_tree.py` on R4 and on R5 | R4: rc 1, traceback, case would fail; R5: rc 2, `[H6] FAIL-CLOSED`, named | R4 `e0c8e3cde3019ba21909842f79494bbc9cfdf4c4f15c6831cfa86d662c0e09d6`, R5 `75d1b9e98293915c8a96848e16e32a04637754aed1ff7a4da1b260b86774e325` |

Setup logs (apply proof): A `61cb5480…cc6cc`, B `d33a0a38…72b7`, C `dcb7bcc5…658d`, D `b97d3c47…f0eaf02`.

Not run: `tests/test_hash_fields_b7_b9_b10_b11.py` (not touched by R5). No GPU/OpenCL run.

## 5. s70x findings, each marked

| Finding | Status |
|---|---|
| H1 non-ImportError import failure tracebacks (Step 6 and harness) | FIXED (FIX H1; W4 import_syntax/import_runtime both modes; MS8 red; G6CK (b2)) |
| H2 non-UTF-8 checkpoint file name: boundary passes, loader tracebacks | RECORDED, not fixed (pre-existing on pre-R2, R2, R3, R4). FOR BETA 6 |
| H3 killed parent_noexec leaves a mode-000 folder | FIXED (FIX H3; s70x r4 now `fresh: ok`) |
| H4 fifo_writer waits forever on a dead writer | FIXED (FIX H4; proof fails fast on R5, hangs on R4) |
| S5 FIFO as a config hangs Step 6 | RECORDED, not fixed. FOR BETA 7 |
| A4 / C4 swap between boundary hash and load | RECORDED, not fixed (TODO :51). FOR BETA 8 |
| A6 bad upstream drops the config | RECORDED, not fixed. FOR BETA 9 |
| Non-path `checkpoint_path` TypeError | RECORDED, not fixed. FOR BETA 10 |

## 6. FOR BETA (one list: R5 items, then every R4, R3 and R2 item still true)

R5 items:

1. **Any exception while importing `models.inference_bundle` is refused by name**
   (`prediction_generator.py:451-458`): `except Exception`, not only `ImportError`. A SyntaxError
   or RuntimeError in the module body gets the named `STEP 6 REFUSED:` line, retirement and
   exit 1, both modes, as R2 did (R2's wording was the post-load "not computed" one; R5's is the
   boundary "not importable" one). Gated by W4 `import_syntax_*` and `import_runtime_*`; mutant
   `MS8_import_narrow` red. `KeyboardInterrupt`/`SystemExit` still propagate.
2. **The e2e harness exits 2 with `[H6] FAIL-CLOSED` on the same shapes**, with no harness change:
   the refusal reaches its existing `_CheckpointIdentityRefusal` catch. Gated by G6CK (b2). Measured
   on R4: the harness tracebacks (rc 1), so the case is not vacuous.
3. **Test hygiene: `fresh()` unlocks a leftover locked folder** before rmtree
   (`tests/test_hash_policy_b1_b6.py:446-468`). A killed parent_noexec case no longer makes every
   later W4 run ERROR. Symlinks are never chmodded.
4. **Test hygiene: the fifo_writer wait has a 30 s deadline** and fails the case when the writer
   thread dies (`tests/test_hash_policy_b1_b6.py:1103-1129`).
5. `MS5_import_swallow` re-anchored on the new `except Exception as e:` text; still red. All 59
   mutant anchor sites occur once (s70x r2).

Recorded, not fixed (do not fix in this round):

6. **H2 (pre-existing):** a checkpoint whose file name holds a non-UTF-8 byte passes the boundary
   (`os.open` uses surrogateescape, `prediction_generator.py:293`) and the LightGBM loader then
   raises `UnicodeEncodeError` (strict UTF-8 in `_c_str`, called from
   `models/wrappers/lightgbm_wrapper.py:430`; per s70x, not re-read here). rc 1, traceback, earlier
   pool left in place. Identical on pre-R2, R2, R3, R4 (s70x r1 `surrogate_path`). Contrived.
7. **S5 (pre-existing):** a FIFO as `--config` or upstream config hangs Step 6 (`_read_json_hashed`
   opens blocking). s68x and s70x measured 30 s timeouts on R3, R4 and pre-R2.
8. **A4 / C4 (open, TODO line 51):** Step 6 re-reads the checkpoint after the boundary hash, and the
   factory re-reads the sidecar. A truncated swap between the boundary hash and the load segfaults
   (rc -11, no Python handler can catch it); a loadable foreign swap is refused by the post-load
   check (B5POST). s70x re-measured on R4: unchanged.
9. **A6 (pre-existing):** `PredictionConfig.from_json` catches only `FileNotFoundError` and
   `JSONDecodeError` for the upstream read; any other error drops the whole config and the run
   votes with default k, exit 0.
10. **Non-path `checkpoint_path`** (an int) still tracebacks with `TypeError`, pool left in place,
    as on R2/R3/pre-R2.

R4 items still true (s69f READY §8):

11. An unimportable `models.inference_bundle` (ImportError: `None` or an empty module in
    `sys.modules`) is refused by name; the import sits in its own try so it can never become
    `UnboundLocalError` (R4 item 1; widened by R5 item 1). Gated by W4 `import_none_*`,
    `import_empty_*`; MS5.
12. Every OSError at the checkpoint boundary is refused by name: a mid-hash read error ("could not
    be hashed") and a locked parent directory's PermissionError from resolve ("could not be
    verified"). `FileNotFoundError` keeps the W3 path (W4 vanished case votes). MS6, MS7, MC2 red
    (R4 items 2, 4).
13. The W4 fifo, directory and unreadable cases check each refusal's own wording; the live-writer
    fifo case requires the payload still queued after the run. MC1 red (R4 item 3).
14. Wording corrected: MT3/MT5/MT6 and MQ4 reasons match the measured kills; the CPU-list e2e
    mutant is M27 (M26 stays the GPU-list G13 mutant) (R4 item 5).

R3 items still true:

15. The checkpoint boundary refuses every checkpoint it cannot hash (unreadable, a directory, a
    FIFO, any non-regular file, an OSError mid-hash or while resolving), never opened blocking. A
    missing checkpoint keeps the W3 path. The signal-gate skip is untouched.
16. The post-load B5 comparison is gated (B5POST); `MB5_postload` red.
17. The harness CLI exits 2 with `[H6] FAIL-CLOSED:` when the sidecar's
    `step5_identity.checkpoint_sha256` does not match the checkpoint (G6CK (b); M27 red).
18. MQ4 is in the B9 mutant table; only the fifo_writer case kills it. `MQ5_DRAIN` is killed by
    the `regular` case, `MG2_NO_REGCHECK` by `dev_zero`.
19. R3 FOR BETA item 2 (a mid-hash read error tracebacks) stays superseded: only the non-path
    TypeError shape (item 10) and H2 (item 6) still traceback at the boundary.

R2 items still true:

20. The digest comparison sits at the checkpoint boundary, before the loader, and refuses by name
    with the existing retirement and exit 1 in every mode; the post-load B5 check stays as the
    second line.
21. Four B5 mutants are two-site mutants: `MB5_nocheck`, `MX2_sealonly`, `MB5_scoredonly`,
    `MZ1_B5_PREFIX`.
22. W4 mutants MT1/MT2/MT3; B6 mutants `MB6_config_missing`, `MB6_upstream_missing`; the B6 record
    starts with `step6_config` and `upstream_config`, hashed from the one read of the parsed bytes.
23. `run_cli` decodes child output with `errors="replace"` (test only).

Not re-verified this round: items 6-10 and 14-23 were not re-run here except where lane A/B
covers them (all W3, W4, B5, B5POST, B6 gates and their mutants passed/red in lane A; G6CK and
M27 in lane B). The fields suite (MQ4, MQ5, MG2: items 14, 18) was not run; R5 did not touch it.

Landing list (all four rounds plus R5 together): `prediction_generator.py`,
`tests/test_hash_policy_b1_b6.py`, `tests/test_hash_fields_b7_b9_b10_b11.py`,
`tests/test_e2e_vote_harness.py`, plus `scripts/diagnostics/e2e_vote_harness.py` as changed by the
earlier patches (R5 does not change it). Nothing in the owner-by-hand set.
