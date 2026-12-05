# READY: hash-policy R3 fix (attack s66x on the R2 fix: A1, A2, A3, A5, A7)

Task s67f, 2026-12-02. Team Alpha build. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261202-214133-s67f_hashr3fix`, HEAD `d6b4235`
detached, the five setup patches applied in order (sha256 prefixes 22523545, 17da80f2, 3c9dacca,
19528ea4, 28809410 — all checked), then this fix on top. The five R2 files were `cmp`-equal to
s64f's worktree before this fix.

## Prior record

### 1. Searches run

In this worktree (d6b4235 + the five patches + this fix), and read only in the main tree at
71fc169 (the X-HASH-POLICY records landed there, not at d6b4235):

```
SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange"
/bin/grep -rli -E "checkpoint_sha256|step5_identity|_CheckpointIdentityRefusal|retired_after_refusal|upstream_config|fifo_writer|HASH_R2|HASH_R3|hash.polic" $SC      # worktree
/bin/grep -rli -E "checkpoint_sha256|step5_identity|_CheckpointIdentityRefusal|retired_after_refusal|fifo_writer|HASH_R2|HASH_R3|hash.polic" $SC                     # main tree
/bin/grep -n -i -E "hash.polic|step5_identity|checkpoint|C4" docs/TODO_CONSOLIDATED.md
/bin/grep -n -i -E "unreadable|permission|directory|FIFO|truncat|segfault|harness|signal.gate" docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md   # main tree
/bin/grep -n "Q14\|MQ4\|fifo\|signal.gate\|Q15\|skip" docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md                                        # main tree
/bin/grep -n -i -E "checkpoint|hash polic" docs/PROJECT_FILE_CATALOG.md docs/BACKLOG.md docs/LEADS.md
```

Read in full: the attack report s66x `ATTACK_HASH_R2_FIX_20261202.md` (sha256 1d3fc8a8…, checked
2026-12-02) and its `repro/` and `out/`; s64f `READY_HASH_R2_FIX_20261202.md` (sha256 abed730c…)
and `HASH_R2_FIX_20261202.patch` (sha256 288094103b947c2f…); the Beta review
`docs/exchange/from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md` (main tree, read only); the request
`docs/exchange/to_beta/X-HASH-POLICY_R1_ALPHA_REVIEW_REQUEST_code.md` (main tree, read only);
`logs/e2e_session/OWNER_RULING_hash_chain_and_headpin_land_20261202.txt` (main tree, read only);
CLAUDE.md; AGENTS.md.

### 2. Documents that decide, authorise, schedule or record the subject

| Subject | Where |
|---|---|
| Finding 2 (Q10, LIVE): a truncated recorded checkpoint tracebacks before retirement; the R2 boundary check is the fix under attack | Beta review from_beta/X-HASH-POLICY_R1_BETA_REVIEW.md Finding 2, Q10 |
| Finding 3 (Q17): B6 config files; Q13 (P2-1) removed-after-freeze; Q14 (P2-2) live-writer FIFO, mutant MQ4 | same review, Q13/Q14; the request :172-176, :255-259 |
| Keep the signal-gate skip (Q15) | same review, Q15 |
| C4: Step 6 re-reads after the check; the general fix OPEN | docs/TODO_CONSOLIDATED.md:51 (main tree) |
| This attack-and-fix chain authorised; landing if verified | OWNER_RULING_hash_chain_and_headpin_land_20261202.txt (main tree) |
| The R2 fix this report corrects | s64f READY_HASH_R2_FIX_20261202.md + HASH_R2_FIX_20261202.patch |
| The attack findings this fix answers | s66x ATTACK_HASH_R2_FIX_20261202.md |

### 3. Labels

| Item | Label |
|---|---|
| A1 unreadable or directory checkpoint: traceback, earlier pool kept | NEW (same shape as Finding 2; behaviour unchanged by R2) |
| A2 FIFO at the checkpoint path hangs Step 6 | NEW (pre-existing hang; R2 moves the hang site) |
| A3 the post-load comparison has no gate | NEW (test gap) |
| A4 swap between boundary hash and load: segfault | ALREADY RECORDED (C4, TODO line 51). NOT fixed here |
| A5 e2e_vote_harness: uncaught _CheckpointIdentityRefusal | NEW |
| A6 a bad upstream config drops the whole config | NEW as a record; behaviour pre-existing. NOT fixed here |
| A7 READY and mutant-reason wording | NEW (nits) |
| Anything that changes a ruling | None |

### 4. Not searched

The host beyond the named reads; ser8 archives; the private repository; project files outside the
repository; rigs. GPU/OpenCL paths were not run (CPU only).

---

## 0. Scope, deliverables, rules kept

- Nothing committed or pushed. No pipeline, GPU, rig, relay or coordinator. Nothing written in the
  main tree. All runs CPU-only (`CUDA_VISIBLE_DEVICES=""`), one suite per lane, three lanes side by
  side in per-lane clones under `/mnt/scratch/s67f_lanes/`.
- Deliverables in `docs/drafts/hash_policy_v1/r3fix/`: `HASH_R3_FIX_20261202.patch` (a diff on top
  of the five setup patches) and this report. Patch sha256
  `54a2e734bc2beca33581d4fef318c35f6778d0f643751d45fef190d7a6aeecea`, five files. The patch applies
  with `git apply` on a fresh clone at `d6b4235` + the five patches: proved twice (proofclones
  under `/mnt/scratch/s67f_lanes/proofclone` and `proofclone2` — the latter against the final
  patch — and again by the lanes, each built that way with every edited file `cmp`-equal to this
  worktree). One metadata-only edit (the MT1/MT2 reason strings, extended to "on the CPU-forced
  env too") landed after lane A launched; it changes no code, the lanes' files were otherwise
  byte-equal to the final worktree, and proofclone2 + laneA2 (below) cover the final text.
- These are plumbing changes. Nothing here measures TFM's hit rate.

## 1. FIX A1 + A2 — an unhashable checkpoint is refused by name, never opened blocking

`prediction_generator.py`:

- `import stat` (`prediction_generator.py:44`).
- `_boundary_checkpoint_sha256(path)` (`prediction_generator.py:282-308`): the checkpoint hash at
  the boundary, using the B9 emit check's house pattern (`selfplay_orchestrator.py:1461-1489`):
  `os.open(path, O_RDONLY | O_NONBLOCK)`, a `stat.S_ISREG(os.fstat(fd).st_mode)` regular-file test,
  then the chunked hash. A FIFO, device, socket or directory is refused by name — never opened
  blocking, never drained. An unreadable file (`PermissionError` from the open) is refused by name.
  `FileNotFoundError` is raised unchanged (the W3 path keeps it).
- The boundary block (`prediction_generator.py:422-456`): `resolve_checkpoint_path` first;
  `_boundary_checkpoint_sha256` second. `_CheckpointIdentityRefusal` re-raised;
  `(BundleError, FileNotFoundError)` still swallowed (a missing checkpoint keeps the W3
  "no model was loaded" path, exactly as before); an unimportable `models.inference_bundle` is
  refused by name instead of the earlier swallow. The signal-gate skip returned at
  `prediction_generator.py:415` and never reaches this (Beta Q15 kept).

Result: a recorded checkpoint that exists but cannot be hashed — unreadable, a directory, a FIFO,
any non-regular file — gets the same named `STEP 6 REFUSED:` line, the same retirement of the
earlier canonical file and exit 1 as a digest mismatch, in both survivor_source modes. The A2 FIFO
hang is gone (the pre-R2 blocking open is no longer used).

Gated (W4): `tests/test_hash_policy_b1_b6.py:906-939` — the three new cases (unreadable,
directory, fifo) in both modes, each checking rc 1, one named refusal starting
`STEP 6 REFUSED: the model checkpoint`, no traceback, the earlier canonical file retired with its
bytes intact. The fifo case runs under a 45 s time limit (a block is a gate failure). One mutant
per case, each red for its own case only:
`MT4_blocking_open` (`:281-284`, O_NONBLOCK removed → the fifo case blocks),
`MT5_unhashable` (`:285-291`, the open-error refusal removed → the unreadable case tracebacks),
`MT6_noregcheck` (`:292-294`, the regular-file test removed → the directory case tracebacks).

## 2. FIX A3 — the post-load B5 comparison is gated again (B5POST)

`tests/test_hash_policy_b1_b6.py`:

- `B5_SWAP_CHILD` (`:119-140`): a child that runs Step 6 with `load_model_from_sidecar` wrapped so
  that, on entry, it replaces the checkpoint (which passed the boundary hash) with a loadable
  foreign file of other bytes, then calls the real loader. Deterministic stand-in for the A4 swap,
  in-process, loadable (s66x's A4 "foreign" shape).
- `test_B5_postload_swap` (`:942-978`, gate `B5POST`, registered `:1279`): rc 1, one refusal
  starting `STEP 6 REFUSED: the model checkpoint loaded` (the post-load wording), no traceback, the
  earlier canonical file retired, no ledger.
- Mutant `MB5_postload` (`:297-299`): only the post-load `if ck_sha != want:` comparison removed;
  the swapped foreign checkpoint then votes (rc 0) and the gate goes red.

## 3. FIX A5 — the harness refuses by its named fail-closed path, not a traceback

`scripts/diagnostics/e2e_vote_harness.py`:

- `_harness_ck_refusal(e)` (`:693-699`): the Step 6 checkpoint refusal as a `HarnessError`
  ("checkpoint refused by Step 6: …"), so the entry point's existing `[H6] FAIL-CLOSED` path exits
  2 with the named line.
- `build_generator` (`:711-713`): `except getattr(pg, "_CheckpointIdentityRefusal", ())` next to
  the existing `NNNormalisationError` catch.

Gated (G6CK): `tests/test_e2e_vote_harness.py` `g6_ck_refusal` (`:461-520`), registered `:1528`:
a models copy whose sidecar names other checkpoint bytes — (a) in-process `H.main` raises the
named `HarnessError`; (b) the harness CLI subprocess exits 2 with `[H6] FAIL-CLOSED:` and no
traceback; (c) control: the matching identity runs. Mutant M26 (`:1423-1425`): the translation
re-raised raw → `_CheckpointIdentityRefusal` escapes → the gate goes red.

## 4. FIX A7 — wording and the MQ4 mutant

- `tests/test_hash_policy_b1_b6.py:270-276`: MT1/MT2 mutant reasons now say the kill is
  `rc -11`, a segfault, on the CPU-forced suite env (`S88_FORCE_LGBM_CPU=1`,
  `CUDA_VISIBLE_DEVICES=""`) too — not only on OpenCL. (Measured: rc -11, no Python exception, in
  the suite's own env; the child log shows the loader still initialises LightGBM's gpu backend in
  that env, so the earlier "on the OpenCL backend" phrasing understated where it happens.)
- `tests/test_hash_fields_b7_b9_b10_b11.py:1050-1055`: s66x's MF2 shape added to the B9 mutant
  table under Beta Q14's name, `MQ4_FIFO_HASH` (the regular-file test also lets FIFOs through).
  Confirmed: only the `fifo_writer` case kills it. Kill attributions (measured, this suite's own
  lane run): `MQ5_DRAIN` is killed by the `regular` case ("returned null, want 909a…"), because it
  returns null for every source; `MG2_NO_REGCHECK` is killed by `dev_zero` (timeout). Neither kill
  needs the fifo_writer case. These correct the R2 READY §4.

## 5. Test results (CPU only, per-lane clones, side by side)

Lanes: A/B/C = fresh `git clone --shared` at `d6b4235` + the five setup patches +
`HASH_R3_FIX_20261202.patch` (every edited file `cmp`-equal to this worktree — the apply proof).
Logs under `/mnt/scratch/s67f_lanes/logs/`; copies of the cited logs are kept in this worktree's
git-ignored `logs/s67f_lanes/` with the same sha256.

| Lane | Suite | Result | Log sha256 |
|---|---|---|---|
| A | `test_hash_policy_b1_b6.py --jobs 6` | **12/12 gates PASS; 48/48 mutants red** | `6f8a1ef6…39c6` |
| A2 | `test_hash_policy_b1_b6.py --only W4,B5POST --jobs 6` (final reason strings) | **2/2 gates PASS; 8/8 mutants red** | `9643348c…48aa` |
| B | `test_hash_fields_b7_b9_b10_b11.py --out /mnt/scratch/s67f_lanes/fields_out_s67f` | **7/7 gates PASS; 41/41 mutants KILLED** | `5bf10768…1aee` |
| C | `test_e2e_vote_harness.py` | **16/16 gates pass; 18/18 mutants killed** (M26 red) | `fd1c390b…86ed` |

Worktree smoke runs before the lanes (targeted, not the record): B5POST+W4 gates
(`logs/s67f_lanes/s67f_quick_b5post_w4.log`, sha `d09fa689…8bc5`); W4 mutants
(`s67f_quick_w4_mut.log`, sha `fb8777e9…3fd8`); B5POST mutant (`s67f_quick_b5post_mut.log`, sha
`fcd07d2f…fea0`).

s66x's reproducers, run verbatim against this worktree (copies under
`docs/drafts/hash_policy_v1/r3fix/repro_s66x/`, outputs under `…/r3fix/out/`):
- r1 (`out/r1_s67f.out`, sha `371b98a6…1448`): all 12 current-code rows now refuse by name with no
  traceback, the earlier file retired; the four pre-R2 rows keep their old shape (traceback /
  45 s timeout / rc -11) — the direct before/after table.
- r3 (`out/r3_MS1..MS4_s67f.out`, sha `48e6db1a…`, `77a8b087…`, `56613e1f…`, `e84b64fb…`): MS1/MS2 still survive B5/W3/W4 (expected — those gates no longer claim
  the post-load site); r3plus (`out/r3plus_MS1..MS4_s67f.out`, sha `ad0ff72c…`, `8a23062e…`, `6584f86d…`, `24e84b8a…`; this agent's extension, same script with `B5POST` added) shows
  MS1 killed by the new gate (`B5POST FAIL (killed): swapped checkpoint: rc 0` — the mutant votes
  with the swapped foreign checkpoint); MS3 survives (the post-load check catches the near-miss);
  MS4 (boundary removed, control) reds W4.
- r5 (`out/r5_s67f.out`, sha `2a99397b…c085`): 30/30 flake runs of the fifo_writer child; MF1 and MF2
  killed by the fifo_writer case.
- r6 (`out/r6_s67f.out`, sha `6781613f…9de4`): foreign identity → rc 2, `[H6] FAIL-CLOSED`, no traceback;
  matching identity → rc 0.

## 6. s66x findings, each marked

| Finding | Status |
|---|---|
| A1 unreadable/directory checkpoint tracebacks, earlier pool kept | FIXED (FIX A1) |
| A2 FIFO at the checkpoint path hangs Step 6 | FIXED (FIX A2) |
| A3 the post-load B5 comparison has no gate | FIXED (FIX A3, gate B5POST + mutant MB5_postload) |
| A4 swap between boundary hash and load: segfault | RECORDED, not fixed (C4, TODO line 51). See FOR BETA 4 |
| A5 e2e_vote_harness uncaught _CheckpointIdentityRefusal | FIXED (FIX A5) |
| A6 a bad upstream config drops the whole config | RECORDED, not fixed (pre-existing). See FOR BETA 5 |
| A7 wording: MT1/MT2 reasons, MQ4 missing, kill attributions | FIXED (FIX A7) |

## 7. FOR BETA

1. **The checkpoint boundary now refuses every checkpoint it cannot hash, not only bytes that
   differ** (`prediction_generator.py:282-308`, `:422-456`): unreadable, a directory, a FIFO, any
   non-regular file → one named `STEP 6 REFUSED:` line, the earlier canonical file retired, exit 1,
   both survivor_source modes, without ever opening the file blocking (the B9 emit check's
   O_NONBLOCK + regular-file pattern). A missing checkpoint keeps the W3 path exactly
   (`BundleError`/`FileNotFoundError` swallowed, the loader's `FileNotFoundError` leads to the
   "no model was loaded" refusal). The signal-gate skip is untouched.
2. **Behavior note (edge):** a checkpoint read error that is not one of the named refusals (an
   `OSError` mid-hash, a non-path `checkpoint_path`) now propagates as a traceback from
   `__init__` instead of R2's blanket swallow. Observable shape equals pre-R2 (traceback, rc 1,
   no refusal, no retirement), which also swallowed at the boundary and let the loader raise.
   An unimportable `models.inference_bundle` is now refused by name instead of the pre-R2
   post-load refusal — same refusal family, earlier and with a clearer message.
3. **The post-load B5 comparison is gated again** (B5POST, `tests/test_hash_policy_b1_b6.py:940-979`):
   a loadable foreign checkpoint swapped in after the boundary hash is refused with the post-load
   wording, and the single-site mutant `MB5_postload` that removes only that comparison goes red.
4. **A4 / C4 is open and recorded, not fixed** (TODO line 51): the post-load
   `_loaded_checkpoint_sha256` still re-reads the checkpoint and the factory still re-reads the
   sidecar. s66x measured on the R2 code, on the CPU-forced env: a truncated swap between the
   boundary hash and the load segfaults (rc -11, no Python handler can catch it); a loadable
   foreign swap is refused by the post-load check. The B5POST case above relies on the post-load
   check firing for the loadable case; the truncated case stays C4.
5. **A6 is recorded, not fixed** (pre-existing): `PredictionConfig.from_json` catches only
   `FileNotFoundError` and `JSONDecodeError` for the upstream read (`prediction_generator.py:162-170`);
   any other error escapes, `main()` prints a warning and runs with code defaults — so a run whose
   `--config` parsed is silently voted with default k and exits 0. Behavior identical pre-R2.
6. **The harness CLI now exits 2 with `[H6] FAIL-CLOSED:`** (not rc 1 with a traceback) when the
   sidecar's `step5_identity.checkpoint_sha256` does not match the checkpoint
   (`scripts/diagnostics/e2e_vote_harness.py:693-699,711-713`). This is a behavior change the R2
   fix caused by making the constructor raise; the R3 fix gives it the harness's own fail-closed
   shape.
7. **MQ4 is in the B9 mutant table** (Beta Q14's name, s66x's MF2 shape,
   `tests/test_hash_fields_b7_b9_b10_b11.py:1050-1055`); only the fifo_writer case kills it. The
   R2 READY §4 kill attributions were wrong and are corrected here (measured): `MQ5_DRAIN` is
   killed by the `regular` case, `MG2_NO_REGCHECK` by `dev_zero`.

Landing list: `prediction_generator.py`, `scripts/diagnostics/e2e_vote_harness.py`,
`tests/test_hash_policy_b1_b6.py`, `tests/test_hash_fields_b7_b9_b10_b11.py`,
`tests/test_e2e_vote_harness.py`. Nothing in the owner-by-hand set; no forbidden files touched
(not `tests/test_item4_step2_reach.py`, `tests/test_item4c_history_binding.py`,
`tests/test_step23_runtree_endpoints_build.py`, `agents/`, `agent_manifests/`, `miner/`).
