# PROOF FIXUP RERUN 2026-12-02 (s62p)

Fresh-copy rerun of the two suites the s62f fixup changed (`tests/test_ll6_inference_bundle.py`,
`tests/test_why_report_flags.py`, plus the mutants runner `tests/why_flags_mutants.py`). No code
written. Tree A = `d6b4235` + the three batch patches + the s62f fixup patch; tree B = clean
`d6b4235`. One suite at a time per clone; A and B side by side.

## Prior record

**1. Searches run** (this worktree, HEAD `d6b4235`, which equals the main tree's HEAD this
session). Scope `SC="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
docs/LEADS.md"`, plus `docs/exchange` searched separately with `-r` (with `/bin/grep`):

```
for P in "s60p|s62f|s62p" "PROOF_FIXUP|proof fixup" \
         "test_ll6_inference_bundle|step6_cli_default_output_identical_to_base" \
         "test_why_report_flags|argv_builders_unchanged|why_flags_mutants" \
         "STEP23_BATCH_V2|WATCHER_HANDDOWN_V2|HASH_POLICY_COMBINED"; do
  /bin/grep -l -i -E -- "$P" $SC; /bin/grep -rl -i -E -- "$P" docs/exchange; done
/bin/grep -rl -i -E "STEP23_BATCH_V2|WATCHER_HANDDOWN_V2|HASH_POLICY_COMBINED|s60p|s62f|PROOF_FIXUP" docs/drafts/
/bin/grep -n -i -E "step23|step 23|batch v2|watcher handdown|hand-down" docs/TODO_CONSOLIDATED.md
```

Also read this session: `CLAUDE.md` and `AGENTS.md` (in full), the s60p proof
`PROOF_STEP23_AND_HASH_20261202.md` (in the s60p worktree, outside the repo) §4/§5, the s62f fixup
record `READY_PROOF_FIXUP_R1_R2_20261202.md` (in the s62f worktree, outside the repo), the four
patch files themselves (sha256 checked), and the owner ruling
`~/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt`
(read-only; verbatim: "lets fix the two known step 2-3 faults- first.").

**2. Documents found that decide, authorise, schedule or record the subject**

| Subject | Where |
|---|---|
| R1 and R2 charged to the build: what fails, the fix form demanded, the targets (A: 14/14 + 13/13, 32 passed, 25/25; B: same as s60p phase B = 14/14 + 13/13, 32 passed) | s60p `PROOF_STEP23_AND_HASH_20261202.md` §4 R1, R2 and §5 phase-B column (worktree `/mnt/scratch/tfm_worktrees/sub/20261202-141227-s60p_freshproof/`, outside the repo) |
| The fixup itself: tests only, two files, +113 −4, its apply chain and its green runs | s62f `READY_PROOF_FIXUP_R1_R2_20261202.md` §1-4 (worktree `/home/michael/.local/state/api-agents/worktrees/20261202-165612-s62f_prooffixup/`, outside the repo) |
| The three batch patches and their sha256s | s57f `READY_STEP23_BATCH_20261202.md`, s58h `READY_HASH_POLICY_COMBINED_20261202.md` (worktrees, outside the repo); sha256s re-verified live before apply (below) |
| Owner ruling ordering this work | `logs/e2e_session/OWNER_RULING_step23_faults_first_20261201.txt` (main tree `logs/`, read-only) |
| The two touched tests are Beta-reviewed | `docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md`; `X-BENCHING-SWITCH_R1_BETA_REVIEW.md`; `X-W2-HOOK_R1/R2_BETA_REVIEW.md`; `X-W3-BINDING_R2_BETA_REVIEW.md` (searches above) |
| TODO: the "step23" rows are the old Brief-I closure report, not this subject; no entry records the batch/fixup work | `docs/TODO_CONSOLIDATED.md` (search above) |

**3. Labels for what this report raises**

| Item | Label |
|---|---|
| This rerun's measurements (apply result + six suite runs) | NEW |
| R1/R2 fixes exist and are owed; the four patches and their sha256s | ALREADY RECORDED (s60p §4 R1/R2; s62f READY §1-4; s57f/s58h READYs) |
| Expected results | ALREADY RECORDED (task brief; s62f READY §2; s60p §5) |
| B's `why_flags_mutants` run (not run in s60p phase B) | NEW (diligence run; green 25/25) |
| Changes a ruling | none |

**4. Not searched:** the host beyond the reads named here; ser8 archives; the private repository;
project files outside the repository (except the named scratch-worktree records, where this
subject's records live).

## 1. Apply result

Two fresh clones of `~/distributed_prng_analysis` (HEAD `d6b4235`) under
`/mnt/scratch/s62p_proof/lanes/{A,B}`, each `git checkout --detach d6b4235` →
`d6b4235afb8c6c5e517feef090001e995c928f65`. Setup log: `/mnt/scratch/s62p_proof/setup.log`.

sha256 checks before applying — all four match the task's stated prefixes:

| Patch | sha256 | Apply (A) |
|---|---|---|
| `STEP23_BATCH_V2_20261202.patch` | `22523545e49d…` (full `…7ff7c4a20`) | rc 0; the one recorded whitespace warning ("new blank line at EOF", `setup.log`; also recorded in s62f READY §3) |
| `WATCHER_HANDDOWN_V2_20261202.patch` | `17da80f28f9a…` | rc 0, clean |
| `HASH_POLICY_COMBINED_20261202.patch` | `3c9dacca69d6…` | rc 0, clean |
| `PROOF_FIXUP_R1_R2_20261202.patch` | `19528ea402b6…` | rc 0, clean |

A cross-checked against the s62f proof tree (built from the same four patches): tracked-modified
set identical (26 files), every modified file byte-identical, all 28 patch-new files present and
byte-identical. B: `git status` clean.

## 2. Runs

Standing s60p form (`lane.sh`, the job lists in `evidence_s60p/`), adapted to the task's
two-clone layout: torch venv, `CUDA_VISIBLE_DEVICES=""`, per-job `TMPDIR` on the big disk, SIGINT
reset before exec, `status_before/after` + rc + wall to `/mnt/scratch/s62p_proof/logs/`. Jobs
verbatim from the s60p job lists: `python3 -u -B tests/test_ll6_inference_bundle.py --out $O/ll6`;
`python3 -B -m pytest -q tests/test_why_report_flags.py --basetemp=$W/pt -p no:cacheprovider`;
`python3 -B -u tests/why_flags_mutants.py --out $O/wf_mut`. One suite at a time per clone; A and B
ran side by side.

| Suite | A (d6b4235 + 3 patches + fixup) | B (clean d6b4235) | Wall A / B | Log sha256 (A / B) |
|---|---|---|---|---|
| `test_ll6_inference_bundle.py` | **14/14 gates, 13/13 mutants killed**, rc 0 | **14/14 gates, 13/13 mutants killed**, rc 0 | 285 s / 279 s | `feb2b778…8897d` / `16b8e3b7…23f2ae` |
| `test_why_report_flags.py` (pytest) | **32 passed**, rc 0 | **32 passed**, rc 0 | 2 s / 2 s | `b0095116…d8020f` / `d3a918b4…65b1ab` |
| `why_flags_mutants.py` | **25/25 ok** (clean pass + mutants killed), rc 0 | **25/25 ok**, rc 0 | 24 s / 24 s | `cffd934e…4b60` / `cffd934e…4b60` (byte-identical) |

No reds: none of the six logs has a failing line (0 `[FAIL]`; the one `FAIL` grep hit per mutants
log is the mutant marker name `WFAIL` in the `[KILLED] WM4_reader_failure_raises … -> WFAIL`
line). Notes:

- A's ll6 detail carries `'hash_policy_inputs_present': True` (the R1 presence check fired; the
  printed detail is truncated at 400 chars by design, `tests/test_ll6_inference_bundle.py:67`,
  `gate()`), and `LL6.no_write_outside_out` is green with `changes: []` (the 54 status lines are
  A's static patch state). B's detail has no such key (no fixup in B), gate green as before.
- A's ll6 ran alone in its clone (the s62f lesson: a concurrent suite in the same tree reds
  `LL6.no_write_outside_out`); the lanes' other suites ran after ll6 finished (CHAIN.txt).
- B's mutants result is new diligence (s60p phase B did not run it); it is green and
  byte-identical to A's log — the fixup and the three patches touch nothing the mutants runner
  exercises differently.

## 3. Rules kept

No commit, push, pipeline, GPU (all runs `CUDA_VISIBLE_DEVICES=""`), no ssh, no Beta/Gemini
relay. Nothing written in `~/distributed_prng_analysis`, `~/miner_staging`, `/dev/shm/prng`.
Nothing deleted outside `/mnt/scratch/s62p_proof/`. This is a plumbing-fault proof; nothing here
says anything about TFM's hit rate.

GREEN
