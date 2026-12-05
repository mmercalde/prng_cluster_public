# ATTACK 2 · Grading link + W2, after fix pass 1 (s11f) · 2026-11-28

Team Alpha attack agent s11f. I wrote none of this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-204153-s11f_gradeattack2`, main `435a46b`.
**Nothing was committed or pushed. Nothing was launched** (no pipeline, no WATCHER, no relay, no
real run). No GPU (`CUDA_VISIBLE_DEVICES=""` on every python run), no rigs, no ssh. The main tree
was only read. Synthetic draws only; no draw value was read or printed. No tracked file was edited
after setup. No `data/` dir here. `TMPDIR` and all run outputs are in
`/mnt/scratch/tfm_worktrees/sub/s11f_out/`, outside the worktree.

## Prior record

### Searches run (this worktree)

1. `/bin/grep -rlniE 'dry.?run.*(grade|pool_grades)|pool_grades.*dry|correction lineage.*(grade|seal)|frozen_check.*exact|predecessor_sha256.*(grade|seal)|unhashable'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   → 2 files: `PROPOSAL_Unified_Agent_Context_Framework_v3_2_8.md` (run-ID "lineage") and
   `exchange/to_beta/X-CACHE-POLICY_R1_ALPHA_REVIEW_REQUEST_cache_policy_v4.md`. I read the hits.
   Both are keyword collisions, not about this link.
2. `/bin/grep -rniE 'dry.?run|correction|lineage|exact' docs/drafts/grading_v1/*.md`, and
   `grep -n 'dry.run'` in the plan. The plan has no dry-run hit. The READY files' hits are the
   `exact` rule (`READY_GRADING_CODE_20261128.md:69-70`, `READY_GRADING_FIX1_20261128.md:82`) and
   schema §4 (`READY_GRADING_FIX1_20261128.md:37`).
3. Read in full:
   - the fix report `READY_GRADING_FIX1_20261128.md`;
   - the first attack `…/20261128-183614-s11d_gradeattack/docs/drafts/grading_v1/ATTACK_GRADING_20261128.md`
     and its scripts;
   - owner records `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` and
     `OWNER_RULING_architecture_reference_20261128.txt` (main tree);
   - Beta `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 (main tree);
   - `docs/DATASET_PUBLICATION_SCHEMA_v1.md` §4;
   - the plan's prior record, which covers the full required scope for this link.

### What already records the subject

| Record | What it says |
|---|---|
| `READY_GRADING_FIX1_20261128.md` deviation 3 (`:81-93`) | The `exact` shortcut: if the grading version's predecessor is the producer's dataset, only its own `published_utc` decides. Limit: a deleted version file cannot be seen. |
| same, B3 (`:150-170`) | The counter moves only on a grade this run wrote (`grade_new`). |
| `docs/DATASET_PUBLICATION_SCHEMA_v1.md:94-111` (§4) | A correction opens a new lineage whose first version has `predecessor_sha256: null`. The old lineage is kept, never deleted. |
| `ATTACK_GRADING_20261128.md` N1 | Torn ledger line. Status, still open. |
| `chapter_13_diagnostics.py:1121,1151` | `--dry-run` is documented as "Generate but don't save". |

### Labels

| Item | Label |
|---|---|
| B4 dry run writes the grade; the miss never moves the counter | NEW (a hole in the B3 fix) |
| B5 `exact` shortcut grades a pool sealed after its draw was published, across a correction lineage | NEW (the `exact` rule is ALREADY RECORDED at `READY_GRADING_FIX1:81-84`; that it misses an earlier lineage is not recorded) |
| N1 torn ledger line | ALREADY RECORDED (`ATTACK_GRADING` N1) — status |
| NOTES n1-n6 below | NEW, not breaks |

### Not searched

The host outside the named trees, ser8 archives, the private repository, project files not in the
repository, rigs.

## Deviations from the brief, said first

1. I saved the probe script as `attack_s11f/attack2_grading.py.txt`, not `.py`, so the record keeps
   its evidence without adding an untracked `.py` (Gate 22 reds on stray untracked `.py`). To run
   it, copy it to a `.py` outside the worktree.
2. `tests/test_grading_code_gates.py` needs `--out`. My first background call left it out (rc 2,
   usage). I reran it with `--out` outside the worktree. That rerun is the result below.

## Setup

- Copied byte for byte from `/home/michael/tfm_worktrees/sub/20261128-194800-s11e_gradefix_r2`,
  using `git status --porcelain -uall` without `data/`. That is 19 files: 3 modified `.py`,
  `pool_contract.py`, 2 tests, 13 drafts.
- Every sha256 equals the landing list in `READY_GRADING_FIX1_20261128.md`. The READY file itself is
  "this file" in that list; here it is `382eed76…`.
- After all runs I checked again: every hash still matches (`SHA_OK`, diff against the landing
  list).
- `git status` shows only those files and the new `attack_s11f/` and this report. No live
  `optuna_studies/` file is newer than the start marker.

## BREAKS

### B4 · class 1 · a Chapter 13 `--dry-run` writes the grade, so that miss never moves `consecutive_misses`

**Fact.**
- `--dry-run` runs `generate_diagnostics` (`chapter_13_diagnostics.py:1200`).
- In sealed mode that calls `grade_sealed_ledger` (`:209`), which appends the new grades to
  `pool_grades.jsonl` (`pool_contract.py:828-829`). Only then does the dry-run branch return without
  saving diagnostics (`chapter_13_diagnostics.py:1213-1218`).
- The next real run on the same version finds that grade already written, so `grade_new` is False
  (`:223`) and the counter is left as it was (`:644-645`).

So that `GRADED_MISS` moves the counter zero times. B3's rule was one move per target draw.

**Repro** (`attack_s11f/attack2_grading.log` `[P1]`). The setup: v1 has dates 0-29, a record is
sealed for the next midday with a missing pool, v2 = v1 + that draw, and the previous counter is 4.

| Run | Grades | Counter |
|---|---|---|
| Control: real run only | `GRADED_MISS` | 4 → 5 |
| `--dry-run` first | `GRADED_MISS`, already written by the dry run | 4 (nothing saved) |
| then the real run | `GRADED_MISS`, not new | 4 → **4** |

The same thing happens if anything in `generate_diagnostics` after `:209`, or in the save, raises.
The grades are on disk, but `.previous_diagnostics.json` is not.

**Limit.**
- Legacy is not affected. It has no grade file; a dry run then a real run moves the counter once.
- The grade itself is right, and `summary_current` still counts it.
- What is wrong is the counter, which drives the regime-change triggers. In this test it misses a
  draw that was in fact a miss.

**Measurement that settles it.** The dry run must not append to `pool_grades`. Two ways: pass a
no-write flag into `grade_sealed_ledger`, or let `grade_new` mean "not yet counted". Then rerun `[P1]`:
the counter should go 4 → 5 after the dry run and the real run.

### B5 · class 1 · the `exact` shortcut grades a pool sealed after its draw was published, when the producer is the first version of a correction lineage

**Fact.** When the grading version's `predecessor_sha256` equals the record's `dataset_sha256`, the
frozen check uses only the grading version's own `published_utc` and skips the publication records
(`pool_contract.py:658-661`). The reason given is "the producer's version lacks it; its ancestors
are subsets".

That holds inside one lineage. It does not hold across lineages. Schema §4 says a correction opens a
new lineage with `predecessor_sha256: null`, and the old lineage stays on disk
(`docs/DATASET_PUBLICATION_SCHEMA_v1.md:101-108`). The old lineage can already hold the target.

**Repro** (`[P2-exact]`). All versions are in one publication directory:

| Step | Time | Content |
|---|---|---|
| L001 v0 | t0 | dates 0-29 |
| L001 v1 | t1 = 14:00Z | v0 + target T. **T is now published.** |
| L002 v1 (correction, predecessor null) | 15:00Z | one old value corrected, no T |
| Step 6 seals on L002 v1 | gen = 16:00Z | target T, the next draw after its history, so the B2 check passes |
| L002 v2 = L002 v1 + T (predecessor L002 v1) | 18:00Z | the pointer's target |

Chapter 13 sealed run → `[('GRADED_HIT', 'exact')]`.

Control `[P2-null]`: the same, except the grading version's predecessor is null. That takes the
publication-records path, which finds L001 v1 at or before gen holding T → `ERROR_NOT_FROZEN`. The
publication records needed to refuse the grade were on disk. The shortcut did not read them.

**Limit.**
- It needs a correction lineage that starts behind the old head: its first version lacks a draw the
  old lineage had already published. The schema allows this, and a human opens it.
- After that, it is the normal flow: Step 6 runs on the current pointer, and Chapter 13 grades the
  next version.
- If grading happens two or more versions later, the records path catches it.

**Measurement that settles it.** Run the publication-records check in the `exact` case too. It is
cheap there, because only files published at or before gen are read. Rerun `[P2-exact]`: it should
give `ERROR_NOT_FROZEN`, and G35-G39 should stay green.

## What held (with what was run)

| Probe | Result | Where |
|---|---|---|
| `tests/test_grading_link.py` (all gates, `GRADING_SELFTEST_DIR` outside) | 41 passed, 0 failed, rc 0 | `attack_s11f/suite_link_summary.log`; full log `s11f_out/logs/suite_link.log` `f327d890…` |
| `tests/test_grading_code_gates.py --out <outside>` | ALL PASS, ALL MUTANTS KILLED, rc 0 | `suite_codegates_summary.log`; full `s11f_out/logs/suite_codegates.log` `f07b67eb…` |
| B1 re-check `[A1]` (s11d script, unchanged, sha `c2a72568…`) | late seal → `ERROR_NOT_FROZEN` | `s11d_attack_grading.log` |
| B2 re-check `[A2a]`, `[A2b]`, `[A2c]` | `ERROR_TARGET_MISMATCH` ×3 | `s11d_attack_grading.log`, `s11d_attack_a2c.log` |
| B3 re-check `[A3a]` rerun, `[A3b]` back-fill | counter unchanged on the second look | same |
| N2 `[A5]` | `ERROR_SEAL_UNPROVEN`, not final | same |
| B3 + N2 chain `[P6]`: v2 has no `published_utc` → unproven; rerun; v3 = the same draws rewritten (new sha, has `published_utc`); rerun | counter 4, 4, **5**, 5: one move, on the version that first grades it | `attack2_grading.log` |
| s11d `[HOLD?]` set (bool value, changed producer value, gen == pub, `+05:00` offsets, 20× one value, target in history, duplicate key, the same line twice) | all as in s11d | `s11d_attack_grading.log` |
| class 2: Step 6 default (G19), Chapter 13 legacy (G17), orchestrator legacy (G18) | pass | suite |
| class 2 by reading: B2 refusal and N7 sit inside `--seal-pool-ledger` / `args.survivors_scored`, both off by default (`prediction_generator.py:1309-1312,1361-1385`) | held | — |
| class 3: scored with another `--survivors-forward` file `[S1]`; config scored without the flag `[s2a]` (exit 2); config + flag `[s2b]`; `{"rows":…}` `[S4]` (exit 1); `--schema-check fail` `[S3b]` (exit 1) | held | `s11d_attack_step6.log`, `s11d_attack_s2.log` |
| B2 at seal time `[S5]` (two bad targets) | exit 5, nothing sealed | `s11d_attack_step6.log` |
| N7 (G40) | exit 2 | suite |

Commands (from `/mnt/scratch/tfm_worktrees/sub/s11f_out`, `W` = this worktree, torch venv):

- `GRADING_SELFTEST_DIR=$PWD/work_suite TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES="" python3 -u $W/tests/test_grading_link.py`
- `TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES="" python3 -u $W/tests/test_grading_code_gates.py --out $PWD/work_codegates`
- `TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES="" PYTHONPATH=$W python3 -I attack/attack2_grading.py $W $PWD/work_a2`
- `… PYTHONPATH=$W python3 s11d_scripts/attack_grading.py $PWD/work_r1`
- `… PYTHONPATH=$W python3 s11d_scripts/attack_a2c.py $PWD/work_r2`
- `GRADING_SELFTEST_DIR=$PWD/work_s6 … python3 s11d_scripts/attack_step6.py $W`
- `GRADING_SELFTEST_DIR=$PWD/work_s2 … python3 s11d_scripts/attack_s2.py $W`

The suites ran one after another.

## NOTES (do not count)

- **N1 (status).** A torn ledger line is still `[A4] BREAK` (`s11d_attack_grading.log`).
- **n1 · torn last line in `pool_grades.jsonl`.** `_read_grades` raises (`pool_contract.py:789`), so
  every later Chapter 13 sealed run stops with rc 2 (`[P4]`). It needs an outside event, like N1.
  The fix is the same: skip or repair a torn last line, or write `\n` first.
- **n2 · one hand-written ledger line whose `target.date` is a list** gives a `TypeError` in
  `first_line.setdefault` (`pool_contract.py:730-731`). Chapter 13 exits 99 and writes no grades for
  any line (`[P3]`). Step 6 cannot write such a line.
- **n3 · B2 counts producer rows, not distinct keys** (`pool_contract.py:391`). A producer file that
  lacks one earlier draw gives `ERROR_TARGET_MISMATCH`. Add one repeated row and the position check
  passes; in `[P5]` the grade then stopped at `ERROR_SEAL_UNPROVEN` only because there were no
  records. By index, `seq[len(history)]`, it is the right slot, so this is not a wrong-target count.
  It needs a malformed producer dataset; the grader checks for duplicate keys in the grading version
  only (`:609`).
- **n4 · a back-fill of a draw older than the history turns a still-open pool into final
  `ERROR_TARGET_MISMATCH`** (`[P6b]`: unproven on v2, then mismatch on v3). This follows the B2 rule
  as built: the producer's history is no longer the full prefix. It drops a grade; it counts nothing
  wrongly. The owner may want to know, given the real schedule gap at 2019-01-25 midday
  (`READY_GRADING_FIX1:107-111`).
- **n5 · Step 6 hashes the history file at seal time** (`prediction_generator.py` `_seal_records`,
  `PC.sha256_file(history_path)`), not when it read it. If the file changes during the run, the sha
  names other bytes. The grader then fails closed (`ERROR_STALE`, or the target is found in the
  producer). This needs an outside writer.
- **n6 · with no model loaded, Step 6 scores by the feature mean** (`prediction_generator.py:937-939`,
  older code). The sealed record carries `model_type: fallback_mean`, so it is not silent. It is the
  same for both survivor sources.

## Files written (untracked, new)

`docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md` (this file) and `docs/drafts/grading_v1/attack_s11f/`:

| File | sha256 |
|---|---|
| `attack2_grading.py.txt` | `96f01f55…` |
| `attack2_grading.log` | `d18f9bd6…` |
| `s11d_attack_grading.log` | `c1c0acd6…` |
| `s11d_attack_a2c.log` | `6475a740…` |
| `s11d_attack_step6.log` | `07a0e7c6…` |
| `s11d_attack_s2.log` | `1a73c150…` |
| `suite_link_summary.log` | `e25f1f3f…` |
| `suite_codegates_summary.log` | `001592ed…` |
