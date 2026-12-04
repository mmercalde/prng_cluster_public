BREAK: 2   WEAK: 3   NOTE: 7

# ATTACK s90ax-attack on s90a-practice-lib (2026-12-04)

Build under attack: worktree `20261203-211756-s90a-practice-lib`, base `f66b534`, uncommitted.
The four landing files were copied into this worktree (sha256 library `7af5e62d...`, test
`e1109982...`, the same as the report). CPU only, synthetic specs only. No commit, push, pipeline,
relay, GPU or rig. No real draw read.

| # | Class | Where | One line | Likelihood in real use |
|---|---|---|---|---|
| 1 | BREAK | `scripts/practice/practice_streams.py:828`, `:816-818`, `:831` | A `controls` link inside an existing truth folder is followed, so the controls are written into `predictions/` (or anywhere, /tmp too) | Low: needs a link already in the truth folder |
| 2 | BREAK | `scripts/practice/practice_streams.py:747-755`, `:825` | `--workspace data/daily3.json` is accepted and creates a directory at the dataset default path of `digit_sequential_sieve.py:200` | Low: a typo or a bad copy of the path |
| 3 | WEAK | `tests/test_practice_streams.py:472-510`, library `:773-774` | No gate covers the holdout split on a two-session stream; a mutant that swaps midday and evening passes 30/30 gates | Medium as a test gap; the build's code is right today |
| 4 | WEAK | `scripts/practice/practice_streams.py:750-752` (`is_real_stream_path` per-file loop) | Dropping the per-file real-stream check passes 30/30 gates (it is shadowed by `d == rs["data"]`) | Low: double protection, but the claim that it is tested does not hold |
| 5 | WEAK | `scripts/practice/practice_streams.py:769` | `fsync` can be dropped with 30/30 gates passing; the report lists it as part of `_create` | Low |
| 6 | NOTE | `scripts/practice/practice_streams.py:737-762` | A link inside the workspace that points at the truth folder is not refused; the learner then sees the truth | Low |
| 7 | NOTE | `scripts/practice/practice_streams.py:825-832` | Not atomic: a failure after `ws.mkdir` leaves a workspace and no manifest; one case (a regular file named `controls`) crashes with a traceback instead of REFUSED | Low |
| 8 | NOTE | `scripts/practice/practice_streams.py:737-832` | Check-then-write race: the folders are resolved once, then written by path; a component swapped for a link in between is followed | Very low (needs a concurrent actor) |
| 9 | NOTE | `scripts/practice/practice_streams.py:855-857` | A bad spec file (not JSON) gives a traceback and rc 1, not `REFUSED` and rc 2 | Low |
| 10 | NOTE | `tests/test_practice_streams.py:669-681` | After the landing commit the default-path gate compares against HEAD, which then contains the landing, so it stops proving anything about `f66b534` | Certain after commit; harmless |
| 11 | NOTE | `tests/test_practice_streams.py:658-666`, `:563-564` | The opt-in gate excludes all of `scripts/practice/`; the test leaves links to the repo root and `predictions/` under `data/practice_selftest/` on every run | Medium (litter); low (blind spot) |
| 12 | NOTE | landing list | The design note is landed too; the brief did not ask for it, but it is the branch's own record with a header note only | - |

No default-path difference was found (attack point 2): `git diff --stat HEAD` is empty in both
worktrees, the build adds only untracked files, and nothing outside `scripts/practice/` and the
test names the tool.

## Claims re-checked (attack point 1)

| Claim | Result |
|---|---|
| Gates 30/30 | Reproduced: `30/30 gates pass, 1.5 s` (`data/attack/gates.log` in this worktree) |
| Mutants 49/49 | Reproduced: `MUTANTS 49/49 killed by their credited assertion; 12.4 s` (`data/attack/muts.log`) |
| Library lines 1-661 byte for byte except `26a27,38` | Reproduced: `diff` of `f2c3b1e:scripts/practice/practice_streams.py` head 661 against the build's head 673 prints only `26a27,38` |
| Design note: header note only | Reproduced: diff starts `2a3,10` |
| No tracked file touched | Reproduced: `git diff --stat HEAD` empty |
| Real-stream names from sources | Reproduced: `scripts/stage_release.py:59-62`, `chapter_13_diagnostics.py:75`, `miner/dataset_authority.py:68,72,77` match the guard; the main checkout root holds `daily3.json`, `daily3_current.json`, `daily3_midday.json`, `daily3_evening.json`, a version file and `predictions/`, all covered |
| Negative holdout refused | Holds: `_check_int` lo=0 (`:137-140`) |
| Holdout keeps true time order | Holds in code: 3-day two-session stream, holdout 1 holds out `2020-01-03 evening` while the file order ends with midday. Not gated (finding 3) |

## Details

### 1. BREAK: planted `controls` link writes into a real-stream path

`check_output_dirs` resolves the two folders only. The pre-write check uses `os.path.lexists(d / name)`
with `name = "controls/daily3_shuffled.json"` (`:816-818`), which follows the `controls` component.
`(tr / CONTROLS_DIR).mkdir(exist_ok=True)` (`:828`) accepts a link to a directory, and `_create`
(`:831`) uses `O_EXCL`, which only refuses a link at the last component. So:

```
mkdir -p data/attack/A/vault predictions
ln -s "$PWD/predictions" data/attack/A/vault/controls
python3 -I scripts/practice/practice_streams.py --spec data/attack/spec.json \
  --workspace data/attack/A/ws --truth-dir data/attack/A/vault --controls-seed 3
rc=0
ls predictions/  ->  daily3_shuffled.json  daily3_uniform.json
```

The brief (point 3) says never write to `predictions/`; the same link to `/tmp` also bypasses the
outside-data rule. Fix in one line: resolve and check every file's parent (or refuse a `controls`
that exists and is a link) before the write.

### 2. BREAK: a folder named like the dataset file is accepted

The real-stream check tests the folder itself only against `predictions/` and `data/` (`:748`), and
the files under it (`:750-752`); it never asks whether the folder's own name is a `daily3*.json`
name directly under `data/`.

```
python3 -I scripts/practice/practice_streams.py --spec data/attack/spec.json \
  --workspace data/daily3.json --truth-dir data/attack/B/vault
rc=0
ls -ld data/daily3.json  ->  drwxrwxr-x ... data/daily3.json   (holds daily3_practice.json)
```

`data/daily3.json` is the default draws path of `digit_sequential_sieve.py:200`, one of the names
the guard itself lists (`:703`). No file is overwritten (if the file exists, `mkdir` crashes with
FileExistsError, a traceback rather than REFUSED), but the path is now a directory, and that sieve's
default read fails. Repro artefact removed after the check. Fix in one line: apply
`is_real_stream_path` to each folder and each of its ancestors as well.

### 3. WEAK: holdout session order is ungated

Mutant X1, added to this worktree's copy of the test only:
`return (rec["date"], _SESSION_TIME_ORDER[rec["session"]])` ->
`return (rec["date"], (1 - _SESSION_TIME_ORDER[rec["session"]]) if _MUT_HIT("X1") else 0)` (`:774`).
`PRACTICE_MUTANT=X1 python3 -u tests/test_practice_streams.py` -> `30/30 gates pass`. Under X1 a
holdout of 1 on a two-session stream holds out midday of the last date and publishes the evening
draw that comes after it: the learner sees a later draw than the held-out one, which would inflate a
hit-rate measurement on the held-out draws. `test_write_split` and `test_cli` use midday-only specs
(`:477`, `:613`). Fix: one two-session holdout assertion.

### 4. WEAK: per-file real-stream check untested

Mutant X2: `if is_real_stream_path(d / f):` -> `if _MUT_HIT("X2") and False:` (`:751`). 30/30 gates
pass. With `d` strictly inside `data/` (or refused as `data/` itself), the file names
`daily3_practice.json` etc. can never be a real-stream path, so the loop is dead today. Not a safety
loss; the report's statement that the file check is part of the tested guard does not hold.

### 5. WEAK: fsync untested

Mutant X3: `os.fsync(f.fileno())` -> `_MUT_HIT("X3")` (`:769`). 30/30 gates pass. Expected: a
crash test is out of proportion; listed so the report does not count it as gated.

### 6. NOTE: workspace link to the truth folder

`mkdir -p data/attack/D/ws; ln -s ../vault data/attack/D/ws/peek`, then a run with truth
`data/attack/D/vault`: rc 0, and `ls data/attack/D/ws/peek/` lists `TRUTH_DO_NOT_FEED_TO_PIPELINE.json`,
`FULL_STREAM_...`, `manifest.json`. Same for stale files: a pre-existing workspace keeps whatever it
held (`old_truth.json` stayed). The brief says the workspace gets only what a real learner sees; the
tool writes only that, but does not refuse a non-empty workspace. Fix: refuse a workspace that exists
and is not empty.

### 7. NOTE: partial writes

Workspace file is written before the truth files (`:829-832`), manifest last. A crash or ENOSPC in
between leaves a workspace with no manifest; a rerun is refused (`exists`), which is safe, but the
orphan workspace is silent. Repro of one uncaught case: truth folder with a regular file `controls`
-> `FileExistsError` traceback, rc 1, empty `ws/` left behind (`lexists("controls/x")` is False
through a file, so the pre-check misses it).

### 8. NOTE: check-then-write race

Folders are resolved in `check_output_dirs` and the writes use those resolved strings
(`:825-831`); a directory swapped for a link in between is followed. Not reproduced; needs a
concurrent actor.

### 9. NOTE: bad spec file

`echo 'not json' > bad.json` -> `json.decoder.JSONDecodeError`, rc 1 (`:855-857` catch only
`PracticeSpecError`). Nothing is written, so no safety loss.

### 10. NOTE: default-path gate after commit

`PRACTICE_PRISTINE_REV` defaults to HEAD (`:672`). Before the commit it proves the build touches no
tracked file; after the commit HEAD contains the landing and the gate compares the tree to itself.
The report's hand-run pristine-copy check (`diff -rq`) is the proof against `f66b534`; it is not in
the suite. The brief asked for "a test against a pristine copy of HEAD"; the gate uses `git diff`,
not a copy.

### 11. NOTE: opt-in gate scope and test litter

`git grep ... ":!scripts/practice"` (`:662`) excludes the whole folder, so a later runner placed in
`scripts/practice/` that wires the tool into a step is not seen. Each test run leaves
`pred_link -> <repo>/predictions` and `repo_link -> <repo>` under `data/practice_selftest/`
(`:563-564`; visible in the build's `git status -uall`), and `data/` is not git-ignored. A recursive
tool that follows links (rsync -L, `find -L`) on `data/` would walk the whole repo.

### 12. NOTE: scope

Changed beyond the brief: the design note lands (header note only) and a `--holdout` option is new
(report labels it NEW). Both are inside the build's purpose; nothing in Steps 0-6, WATCHER or the
loop is touched.

## Evidence in this worktree

`data/attack/` (untracked): `gates.log`, `muts.log`, `muts/mutants_report.json`,
`mut_X1.log`, `mut_X2.log`, `mut_X3.log`, repro folders A-F. The X1-X3 mutants were applied to a
copy of the test that was then restored from the build (sha256 `e1109982...`). The temporary
`predictions/` and `data/daily3.json` created by the repros were deleted.
