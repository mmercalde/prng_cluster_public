# READY: the owner-notice writer's landing set on `aafa0c0` (s642a)

## Prior record

**Searches run** at `aafa0c0`, `grep -rlE -i -- "<term>" S`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` includes the requests):

| Term | Hits |
|---|---|
| `NOTICE-WRITER` | the request and Beta's review of this thread, `LEDGER.md`, `DEFERRED.md` |
| `owner_notice\.py`, `child_journal`, `NOTICE_WRITE_FAILED` | the request and the review only |
| `notice.writer` | the four above, and `docs/TODO_CONSOLIDATED.md` (row B176) |

**What decides this landing:** `docs/exchange/to_beta/X-NOTICE-WRITER_R1_ALPHA_REVIEW_REQUEST_owner_notice_writer.md` (rulings of 2026-12-22, file
hashes); `docs/exchange/from_beta/X-NOTICE-WRITER_R1_BETA_REVIEW.md` (no LIVE objection, four THEORETICAL); the brief's advisor ruling of
2026-12-23 11:17 AM (choice A as its own later item; the package lands as reviewed). Inputs: s602a's prep, s623a's runner, s632a's read of the review.

| Item | Label |
|---|---|
| The package, its limits, the rows' subjects | ALREADY RECORDED: the request, Beta's review, `DEFERRED.md` |
| Rows B205, B206, B207 | ALREADY RECORDED: request, "Prior record" |
| Row B209 (choice A) | NEW in the repository; ruling given in the brief |
| The runner's temporary folder names turn a package test red | NEW |
| CHANGES A RULING | none by this set. See "For the lead" 1 |

**Not searched:** the ruling file (RF, git-ignored, not in this worktree: every RF line number is copied from the inputs), VM101, SER8, the private
repository, project files not in the repository.

Base: aafa0c09e7b9eacc56762ff55225ef9f1540bbb7 (checked by the first command; main at launch, by the brief, is the same)
Proof folder: none (no proof was run). Scratch folder: `/home/michael/s642a_scratch/` on the Kamrui (388 MB). Remove at landing.
STOPPED-MEMORY: none.
Stopped on: nothing.

## The package

`package_nw_land.diff` is **unchanged**, byte for byte s602a's. `git apply --check` passes on `aafa0c0`, with the known warning "new blank line at EOF".
It adds four files and changes none. After applying it to an export of `aafa0c0`, each file has the hash in the "as landed" column of the request Beta
reviewed (lines 76-79 there):

| File | sha256 | Equal to Beta's |
|---|---|---|
| `utils/owner_notice.py` | `368aff6c87d3cb435d9d29e7344d3254b100a3e30c8d40a8a985af8ff158f4b3` | yes |
| `tests/test_owner_notice.py` | `b7733c3f5ebdef700fcb1696a1a5a8e01621ed02b9ff0831b3a9955488bcb84a` | yes |
| `tests/test_owner_notice_attack_s572a.py` | `8dbaf6471662de50b76a4a8a9208caf0c7f130775572d0ee58677c1d825e9b3a` | yes |
| `tests/test_owner_notice_attack_s581a.py` | `d23a5024892823f098580459174b3b601cff063ea4df74606800b29f5d29a9dc` | yes |

**What landed since `eb11b1b`** (B166 and the two exchange commits, 48 files): none is a package file, a file on the proof list, or one of the two main
files the package or its tests import directly (`utils/staged_label.py`, `pool_contract.py`). The one shared file is `docs/TODO_CONSOLIDATED.md`.

## The to-do edit (`todo_edit.diff`)

- New rows B205, B206, B207 and B209, after B201, four cells each.
- Row B166 said "this commit" twice; both are now `aafa0c0`. The second is the open note about `_D4_THIS_COMMIT`, which said "in the next commit".
  This landing is the next commit and does not do it, so the note now says "in a later commit (not part of the B205 landing)".
- The old "Brought current ... at this commit" line got `aafa0c0`; a new one stands above it.
- "this commit" now stands in one row only, B205. Fill in its hash at the next landing.
- Changed against `todo_rows.txt`: Beta's result, the limits as worded below, "the path check with the open" added to the raw-error list, B206's caller
  rules from Beta's review, and the memory-error questions moved from B206 to B209.

The landing check, run as the runner runs it, on a tree with the package and the to-do edit. Whole output (exit code 0):

```
NOTE C2 line 472: row says 'this commit': hash to fill in after landing
todo landing check: pass against base aafa0c09e7b9eacc56762ff55225ef9f1540bbb7
```

## The package's tests

Each file alone, pytest form, under the 4G limit through the runner's own scope function, about 20 GB available before each. Thread limits 2, no GPU.

| File | `aafa0c0` as it is | `aafa0c0` plus the tests, no module | With the package | Peak |
|---|---|---|---|---|
| `test_owner_notice.py` | not there (rc 4) | does not load (rc 2) | 23 passed | 38 MB |
| `test_owner_notice_attack_s572a.py` | not there (rc 4) | does not load (rc 2) | first run 1 failed, 17 passed, 1 xfailed; rerun with a short temporary folder **18 passed, 1 xfailed** | 253 MB |
| `test_owner_notice_attack_s581a.py` | not there (rc 4) | does not load (rc 2) | 19 passed, 2 xfailed | 37 MB |

**The one red:** `Holds::test_HOLD_special_files_refused_without_hanging`, `OSError: AF_UNIX path too long`. The test makes a Unix socket in the temporary
folder, and Linux limits a socket path to 107 bytes. My TMPDIR was 65 characters long. Measured on this test: 60 passes, 61 fails. It is the folder, not the module.
Expected failures: F9 (s572a), A2 and A4 (s581a). The counts equal s602a's on VM101. Output: `test_output/` in this folder on the Kamrui (not landed).

## The runner

**BASE_SHA to pass now:** `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`. s623a's runner would stop on it, because it holds `eb11b1b`.

| Change (`RUNNER2.diff`, against s623a's) | Why |
|---|---|
| `BRIEF_BASE` and the usage text are `aafa0c0` | the new base |
| Each file's TMPDIR is `OUT/t/<number>`, no longer `OUT/tmpd/<test name>` | with the old names, any OUT longer than 24 characters gave the red above |
| It stops before making anything if OUT is longer than 47 characters | 47 + 13 = 60, the measured limit |
| Comments and the warning name `todo_edit.diff` and this READY | `todo_rows.txt` is no longer used |

Not changed: the 27 list lines, the memory code, and the five `chk` hashes (all still right on `aafa0c0`). **BASE results must be made for `aafa0c0`:**
B166 changed code, so a cache for `eb11b1b` does not count. `bash -n` is clean. **The runner was not run;** of its new lines, only the 60-byte limit was measured.
Its scope function (4G limit, kill count, peak) did run here, around the tests above, and worked.

Command: `run_nw_proof.sh NEW_ROOT OUT aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`

## Stated limits

**Where they go:** here in full, and in short form in row B205. Not in the landing message (one line). These replace the wording in s602a's READY.
The first five are s632a's four limit sentences and its one wording fix, word for word:

1. **Q1:** "A seal notice read back from a file no longer carries the v1 key. Appended to another file that holds only the matching v1 line, it is written again. Callers build seal notices from the grade, also on a retry. And if someone who ignores the lock replaces the file during a call, `False` can be returned for a notice the new file does not hold: replace or rotate the file only while holding its lock."
2. **Q3:** "Nesting is counted in the bytes. A line that repeats a member name is skipped when any copy is deeper than 128 levels, even if the parser would keep a shallow one; the notice is then written again."
3. **Q5:** "A destination with close to a thousand missing folders gives a raw `RecursionError`; nothing is created." (B209 closes it.)
4. **G2, whole:** "A `MemoryError` in append's bracket scan, line building, write or sync steps leaves raw. The lock is freed. Whether the line was written is unknown to the caller; the next call settles it." (B209 closes it.)
5. **A4 (the wording fix):** "A path object whose `__fspath__` returns neither a string nor bytes gives a raw `TypeError`. Bytes give `NOTICE_BAD_PATH`."

Also limits, from Beta's review and the attack reports:

- **Q2:** a "file not found" error after the file was opened makes the reader return an empty list with no error (B209).
- **The reader's raw errors:** a memory or stack error in the path check with the open, the byte read, the bracket scan or the copy leaves raw (B209).
- **Q4:** output drops fields by name. A version file name or a digest inside an ordinary text field or a file-name field is shown (before anything displays notices; B206).
- **`child_journal`** is already shown on output, though the contract waits for K4's list (B209).
- **A2:** a folder above the parent, swapped after the check, sends the line and the lock into the swapped place.
- **A3:** these key spellings are not dropped: `versionid`, `versionId`, `SHA256`, `Sha256`, `line_sha256_2`, and an id used as a key.
- **F9:** `NOT_A_VERSION_NAME` keeps the label error, which holds the version id, as its context. Callers print the code only.
- **Near-empty caller stack:** a call made with about 15 frames or fewer left can give a raw error; no duplicate, no lock left held.
- **The v1 reader on main** has the deep-line hole of row B207; not touched.

**Would need a change to a file Beta reviewed, so not made:** the docstring of the A4 test (`tests/test_owner_notice_attack_s581a.py:160`) says
"non-string", which is wrong for bytes. Row B209 carries it. s602a's READY, a record Beta read, keeps its older G2 and A4 wording.

## Landing

`landing_paths.txt`: 13 paths. `git check-ignore --no-index -v` prints nothing for them; none is in `GOVERNED_FILES`, on the hand-landed list, or under
`miner/` or `agent_manifests/`. The lead first puts the 13 files in `~/tfm_worktrees/nw-land-20261223/` on VM101 (the two diffs applied to
`aafa0c0`, plus this folder). That folder is not on the Kamrui, so the command is untested. After a green proof, the owner runs:

```
cd /home/michael/distributed_prng_analysis && python3 /home/michael/distributed_prng_analysis/scripts/owner_land.py --worktree nw-land-20261223 utils/owner_notice.py tests/test_owner_notice.py tests/test_owner_notice_attack_s572a.py tests/test_owner_notice_attack_s581a.py docs/TODO_CONSOLIDATED.md docs/drafts/nw_landing_set_20261223/READY_nw_land.md docs/drafts/nw_landing_set_20261223/PROOF_LIST_NW.md docs/drafts/nw_landing_set_20261223/run_nw_proof.sh docs/drafts/nw_landing_set_20261223/RUNNER2.diff docs/drafts/nw_landing_set_20261223/package_nw_land.diff docs/drafts/nw_landing_set_20261223/todo_edit.diff docs/drafts/nw_landing_set_20261223/landing_paths.txt docs/drafts/nw_landing_set_20261223/SHA256SUMS -m "B205: the owner-notice writer utils/owner_notice.py with its three test files, as Beta read it (X-NOTICE-WRITER R1, no live objection); new rows B205, B206, B207, B209; row B166 gets its landing hash"
```

## For the lead

1. **Choice A and the 9:06 PM ruling.** The owner called g918a "the second and last fix round", and s632a says choice A needs the owner's yes. The brief calls
   the 11:17 AM ruling the advisor's. Row B209 says "advisor ruling"; add the owner's line if there is one.
2. **`_D4_THIS_COMMIT`** in `tests/test_discovery_boundary.py` is still open from B166 and is not in this set.
3. **The records Beta cites are not on main.** The request points to 15 records in `docs/drafts/notice_writer_landing_prep_20261223/`, a folder that is only in the
   review clone. This set does not hold them. Land them or keep that clone until they are kept elsewhere.
4. **Row B176** still lists "the notice writer" as left to do. I did not change it, because the brief names the rows to edit.
5. **Still the owner's to decide:** what a status page may show from a line the module did not write (s632a, question 2). It is noted in row B206.

Limits of this work: one machine (the Kamrui), Python 3.10; the other 24 proof lines were not run. Nothing here measures hit rate.
