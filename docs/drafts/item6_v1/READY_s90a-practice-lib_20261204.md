# READY: practice-stream library on main as an opt-in tool (task s90a-practice-lib, 2026-12-04)

Agent s90a-practice-lib (Team Alpha build agent). Worktree on `f66b534` (HEAD), everything
uncommitted. Source: `origin/practice-streams` `f2c3b1e`. CPU only, synthetic data only. No GPU,
no rig, no real draw read, no relay run, no commit, no push.

## Prior record

Searches run (worktree at `f66b534`):

| Command | Scope | Hits read |
|---|---|---|
| `git diff --stat $(git merge-base HEAD origin/practice-streams) origin/practice-streams` | branch | 4 files: the library, its test, its mutant runner, the design note |
| `grep -n -i practice` | `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md` | reconciliation `:70`, `:81`, `:149`, `:154`, `:170`, `:213`; Beta R2 `:39`, `:54`, `:61` |
| `git grep -n -i -c` for `practice_streams`, `practice stream`, `PRAC-[0-9]`, `practice_vault` | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*` (via `TB_RULING_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/` | hits only in TODO, drafts and exchange (listed below); none in the catalog, TB rulings, proposals, chapters, audits, BACKLOG, LEADS |
| `git log --oneline -S practice_streams --all` | all refs | `f2c3b1e` (branch WIP), `76234eb` (switch-check records), `c513ffc` (Beta R2) |
| `sed -n 150,170p docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`; `sed -n 80,130p scripts/stage_release.py` | K6 layout, K3 guards | K6 row `:160` |
| `git grep` for `outcome_known*.jsonl`, `"daily3*.json"`, `data/daily3` | `*.py` | real-stream names, see "What changed" |

Documents that already decide, authorise, schedule or record the subject:

- Owner 2026-12-03 20:40, "And it needs landed!": `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md:5`.
- Reconciliation section 12, row "Practice-stream library": "Rebuild as an opt-in tool; keep full stream, truth and seeds outside the learner's workspace", review "After commit for the isolated tool" (`:213`); build order row 5 (`:149`); branch record 21/21 gates, 37/37 mutants (`:70`).
- Beta X-SELFPLAY-DESIGN R2 Q4 (`docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:54`): opt-in tool; generator-side outputs outside the learner's workspace; K6 design for released draws; after commit for the isolated tool, before commit for verifier or launch changes in any route that counts. `:61`: TODO `:82` row to record the library; K6, PRAC-3, PRAC-4, scout, item 8 placement stay open.
- `docs/TODO_CONSOLIDATED.md:84` item 8: "LIBRARY BRANCH-BUILT, UNLANDED"; Q1 yes, Q2-Q5 not asked; placement is the owner's.
- K6 layout: `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:160` (`data/practice/<stream_id>/` root, `data/practice_vault/<stream_id>_CONTAINS_UNSEEN.json` outside the root). K3 runs practice streams only: `scripts/stage_release.py:34-36`, `:94-111`.
- Switch inventory of the branch CLI: `docs/drafts/loop_v1/SWITCH_CHECK_20261123.md:475-477`, `:2413-2415` (`--spec`, `--out-dir`, `--controls-seed`, "not registered").
- Design note (branch): `f2c3b1e:docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md`, owner questions section 9.

Each item this report raises:

| Item | Label |
|---|---|
| Port the library to main | ALREADY RECORDED (reconciliation `:149`, `:213`; owner `:5`) |
| Workspace / truth-folder split | ALREADY RECORDED (Beta R2 Q4 `:54`; reconciliation `:213`) |
| Refusal of a truth folder inside the workspace or on a real-stream path, links resolved | NEW (the task's build point 2; no record names the check) |
| No write to predictions/, daily3 files, the outcome-known log | NEW as a check in this tool; the same intent is in K3's guards (`scripts/stage_release.py:94-111`) |
| `--holdout` (last N draws kept out of the workspace) | NEW |
| Merging the branch's mutant runner into the one test file (in-memory mutants) | NEW (task rule: one test file) |
| SWITCH_CHECK rows `:475-477`, `:2413-2415` now stale (`--out-dir` gone) | NEW (open point 3) |
| K6, PRAC-3, PRAC-4, scout, sbi, item 8 placement | ALREADY RECORDED, out of scope (TODO `:84`) |
| Nothing here changes a ruling | - |

Not searched: the host, ser8 archives, the private repository, project files outside the repository
(the project notes of 11-21, 11-24, 11-27, 11-29 named in reconciliation `:11`), `logs/` (git-ignored,
not in this worktree).

## What changed

Three new files; no tracked file is touched.

### `scripts/practice/practice_streams.py` (864 lines; branch 708)

- Lines 1-661 of the branch file (spec, calendar, raw streams, construction, controls, rung 0,
  `pm_tight_spec`) are carried over byte for byte, except two rules added to the docstring:
  P6 opt-in (`:27`) and P7 two folders (`:28-33`), and a run line (`:35-38`). `diff` against
  `f2c3b1e` shows only `26a27,38` in that range.
- The writing section is rewritten (`:675-864`):
  - `WORKSPACE_FILE`, `TRUTH_FILE`, `FULL_STREAM_FILE`, `MANIFEST_FILE`, `CONTROLS_DIR` (`:689-693`).
  - Real-stream names (`:695-705`): `<repo>/predictions/` (holds the outcome-known log,
    `chapter_13_diagnostics.py:75`, `scripts/stage_release.py:60-62`); `daily3*.json` directly under
    `<repo>` (alias, pointer, candidate pointer, version files, session files:
    `miner/dataset_authority.py:68-79`, `scripts/stage_release.py:59`,
    `docs/DATASET_PUBLICATION_SCHEMA_v1.md:24-26`); `daily3*.json` directly under `<repo>/data`
    (`digit_sequential_sieve.py:200`). The test checks these names against those files.
  - `PracticePathError` with a `rule` field (`:708`): `real_stream`, `outside_data`, `overlap`, `exists`.
  - `is_real_stream_path` (`:727`), `check_output_dirs` (`:737`): both folders resolved with links
    followed, then refused if either is, holds or sits in a real-stream path or is `data/` itself;
    if either is not strictly inside `<repo>/data` (the branch's never-/tmp rule, kept); if the truth
    folder equals, sits inside or holds the workspace.
  - `_create` (`:764`): `O_CREAT|O_EXCL`, fsync. An existing file or a planted link is never
    followed or overwritten.
  - `split_published` (`:777`): the last `holdout` draws in true time order are held out; refuses a
    holdout that leaves nothing published.
  - `write_practice(spec, workspace, truth_dir, controls_seed=None, holdout=0)` (`:790`): checks the
    folders first (`:799`), builds everything in memory, refuses any target that already exists
    (`:816`), and only then creates folders and files. Workspace: `daily3_practice.json` only
    (published draws, daily3 shape). Truth folder: the full stream, the truth file (spec with seeds,
    per-draw rows), `controls/` (shuffled and uniform, built on the full stream), `manifest.json`
    (every sha256, holdout, held-out keys, spec).
  - `main` (`:836`): `--spec`, `--workspace`, `--truth-dir`, `--holdout` (default 0),
    `--controls-seed`. A refusal prints `REFUSED: ...` on stderr and exits 2. Stdout carries file
    names, hashes and counts, never the spec or seeds.
- Imports are unchanged from the branch (stdlib, numpy, `prng_registry`). It imports nothing from
  Steps 0-6, WATCHER or `miner/`.

### `tests/test_practice_streams.py` (947 lines)

One file: the branch test and the branch mutant runner (`tests/mutate_practice_streams.py`, not
landed) merged, with mutants applied in memory as in `tests/test_outcome_known_k125.py` (no mutant
.py written). A mutant is KILLED only if its text occurs once, the mutated code ran (`_MUT_HIT`),
and its credited gate failed on its credited tag.

- 21 branch gates kept (`:121-445`); `test_write_and_calendar_file` split into `test_calendar_file`
  (`:445`) and the new writer gates.
- New gates: `test_write_split` (`:472`), `test_refuse_truth_in_workspace` (`:521`),
  `test_refuse_real_stream` (`:543`), `test_refuse_outside_data` (`:575`), `test_no_clobber` (`:586`),
  `test_cli` (`:609`), `test_real_stream_names_from_sources` (`:634`), `test_opt_in_no_importer`
  (`:658`), `test_default_path_unchanged` (`:669`).
- Mutants (`:685`): the branch's PM1-PM37 except PM24 (it mutated the removed single `out_dir`
  check; its job is now done by PW3), and PW1-PW13 for the new code.

### `docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md` (431 lines)

The branch design note, with one note added at the top (`:3-9`) saying section 2.3's single
`out_dir` is superseded and naming the new flags.

## Test counts

Run on VM 101 venv, CPU only, 2026-12-03 (local), `-u`, mutants 10 workers in parallel.

| Run | Result | Evidence (worktree `data/practice_selftest/evidence_20261203/`) | sha256 |
|---|---|---|---|
| Gates | **30/30 pass**, 1.4 s | `gates.log` | `47cb76b205f1e3e04e20983f81e6e0aa086c8d504a7594e2df2c4035f2a9df0b` |
| Mutants | **49/49 killed** by their credited assertion, 12.4 s, every credited gate passing unmutated first | `mutants.log`, `mutants/mutants_report.json` | `3ff2e197...1b87`, `e30bb4d9...9df0b` |

Hashed sources of that run: library `7af5e62d9c312c6fcc89e229706cd9cc01133814f71fe17bece1a9b7bd7087b9`,
test `e1109982aebb5c90897cf9db965073a86b18f00a28048da983f931bd1b83dff3`. The design note was edited
after the run (header only; no test reads it).

Branch record for comparison (not re-run there): 21/21 gates, 37/37 mutants. Here: the same 21 gate
bodies (one split in two), 36 of the 37 branch mutants, and 13 new.

Two negative checks of the repo-state gates, run by hand: a probe file `tests/_optin_probe.py`
containing `import practice_streams` turned `test_opt_in_no_importer` red (`[A-OPTIN] named by:
['tests/_optin_probe.py']`), then was deleted; `PRACTICE_PRISTINE_REV=HEAD~1` turned
`test_default_path_unchanged` red (names the two docs changed by `f66b534`).

Two test faults found and fixed during the build, both in the test, not the library: mutant PW11's
anchor had the wrong indent (NOT APPLIED), and PW13 could not reach `main` in a subprocess (moved the
refusal case in-process). A relative `PRACTICE_SELFTEST_DIR` gave relative link targets; WORK is now
resolved.

## Proof the default path is unchanged

1. `git diff --stat HEAD` is empty; `git status --short` shows only untracked paths (below).
2. Pristine copy: `git archive HEAD | tar -x` into a scratch folder, then
   `diff -rq --no-dereference <pristine> . -x .git -x data`: the only differences are
   `docs/drafts/masking_v1`, `scripts/practice`, `tests/test_practice_streams.py` and two git-ignored
   `__pycache__` folders from running the tests. Scratch copy deleted afterwards.
3. Gate `test_default_path_unchanged` (`tests/test_practice_streams.py:669`) repeats check 1 against
   `PRACTICE_PRISTINE_REV` (default HEAD) inside the suite, allowing differences only in the three
   landing files, and checks no file of that revision is missing.
4. Gate `test_opt_in_no_importer` (`:658`): `git grep --untracked` finds no file outside the tool and
   its test (docs, data, logs excluded) that names `practice_streams` or `scripts/practice`. So no
   Step 0-6 script, WATCHER, agent manifest or loop code imports or calls it.

## Open points

1. **Controls and holdout.** The controls are built on the full stream and stored in the truth
   folder. To run a control as a learner dataset, someone must publish its first part to its own
   workspace; no tool does that yet. Flag-selectable alternative if wanted: write each control to its
   own workspace with the same holdout.
2. **K6 integration not built.** The workspace holds one daily3-shape file, not the publication
   schema (version files, pointer, lineage, ledgers) that K3 `scripts/stage_release.py` reads. Feeding
   `stage_release --source vault:` from the truth folder's full stream is K6 work (TODO `:84`).
3. **Switch inventory stale.** `docs/drafts/loop_v1/SWITCH_CHECK_20261123.md:475-477`, `:2413-2415`
   and the unlanded registry patch list `--out-dir`; the flags are now `--workspace`, `--truth-dir`,
   `--holdout`, `--controls-seed`. Not edited (a draft record of another task).
4. **Paths are relative to the repository the file sits in.** Run from a worktree, the real-stream
   guard protects that worktree's `predictions/` and `daily3*.json`, not the main checkout's. Both
   folders must be inside that worktree's `data/`, so a write cannot reach the main checkout either.
5. **`data/` is not git-ignored in this repository** (`git check-ignore data/x` returns nothing). Test
   scratch and evidence under `data/practice_selftest/` show as untracked `?? data/`. They are not part
   of the landing. The evidence is in this worktree only; copy it before the worktree is removed if it
   is to be kept.
6. **Untracked .py sensitivity.** Until committed, the new .py files are untracked; the Phase-4
   coexistence gate (Gate 22) reds on stray untracked .py (memory note). Run that gate after the commit.
7. **Review class.** Beta R2 Q4 puts the isolated tool "after commit". Any later change that wires it
   into a verifier or launch path for a run that counts is "before commit".
8. **Owner questions not touched:** practice Q2-Q5 and item 8's placement stay with the owner.

## Landing file list

```
$ git status --short
?? data/
?? docs/drafts/masking_v1/
?? scripts/practice/
?? tests/test_practice_streams.py
```

`git diff --stat` against HEAD is empty (all new files are untracked). Files to land (do not add
`data/`, and add this report):

```
docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md         (this report)
docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md       431 lines
scripts/practice/practice_streams.py                             912 lines (after fix pass 1)
tests/test_practice_streams.py                                  1166 lines (after fix pass 1)
```

Not landed: `tests/mutate_practice_streams.py` from the branch (merged into the test file).

## Fix pass 1 (task s90af-fix, 2026-12-03, from attack s90ax)

Attack report: worktree `20261203-215033-s90ax-attack`,
`docs/drafts/item6_v1/ATTACK_s90ax-attack_20261204.md` (2 BREAK, 3 WEAK, 7 NOTE). Fixed here:
#1, #2, #3, #6, #7, #9, #10, #11. Not now (owner list): #4, #5, #8, #12. Same rules as the build
brief: no commit, push, pipeline, relay, GPU, rig or real draw. Base still `f66b534`.

### Per finding

| # | Class | What changed | Gate (fails on the old library) | Mutant (killed) |
|---|---|---|---|---|
| 1 | BREAK | New `check_output_tree` (`scripts/practice/practice_streams.py:770-797`), called for both folders in `write_practice` before the exists check and before any write (`:850-851`). Refuses `link`: the folder as given is a link (`:779`), or anything at any depth under the existing folder is a link (`os.walk`, `followlinks=False`, `:786-790`). A link is never followed; the planted `controls` link is refused. | `test_refuse_links` (`tests/test_practice_streams.py:698`) `[A-LINK-CTRL]` (controls link to a decoy folder, and to `predictions/`), `[A-LINK-TREE]`, `[A-LINK-AT]` | PW17 (given link), PW18 (walk) |
| 2 | BREAK | `check_output_dirs` applies `is_real_stream_path` to each folder and every folder above it (`:752-757`), so `data/daily3.json`, `data/daily3.json/sub`, `<repo>/daily3.json/x` are refused `real_stream`, existing or not, before any filesystem write. A folder at or under any existing plain file is refused `not_a_folder` (`:781-783`), not a mkdir traceback. | `test_refuse_dataset_named_folder` (`:762`) `[A-REAL-NAME]` (pure checks; the test never creates a `daily3*.json` name); `test_refuse_not_a_folder` (`:747`) `[A-NOTDIR]` | PW15, PW16 |
| 3 | WEAK | Test only: a 4-day midday+evening stream; holdout 1 must hold out the last evening and publish that date's midday; holdout 3 must hold out the evening before, then the last midday and evening (`tests/test_practice_streams.py:532-550`). | `test_write_split` `[A-HOLDOUT-2S]` (passes on the old library, which was right; it is the missing gate) | PW14 = attack mutant X1 (swap midday/evening in `_chrono_key`) |
| 6 | NOTE | A link inside the workspace (to the truth folder or anywhere) is refused by the same walk (#1). A workspace that already holds entries is accepted and said so: the manifest records them as `workspace_preexisting` (`:862-864`) and the CLI prints `NOTE: the workspace already held N other entries, which the learner also sees: [...]` on stderr (`:900-903`). | `test_refuse_links` `[A-LINK-TREE]` (`ws/peek -> ../vault3`); `test_cli` `[A-WS-PRE]`, `[A-CLI-NOTE]` | PW18, PW21, PW22 |
| 7, 9 | NOTE | #7: a sub-folder an output needs (`controls/`) that exists and is not a folder is refused `not_a_folder` before anything is written (`:791-796`). #9: `main` turns an unreadable or non-JSON spec (`OSError`, `ValueError`) into `PracticeSpecError`, so both print `REFUSED:` and exit 2 (`:892-895`). A JSON spec that is not an object was already refused by `_merge` (`:125-126`). | `test_cli` `[A-NOTDIR]` (plain file `controls`: rc 2, no workspace created, truth folder unchanged), `[A-CLI-SPEC]` (not-JSON and missing spec: rc 2, nothing written) | PW19, PW20 |
| 10 | NOTE | `PINNED_BASE = "f66b534"` (`tests/test_practice_streams.py:832`); `test_default_path_unchanged` compares against it, not HEAD (override `PRACTICE_PRISTINE_REV`). Before the landing commit it compares the working tree to `f66b534` and checks no file of `f66b534` is missing. After the landing it finds the first commit adding the library, asserts that commit descends from `f66b534`, and checks what that commit itself changed, so later commits on main do not turn it red. This report was added to `LANDING_FILES` (`:74-76`). | `test_default_path_unchanged` `[A-PRISTINE]` | (repo-state gate; no library mutant) |
| 11 | NOTE | With no `PRACTICE_SELFTEST_DIR`, scratch is `tempfile.mkdtemp(prefix="practice_selftest_tmp_", dir=<repo>/data)` and is removed at exit (`atexit`, `:47-66`); `data/` itself is removed again if the run created it. The mutant runner's children get folders inside that temp folder; the mutant report is printed (`MUTANTS_REPORT_JSON`) and written to disk only when `PRACTICE_SELFTEST_DIR` is given. Also narrowed the opt-in grep exclusion from all of `scripts/practice/` to the library file only (`:824`), the blind spot in the same note. | Checked: after the gate run, the 9-mutant run and the final run, `ls -a data` shows only `practice_selftest` (the build's evidence plus this pass's evidence, below); a run in a scratch clone with no `data/` left none. | - |

One existing assertion changed: `test_no_clobber` (`:635`) now accepts `link` as well as `exists` for a
planted link at the workspace file, because the new tree check runs first and names it a link. It
is still refused and the decoy is still checked unchanged. PW7 (exists check removed) is still
killed by the second-run case of the same gate.

### Gates fail on the old library

Scratch clone at `f66b534` with the old library (sha256 `7af5e62d9c31...`, the attacked one) and the
new test: `29/33 gates pass`; failing: `test_cli` (`JSONDecodeError` traceback, #9),
`test_refuse_links` `[A-LINK-CTRL]` (#1), `test_refuse_not_a_folder` `[A-NOTDIR]` (#2/#7),
`test_refuse_dataset_named_folder` `[A-REAL-NAME]` (#2). The #3 gate passes on the old library (the
code was right; the gate was missing) and kills X1. Scratch clone deleted.

### Final counts (one run, gates and mutants side by side, CPU only)

| Run | Result | Evidence (worktree `data/practice_selftest/evidence_fix1_20261203/`) | sha256 |
|---|---|---|---|
| Gates | **33/33 pass**, rc 0 (30 + 3 new) | `gates.log` | `7a90ebd72193e60ad08299959a133164a376b916417919d4ed459f980c0394ae` |
| Mutants | **58/58 killed** by their credited assertion, 12.8 s, rc 0 (49 + PW14-PW22) | `mutants.log` | `c657bf4cf91397cd4c18563a27132f755cd05e862083e8a074064d7b2f2e28d1` |

Sources of that run: library `873df1601662d9f28af6ca47bd52d81c08440e6b7b9c16bb6d47c252dc98cd08`
(912 lines), test `b735ac5414ac69c44224dc05ad9cc7350587ae2fe5b4f1939d0427d8698d0e48` (1166 lines). No
other suite was touched (only these two files changed), so no other suite was run.

### Not fixed (open points)

- **#4** per-file real-stream check in `check_output_dirs` is dead today (shadowed by the `data/`
  checks), so no mutant on it can be killed. Owner list: not now.
- **#5** `fsync` in `_create` is not gated; a crash test is out of proportion. Not now.
- **#8** check-then-write race: the folders are checked, then written by path; a component swapped
  for a link in between by a concurrent actor is followed. Closing it needs `openat`-style
  directory-fd writes. Not now.
- **#12** scope: the design note lands with a header note only, and `--holdout` is new. Not now
  (owner decides).
- The build's earlier evidence folder `data/practice_selftest/evidence_20261203/` still holds the
  old run's `pred_link` and `repo_link` links (litter from before #11). Left as cited evidence of
  the build report; it is not part of the landing. Delete it with the worktree, or copy the logs
  first.
- Pre-write checks still do not make the write atomic: a failure after the first file (ENOSPC, a
  kill) leaves a partial workspace with no manifest; a rerun is refused `exists`. Part of #7 that
  was not in the fix list.

### Landing file list after fix pass 1

```
$ git status --short
?? data/
?? docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md
?? docs/drafts/masking_v1/
?? scripts/practice/
?? tests/test_practice_streams.py
```

`git diff --stat` against HEAD (`f66b534`) is empty: all files are new and untracked. Land these
four (not `data/`):

```
docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md         (this report)
docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md       431 lines (unchanged by this pass)
scripts/practice/practice_streams.py                             912 lines
tests/test_practice_streams.py                                  1166 lines
```

## Fix pass 2 (gate A-PRISTINE)

Task s90g-gatefix, in the combined landing folder `land-s90` (uncommitted, base `f66b534`). Test
file only; no product code changed (library sha256 unchanged,
`873df1601662d9f28af6ca47bd52d81c08440e6b7b9c16bb6d47c252dc98cd08`).

**Why.** The old `test_default_path_unchanged` required every tracked file outside the landing list
to match `f66b534`. In the combined tree it was red because the other s90 builds change six other
files (`docs/drafts/item6_v1/PROOF_S90_COMBINED_20261204.md`; `/mnt/scratch/s90p/logs/A_new_practice_gates.log`
line 38). That check goes red whenever main moves and does not test the practice library.

**What the gate checks now** (`tests/test_practice_streams.py:866`, tag `[A-PRISTINE]` kept):

1. (`:883`) every file on the landing list is absent at the pinned base (`git cat-file -e
   f66b534:<path>` fails), so the landing adds files and edits none; and every listed file exists
   in the tree as a regular file.
2. (`:880`) the list is exactly `scripts/practice/practice_streams.py`,
   `tests/test_practice_streams.py`, `docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md`
   and this report (`EXPECTED_LANDING`, `:839`, checked against `LANDING_FILES`, `:76`); and
   (`:896`) every file under `scripts/practice/` (tracked, or untracked and not ignored) is on the
   list, so an added file there fails the gate.

Files outside the list are no longer compared. That no file outside the tool names it stays the
separate gate `test_opt_in_no_importer` `[A-OPTIN]`, unchanged. `PRACTICE_PRISTINE_REV` still
overrides the base; with it set to `HEAD` before the landing commit the gate passes (the files
are untracked at HEAD). The post-commit branch of the old gate (`_landing_commit`) is removed: the
`cat-file` probe at the pinned base holds before and after the commit.

**Mutants.** No library mutant was credited to the old check (row 10 above: "repo-state gate; no
library mutant"). Four repo-state mutants are added (`:1091`), applied inside the gate by
`_r_mut(id)` (`:844`), with no library text (old text `None`; loader `:89`, runner `:1157`):

| id | Breaks | Result |
|---|---|---|
| PR1 | a landing-list file is an edit of a file the base already tracks: the probe runs against a real git tree equal to `f66b534` plus `tests/test_practice_streams.py`, written by `_scratch_base_with` (`:849`) to a scratch object folder under the temp scratch (git alternates; the repo's objects, index and refs are not written: `git count-objects` 5138 before and after) | KILLED [A-PRISTINE] |
| PR2 | a file added under `scripts/practice/` that is not on the list | KILLED [A-PRISTINE] |
| PR3 | a landing-list file not delivered to the tree | KILLED [A-PRISTINE] |
| PR4 | the landing list allows a fifth file | KILLED [A-PRISTINE] |

**Runs (combined tree, `land-s90`, CPU only, no real draws; nothing left under `data/`):**

| Run | Result | Log | sha256 |
|---|---|---|---|
| Old gate text (before the edit), `--only test_default_path_unchanged` | **FAIL**, rc 1, same six files as the combined proof | `/mnt/scratch/s90g/logs/old_gate.log` | `3b3904ea56d5b9effe86bbea835d604a51d81ae6067752b038ed7a69f38c41fe` |
| New gate, `--only test_default_path_unchanged` | **PASS**, rc 0 | `/mnt/scratch/s90g/logs/new_gate.log` | `7ea5801ba1f4dcf9cc16d217250eb15e4b106dbd94ba7cdc6b5410e1da43e1f5` |
| Gates (all) | **33/33 pass**, rc 0 | `/mnt/scratch/s90g/logs/gates.log` | `6f202526c34feab3cdb21467b2ea0dfcb4d76ad8bde72d4739de53bc23a401e8` |
| Mutants, `--mutants --workers 10` | **62/62 killed** by their credited assertion, 12.6 s, rc 0 (58 + PR1-PR4) | `/mnt/scratch/s90g/logs/mutants.log` | `d35ce706ce7cb2d09d8340355ac37835801548f56158240d75f4751b0ddecb42` |

The old gate text is kept for comparison at `/mnt/scratch/s90g/test_practice_streams_OLD.py`
(sha256 `b735ac5414ac69c44224dc05ad9cc7350587ae2fe5b4f1939d0427d8698d0e48`).

New `tests/test_practice_streams.py`: 1214 lines, sha256
`84fc7109d4d5f02479dc27878e5933e85e3e4624d55fcbe2901271bd6f2ab8b7`.
