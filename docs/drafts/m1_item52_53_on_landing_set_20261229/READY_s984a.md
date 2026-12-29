# READY s984a: items 52 + 53 ON, last correction (Beta R2 Q3): a failed look is not an absence

Base: 560bf5b6eccbfa47f76e50df03424f3808b762ad (worktree HEAD checked first: `560bf5b`)
Proof and scratch folders: `/tmp/s984a_trees.Phs3` (test trees `new`, `pkg`, `base`, work folders) and
`/tmp/pytest-of-michael/pytest-900`, `/tmp/pytest-of-michael/pytest-901` (the first two runs, before I set
`--basetemp`). All three were removed at the end of this job, each by its full name.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s984a_inputs`: rc 0, every file matches.

## Prior record

Searches run (worktree at 560bf5b plus the package, from the repo root):

    for p in "s984a" "STREAM_SETTINGS_UNREADABLE" "lexists" "X-M1-SEAL-ON"; do
      grep -rlF "$p" docs/PROJECT_FILE_CATALOG.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md \
        docs/exchange docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md; done
    grep -nE "item 5[23]|items 52" docs/TODO_CONSOLIDATED.md

Found:
- `docs/TODO_CONSOLIDATED.md:889`: items 52 and 53 were released for building and are off by default (owner 2026-12-27, 2:16 PM).
- `docs/exchange/LEDGER.md:218` and `docs/exchange/DEFERRED.md:87`: X-M1-SEAL-ON R1 (its Q2 link finding is deferred as theoretical).
- `docs/exchange/from_beta/X-M1-ITEM52_R1_BETA_REVIEW.md:71`: an earlier `lexists` exemption, in `chapter_13_diagnostics`, which is a different place.
- The R2 review itself (input `X-M1-SEAL-ON_R2_BETA_REVIEW.md`, Q3) and `ATTACK_s969a.md:89-96` (N2).
- No hit for `s984a` or for `STREAM_SETTINGS_UNREADABLE` in the tracked documents. The refusal exists only in the package code.

Labels:
- Q3, a failed look taken for absence in `stream_settings`: **ALREADY RECORDED** (Beta R2 Q3, LIVE). Corrected here.
- The separate-root link plus EIO inside `resolve`: **ALREADY RECORDED** (`ATTACK_s969a.md:89-96` N2; Beta R2 Q3 "Separate root"). Not worked on.
- Q1, a marker moved between the look and its opening: **ALREADY RECORDED** (Beta R2 Q1). Not worked on; it stays a stated limit.
- The deviation from point 1 (below): **NEW**. It is an implementation detail and changes no ruling.
- Nothing here **CHANGES A RULING**.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, and
`docs/drafts/` beyond this folder.

## What TFM can do with this that it cannot do now, and what turns it on

When the real stream is the source checkout itself, `create --real` no longer takes a passing read fault for a
missing file. Before, one such fault could do three things:
- write a null sum for an existing settings file into the marker;
- write a policy file into the source checkout;
- refuse correct, locally edited settings as `STREAM_SETTINGS_DIFFER`.

Now the same fault stops with `STREAM_SETTINGS_UNREADABLE` and nothing is copied. The next healthy `create` gives
the right record. Nothing else changes. The fix comes into play with `create --real` (real mode is off on main)
together with the package's switch for items 52/53. Nothing here measures hit rate.

## The points, one by one

1. **`samefile(root, src)` inside the existing handler.** Done, with one deviation, stated here plainly.
   - Line: `scripts/make_loop_workspace.py:242`, `same = _look(src) is not None and os.path.samefile(root, src)`.
   - The caller makes sure of `src` at `scripts/make_loop_workspace.py:304` (`source {src} is not a git checkout`
     refusal, after `src = os.path.realpath(a.source)` at :297), before the clone at :312.
   - **Why it is not a bare `samefile`:** the bare form broke `tests/test_loop_entry_real.py`. Its fixture's
     clone stand-in *moves* the source to the clone (`tests/test_loop_entry_real.py:61-64`, "one tree on the
     disk, not two"), so `src` is truly gone when `stream_settings` runs. The bare form then refused with
     `STREAM_SETTINGS_UNREADABLE: .../repo (FileNotFoundError)`: 2 errors (log `logs/loop_entry_real_new.log`;
     green on the package, `logs/loop_entry_real_pkg.log`).
   - The guard now uses point 2's rule on `src`: only `FileNotFoundError` at `lstat` means "gone, so not the same
     folder". Any other failure (EIO) raises into the handler and the job is refused. This costs no line more.
     A real `git clone` never removes its source.
2. **Only a name truly missing at `lstat` counts as missing.** Done.
   - New helper `_look`, `scripts/make_loop_workspace.py:225-230`: `os.lstat`, giving None only for
     `FileNotFoundError`. Every other `OSError` goes on to the existing `except OSError` at :268, which is
     `STREAM_SETTINGS_UNREADABLE`, and nothing is copied.
   - Line 247 (source-same branch): `want = None if _look(there) is None else Path(there).read_bytes()`. A read
     failure after a positive look, including a link that leads nowhere, raises and is refused, as before.
   - Line 251 (separate branch, the old line 243): the same helper, `(st := _look(there)) is not None and not
     stat.S_ISREG(st.st_mode)`. This takes no extra line: the walrus replaces the second `lstat`.
3. **"The stream lies in the source: compare nothing, copy nothing" stays.** Done.
   - Unchanged at :245-249 (`continue` before any compare or copy).
   - Tests `test_the_stream_in_the_source_checkout_itself_gets_nothing`,
     `test_the_source_checkout_is_left_alone_even_when_its_files_differ_from_the_clone` and
     `test_the_source_checkout_is_recorded_as_it_stands_and_left_alone` all pass.
4. **Limit of a dozen program lines.** Done: 9 program lines.
   - 6 new lines for the helper with its docstring, plus 2 blank lines.
   - 3 lines changed.
   - Q1 is not closed by these lines and stays a stated limit.
5. **Tests.** Done. One new parametrized test in `tests/test_create_real_stream_settings_s950a.py`,
   `test_one_failed_look_in_the_source_checkout_refuses_and_a_healthy_retry_is_right`, with Beta's four rows
   as cases:
   - `policy there`: one EIO at the policy's look.
   - `schedule there`: one EIO at the schedule's look. With the policy row, this covers "both files".
   - `folder look, policy missing`: one EIO at the look of the source folder.
   - `folder look, policy one newline more`: the same EIO, with the local policy edited.

   Each case asserts that the fault is refused with `STREAM_SETTINGS_UNREADABLE` and that the source tree is
   unchanged by its sums. A healthy retry then gives `[]` and the right record (true sums, None only for the
   truly missing policy). A helper `_one_eio` fails the first `os.lstat`/`os.stat` of one path once.

   Results:
   - **On the package (without this delta): 4 red** (3 "DID NOT RAISE"; row 4 is `STREAM_SETTINGS_DIFFER`,
     Beta's row exactly). Log `logs/s950a_pkg.log`.
   - **After: 20/20 green.** Log `logs/create_real_stream_settings_s950a_new_r2.log`.
   - **Two planted faults**, run on the final form:
     - `_look` catching every `OSError`: 4 red (`logs/s950a_plant1_r2.log`).
     - the `src` guard put back to `os.path.lexists`: 2 red, the two folder rows (`logs/s950a_plant2_r2.log`).
6. **Runs.** Done for every file within my limits. See the table.

## Every new stop or refusal, and who meets it

There is no new refusal name. `STREAM_SETTINGS_UNREADABLE` (it exists in the package) is now also reached by a
failed `lstat`/`stat` other than "missing": on the source folder, on either settings file in the source checkout,
and on either file's final name in a separate stream folder. This happens only in `create --real`, and only on an
I/O fault or a permission fault. A person running `create` meets it and runs it again. Nothing is written before it.

## Limits, plainly

- **Q1 (Beta R2):** a marker moved between the look and its opening in `chapter_13_diagnostics.py:140-150` is
  still read as absent. Untouched.
- **N2 / Beta's "separate root":** an EIO inside non-strict `Path.resolve()` on a linked `configs` is still read
  as "not a link" (`scripts/make_loop_workspace.py:251`). Untouched, theoretical.
- **Separate folder, after a positive look:** a settings file that vanishes between `_look` and its `open` is still
  put on the copy list (`FileNotFoundError` at the open, :256-266). The writer makes a new file and never writes
  over one, so a file that is in fact absent is written whole. Left as it is, within the line limit.
- **`src` truly removed while `create` runs:** this counts as "not the same folder" (point 1's deviation). Only a
  moving stand-in does that.

## Lines by file

| File | Delta on the package (`delta_s984a.diff`) |
|---|---|
| `scripts/make_loop_workspace.py` | +11 / -3 (9 program lines, 2 blank) |
| `tests/test_create_real_stream_settings_s950a.py` | +46 / -0 |

`package_s984a.diff` is the whole package on 560bf5b (9 files). `git apply --check` and `git apply` were run on a
fresh `git archive HEAD` tree; the result is byte-identical to the test tree (`diff -r`, apart from `.git`).
Test files: `/home/michael/.local/state/api-agents/worktrees/20261229-053528-s984a/tests/test_create_real_stream_settings_s950a.py`
(new in the package; extended here). No other new test file.

## Runs

Every run was in the foreground, one test file at a time, in `git archive` trees with a private git folder
(`gitenv16.sh`). Each command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY
CUDA_VISIBLE_DEVICES=`, used the torch python first in PATH, and set TMPDIR and the self-test folders inside the
temporary tree. The highest peak RSS was 639 MB, so nothing came near 3 GB, and nothing was killed for memory.

Two runs went to the background: the harness moved them there after its 2-minute and 10-minute tool timeouts.
Each was still one sequential test command, and I started no other test until it ended.

Before running, I grepped every file for `/home/michael/distributed_prng_analysis`, with no hits. The real-data
names it found (`daily3_current.json`, `outcome_known.jsonl`, `daily3.json`) are all written under `tmp_path` or the
basetemp, or are manifest strings. `tests/fixtures/loop_replay/loop_harness.py` defaults to `~/tfm_loop_selftest`;
it is used only by `test_loop_entry_replay` (forbidden) and `test_loop_wiring` (not run).

| Test file | Tree | Result | Log |
|---|---|---|---|
| test_create_real_stream_settings_s950a.py | package, new tests | 4 failed, 16 passed (expected red) | s950a_pkg.log |
| test_create_real_stream_settings_s950a.py | new (final) | 20 passed | create_real_stream_settings_s950a_new_r2.log |
| test_loop_real_mode.py | new (final) | 83 passed | loop_real_mode_new_r2.log |
| test_stage_release_k3.py, pytest form | new (final) / base | 18 passed / 15 passed | stage_release_k3_new_r2.log, k3_base.log |
| test_stage_release_k3.py, script form | new / base | GATES 18/18 PASS, CONTROL KX0 CRASH / GATES 15/15 PASS, the same KX0 CRASH | k3_script_new.log, k3_script_base.log |
| test_loop_entry_real.py | new (final) / package | 2 passed / 2 passed | loop_entry_real_new_r2.log, loop_entry_real_pkg.log |
| test_loop_real_cycle.py | new (bare-samefile form), in 4 parts | 51+40+47+40 = 178 passed | loop_real_cycle_new_p0..p03.log |
| test_b183_reader_survey.py | new (bare form) | 16 passed | b183_reader_survey_new.log |
| test_b189_attack_s529a.py | new (bare form) | 57 passed, 2 xfailed | b189_attack_s529a_new.log |
| test_item54_inputs.py | new (final) | 67 passed | item54_inputs_new.log |
| test_play_once.py | new (final) | 59 passed | play_once_new.log |
| test_sequence_alignment_s909a.py | new (final) | 124 passed | sequence_alignment_s909a_new.log |
| test_u1_attack_s476a.py | new (final) | 113 passed, 2 xfailed | u1_attack_s476a_new.log |
| test_practice_loop_aligned_s911a.py | new (final), PYTHONPATH=tests | 15 passed | practice_loop_aligned_s911a_new_pp.log |
| test_watcher_loop_lane_a.py, script form | new (final) | 41 passed, 0 failed | watcher_loop_lane_a_script_new.log |
| test_practice_loop_item54.py | new (final), PYTHONPATH=tests | stopped at the 540 s limit: 56 passed, 0 failed so far | practice_loop_item54_new_pp.log |

Notes:
- **KX0:** the same text on both trees: `AttributeError: module 'pool_contract_baseline' has no attribute
  'key_grade_lines'`. It is a control, not a gate, and was red on the base before this job.
- **The two practice files:** without `PYTHONPATH=tests`, both stop on `ModuleNotFoundError` for their sibling
  test modules. s911a gives the identical error on the base tree, so this is a run-form issue.
- **"Bare form":** these runs were made before point 1's deviation. They used the bare `samefile(root, src)`.
  The final line differs from it only when `src` is truly gone, and in these files `src` exists. `loop_real_cycle`
  alone takes about 12 minutes, so I did not run it again.
- **`test_watcher_loop_lane_a.py`:** its pytest form collects nothing (rc 5), so it ran in script form.

**Every test file that opens `make_loop_workspace.py`**, by
`grep -rlE "make_loop_workspace" --include=*.py tests scripts/diagnostics`, plus the files that reach it through
`test_loop_real_mode` or `loop_harness`:
- b183, b189, create_real_stream_settings_s950a, item54_inputs, loop_entry_real, loop_real_mode, loop_wiring,
  play_once, practice_loop_aligned_s911a, practice_loop_item54, sequence_alignment_s909a, u1_attack_s476a and
  watcher_loop_lane_a;
- through the imports: loop_real_cycle and loop_entry_replay;
- the fixture `tests/fixtures/loop_replay/loop_harness.py`.

**Files that never open it:** 430 `tests/**/test_*.py` files in all, minus the 15 above, leaves **415**. I counted
with `find tests -name 'test_*.py' | wc -l` and the grep above. `test_stage_release_k3.py` is one of the 415; it
ran because the brief names it.

## Not run, left to the lead

- `test_loop_wiring.py`: it runs `git clone` itself (line 137), and it uses `loop_harness` with its home-folder default.
- `test_loop_entry_replay.py`: forbidden.
- `test_practice_loop_item54.py` after its first 56 cases: it needs more than 9 minutes and should be split.
- `test_hash_fields_b7_b9_b10_b11`: excluded by the brief.
- The full proof.

## Refused or blocked

One grep was refused by the harness's permission check: a scan of 11 test files for git `init`/`config`/`clone`
calls, whose pattern also held the text `watcher_agent.*--run-pipeline`. I did not retry it in any form. For that
question I relied on the earlier grep in this job (`git (init|config)`, `"init"`, `"config"`, `subprocess.*git`),
which found only `git show`, `git ls-files`, `git status`, `git rev-parse` and `test_loop_wiring`'s `git clone`.

Also stated: while checking the trees, I once ran a needless `git init` in a throwaway copy, `/tmp/s984a_trees.Phs3/chk`,
whose `.git` I had removed first. It had no link to the shared clone. I removed the copy at once.

## Closing checks

`git config --get core.worktree` in this worktree, and in each test tree, returned nothing (exit 1). The test trees
were removed afterwards.
