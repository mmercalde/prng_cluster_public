## Prior record

- Searches run at BASE (`git grep -l -i -E 'staged_label|U0-label|G-STAGED-NAME-HIDDEN' 1cf593d -- <scope>`), one per
  scope: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/BACKLOG.md`, `docs/LEADS.md`: no hit. `docs/TODO_CONSOLIDATED.md`: rows B139, B140 only (:389-390; they use the
  label, no row for the unit; `todo_row_grep.txt`). `docs/exchange/`: `LEDGER.md:171` (X-U0-LABEL R1),
  `DEFERRED.md:63` (R1 Q1 deferred, THEORETICAL), `from_beta/X-U0-LABEL_R1_BETA_REVIEW.md` (byte-equal to the input
  `BETA_R1.md`), `to_beta/X-U0-LABEL_R1_ALPHA_REVIEW_REQUEST_staged_label.md`.
- Documents that decide the subject: owner 2026-12-22 11:15 AM item 1 (RF:4347, `RULING_1115.txt`); GAP-1 a stated
  limit (RF:4280); GAP-2, 3, 4, 6 stated limits, the U3 line and the fixed-code line (RF:4306); REV9 §5.8.1 and §9.1;
  `ATTACK_s526a.md`; Beta R1.
- Labels: the test changes in this round are **NEW**; GAP-1 to 4, GAP-6, NIT-1 to 4 are **ALREADY RECORDED** (RF:4280,
  RF:4306; request :32, :84-91); the context case (Beta R1 Q1) is **ALREADY RECORDED** as a stated limit (RF:4347,
  `DEFERRED.md:63`); the Q1 non-boolean comparison result is ALREADY RECORDED under NIT-1. **CHANGES A RULING:** none.
- Not searched: the host, ser8 archives, the private repository, project files outside the repository, the owner
  ruling file itself (cited through `RULINGS_u0.txt`).

Base: 1cf593dbfd5d7e0a5c40f6e84b42f4baed68a4f6

Proof and scratch folders: `~/s539a_scratch/` (holds the clones `fresh/` and `base/`, the full-tree copy `tree/`, the
numpy user folder `userbase/`, `q6/`, `probe/`, `collect/`, `logs/`, `mutants_s539a.py`). Nothing in it needs keeping.
No proof was run (proof folder: none).

## What

Fix round of U0-label, **tests only** (RF:4347). `utils/staged_label.py` is unchanged: sha256
`96e9c1d0589e0764dbc01bd4ef5f5f9df9f87ee1a0818105aa81a682a78690f3`, the module Beta read (checked in the worktree,
the fresh clone and after the mutant run). `tests/test_staged_label_u0.py` is unchanged from Beta's copy. All changes
are in `tests/test_staged_label_attack_s526a.py`, plus row B201 in the to-do list.

## Q6 reproduced (Kamrui, 2026-12-22)

- `/usr/bin/python3` (3.10.12) has no numpy, and there is no user site
  (`~/.local/lib/python3.10/site-packages` absent). Original GAP-3 body with its decorator removed: it reached line 287
  and failed on `ModuleNotFoundError: numpy` at `utils/__init__.py:4` → `utils/survivor_loader.py:29`. Right reason here.
- With a user folder that holds numpy (`PYTHONUSERBASE=~/s539a_scratch/userbase`, numpy 1.22.0 linked in): the body
  stopped at line 284 ("`/usr/bin/python3 has numpy`") and never tried the package import. **Beta's Q6 reproduced.**
- With the same user folder and `PYTHONNOUSERSITE=1`: it reached line 287 and failed on numpy as in the first case.
- `-I -S` with the user folder set: `import numpy` fails. Logs: `~/s539a_scratch/q6/`.

## The test changes (`tests/test_staged_label_attack_s526a.py`)

- **Strict expected failures** (`_expected_failure`, :74-94): counts only the named exception whose text holds a named
  phrase. Any other exception, or the right type with other text, is turned into a failure by a cleanup (run after the
  expected-failure part, so it is reported); an unexpected pass is red. Checked with a probe under unittest 3.10, 3.11
  and pytest 9.1.1 (right failure → XFAIL; wrong assertion, wrong exception, pass → FAILED). Mutant K03 shows it live:
  the two GAP-1 bodies raise "no StagedLabelError" and are reported FAILED, not XFAIL. Three remain:
  GAP-1 locals traceback (:144), GAP-1 unit frames (:152), NIT-1 (:290), each assertion carrying its phrase.
- **GAP-1** (:152-164): the frame check reads only frames whose code file is `utils/staged_label.py`, and asserts there
  is exactly one such frame (a setup failure is not the expected failure). The full traceback test (:144-150) stays as
  the demonstration for callers.
- **GAP-3** (:344-390): ordinary test. `/usr/bin/python3 -I -S` with the repository root inserted explicitly, cwd a
  temp folder, env `PATH` and `PYTHONDONTWRITEBYTECODE` only. Asserts: the file alone loads and prints the label; the
  package import raises `ModuleNotFoundError` with `name == "numpy"`, innermost frame `utils/survivor_loader.py`,
  through `utils/__init__.py`, not `utils/staged_label.py`. Skips with its reason if `/usr/bin/python3` is absent or
  imports numpy under `-I -S`; never an expected failure. Passes with and without the numpy user folder.
- **GAP-4** (:392-): ordinary test. Asserts the unchanged copy gives `(True, [], [])` and, after one added import of the
  label in `miner/dataset_authority.py`, exactly `(False, ["utils/staged_label.py"], [])`.
- **Q1 context case** (:166-193): ordinary test, all three functions. Raised inside `except ValueError` of an error that
  holds a synthetic name: `__context__` is the old error, `__cause__` None, `__suppress_context__` False, args the fixed
  code, the formatted traceback holds the hex, the fixed code alone does not. Docstring: stated limit; a caller prints
  the fixed code only, without exception text.

## Tests (venv `~/venvs/torch`, thread limits, `-p no:cacheprovider`)

Worktree and fresh clone, both files: pytest `26 passed, 3 xfailed, 331 subtests passed`. Script form:
`Ran 9 tests … OK`; `Ran 20 tests … OK (expected failures=3)`. Logs: `~/s539a_scratch/logs/`.

## Mutants (`~/s539a_scratch/mutants_s539a.py`, full-tree copy, both files in pytest form, GAP-3 not deselected)

| Mutant | Unit file | Attack file |
|---|---|---|
| M235, M238, K01-K06, K08, K14, K15 | killed | killed |
| M237, K13 | killed | survived (as in s526a) |
| K07, K09, K10, K11, K12, K16, K18 | survived | killed (K09, K11 now also by the Q1 test) |
| K17 (`name[7:29]` slice) | survived | survived: equivalent on valid names |
| O1 `name = None` before the raise | survived | killed: GAP-1 unit frames XPASS |
| O2 `raise … from None` | survived | killed: Q1 test |
| O3 module imports numpy | killed (stdlib-only test) | killed: GAP-3 test |

Together 23 of 24 killed; K17 is the only survivor, equivalent. The module was restored and its hash rechecked.

## Beta R1, point by point

- **Q6 (LIVE, held the commit):** reproduced above. GAP-3 now an ordinary isolated test that asserts the exact outcome;
  GAP-1 frame check restricted to the unit's frames; GAP-4 an ordinary test with the exact closure change; every
  remaining expected failure names its assertion, so an unrelated failure in its body is red.
- **Q1 (THEORETICAL):** stated limit by the owner (RF:4347). Pinned by the Q1 test; into the callers' briefs and
  `G-STAGED-NAME-HIDDEN` (below). The `str`-subclass `__eq__` result: stays under NIT-1, no module change.
- **Q2-Q5 (NO OBJECTION):** their conditions go to the callers' briefs below. No test change.

## Limits (stated, not fixed)

- GAP-1: the input stays in the raising frames' locals; a locals-printing formatter prints it.
- GAP-2: same-stamp names share a label; uniqueness rests on U3 (below).
- GAP-3: `import utils.staged_label` needs numpy through `utils/__init__.py:4`.
- GAP-4: wiring the label into `miner/dataset_authority.py` turns gate 12's closure check red for
  `utils/staged_label.py`; where the label is imported from is decided with B191 (RF:4306).
- GAP-6: names `miner/dataset_authority.py` accepts (B191) make the label raise; no label for a digest, path, size or
  pointer sha256.
- NIT-1 always-equal `str` subclass; NIT-2 released subclass prints its own `__format__`; NIT-3 the unit test's import
  fallback catches only numpy; NIT-4 calendar-invalid stamps are labelled.
- Context case: raised inside a handler of an error that holds the name, the old error stays as context.

## For the callers' briefs

1. When no label can be made, print a fixed code (`NOT_A_VERSION_NAME`), never the input.
2. Print no exception text and no traceback for a label error: no `exc_info`, no `str(e)`, no `logging.exception`.
3. Practice output skips the function and keeps its path byte for byte (REV9:1206-1222, 2072).
4. `released` comes straight from the release check of this version (`check_released`), passed as is; unreadable
   state stays unknown, never `bool(...)` of a string.
5. U3 refuses, under its lock and before writing, a stage whose label is already in the folder; tested with a file of
   the same stamp and another suffix (Beta R1 Q4).
6. `G-STAGED-NAME-HIDDEN` gets the context case (raised inside a name-bearing handler) and the locals case
   (traceback with locals).

## Landing files (this folder)

`package_s539a.diff` (3 added files + to-do; applied with `git apply --check` then `git apply` to a fresh clone at
BASE: all four sha256 equal the worktree's), `todo_edit.diff`, `todo_row_grep.txt`, `PROOF_LIST_U0_label.md`,
`run_u0label_proof.sh` (`bash -n` clean, not run), `landing_paths.txt`, `SHA256SUMS` (paths from the repository root; `sha256sum -c` there). To-do landing check, fresh
clones: BASE and NEW both FAIL C2 on rows B78, B192, C25 only; B201 gives a NOTE.

## Stopped on

- Folder written; nothing run beyond the unit's two files, the mutants and the landing check. The module did not need
  to change.
- The user-site case was built with a link to the venv's numpy (no user site exists on this machine); not VM101.

Nothing here measures hit rate.
