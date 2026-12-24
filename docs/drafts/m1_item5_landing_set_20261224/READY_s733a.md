# READY s733a: M1 item 5, test-only correction after Beta R1

## Prior record

**Searches run** at `a0b37b3`: `grep -rlEi -- "<term>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` also covers the requests).

| Term | Files with hits |
|---|---|
| `dataset_release` | 2, the item 5 request and Beta's review |
| `check_released` | 5 |
| `traceback` | 38 |
| `nesting\|JSON depth` | 9 |
| `m1.item5` | 4 |

Of these hits I read only Beta's review, from the inputs. For the rest I have file names or counts only. `git grep -n dataset_release -- '*.py' '*.sh'` finds nothing: no program calls the module.

| Item | Label |
|---|---|
| The 83 checks ran without a trace; the nesting cases were wrong for a second reason | ALREADY RECORDED (`X-M1-ITEM5_R1_BETA_REVIEW.md`, Q5) |
| Test-only correction, no second Beta round | ALREADY RECORDED (advisor, 2026-12-23 10:20 PM, quoted in my task) |
| Q3 (seven missing cases), Q4, Q6 | ALREADY RECORDED; not touched, as ordered |
| The tree's own folder is cut from the trace before the check (limit 1) | NEW |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the ruling file, REV10, VM101, SER8, the private repository. No dataset, pointer, draw or ledger file was opened.

Base: a0b37b3e3ddce6b99be5f71ba00b829ca29f51cc
Proof and scratch folders: none left. The scratch tree was under `/tmp/s733a_*` and is removed.
Nothing here measures hit rate.

## Result

Both points of Beta's LIVE objection are corrected. The corrected tests found **no leak** and no fault in the module.

| | Before (s708a) | Now |
|---|---|---|
| Checks of an error's text | 83 (43 dataset, 40 pointer) | 83 (43 and 40) |
| ... on a real trace that reaches into the module | **0** | **83** |
| Beta's case: marker only in the code file name of `check_released` | 39 tests, none red | 2 tests red |
| Nesting limit switched off in memory | 39 tests, none red | 2 tests red (3 results) |

## Package

| File under `files/` | sha256 | |
|---|---|---|
| `utils/dataset_release.py` | `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152` | unchanged, equal to the sum in the request Beta reviewed |
| `tests/test_dataset_release.py` | `889f6f6032558c29d8f9aa539dbdf99a62ee93683d465056566d8ef30aeb8d06` | the correction |
| `docs/drafts/m1_item5_p1_20261223/run_broken_rules.py` | `4b65b73265987a713971ac71eea9ec08e3247f6159dcd334cb9c6baa60775ee5` | unchanged; by the brief it does not land |

`package.diff` holds these three files, applies cleanly to a `git archive HEAD` tree and gives the same bytes. `delta_since_s708a.diff` is the whole change.

## Test results

One test process at a time; highest memory of the whole job under 0.5 GB; nothing was killed. Lead checksums of the inputs: all pass.

| Run | Result |
|---|---|
| pytest form | 40 passed, 0 failed (204 subtests passed) |
| script form | 40 OK |
| Runner of broken rules | **92 of 92 caught** (`broken_rules_results.txt`) |
| My planted faults | **11 of 11 red**: eight in the lines I changed, three in the module's nesting limit (129, 127, off) (`faults_results.txt`) |
| Side run, U4 `tests/test_scraper_u4.py` with both diffs | 145 passed, 0 failed (`u4_test_results.txt`) |

Before each run I searched the test file for real paths. All data paths of both files lie in temporary folders they make. U4's tests also read its settings, `.gitignore` and unit texts in the scratch tree.

**Not run again:** the two label suites, the attacker's probe script and the trace of file opens. The module they concern is unchanged.

## One addition

The test count goes from 39 to 40. The new test is the negative control of point 2, kept in the test file as Beta asks. It also holds that the helper fails when a call returns.

## Stated limits

1. The folder of the tree itself is cut from the file names in the trace before the check. Without this, a tree in a folder such as `...737...` would look like a leaked draw value. A marker in the rest of a file name is still caught.
2. A printed trace shows file names, line numbers and source lines, not the values of variables. A tool that prints variables is not covered.
3. Only the 83 checks look at the trace. The other refusals in the test file check the error's type, and often its reason, as before.
4. With the limit off, the pointer case at depth 2000 stays green: Python's own reader gives up there, and the module gives the same reason. The case at 129 is the one that tells.
5. The limits of `READY_s708a.md` stand.

## Files

- `DELTA_FOR_ATTACK.md`: what changed and where to attack
- `evidence_s733a.py`, `test_runs.txt`: the counts, Beta's two cases, old and new test file
- `faults_s733a.py`, `faults_results.txt`: the planted faults

