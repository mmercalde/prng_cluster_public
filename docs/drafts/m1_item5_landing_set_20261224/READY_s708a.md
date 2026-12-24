# READY s708a: M1 item 5, first package, fix round 2 of 2

## Prior record

**Searches run** at `665e8b4`: `grep -rlEi -- "<term>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. The `TB_RULING_*` pattern also covers `TB_RULING_REQUEST_*`.

| Term | Files with hits |
|---|---|
| `dataset_release` | 0 |
| `s697a\|s700a\|s708a\|g919a` | 0 |
| `check_released` | 3 |
| `release_record` | 5 |
| `(duplicate\|repeated\|look-alike) (JSON )?(name\|key)\|object_pairs_hook` | 5 |
| `casefold\|lower-cas` | 1 |

I read the start of the matching lines for repeated names and of rows B201 and C25; for the other hits only file names. `git grep -n dataset_release -- "*.py" "*.sh"` finds nothing: no program calls the module. In the inputs I read `ATTACK_s700a.md` with its scripts and results, all of fix round 1's documents, the module, and most of the test file and the runner.

| Item | Label |
|---|---|
| Gaps 1 to 3, N1 to N5 | ALREADY RECORDED (`ATTACK_s700a.md`, not on main) |
| Look-alike names are refused | ALREADY RECORDED (advisor, 2026-12-23 5:17 PM, quoted in my task). It extends the brief: `BRIEF_CORRECTION.md` |
| A NUL at the end of a name counts as white space | NEW, my reading: the task asks for every form the attacker built |
| Names the comparison still tells apart (limit 2) | NEW |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the ruling file, REV10, VM101, SER8, the private repository. No dataset, pointer, draw or ledger file was opened.

Base: 665e8b4d3be0a844cdf8df8539c74acdbad36d39
Proof and scratch folders: `/tmp/s708a_hZocUa`, removed at the end.
Nothing here measures hit rate.

## Result

| Attack finding | Result |
|---|---|
| Gap 1, 14 rules without a test | **Fixed, 14 of 14.** Each new test goes red on its broken rule |
| Gap 2, look-alike names | **Fixed.** Every look-alike pair the attacker built is refused, for the older version, the current version and an ordinary file |
| Gap 3, untrue sentence | **Fixed** |
| N1 (no text about a rename during the open) | Fixed, one sentence |
| N2 (runner stops on a read-only module) | Fixed |
| N3 (eight more untested rules, and A37) | A02, A03, A23 and A37 now tested; five left, see limit 6 |
| N4 (neighbour folder) | Now tested |
| N5 (indirect calls escape the seal check) | Not fixed, see limit 5 |

## Package

| File under `files/` | sha256 |
|---|---|
| `utils/dataset_release.py` | `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152` |
| `tests/test_dataset_release.py` | `a8a77e04cd85372402860bcb171105d4a4532434a4e56218684204a70bce5d9b` |
| `docs/drafts/m1_item5_p1_20261223/run_broken_rules.py` | `4b65b73265987a713971ac71eea9ec08e3247f6159dcd334cb9c6baa60775ee5` |

`package.diff` holds these three files, applies cleanly to a `git archive HEAD` tree and gives the same bytes. By the brief the runner does not land.

## Test results (torch environment, one test process at a time)

| Run | Result |
|---|---|
| New tests, new module | **39 passed, 0 failed** (204 subtests passed); script form: 39 OK |
| New tests, module of fix round 1 | 10 subtests failed, all in the look-alike test |
| Tests of fix round 1, new module | 32 passed |
| `tests/test_staged_label_u0.py` | 9 passed |
| `tests/test_staged_label_attack_s526a.py` | 17 passed, 3 expected failures |
| Each rule broken | **92 of 92 caught** (`broken_rules_results.txt`) |
| The attacker's probe script | Six lines changed, all look-alike names, all to refusals (`probe_results.txt`) |

Lead checksums of the inputs: all pass. No job was killed for memory. Gemini's delivered test file was not run.

**Opens outside the temporary folder.** I ran the attacker's own check: made-up pointers, versions, record and staged file planted in the scratch tree, every file-name call traced (`open_audit.txt`).

- No planted file was opened in any of the three runs, and there were no network connections. The control run shows the method sees such opens.
- Pytest itself looks up the planted names (`stat`) while collecting, when started in the tree.
- The tests do open Python's own files, the source files they import or read as text, and nameless temporary files in `/tmp`.

## Stated limits

1. **Pointers and dataset rows:** a repeated JSON name is still read with its last value.
2. **Look-alike names:** only case, surrounding white space and NUL are covered. A name with a zero-width space, an inner space, a Cyrillic letter or a full-width letter is a different, unknown name and is ignored, so such a line still releases (`limits_evidence.txt`). The same holds for `phase` inside a nested object.
3. **Path check:** someone who swaps a folder link and puts it back at exact moments between the steps is not stopped (`ATTACK_s700a.md`, section 4).
4. **Seal in the tests:** it watches opens and folder listings, not `stat` calls, and covers calls of the module, not the test's own set-up code.
5. **Check that every call goes through the seal:** it sees only the form `X.check_released`. `getattr`, `import *` or a private helper would escape it. No test does this today.
6. **Five rules still have no test** (rerun, still green): a file handle left open on refusal (A19); the second look skipped for version names (A21); `stat` in place of `lstat` (A22); a version link inside the root (A30); `RecursionError` in the second look (A34).
7. **The closed-folder test is skipped when run as root,** because root can enter the folder.
8. **The module's own limits stand:** other games' files are refused, and it must not be used on real data before the `bootstrap`, `root` and `withdrawn` lines are added.

## Files

- `DELTA_FOR_ATTACK.md`, three `delta_*.diff`: what changed since fix round 1
- `BRIEF_CORRECTION.md`: the rule as it now stands, with the sentence for Beta
- `test_runs.txt`, `broken_rules_results.txt`, `probe_results.txt`, `open_audit.txt`, `limits_evidence.txt`: results
- `probe_s700a.py`, `mutate_s700a.py`, `open_audit_s700a.sh`: the attacker's scripts, unchanged
