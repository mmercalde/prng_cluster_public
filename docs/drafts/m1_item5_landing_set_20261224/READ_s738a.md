# READ s738a: item 5, the test-only correction s733a, read by a non-author

## Prior record

**Searches run** at `53e23ae`, with `grep -rlEi -- "<term>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` also covers the requests):

| Term | Files with hits |
|---|---|
| `dataset_release` | 2 |
| `check_released` | 5 |
| `traceback` | 38 |
| `nesting\|JSON depth` | 9 |
| `m1.item5` | 4 |

These are the counts the READY gives. `dataset_release` or `m1.item5` hits `DEFERRED.md`, `LEDGER.md`, and item 5's request and review, all in `docs/exchange`. I read parts of the request and review (input copies); the other hits are counts only. `git grep -n dataset_release -- '*.py' '*.sh'` finds nothing: no program on main calls the module. I also grepped the input READYs, delta notes, request, review and rule results for depth, brackets and nested objects.

| Item | Label |
|---|---|
| Beta's Q5, both halves | ALREADY RECORDED (`X-M1-ITEM5_R1_BETA_REVIEW.md`, Q5) |
| Values of local variables are not seen | ALREADY RECORDED (`READY_s733a.md`, limit 2) |
| Q6 | ALREADY RECORDED; a limit by ruling, not counted |
| G1, N1, N2 below | NEW (not found in the places above) |
| U4's hand-landed diff no longer applies | NEW |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the ruling file, the build brief, REV10, VM101, SER8, the private repository.

## Result

**BREAK 0, GAP 1, NIT 2. The module is unchanged. The correction does what it says and is ready for its landing set.** G1 is a missing test, not a fault in the module.

Nothing was blocked or killed for memory. Input checksums: all pass. Nothing here measures hit rate.

## The seven points

**1. Module untouched: yes.** Its sha256 is `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152`, the value in the request Beta reviewed. Between `pkg/files` and `fix/files` only `tests/test_dataset_release.py` differs, and `delta_since_s708a.diff` is exactly that difference.

**2. It applies: yes.** `git apply --check` passes on `53e23ae`, and all three resulting files equal `fix/files/`.

**3. The trace is now real: yes.** My own count (`count_results.txt`):

| Test file | Checks | With a trace that reaches into the module |
|---|---|---|
| s708a | 83 (43 dataset, 40 pointer) | 0 |
| s733a | 83 (43 dataset, 40 pointer) | 83 |

With Beta's marker only in the code file name of `check_released`, the old file stays green and two tests of the new file turn red. They also turn red when the marker sits below the tree's own folder, so the cut folder name does not hide it.

My planted leaks (`plant_results.txt`). "Refusals" is `test_refusals_leak_no_secrets_and_module_writes_no_output_or_logs`; "extra field" is `test_extra_field_in_last_draw_or_first_draw_refuses_without_leak`:

| File content is in | Result |
|---|---|
| the message (late row; bad dataset; pointer) | red: refusals and `test_every_row_is_checked_and_a_very_deep_file_refuses`; the same two; extra field |
| the chained cause (dataset; pointer) | red: refusals; extra field and `test_bad_pointer_inputs_fields_and_depths_refuse` |
| the hidden context, `from None` (dataset) | red: refusals |
| only the trace, as a frame's file name (dataset; pointer) | red: refusals; extra field |
| the message of a damaged record line | red: the two repeated-name tests |
| **only the value of a local variable** | **green, all 40 pass** |

The last row is stated limit 2: a printed trace does not show values. It matters only if a caller uses a tool that prints variables. The delivered module already holds the file's bytes in a local variable (`given_bytes`).

**4. Nesting limit: tested in both directions.**

| Change in the module | Tests that turn red |
|---|---|
| Off | `test_bad_pointer_inputs_fields_and_depths_refuse`, `test_release_record_table_rows` |
| 129 | the same two |
| 127 | the same two |
| Off for pointers only | the first |
| Off for record lines only | the second |
| Nested objects no longer counted, only arrays | **none** (G1) |

With the limit off, the old test file stays green, as Beta found.

**5. No new false pass found.** I planted seven faults in the refusals, and all seven are caught:

- a late key compared by date only
- a link into the staging folder
- the unseen marker in the given name
- the pointer's size
- an open last record line
- a `releasing` line that releases
- the digest in the given version name

No test is skipped, and all 83 checks reach the trace. All ten old check places still have the same markers. Of 343 marker checks, 29 look for text that is in neither the path nor the files, so they cannot fail through file content; the count is the same in the old file.

**6. Tests pass on `53e23ae`.**

| Run | Result |
|---|---|
| Item 5, pytest form | 40 passed, 204 subtests passed |
| Item 5, script form | 40 OK |
| U4's tests beside item 5 | 145 passed, 205 subtests passed |
| Item 5 beside U4 | 40 passed, 204 subtests passed |

Highest memory of the two runs I measured (item 5 in pytest form, U4): 76 MB. Before running, I searched both test files for real paths. Their data files are in temporary folders they make; the paths into the real folder are text in U4's service file.

**U4's `hand_landed_s722a.diff` no longer applies on `53e23ae`.** Item 10 has landed ignore rules that cover the same two entries, and U4's tests pass without that diff. U4's READY still says to land both together. This concerns U4's landing, not item 5.

**7. Is the READY true?** For what s733a changed, yes, with one sentence too wide (N1). Rechecked:

- The hashes, the search counts, the 83 and 0 counts, both of Beta's cases and limits 1 to 4.
- The 11 planted faults: same result.
- The 92 broken rules: 92 of 92 caught. A37 gave one failure fewer than in the READY's file, in the same test.
- Not checkable from here: the author's memory figure and the removal of the author's scratch tree.

## Findings

**G1 (GAP). No test holds that nested objects count towards the depth limit.** The new cases nest arrays only. I changed the module to count only arrays below the outermost object, and all 40 tests stayed green (`plant2_results.txt`, D5b).

- The delivered module is right: 129 nested objects are too deep and 128 are not (`objects_results.txt`).
- The old file did not catch this either, and arrays are the shape Beta asked for. So it is not a step back.
- One more case with nested objects in `notes` would close it. It need not hold the landing.

**N1 (NIT). The tree's folder is cut only when the test is started by its real path.** Started through a link whose name contains `737`, 11 results turn red with no leak (`folder_name_results.txt`). In a real folder of such a name the tests pass. This can only give a false red. Limit 1 of the READY does not say so.

**N2 (NIT, older than s733a). No test holds that brackets inside text are not counted.** With that rule broken, both the old and new files stay green (D6). The effect would be a wrong refusal, not a wrong admission. The delivered module is right.

## My own mistake

My first form of the nested-objects fault (D5 in `plant_results.txt`) was badly built: it skipped the opening brackets but still counted the closing ones. It turned red for that reason. D5b replaces it.

## Files

- `count_s738a.py`, `count_results.txt`: the count and the marker cases
- `plant_s738a.py`, `plant_results.txt`, `plant2_s738a.py`, `plant2_results.txt`: planted leaks and faults
- `objects_s738a.py`, `objects_results.txt`: the delivered module on nested objects and brackets in text
- `folder_name_results.txt`: the tree in a folder, and behind a link, named like a marker
- `run_*.txt`: the test runs
- `rerun_faults_s733a.txt`, `rerun_broken_rules.txt`: the author's two scripts, run again

Proof and scratch folders: none left. `/tmp/s738a_aazX` is removed.
