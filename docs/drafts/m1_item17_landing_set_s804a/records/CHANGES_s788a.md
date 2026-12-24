# CHANGES s788a: item 17, fix round 2 of 2, against Beta X-M1-ITEM17 R1

Base 4128f4ff68dca2a3605b6c1185b99bd9288fb284. Line numbers are of the result. L = `agents/watcher_loop.py`, B = `tests/test_b140_loop_staged_name.py`.
Every test below was red on the l077a package first, and is red again when its fix is taken out (`logs/take_fix_out.txt`).

| Beta | What was done | Test |
|---|---|---|
| Q6, replay | L:819-828. `context.json` is read only when the workspace is not a replay. Outside replay, an error of that read no longer replaces the refusal: before, the same file crashed there too (`RecursionError`). Now the refusal comes and the staged name is a label | B:386 |
| Q1, mixed record | L:548-573. For each withheld digest the loop now remembers beside which versions it stood (`withheld_beside`, an internal field). A released version clears only its own digest and those that stood beside no other version. L:623-640: a block that holds a withheld digest is never printed whole; the existing message with the differing fields is used | B:259-287 (the mixed field added at :273), B:289 |
| Q3, damaged marker | L:594-620. The last pass now also works before a workspace exists: version names become labels, runs of 64 or more hex digits the fixed word. The three refusals keep all other text, and already say which field is wrong | B:615; the test at B:326 expected the bypass and now expects the label |
| Q7, loose assertions | Both marked tests assert that the version's name is in the freeze log, or in the dataset code's own error. The "expected failure" marks are off, because under a mark any failure counts as the expected one. With an unrelated error planted, the old freeze-log test still counted as expected; both new ones are red | B:572, B:589 |
| Q7, hex test | Renamed only: `test_sampled_hex_forms_of_a_noted_digest_are_hidden` | B:433 |
| Q8, limit 9, prior record, finding 2 | READY only | none |

In the list of message sites, the three marker refusals moved from "cannot carry a version" to "covered": 18 and 47, still 65.

`utils/dataset_release.py`, `tests/test_dataset_release.py` and `tests/test_release_status.py` are byte for byte what Beta read.
