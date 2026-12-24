# M1 item 7, the check before a release that shows nothing unreleased: proof record (finisher, 2026-12-24)

**Package:** `package_i7_on_item25.diff` in this folder (sha256 `a56c4fbbf5f5c6a824bc7436594a85b70f3f0033d7eb1194cb7154f8baa6e087`), seven files. It is `package_lh07.diff` with three unchanged context lines refitted: item 25 changed the import lines below item 7's first change in `chapter_13_orchestrator.py`. The added and removed lines are the same, compared at staging; the lead compared it and said yes (2026-12-24, 12:04 PM). The six other files have the sums of `READY_lh07.md`.

**What it does, only where asked for by option:** `chapter_13_diagnostics.py --pre-release` grades a staged version in a dry run and prints fixed words, never a draw, a version name or a path; `scripts/verify_dataset_publication.py --release-safe` does the same for the publication check and `--predecessor` checks one named earlier version; `chapter_13_orchestrator.py --pre-release` refuses. Without these options the three programs do what they did. No program calls them yet, and the label still says that the release status is not available.

**Reviews:** built by Codex; attacked by Claude agents l032a, l040a and l050a; read by Gemini in the place of Beta (X-M1-ITEM7 R1, in this landing): one LIVE objection, Q3, and one THEORETICAL, Q2. **Q3 is fixed in a last round, owner 10:27 AM; Q2 is a stated limit.** The one read after it, by a Claude agent that wrote none of it (`ATTACK_l073a.md`): BREAK 0, GAP 3, "the package can land".

**Limits, in the reader's words:**
- One graded error that nothing replaces, such as a draw with no pool, keeps the preview without its label for good, even where the ordinary dry run is clean again.
- A hand-edited grade line of an older draw or another arm, whose state is not a grader word, does not remove the label.
- Eleven planted faults have no test; the two that matter are errors of an earlier grading version and seal damage passed on from the grader.
- With several arms and none named it says `DUE GRADE UNSETTLED`, the same words as for a real unsettled grade.
- Q2: a direct Python caller of the preview can still receive an exception that holds private paths. All others: `READY_lh07.md`, "Limits".

**Tests on SER8** (the launcher; list `i7_list.txt`, 67 files): 59 of them, 12:20 to 12:31 PM, on main `4128f4f` with item 25 and this package (tree `788dcf92c40fa9d0ccf32501c6c69eca149151c8`): 55 green, 4 red, none of them the package's. `test_chapter1_p0_corrections` and `test_registry_ll_register` are red with the same text without item 7; `test_s172_phase4_coordinator` is Gate 22, red on any uncommitted `.py`; `test_benching_switch` was red only beside another test that writes in the same clone, and is green alone, with and without item 7. The other eight ran on VM101.

**Tests on VM101:** 2026-12-24, 12:56 PM to 2:05 PM, main `d563a51` with items 49 and 25 and this package (tree `668afef21d3bb664281d48da8eb673a99e542e07`), one file at a time. Five green: `test_step23_auto_proof`, `test_todo_landing_check`, `test_hash_fields_b7_b9_b10_b11`, `test_ll6_inference_bundle` (16 of 16, 17 of 17 planted faults caught), `test_loop_wiring`. Two red with main's own failing lines: `test_grading_link` (G61), `test_loop_entry_replay` (E09, E28). The eighth, `scripts/todo_landing_check.py`, runs at the staging. Main moved after the runs by U4 (the draw scraper) and item 17's exchange; neither touches one of the seven files.
