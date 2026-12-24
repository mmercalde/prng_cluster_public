# M1 item 49: proof record (finisher, 2026-12-24)

**Change:** two values in `agent_manifests/prediction.json` (`survivor_source` "scored", `survivors_scored` "survivors_with_scores.json"), as built (s745a) and read by a non-author (`READ_s754a.md`: BREAK 0). The loop workspace fragment and one test of B35 carry the same two values, in the same commit.

**Refitted:** the test hunk stands behind B119's and B137's entries (`i49_test_hunk_refit.diff`, s758a; the same five lines). `hunk_b35_test.diff` is the older form. `after_sha256.txt` and `SHA256SUMS` are made again on this tree. The landing lines in `READY_i49_s745a.md` were not used; the owner's helper took their place. `RECORD_ADDITIONS.md` holds the limits the read added.

**Tests on VM101,** one file at a time, 8 GB cap, no GPU:
23 files, 11:24 AM to 12:44 PM, on main `d563a51` with this change (tree `8b9856f3d21ba0594397c49adc2f2f7b68d7b641`): 19 green, 4 red with the text they have on main without it: `test_loop_entry_replay` (E09, E28), `test_grading_link` (G61), `test_item4_step2_reach` (79 of 80), `test_registry_ll_register` (A-LL-ARGV: `agent_manifests/reinforcement.json`).

Main moved after the runs: `4128f4f` (U4, the draw scraper) and documents. None of U4's changed files is named in any of the 23 test files, and U4 shares only the to-do list with this change.
