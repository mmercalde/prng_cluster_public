# The roads: what s917a changes in `PATH_TABLE_s915a.md`

All 29 rows of `PATH_TABLE_s915a.md` stand, with these changes. T = `tests/test_sequence_alignment_s909a.py`, L = `tests/test_sequence_alignment_lines_s913a.py`, LL8 = `tests/test_ll8_attribution_cycle.py`.

| # | Road | State after s917a | Test |
|---|---|---|---|
| 3, 7 | Step 3's job maker | the folder is always asked; a lost marker is refused while something still names the rule | T::test_a_lost_marker_is_refused (seven cases), T::test_two_things_lost_at_once |
| 9 | Step 5 | the same; and rows with a place in a folder without the setting make no model | T::test_a_lost_marker_is_refused, T::test_step5_refuses_placed_rows_in_a_folder_without_the_setting |
| 10, 12 | Step 6 loads its rows | the same as Step 3; its main compares rows and model's record before the vote, now with a test | T::test_a_lost_marker_is_refused, L::test_step6_rows_and_the_models_record |
| 18 | Retrain, steps 3 and 5 in the clone | a source without a marker is off, as before; if its model's record names the rule, or the source is gone, or the clone was renamed or lost its marker: refused | T::test_a_lost_marker_is_refused, T::test_two_things_lost_at_once; the unmarked side: T::test_a_retrain_of_an_unmarked_folder_..., T::test_a_folder_that_never_had_the_setting_goes_on |
| 19, 20 | The harness | its own folder is asked the same way, now with a test | T::test_harness_from_another_folder, T::test_a_lost_marker_is_refused |
| 22 | Recipe | the rule's program is part of it, now with a test | L::test_retrain_swap |
| 23 | Attribution's votes | program unchanged; its two checks moved, because only LL-8's own test may load it in its process | LL8.loop_votes_from_each_survivors_place, LL8.loop_refuses_damaged_places |
| 25 | The miss report's fixed sum | unchanged | LL8.miss_report_default_is_this_tree (T's copy of it is gone) |
