# Correction 1 of the training alignment: proof record (finisher, 2026-12-26)

NEW = `b60eb43` plus this package (`1632169e5fcf`), without the console sets beneath.

**SER8, `c1set`, 2:47 to 3:40 PM (launcher): 72 files, 65 green, 7 red, each run again and on main alone, the same failing lines** (one differs only in the name of a temporary folder; compared by the advisor): `mutate_e2e_grader`, `attack2_item7/test_io_apply`, `attack_s304a/test_attack_s304a`, `attack_s304a/test_attack_s304a_run`, `attack_s307a/test_attack_s307a`, `test_hash_policy_b1_b6`, `test_registry_ll_register`.

**VM101, 2:59 to 3:44 PM, one file at a time, no card.** Green: `test_loop_wiring` 10, `test_step23_auto_proof` 21, `test_b120_default_obj_scratch` 5, `test_ll6_inference_bundle` 16 and 17, `e2e_wf_retrain_selftest` 25 of 25, `test_todo_landing_check` 23. Red with the failing lines of main: `test_grading_link` 61 of 62 (G61; G30, the changed case, is green in the real file), `test_loop_entry_replay` 11 of 12 (E28), `test_item4_step2_reach` 79 of 80 (G1.step5_off_log_identical, its line equal to the one in the training history's proof of the same day).

**`e2e_walk_forward_selftest`: part G 86 of 86, part W 102 of 103. THE STATED GAP is W11:** it compares old command lines on a copy of the real draws, and that copy was not given to it. The file ran unchanged, with a stand-in home folder: an empty folder in the copy's place and a scratch clone in main's.

**Beta:** X-ALIGN-WF R1, no objection to all five questions.

**Words changed by the finisher, by the advisor's order of 3:09 PM (Beta, 3:05 PM):** READY line 41 and the to-do edit say 53 of the 89 inputs, and name the 19 and the 34 it is made of. No program line and no test line differs from the set that Beta and the attack read.

**For READY's line on `PAGE_s894a.md` and `ATTACK_s896a.md`:** documents set 4 lands them in `docs/drafts/align_votes_s894a/` and `docs/drafts/align_attack_s896a/`.

## Not run

`test_ch14_diag_land_defaults` (left out by the set, it changes no Step 5), `attack2_item7/test_res_leak` (rule of its own). Made-up draws only; nothing here measures hit rate on real draws.
