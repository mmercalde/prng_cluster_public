# B137: proof record (finisher, 2026-12-24)

**Package:** the 20 code and test files as Beta read them (X-B137-DEAD-RIG R2, no LIVE objection). Three of them also carry B35's or B119's changes, which landed first: `agents/registry/parameter_registry.py`, `agents/watcher_applied_types.py`, `run_scorer_meta_optimizer.sh`. No line of the package changed. The to-do edit is remade on main's list.

**SER8 (launcher), 2026-12-23 night, one file at a time.** BASE is `56515f3` with B179's and item 10's files (tree `a0965a02...`), the code of `53e23ae`; NEW is that plus the package (tree `f64a03d6...`). NEW 52 files, 46 green; BASE 45 files, 39 green; no memory kill. Six files are red in both trees, with the same failing names: `attack_s293a/test_s293a_attacks`, `attack_s299a/test_s299a_attacks`, `test_item4c_history_binding`, `test_loop_entry_replay` and `test_loop_wiring` (they need VM101's host name; run on VM101 for B35 and B119), `test_registry_ll_register`.

**VM101, ten files, in the order of landing,** 2026-12-24, 8:06 to 8:20 AM, one at a time, 8 GB cap. BASE is `53e23ae` + B35 + B119 (tree `b53a072b33f73cebc5a92fadf04ce90732ed9ee8`), NEW is that plus the package (tree `c7eb4eab0d17ba5db25e685829c5d75d1df69ce0`).
- Green in both: `test_step2_launcher_c1`, `test_step2_recheck_inputs_s109f`, `test_registry_repair` 5, `test_s57f_step23_fixup` 25, `test_step23_auto_proof` 21, `test_step23_runtree_endpoints_proof` 19, `test_step2_b17_results_tree` 16, `test_step2_provenance` 13, `test_switch_check` 15.
- `test_item4_step2_reach`: 79 of 80 in both, the same failing lines (`G1.step5_off_log_identical`, red on main since 2026-12-10).

**SER8 (launcher), 25 files in the order of landing,** 2026-12-24, 8:51 AM, on the same two trees as the ten files above; NEW first, a red then alone in BASE. 23 green, 2 red:
- `test_registry_ll_register`: the same failure text without B137.
- `test_b35_step2_pin_default`: 86 of 87, red only with B137. Its test `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` holds `agent_manifests/full_scoring.json` to its bytes at `ffdec6d`, and B137 adds one entry there, `"rescore_margin_s": null`.

**The test entry (s758a, 2026-12-24), landed in this commit:** `tests/test_b35_step2_pin_default.py` gains B137's one manifest entry, `B137_MANIFEST_ENTRIES`, in the form of B119's: it must be in the file exactly once, word for word, and is taken out before the comparison with `ffdec6d`; any other change of that file still fails the test. Six lines, `test_entry_s758a/`.

**VM101, that one file on main `6f70b93`,** 2026-12-24: without B137 and the entry 87 of 87; with both 87 of 87 (9:29 AM). Main moved between the trees above and `6f70b93` by item 5, the fetch transport (both only add files that nothing calls), two rules in `CLAUDE.md` and exchange documents; the 20 package files are the bytes of the runs above.

**The two loop files on VM101, main `6f70b93` + this package and the test entry:** 2026-12-24, 9:30 to 9:34 AM: `test_loop_wiring` 10 passed; `test_loop_entry_replay` 10 passed, 2 failed (E09, E28), the same two with the same text as on main ("regime plumbing not built").

`test_s172_phase4_coordinator` Gate 22 is red only while the files are uncommitted; it is run on the landed commit.
