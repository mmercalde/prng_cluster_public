# M1 item 5, first package: proof record (finisher, 2026-12-24)

**Package:** `utils/dataset_release.py` (sha256 `0bdba7f7...`, the bytes Beta read) and `tests/test_dataset_release.py` (`889f6f60...`, the tests corrected after Beta's one live objection, s733a). No program calls the module.

**Its own test on VM101:** 40 passed, 204 subtests passed; script form OK. On the Kamrui the same (s733a, s738a), and 92 of 92 broken rules caught (`broken_rules_results.txt`).

**VM101, 2026-12-24, 8:20 AM on:** one tree holds both small packages of this morning, item 5 and the fetch transport, with both to-do edits, on main `7495239` (tree `ef82fca3362dd3dd1caf5d4df4083212636e0fc4`). Both only add files, and no program or test on main names them. One file at a time, 8 GB cap, no GPU.
- Core list, green: `test_why_report_flags` 32, `test_switch_check` 15, `test_registry_repair` 5, `test_b39_s149_no_alias_write` 4, `test_b106_finalizer_alias_guard` 20, `test_b107_trial_end_flush` 26, `test_step23_auto_proof` 21, `test_watcher_dispatch_nollm_notify` 35, `test_watcher_retries_zero_r18` 32, `test_benching_switch` 30, `test_r19_score_carryover` 17, `test_walk_forward_gate_core` 28.
- `test_registry_ll_register`: 1 failed, 8 passed (`test_ll_argv_behaviour`), the same as on main.
- `test_hash_policy_b1_b6`: 1 failed, 11 passed; the message is main's, word for word (`ENC: prediction_generator.py: 3 json.load/json.loads calls, want 4`), and names no file of these packages.
- The nine files that name the to-do list, green: `test_b136_step5_all_families_failed` 210, `test_proof_select` 287, `test_proof_select_measured` 34, `test_step6_open_items_h2_s5_a6` 7, `test_todo_landing_check` 23, `attack_s387a/test_s387a_attacks` 11, `test_s81b_stale_chunk_off` 29 of 29 gates and 19 of 19 mutants, `test_selfplay_trend_record` 5, `test_step3_stale_chunk_repro` 15 of 15.
- Ended 8:34:49 AM. `c7f34e3`, which landed meanwhile, holds exchange documents only.

**Limits to know before anything calls it**
- **It refuses every read once a closed release line of the kinds `bootstrap`, `pending_root`, `root` or `withdrawn` stands in the release record.** The owner's first release writes such a line, so from then on every read would stop (module docstring; check l026a). The brief of M1 items 16 and 17 must close this before the first caller.
- No test holds that nested objects count towards the depth limit; the module does it right (`READ_s738a.md`, G1).
- Beta Q3 (seven missing cases), Q4 and Q6 (theoretical) stay open; Q4 goes into the brief of items 16 and 17.
- The limits in `READY_s708a.md` and `READY_s733a.md` stand. The files those two name that are not in this folder were not landed: the runner of broken rules (by the brief), the probe scripts and their outputs.
