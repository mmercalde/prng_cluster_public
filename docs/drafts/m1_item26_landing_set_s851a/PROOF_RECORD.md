# M1 item 26: proof record (finisher, 2026-12-26)

NEW = main `c6ed5ce` with the console's practice view beneath, plus this package (l223a's corrected draws, read by l225a). The earlier runs named below stood on `56a15b1` and `53f2404`; what came between changes documents and the console only. Between those runs and the landed package only `agents/retrain_check.py` and `tests/test_retrain_histories.py` changed.

**SER8, 99 files, 2026-12-25 (launcher, `i26-20261225`): 88 green, no red that item 26 causes.** Red on main with the same text: `test_hash_policy_b1_b6`, `test_registry_ll_register`, `test_item4c_history_binding`, `test_s172_run4_routing_patch` (only the order of four names differs), `ch14_wave2_mutants`, `ch14_wave1_mutants`. `test_item4b_input_binding` was red there because other tests had left `.py` files under `data/` of the same clone; alone in a fresh clone 35 of 35 gates and 33 of 33 mutants (VM101, 7:00 PM). `test_retrain_swap` 63 of 64, because SER8 has no NVIDIA card; 64 of 64 on VM101 with its card (4:16 PM). `test_hash_fields_b7_b9_b10_b11` checked nothing there without `--out`; it ran on VM101, below.

**SER8, eight files on `53f2404`, 6:30 PM (`i26e-20261225`): 8 of 8 green.**

**SER8, with l223a, 2026-12-26, 12:55 AM (`i26f-20261226`):** `test_retrain_histories`, `test_practice_loop_item54`, `test_why_report_flags` and `test_step3_stale_chunk_repro` green; `test_retrain_swap` 63 of 64, the card again.

**VM101, 2026-12-25, 7:00 PM, on `53f2404`:** `test_chapter13_storage_errors` 180, `test_chapter13_previous_result` 89, `test_outcome_known_k125` 11, all green.

**VM101, 2026-12-26, 12:51 to 1:21 AM, one file at a time, no card:** green: `test_loop_wiring` 10, `test_step23_auto_proof` 21, `test_hash_fields_b7_b9_b10_b11` with all mutants caught, `test_todo_landing_check` 23, `test_ll8_attribution_cycle` 32 gates and 27 mutants, `test_ll6_inference_bundle` 16 gates and 17 mutants, `why_flags_mutants` 25 of 25. Red with the same failing lines as on main: `test_loop_entry_replay` (E09, E28) and `test_grading_link` (G61).

## One red that main does not have, closed in the test and not in a program

`tests/test_item4_step2_reach.py`, gate `G6.step5_records`: it had run nowhere with item 26 and was found when every test that names a changed program was laid against what had run. It compares Step 5's record with the Step 2 switch on and off and allows only named keys to differ. Item 26 writes one key more, `data_context.retrain_recipe` (`meta_prediction_optimizer_anti_overfit.py:5187`); it names the Step 2 pin, so on and off must differ. By reading, the key is added after the data fingerprint is made; `fingerprint_hash` does not move and is still compared. The correction is written by the finisher and is not in the builders' set, nor was it before Gemini: the advisor read it at its lines and said yes on 2026-12-26, 2:02 AM.

```diff
+    # [item 26, 2026-12-26] data_context.retrain_recipe is new: it names the Step 2 pin, so on and off differ (gated in
+    # tests/test_retrain_histories.py); it is added after the fingerprint, and fingerprint_hash is still compared here
+    dc.pop("retrain_recipe", None)
```

With it 79 of 80 (1:21 AM), as on main. The one left, `G1.step5_off_log_identical`, is main's; with item 26 its text has one line more, because Step 5 says "the recipe of this model is not kept" when a run has no Step 2 file. With both switches off that line and the recipe in the model's record are what differs.

**Known:** `test_retrain_histories` can be red at its line 2273 in about 1 of 13 runs, because its made-up net has no fixed seed (l225a); a seed comes with the training history's package.

## Not run

`test_watcher_halt_persistence` (owner's direction of 2026-12-25, 11:38 AM) and `test_ll_feature_settings`, as in the earlier lists. `test_ch14_diag_land_defaults` ran before l177a (lead, both parts green) and is not touched since.
