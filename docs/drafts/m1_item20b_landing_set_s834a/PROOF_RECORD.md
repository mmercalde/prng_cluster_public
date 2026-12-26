# M1 item 20 part b: proof record (finisher, 2026-12-25, 4:01 PM)

The proofs stand on `ee19d38`; the commits since then (`56a15b1`, `7e81968`) change documents under `docs/exchange` only. NEW = main + this package.

**VM101, 22 files, one at a time, in a scratch clone, WITHOUT item 27 beneath, 2:27 to 2:47 PM.** 18 green, among them `test_chapter13_storage_errors` 180, `test_chapter13_previous_result` 89, `test_practice_loop_item54` 46, `test_retrain_histories` 120, `test_walk_forward_gate_apply` 77, `test_watcher_loop_lane_a` 30, `test_loop_wiring` 10. Red as main is, by earlier runs of main: `test_loop_entry_replay` (E09, E28), `test_stage_release_k3` (KX0), `test_grading_link` (G61). The fourth red is the first below.

**SER8, 54 files, 2:08 to 2:26 PM, with items 59 and 27 beneath.** 50 green, 4 red in NEW and BASE with the same text: `test_practice_loop_item54` (because of item 27; 46 of 46 without it, above), `test_s172_run4_routing_patch`, `test_registry_ll_register`, and `test_hash_fields_b7_b9_b10_b11`, which was started without `--out` and checked nothing in either tree. It then ran on VM101 with it: the second below.

## Two reds that main does not have, each closed in the test and not in a program

Both changes were written by the finisher and are not in the lead's set, nor were they before Beta. The advisor read both and said yes: the first 3:05 PM, the second 3:58 PM.

1. `test_ll6_inference_bundle` builds the Chapter 13 object without `__init__`, so it had no `trigger_manager`, which `run_cycle` now reads first (`chapter_13_orchestrator.py:488`). Every real start sets it (`:239`). With the line 16 of 16 gates, 17 of 17 mutants (2:53 PM).
2. `test_hash_fields_b7_b9_b10_b11`, gate ENC, compares class and text of each loader's error with commit `75dc413`. For a damaged file `load_json_safe` now raises a `ValueError` that names the file and says what to do; the loader's own error is its cause. 23 of 224 cells differed, all of this loader. The test now compares the cause there, class and text. A search and reading found no caller that asks for the narrower class. With the lines 7 of 7 gates, 41 of 41 mutants (3:48 PM); main alone passes all too (3:46 PM).

The added lines, nothing is taken out:

```diff
+        o.trigger_manager = None  # built without __init__; run_cycle reads its cooldown first (M1 item 20 part b)
+                if ln == "c13.load_json_safe" and " cannot be used, it is cut short or damaged: " in str(e):
+                    e = e.__cause__  # M1 item 20 part b names the file and keeps the loader's own error as the cause
```

## Not run

- `test_watcher_halt_persistence`, which names `chapter_13_orchestrator.py`: a test of the stop flag, left out by the owner's direction of 2026-12-25, 11:38 AM (nothing of items 45 and 47 is tested until the reboot investigation is closed).
- `test_ll_feature_settings`: as in the earlier lists.
