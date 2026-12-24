# Item 49: what the read s754a adds to s745a's record (lead, 2026-12-24 9:14 AM)

Base: restate as main's head at staging. The three hunks applied on `684a012` and `after_sha256.txt` held there (s754a); the test hunk moves once B119 and B137 are on main: use `i49_test_hunk_refit.diff` of s758a and make `after_sha256.txt` again.

To-do check: the landing before it leaves a row that says "this commit"; fill its hash, or C2 fails. Two stop lines in the owner's block: after `sha256sum -c` (OK three times, stop otherwise) and after `python3 scripts/todo_landing_check.py` (no FAIL line, stop otherwise).

Limits to add, word for word:
- With `scored` as the default on every WATCHER route except the loop, Step 6 also refuses (exit 1, "STEP 6 REFUSED") when the model's sidecar records neither `training_input` nor `survivor_source.survivor_count` (a model from before Step 5 v3.1), has no `holdout_window`/`training_window` `end_draw`, is missing, or when the scored rows carry an applied Step 2 stamp and the model does not, or the other way round (`prediction_generator.py:1516-1520`, `:1588-1591`, `:1599-1602`, `:1567-1569`).
- A person who passes an own `survivors_forward` file and no `survivor_source` used to get `intersection` on that file; now `scored` is used and the file is only logged as "not read" (`prediction_generator.py:1985-1987`).
- On current output none of these worked before, because every Step 1 run writes `forward_survivors.json` as a summary (`window_optimizer_integration_final.py:4594`). They act on old run folders and on runs by hand.
- The stale text in the fragment (`why_null_is_byte_identical`, old line numbers) is read by no program and stays.
