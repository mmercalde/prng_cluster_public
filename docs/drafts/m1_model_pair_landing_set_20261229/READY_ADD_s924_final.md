# Item 26, the judged model beside the refit: the package behind its attack (lead, 2026-12-27, 7:04 PM)

`package_item26_pair.diff` (`79c70a1d92c23014`) on `9691f25` = s924a's package plus the corrections that attacker s925a tried. The attacker's three tests stand at the end of `tests/test_retrain_histories.py`, not in a new file; the lead moved them and changed no line but their imports. It replaces `package_s924a.diff`. `READY_s924a.md` and `ATTACK_s925a.md` stay valid beside this page. Off by default; its activation on real draws is held by Michael.

**What changed behind the attack (BREAK 0, GAP 4, NIT 4; no road on which a model that has seen a held-back draw votes, no draw and no model lost):**
- GAP 1, fixed: when only files of the judged reference are half replaced, the notice says that the live model is the old one, whole, and predicts; before it said that Step 6 refuses the folder.
- GAP 2, fixed: the second training starts without the first training's model files, as the first one did.
- GAP 3, fixed: three tests, each red with its planted fault.
- GAP 4, NOT REACHABLE TODAY, TO BE CLOSED WITH THE ACTIVATION: `_adopt_live_model` (`agents/watcher_loop.py:3668-3686`) takes the first file of the list as the model. With a pair the first file is the judged model. The loop gives requests to this road in practice only, where the setting does nothing.

**Limits, in addition to READY:**
- Turning the setting off behind a pair is no clean way back: the live refit has seen the held-back draws, so every retrain is refused until 300 newer draws are there (row B235's known consequence). READY's sentence on this point is too short.
- Three refusals call the judged reference "the live model", and one names Step 6 for a foreign file in `judged_reference/`, which Step 6 never reads. The refusals themselves are right.

**Run:** `tests/test_retrain_histories.py` 287 of 287 with all corrections, VM101, processor only, by the lead, 6:54 to 6:58 PM. By the attacker before them: `test_practice_loop_item54` 74, `test_practice_loop_aligned_s911a` 15, `test_sequence_alignment_s909a` 124, `test_watcher_loop_lane_a` 40, `test_watcher_safety_repairs`: all green. A practice loop with four retrains gave the same files and decisions with the setting off and on as `9691f25`.
