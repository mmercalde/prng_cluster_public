# One Telegram text at the retrain limit: proof record (finisher, 2026-12-28 and 29)

**The set.** `package_cap_text.diff` is byte for byte the package of Beta's third review (`f13378ed16665781`). Main took only documents between its base `9691f25` and this landing. No switch of its own; as shipped a person approves retrains and no text is sent.

**Owner's yes to this landing:** the landing itself is his: he alone runs the landing command, and nobody lands this for him. His words for the proof and this set, 2026-12-29, 5:31 AM: "Yes, authorize the Finisher to run the 16 Telegram verification tests on VM101 under the stated isolation, memory and execution safeguards. Once verification passes, prepare the implementation landing immediately."

**Which tests.** Every test file on main that names one of the two changed programs, the two changed test files and `docs/PROOF_CORE_LIST.md`: 20 files, each on exactly this package, VM101, processor only, one at a time, scratch copies, no real draws, no real Telegram text (a guard refuses the sender).
- **5 by the lead, 2026-12-28:** green: `test_watcher_trigger_approval` 256, `test_watcher_safety_repairs` 21 of 21, `test_why_report_flags` 32, `test_retrain_histories` 257, `test_practice_loop_item54` 75.
- **15 by the finisher in 16 runs, 2026-12-29, 5:35 to 5:38 AM, on main `560bf5b`:** 14 files green, among them `s109h_dispatch_nollm_notify_mutants` (every planted fault caught), `test_watcher_dispatch_nollm_notify` 35, `test_watcher_followup_repairs`, `test_watcher_retries_zero_r18` 32, `test_walk_forward_gate_core` 28, `test_proof_select` 287. One is red on main too, with the same failing text: `test_registry_ll_register`, A-LL-ARGV, 1 of 9.
- **`test_step23_auto_proof`, 21 passed, ran a second time:** the first run stood beside a review by Beta that had just begun, which the order did not allow; it touched nothing in main. Again with main quiet: 21 passed, 6:06 AM, on main `dd0ad96`.
**No red is the package's.** After `560bf5b` main took only exchange documents.

**Left out, with the reason:** `test_watcher_halt_persistence` (owner's direction of 2026-12-25); `test_selfplay_nn` (names a changed program in a comment only).

**Stated limits** stand in `READY_cap_text.md` and in row B225.
