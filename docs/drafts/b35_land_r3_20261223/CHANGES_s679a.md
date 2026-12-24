# Changes from r2 to r3 (s679a)

Base: d1ec02ecf90452ad57f00c345e705af469f375f8. Searches and labels: `READY_b35_land.md`, "Prior record". Nothing here measures hit rate.

## Test edits, by file and line

Line numbers are after the package. The edits are s674a's, applied as drafted.

- **`tests/test_attack_s467a_b143_b144.py:238`.** `T._b143_b144_undo(live)` becomes `T._b143_b144_undo(T._b35_undo(live))`. Reason: the test compares the live WATCHER with the file at `53e19fc`, byte for byte, and B35 adds 26 lines. `_b35_undo` (`tests/test_why_report_flags.py:586`) takes out exactly those lines and refuses any other line with the B35 mark.
- **`tests/test_watcher_b109_loopback.py:29`.** Imports `utils.step2_config`. Reason: the stub at `:119` uses its writer.
- **`tests/test_watcher_b109_loopback.py:36-38`.** Adds `SCORER`, eleven Step 2 settings. Reason: the writer refuses a config that is not complete and inside the declared search space.
- **`tests/test_watcher_b109_loopback.py:68-69`.** The rig copies `run_scorer_meta_optimizer.sh` into its folder. Reason: WATCHER reads it before Step 2 (`agents/watcher_agent.py:3143`) and refuses the step when it cannot. The rig never runs it.
- **`tests/test_watcher_b109_loopback.py:119-122`** (was `:113`). The Step 2 stub writes a config and its pin through the real writer. Reason: WATCHER checks after Step 2 that the pair matches and the pin is new (`agents/watcher_agent.py:3180-3186`). The study name holds a time stamp so that the pin differs on each run.

No assertion was removed or loosened to accept a different outcome; the first edit changes what one assertion compares, as described.

## Set files

- `package_b35_land.diff`: r2's diff byte for byte, then `delta_r2_to_r3.diff`.
- `delta_r2_to_r3.diff`, `DELTA_FOR_ATTACK.md`, `CHANGES_s679a.md`, `log_r3_*.txt`: new.
- `landing_sha256.txt`: the two test files added; the to-do line taken out (the lead adds it).
- `landing_paths.txt`: the two test files, the r3 folder and its files. `docs/TODO_CONSOLIDATED.md` stays on it.
- `run_b35_proof.sh`: the base (two places), two hash checks added, the to-do hash left as `TODO_SHA256_SET_BY_LEAD`, which makes the runner refuse. The job table is unchanged.
- `PROOF_LIST_B35.md`: title, base, a note on r3, and the notes of rows 13, 16 and 62. The B109 file was already row 62.
- `HAND_LANDING.md`: base, folder names, the two test files, the to-do hash step, the commit text.
- `READY_b35_land.md`: r3's head, prior record, package, to-do and proof sections. The limits are unchanged.
- Left out: `todo_edit.diff` and `todo_landing_check.txt` (the lead makes the to-do edit last) and `CHANGES_s657a.md` (r2's own record).
- Copied unchanged: r2's eleven `log_*.txt` files.
