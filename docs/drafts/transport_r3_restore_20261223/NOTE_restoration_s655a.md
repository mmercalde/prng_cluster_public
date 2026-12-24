# The two restored catches (s655a, 2026-12-23)

Where an older record in this clone differs from the R3 request, the request is right. The older records are kept as written.

- `RESTORATION.diff`: the restoration alone, against s639a's delta (the state s645a attacked). Two files: the s553a tests and the runner.
- `package_tests_r3_restored.diff`: all test changes against the package read in R2. It replaces `../transport_r3_20261223/package_test_fixes_r3.diff`,
  which stops before the restoration. (That older diff also adds `LIMITS_TEXT_for_R3.md`; that file is unchanged.)
- `run_logs/`: s655a's runs. `checks.py`, `parts.py` and `lookup_late.py` made three of them; `lookup_late.py` needs `lib.py`
  from `../transport_r3_attack_20261223/repro/`. The attack's own scripts were run again with their row number changed from 68 to 70, because
  the runner now has 69 rows of its own.
- Out of date in the older records: `NOTE_corrections_s653a.md` names HEAD `6a0613e` (now `b11ce2f`) and says that the runner loses the two late-return
  faults (it catches both now). `ATTACK_s645a.md` and `check_s653a/` describe the state before the restoration, and their A553 and M line numbers are of that state.
- `tests_s597a.py` now runs its three owner-notice tests, because `utils/owner_notice.py` is on main at `b11ce2f`: 5 run, 2 expected failures, no skip.
  The same on s639a's files.
