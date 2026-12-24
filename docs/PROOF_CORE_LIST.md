# Targeted proof: the core list

Owner rule 2026-12-15 18:00 (`CLAUDE.md`, "API-credit agents", proof routine). The core list is part of every
targeted proof: the landing gate runs every test file that imports or names a changed path, plus this list, in
NEW only, using every core; NEW reds are compared against the cached BASE results for the main commit. There is
no full-proof trigger here. The full suite list runs on main on demand, with Michael's yes, until he decides
where it runs; a new red there is traced to its landing and fixed forward.

Each suite below guards a contract that several packages share. Times are the longest seen on VM101 on
2026-12-11 under heavy load (agents' test logs), so they are upper bounds. Run with `~/venvs/torch`;
pytest suites with `-p no:cacheprovider --basetemp=<copy>/data/pt_<suite>`.

| Suite | Guards | Time |
|---|---|---|
| `scripts/todo_landing_check.py` | master list changed with any code landing | about 1 s (not timed) |
| `tests/test_why_report_flags.py` | argument-builder allow-list | 2 s |
| `tests/test_switch_check.py` | pipeline switches | 1 s |
| `tests/test_registry_repair.py` | switch registry | 1 s |
| `tests/test_registry_ll_register.py` | switch registry (LL switches) | 2 s |
| `tests/test_b39_s149_no_alias_write.py` | dataset alias | 2 s |
| `tests/test_b106_finalizer_alias_guard.py` | dataset alias at the finalizer | 2 s |
| `tests/test_b107_trial_end_flush.py` | Step 1 records | 14 s |
| `tests/test_step23_auto_proof.py` | Step 2/3 endpoints | 8 s |
| `tests/test_watcher_dispatch_nollm_notify.py` | WATCHER dispatch | 1 s |
| `tests/test_watcher_retries_zero_r18.py` | WATCHER retries | 2 s |
| `tests/test_benching_switch.py` | Step 5 benching switch | 19 s |
| `tests/test_r19_score_carryover.py` | Step 5 score carry-over | 1 s |
| `tests/test_walk_forward_gate_core.py` | walk-forward gate core | 60 s |

About 2 minutes one after another; about 1 minute of wall time spread across cores in both copies,
plus the clones and the package's own suites.

Changing this list is the owner's call.
