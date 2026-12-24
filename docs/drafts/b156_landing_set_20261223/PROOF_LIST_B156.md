# B156 targeted proof list (s615a, 2026-12-23)

Base: eb11b1b902b2fcd89317cd3c74960e6df0755d99

**27 files: 26 on the Kamrui, 1 on VM101.** NEW only. That is the 23 jobs of cx-b156j plus the four review files.
Nothing here was run as a proof. Each file has one form.

    bash run_b156_proof_kr.sh NEW_ROOT OUT eb11b1b902b2fcd89317cd3c74960e6df0755d99

NEW_ROOT is a fresh full clone whose HEAD is one local commit on the base: `package_b156_land.diff` and the to-do edit.

## Forms

- `py`: `python3 -B -m pytest -q -p no:cacheprovider --basetemp=<under OUT> FILE`
- `sc`: `python3 -B -u FILE ARGS`
- `b156`: the shipped file, unittest, through a small driver the runner writes
- `rv`: a review file, pytest, through the same driver

The B156 files hard-code the scratch root `/tmp/b156f_scratch`. The driver moves it under OUT in memory, the way
`run_review_suite.py` (s606a) does. The files are not changed for this.

## Files

| # | Why | File | Form | Arguments | Where |
|---|---|---|---|---|---|
| 1 | package | `tests/test_b156_proof_lane.py` | b156 | none | Kamrui |
| 2 | package | `tests/test_b156_proof_lane_attack_s455a.py` | rv | none | Kamrui |
| 3 | package | `tests/test_b156_proof_lane_attack_s464a.py` | rv | none | Kamrui |
| 4 | package | `tests/test_b156_proof_lane_attack_s469a.py` | rv | none | Kamrui |
| 5 | package | `tests/test_b156_proof_lane_attack_s480a.py` | rv | none | Kamrui |
| 6 | core | `scripts/todo_landing_check.py` | sc | `--base BASE_SHA --include-untracked` | Kamrui |
| 7 | core | `tests/test_why_report_flags.py` | py | none | Kamrui |
| 8 | core | `tests/test_switch_check.py` | py | none; `E2E_SELFTEST_DIR` under OUT | Kamrui |
| 9 | core | `tests/test_registry_repair.py` | py | none | Kamrui |
| 10 | core | `tests/test_registry_ll_register.py` | py | none; `E2E_SELFTEST_DIR` under OUT | Kamrui |
| 11 | core | `tests/test_b39_s149_no_alias_write.py` | py | none | Kamrui |
| 12 | core | `tests/test_b106_finalizer_alias_guard.py` | py | none | Kamrui |
| 13 | core | `tests/test_b107_trial_end_flush.py` | py | none | Kamrui |
| 14 | core | `tests/test_step23_auto_proof.py` | py | none | **VM101 ONLY** |
| 15 | core | `tests/test_watcher_dispatch_nollm_notify.py` | py | none | Kamrui |
| 16 | core | `tests/test_watcher_retries_zero_r18.py` | py | none | Kamrui |
| 17 | core | `tests/test_benching_switch.py` | py | none | Kamrui |
| 18 | core | `tests/test_r19_score_carryover.py` | py | none | Kamrui |
| 19 | core | `tests/test_walk_forward_gate_core.py` | py | none | Kamrui |
| 20 | names the to-do list | `tests/test_b136_step5_all_families_failed.py` | py | none | Kamrui |
| 21 | names the to-do list | `tests/test_proof_select.py` | py | none | Kamrui |
| 22 | names the to-do list | `tests/test_proof_select_measured.py` | py | none | Kamrui |
| 23 | names the to-do list | `tests/test_s81b_stale_chunk_off.py` | sc | `--out logs/proof_b156/s81b` | Kamrui |
| 24 | names the to-do list | `tests/test_selfplay_trend_record.py` | sc | none; reads old commit `f66b534`, so a full clone | Kamrui |
| 25 | names the to-do list | `tests/test_step3_stale_chunk_repro.py` | sc | `--out logs/proof_b156/step3_stale_chunk_repro` | Kamrui |
| 26 | names the to-do list | `tests/test_step6_open_items_h2_s5_a6.py` | py | none | Kamrui |
| 27 | names the to-do list | `tests/test_todo_landing_check.py` | py | none | Kamrui |

- **#14 is VM101 only:** the committed rig map names VM101's host name. On the Kamrui 13 of 21 are red (B150 record).
  The runner names it, writes it to `OUT/vm101_only.txt` and does not run it. On VM101, from the same package commit:
  `python3 -B -m pytest -q -p no:cacheprovider --basetemp=<proof folder>/pt tests/test_step23_auto_proof.py`.
- **Left out:** `tests/attack_s387a/test_s387a_attacks.py`. It names only the landing checker, which does not change.
- **Selection:** `grep -lE 'TODO_CONSOLIDATED|todo_landing_check|proof_lane' -r tests` on eb11b1b with the package gives the
  13 test files above plus s387a; the core list is `docs/PROOF_CORE_LIST.md` (14 entries, all present).
- **Dataset copies:** the B167 list says the core suites read the dataset copies at the clone's root. The runner allows
  those ignored files in NEW_ROOT and nothing else. I did not check which file needs them.

## Expected

- #4: 32 passed, 1 xfailed (T5). #5: 16 passed, 2 xfailed (A4, A7). An `XPASS(strict)` is a red.
- #10: one red, `test_ll_argv_behaviour`, red on main (B150 record). Compare the name with the BASE cache.
- #6: green only with the whole of `todo_rows.txt` edits 1 to 3 in the commit.
