# Proof list for the fetch transport's landing (s717a, 2026-12-23)

Made on `665e8b4`. NEW only, on a clone whose HEAD is one local commit equal to the staged tree. New reds are compared
with the BASE cache of the main commit it lands on. **28 files: 6 of the package, 14 core, 8 that name the to-do list.**

- **Selection, commands:** `grep -rlE 'scraper_fetch_transport' tests scripts utils *.py agent_manifests configs` on `665e8b4`: no file, so
  only the package's own six name the module. `grep -rlE '\b(TODO_CONSOLIDATED|todo_landing_check)\b' tests`: nine files.
  `docs/PROOF_CORE_LIST.md`: 14 entries.
- **Left out:** `tests/attack_s387a/test_s387a_attacks.py`. It names only the landing checker, which does not change (as in B156's list).
- **If item 10 changes a file that names the to-do list or the core list, run the two searches again.**
- **Forms.** `sc`: `python3 -B -u FILE ARGS` (package files: no arguments). `py`: `python3 -B -m pytest -q -p no:cacheprovider
  --basetemp=<proof folder>/pt_<suite> FILE`. The forms of rows 7 to 28 are those of B156's proof (`PROOF_LIST_B156.md`).
- **Where.** "any" = VM101, the Kamrui or SER8. Taken from B156's list for rows 7 to 28; not measured again here.
- **Python.** The transport was built and reviewed on 3.10.12; row 55 of the runner depends on it (stated limit).
- **Network.** The package's files use 127.0.0.1 only. A sandbox that refuses sockets cannot run them all (Beta's could not).

| # | Why | File | Form | Arguments | Where | Expected / run here |
|---|---|---|---|---|---|---|
| 1 | package | `tests/test_scraper_fetch_transport.py` | sc | none | any | 65 run, OK; run here |
| 2 | package | `tests/test_scraper_fetch_transport_attack_s536a.py` | sc | none | any | 26 run, OK; run here |
| 3 | package | `tests/test_scraper_fetch_transport_attack_s545a.py` | sc | none | any | 41 run, OK; run here |
| 4 | package | `tests/test_scraper_fetch_transport_attack_s553a.py` | sc | none | any | 47 run, OK, 5 expected failures; run here |
| 5 | package | `tests/test_scraper_fetch_transport_attack_s565a.py` | sc | none | any; a loaded machine can turn one test red (0.02 s deadline, stated limit): rerun it alone | 22 run, OK, 1 expected failure; run here |
| 6 | package | `tests/test_scraper_fetch_transport_mutants.py` | sc | none; about 10 minutes | any; run it alone, not beside heavy suites | rc 0, 75 rows: 74 killed, row 55 declared; run here |
| 7 | core | `scripts/todo_landing_check.py` | sc | `--base <BASE> --include-untracked` | any | also in `stage_transport.sh`, check E |
| 8 | core | `tests/test_why_report_flags.py` | py | none | any | owed |
| 9 | core | `tests/test_switch_check.py` | py | none; `E2E_SELFTEST_DIR` in the proof folder | any | owed |
| 10 | core | `tests/test_registry_repair.py` | py | none | any | owed |
| 11 | core | `tests/test_registry_ll_register.py` | py | none; `E2E_SELFTEST_DIR` in the proof folder | any | owed; `test_ll_argv_behaviour` is red on main (B156's list) |
| 12 | core | `tests/test_b39_s149_no_alias_write.py` | py | none | any | owed |
| 13 | core | `tests/test_b106_finalizer_alias_guard.py` | py | none | any | owed |
| 14 | core | `tests/test_b107_trial_end_flush.py` | py | none | any | owed |
| 15 | core | `tests/test_step23_auto_proof.py` | py | none | **VM101 only** (the rig map names its host name) | owed |
| 16 | core | `tests/test_watcher_dispatch_nollm_notify.py` | py | none | any | owed |
| 17 | core | `tests/test_watcher_retries_zero_r18.py` | py | none | any | owed |
| 18 | core | `tests/test_benching_switch.py` | py | none | any | owed |
| 19 | core | `tests/test_r19_score_carryover.py` | py | none | any | owed |
| 20 | core | `tests/test_walk_forward_gate_core.py` | py | none | any | owed |
| 21 | names the to-do list | `tests/test_b136_step5_all_families_failed.py` | py | none | any | owed |
| 22 | names the to-do list | `tests/test_proof_select.py` | py | none | any | owed |
| 23 | names the to-do list | `tests/test_proof_select_measured.py` | py | none | any | owed |
| 24 | names the to-do list | `tests/test_s81b_stale_chunk_off.py` | sc | `--out logs/proof_transport/s81b` | any | owed |
| 25 | names the to-do list | `tests/test_selfplay_trend_record.py` | sc | none; reads old commit `f66b534`, so a full clone | any | owed |
| 26 | names the to-do list | `tests/test_step3_stale_chunk_repro.py` | sc | `--out logs/proof_transport/step3_stale_chunk_repro`; never in two lanes at once (`/dev/shm/prng`) | any | owed |
| 27 | names the to-do list | `tests/test_step6_open_items_h2_s5_a6.py` | py | none | any | owed |
| 28 | names the to-do list | `tests/test_todo_landing_check.py` | py | none | any | owed |

The core suites read the dataset copies at the clone's root (B156's list); no dataset was available or read in this job, one more reason rows 8 to 28 are owed.
