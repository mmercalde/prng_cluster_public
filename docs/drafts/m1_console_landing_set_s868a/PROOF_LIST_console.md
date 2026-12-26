# The console's landing: targeted proof list (s868a)

Base `53f2404`; NEW = that plus `package_console_land.diff`, the edited to-do and this folder. Rule: `CLAUDE.md`, proof routine item 1. `land_defaults` is not run: neither Step 5 nor the landing path changes.

**How it was made:** `grep -rlE` for each changed file's name, and for `observation_console`, over all `*.py` and `*.sh` outside `docs/drafts/`. Only the 13 console test files answer. All are pytest, need the torch venv, and node on the PATH (`~/.local/bin` on the Kamrui), or some tests are skipped.

| # | `tests/` | s868a, on `53f2404` + package | Time, peak | Earlier |
|---|---|---|---|---|
| 1 | `test_console_o2_practice.py` (new) | 17 passed | 6 s, 0.46 GB | l198a: 17 |
| 2 | `test_console_o2_view.py` | 65 passed, 2 skipped | 22 s, 0.15 GB | l198a: same |
| 3 | `test_observation_console_o1.py` | 51 passed, 6 skipped | 4 s, 0.05 GB | l198a: same |
| 4 | `test_console_o2_serve.py` | 88 passed | 6 s, 0.06 GB | l198a: same |
| 5 | `test_console_o2_cache_swap.py` | 25 passed | 115 s, 0.49 GB | l198a: same |
| 6 | `test_console_o2_trust.py` | 56 passed, 1 skipped | 53 s, 0.43 GB | l191a, before the corrections: same |
| 7 | `test_console_o2_ingest.py` | 69 passed | 7 s, 0.43 GB | l191a: same |
| 8 | `test_console_o2_split_seed.py` | 5 passed | 1 s, 0.04 GB | l191a: same |
| 9 | `test_console_o2_metric_receiver.py` | 24 passed | 8 s, 0.04 GB | l191a: same |
| 10 | `test_console_o2_metric_receiver_s161r.py` | 23 passed | 1 s, 0.04 GB | l191a: same |
| 11 | `test_console_o2_metric_receiver_s164r.py` | 76 passed | 13 s, 0.05 GB | l191a: same |
| 12 | `test_s263a_console_o2_attack.py` | 6 passed | 4 s, 0.43 GB | l191a: same |
| 13 | `test_s271a_console_o2_attack.py` | 3 passed | 20 s, 0.43 GB | l191a: same |
| 14 | `scripts/todo_landing_check.py` (script) | pass, on main and in both orders with the documents set | 1 s | |

**Not run here, for the finisher:**
- They name the to-do list: `test_todo_landing_check.py`, `test_proof_select.py`, `test_proof_select_measured.py`. In a comment or docstring only, by the lists of s854a and s865a: `test_b136_step5_all_families_failed.py`, `test_s81b_stale_chunk_off.py`, `test_selfplay_trend_record.py`, `test_step6_open_items_h2_s5_a6.py`, `test_step3_stale_chunk_repro.py`.
- The 13 test files of `docs/PROOF_CORE_LIST.md`. None names a changed path. `test_step23_auto_proof.py` runs on VM101 only (item 6's list, by s854a).

**Known red on main:** none known for 1 to 14; no BASE run was made here.
