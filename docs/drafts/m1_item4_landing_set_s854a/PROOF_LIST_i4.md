# M1 item 4 landing: targeted proof list (s854a)

Base: `56a15b1`; NEW = that plus `package_i4_land.diff`, the edited to-do and this folder. BASE is the cache of main's commit at the landing.
Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file. `land_defaults` is not run: neither Step 5 nor the landing path changes.

**How it was made** (on `56a15b1` with the package; `docs/drafts/` left out):
- **A**, every test file that names a changed path: `grep -rlE 'daily3_scraper|scraper_6p2|scraper_mask_saved_pages|scraper_transport_adapter|scraper_config|scraper_u4_mutants|test_scraper_u4' --include=*.py --include=*.sh .`
- **T**, the tests of the transport. They name no changed path, and its file is unchanged; the finisher may cut them.
- **C**, every test file that names `TODO_CONSOLIDATED`. **K**, the 14 entries of `docs/PROOF_CORE_LIST.md`.

Form was read from each file (pytest where it has a `def test_`), the times are of this job on its own machine unless said otherwise. No file of A, T or K holds `/home/michael`.

| # | Group | File | Form | Needed first | Last result |
|---|---|---|---|---|---|
| 1 | A, new | `tests/test_scraper_mask_saved_pages.py` | pytest | nothing | s854a: 26 pass (script form), 1 s, 25 MB |
| 2 | A, new | `tests/test_scraper_transport_adapter.py` | pytest | numpy (the torch venv) | s854a: 41 pass (script form), 6 to 11 s, 63 MB |
| 3 | A, changed | `tests/test_scraper_u4.py` | pytest | the torch venv | s854a: 162 pass (script form), 97 s with its folders on disk, 71 MB. With `TMPDIR` in memory it takes seconds |
| 4 | A, changed | `tests/scraper_u4_mutants.py` | script: `TMPDIR=<folder in memory> python tests/scraper_u4_mutants.py --tree <throw-away git archive tree>` | the torch venv; a tree of its own without `.git`, never a lane's clone: it changes files and puts them back | s854a: 179 of 179 caught, **105 s with `TMPDIR` in memory**, 70 MB; on disk much longer (each fault runs its test class again) |
| 5 | A | `tests/test_stage_release_u3.py` | pytest | the torch venv | READY_l152a: 305 pass, with item 6; not run here |
| 6-9 | T | `tests/test_scraper_fetch_transport.py`, `_attack_s536a`, `_attack_s545a`, `_attack_s553a` | pytest | nothing known | READY_l152a: 65, 26, 41, 47 (5 expected failures) |
| 10 | T | `tests/test_scraper_fetch_transport_attack_s565a.py` | pytest | l152a ran it in pieces | READY_l152a: 22 (1 expected failure) |
| 11 | C, K | `scripts/todo_landing_check.py` | script | a clone with git history; the to-do edited with `--final`; always NEW | not run |
| 12 | C | `tests/test_todo_landing_check.py` | pytest | git | not run |
| 13 | C | `tests/test_proof_select.py` | pytest | git | not run |
| 14 | C | `tests/test_proof_select_measured.py` | pytest | git | not run |
| 15 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | git | not run |
| 16 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | LightGBM: run it alone (item 6's list) | not run |
| 17 | C | `tests/test_s81b_stale_chunk_off.py` | script | `--out` under the clone's `logs/` (item 6's list) | not run |
| 18 | C | `tests/test_selfplay_trend_record.py` | script | git | not run |
| 19 | C | `tests/test_step3_stale_chunk_repro.py` | script | **names `/home/michael` in three lines: read them before running**; `--out` under the clone's `logs/` | not run |
| 20-32 | K | `test_why_report_flags`, `test_switch_check`, `test_registry_repair`, `test_registry_ll_register`, `test_b39_s149_no_alias_write`, `test_b106_finalizer_alias_guard`, `test_b107_trial_end_flush`, `test_step23_auto_proof`, `test_watcher_dispatch_nollm_notify`, `test_watcher_retries_zero_r18`, `test_benching_switch`, `test_r19_score_carryover`, `test_walk_forward_gate_core` (all `tests/`) | pytest | git for the first five, `test_step23_auto_proof`, `test_benching_switch`, `test_r19_score_carryover` | not run |

**32 distinct files.** Lines 15 to 19 name the to-do only in a comment, not as a file they read; the finisher may cut them.

**Machine:** `tests/test_step23_auto_proof.py` on VM101 only (it checks the host name; item 6's list). All others on VM101, the Kamrui (4 GB, no swap, at most five jobs, 8 GB free at the start) or SER8 (6 GB, two jobs). No line needs a GPU. Nothing in A goes out to a site: the sender is a stand-in, and the real one ends the test.

**Known red on main:** none known for A. For the rest compare with the BASE cache.
