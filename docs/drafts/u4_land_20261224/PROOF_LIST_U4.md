## Prior record

Searches (at `1965846`, in a `git archive` tree with `package_u4_land.diff` applied, `/bin/grep`, every file type the grep names):
`/bin/grep -rlE 'daily3_scraper|scraper_config|scraper_sources|scraper_guards|scraper_evidence|scraper_6p2|scraper_u4|daily3scraper'
--include='*.py' --include='*.sh' --include='*.json' --include='*.txt' --include='*.md' --include='*.toml' --include='*.cfg' --include='*.ini' .`
without `docs/drafts/` and `docs/exchange/`; `/bin/grep -rlE 'owner_notice' tests --include='*.py'`, then in those files
`/bin/grep -lE 'daily3_scraper|utils/scraper_|utils\.scraper_|scraper_(config|sources|guards|evidence|fetch_transport)'`;
`/bin/grep -rlE 'TODO_CONSOLIDATED|todo_landing_check' tests scripts --include='*.py'`; `/bin/grep -rlE 'drafts/u4_land|u4_land_20261224' tests scripts`.
Forms followed: `docs/drafts/b209_landing_set_s765a/PROOF_LIST_b209.md` (base `16b1e35`, the latest list on main, its groups B and C) and
`docs/drafts/nw_landing_set_20261223/PROOF_LIST_NW.md` (arguments of the script-form files). **ALREADY RECORDED**: the forms, groups B and C,
the known reds. **NEW**: this list for U4 on `1965846`. **CHANGES A RULING**: nothing. Not searched: other machines, the private repository.

# U4 proof list on `1965846` (s774a, 2026-12-24)

Base: 1965846e4886f8b75b5f44b0763b8305bd457f61. **Not run here**: s774a runs no test. Rule: `CLAUDE.md`, proof routine item 1 (owner
2026-12-15): every test file that imports or names a changed path, every test file the package adds or changes, and
`docs/PROOF_CORE_LIST.md`, in NEW only; BASE from the main-sha cache; `scripts/todo_landing_check.py` and every suite that reads docs or git
history always in NEW. land_defaults does not run: neither Step 5 nor the landing path changes. Nothing here measures hit rate.

**What the greps found.** No test file on main imports or names a path the package changes; the hits outside the package are
`pa_pick3_scraper.py` (a comment naming `daily3_scraper.py` as its origin; not a test file), `CURRENT_STATUS.txt` and documents. Of the test
files that name `owner_notice`, only `tests/test_scraper_u4.py` also names a scraper file. The four owner-notice test files
(`tests/test_owner_notice.py`, `tests/test_owner_notice_attack_s572a.py`, `tests/test_owner_notice_attack_s581a.py`,
`tests/test_owner_notice_b209.py`) hold the word `scraper` once each, as a writer's name, and no scraper file; `utils/owner_notice.py` is not
changed by this landing, and they were run green at B209's landing (`docs/drafts/b209_landing_set_s765a/PROOF_RECORD.md:9`). They are not
in the gate by the rule; listed as group D, for the lead to add if wanted. `docs/TODO_CONSOLIDATED.md` changes: group C is every test file
that names it or `scripts/todo_landing_check.py`, as the B209 list (nine; `tests/attack_s387a/test_s387a_attacks.py` names the script in a
docstring, and the B209 list took it). No test names the record folder `docs/drafts/u4_land_20261224/`.

**Fixed paths** (`/bin/grep -noE` for `/home/michael…`, `'/tmp…'`, `/dev/shm…`, `~/…`, `/mnt/…` in each file; count in brackets):

| # | Grp | File | Form | Machine | Fixed paths found by grep |
|---|---|---|---|---|---|
| 1 | A | `tests/test_scraper_u4.py` (new) | script, `python3 tests/test_scraper_u4.py`, as every earlier run (146 tests; unittest classes) | VM101; or the Kamrui under `MemoryMax=4G`; or SER8 through `capjob.sh`: measured peak 68 MB, about 4 s (s739a, s742a). Its `TestTree` runs `git init` in its own temporary folder | none |
| — | A | `tests/scraper_u4_mutants.py` (new) | **not in the landing gate.** Not a test file: it rewrites files; pytest collects nothing in it. Only as `python3 tests/scraper_u4_mutants.py --tree <throw-away git archive tree>`, alone, on VM101 | — | none |
| 2 | B | `scripts/todo_landing_check.py` | script, `--base <BASE_SHA> --include-untracked`; always NEW; needs git history (a clone, not an archive tree) | VM101 | none |
| 3 | B | `tests/test_why_report_flags.py` | pytest | VM101 | none |
| 4 | B | `tests/test_switch_check.py` | pytest | VM101 | `/dev/shm` (3), `/dev/shm/sc_fixture_x` (1), `~/distributed_prng_analysis` (1), `~/tfm_test_fixtures/switch_check` (1), `~/tfm_test_fixtures/switch_check/sc_run_` (1), `"/tmp` (1), `"/tmp/sc_fixture_x` (1) |
| 5 | B | `tests/test_registry_repair.py` | pytest | VM101 | `~/distributed_prng_analysis` (1) |
| 6 | B | `tests/test_registry_ll_register.py` | pytest | VM101 | none |
| 7 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | VM101 | none |
| 8 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | VM101 | none |
| 9 | B | `tests/test_b107_trial_end_flush.py` | pytest | VM101 | none |
| 10 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 (red off VM101) | `/dev/shm` (6) |
| 11 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | VM101 | none |
| 12 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | VM101 | none |
| 13 | B | `tests/test_benching_switch.py` | pytest; git history | VM101 | none |
| 14 | B | `tests/test_r19_score_carryover.py` | pytest | VM101 | none |
| 15 | B | `tests/test_walk_forward_gate_core.py` | pytest | VM101 | `"/tmp/gate_STOP` (1) |
| 16 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | VM101 | `~/d7b_attack_inputs/ADMISSION_STALL_MAIN_RED.txt` (1), `"/tmp/x` (1) |
| 17 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | VM101 | none |
| 18 | C | `tests/test_proof_select_measured.py` | pytest | VM101 | `/mnt/scratch/tfm_worktrees/d2proof-20261214/pt/` (1) |
| 19 | C | `tests/test_proof_select.py` | pytest | VM101 | none |
| 20 | C | `tests/test_s81b_stale_chunk_off.py` | script (no `def test_`), `--out <NEW_ROOT>/logs/proof_u4/s81b`; checks git status: runs alone | VM101 | `/dev/shm.` (1) |
| 21 | C | `tests/test_selfplay_trend_record.py` | script (no `def test_`) | VM101 | none |
| 22 | C | `tests/test_step3_stale_chunk_repro.py` | script (no `def test_`), `--out logs/proof_u4/step3_stale_chunk_repro` (relative, under `logs/`); runs alone | VM101 | `/dev/shm.` (1), `/dev/shm/prng` (5), `/dev/shm/prng/step3` (1), `/dev/shm/prng/step3/` (2), `/home/michael/distributed_prng_analysis` (1), `/home/michael/distributed_prng_analysis/` (2) |
| 23 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest; LightGBM ignores the thread limit: runs alone | VM101 | none |
| 24 | C | `tests/test_todo_landing_check.py` | pytest; git history; always NEW | VM101 | none |
| D1-D4 | D | the four owner-notice test files above | pytest | VM101 | not grepped; not in the gate |

Pytest form, as `docs/PROOF_CORE_LIST.md`: `-p no:cacheprovider --basetemp=<copy>/data/pt_<suite>`, `~/venvs/torch`. Group B and C
peaks are not stated in my inputs, so they are placed on VM101.

**Known reds to compare against the BASE cache:** `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (red on main; the B209
proof saw the same failure text without the package, `PROOF_RECORD.md:9`); `tests/test_step23_auto_proof.py` off VM101.

**A chance red in row 1.** `test_marker_is_only_in_the_staging_files` goes red by chance about once in 260 runs. READY limit 29 says how to
tell it from a real red: only the `re.Match … match='987'` form can be chance; rerun the file alone once; record both.

**In a NEW tree** where the package is applied and not committed, its six new `.py` files are untracked; this list has no gate-22 suite.
`apply_todo_u4.py` stays outside every proof tree (an untracked `.py`).
