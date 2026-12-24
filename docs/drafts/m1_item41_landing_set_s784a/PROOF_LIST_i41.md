# M1 item 41 landing: targeted proof list (s784a)

Base: `4128f4ff68dca2a3605b6c1185b99bd9288fb284`.

**24 lines, plus one line the lead decides. Not run here**: s784a runs no test. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE results must be those of `4128f4f`, or of a docs-only commit after it, such as the exchange commit E (proof routine item 2).

**No test has ever run on `4128f4f`**, nor on `d563a51`. The builder ran the new file on `496fa25` (14 passed), the last attack (l076a) on `36c0a3b` (14 passed); Gemini ran nothing. Between `496fa25` and `4128f4f` none of `agents/watcher_agent.py`, `agents/walk_forward_gate_apply.py`, `agents/watcher_loop.py`, `agent_manifests/full_scoring.json`, `agent_manifests/reinforcement.json`, `run_step3_full_scoring.sh`, `generate_step3_scoring_jobs.py`, `meta_prediction_optimizer_anti_overfit.py` changed (request S6 for `496fa25..d563a51`; `git diff --name-only d563a51 4128f4f` on the same paths: none).

Changed paths: `tests/test_item41_watcher_step2_argv.py` (new) and `docs/TODO_CONSOLIDATED.md` in commit A; `docs/exchange/GEMINI_LEDGER.md` and new documents only in commit E.

## How the list was made (on a `git archive 4128f4f` tree with the package applied)

- **A**, every file that imports or names the new file: `/bin/grep -rlE 'test_item41|WATCHER_STEP2_ARGV_CHECK|check_watcher_step2_argv|WatcherArgvMismatch' --include='*.py' --include='*.sh' --include='*.json' --include='*.toml' --include='*.ini' --include='*.cfg' .` gives 1 hit, the new file itself. No other file names it.
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries (`:15-28` on `4128f4f`), none in A.
- **C**, because the to-do changes, every test file that names `TODO_CONSOLIDATED` or `todo_landing_check`: `/bin/grep -rlE 'TODO_CONSOLIDATED|todo_landing_check' --include='*.py' --include='*.sh' .`, kept to `tests/` and root `test_*.py`: 9 files, none in A or B. The other hits are drafts, `scripts/` and `utils/` modules. The same 9 as item 19's list.
- **L**, because the Gemini ledger changes: `/bin/grep -rlE 'GEMINI_LEDGER' --include='*.py' --include='*.sh' .` gives two files, the relay script and one test file of the relay (line 25 below). **A second command that opened that test file was refused by the session's permission check** (its text named the relay); per the brief it was not tried another way. So whether that test reads the real ledger is not known here.
- Forms, fixed paths and git counts for the B and C files are taken from item 19's list (`docs/drafts/m1_item19_landing_set_s772a/PROOF_LIST_i19.md`, given as the model): `git diff --name-only 36c0a3b 4128f4f -- tests/ scripts/todo_landing_check.py` lists only `tests/scraper_u4_mutants.py`, `tests/test_owner_notice*.py` and `tests/test_scraper_u4.py`, none of which is on this list, so the 23 files are byte for byte the ones item 19's list was made on.
- Line 1, by reading: 6 `def test_` (14 pytest items with the parametrized one, builder and attack); fixed paths `/bin/grep -noE "/home/michael[^\"' ]*|~/[A-Za-z_./-]+|/tmp/[A-Za-z_./-]*|/dev/shm[^\"' ]*"`: none; git calls: 0. It copies the two manifests from the tree (`:106-107`), moves into `tmp_path` (`:102`) and imports `agents.watcher_agent` and `agents.walk_forward_gate_apply` (`:12-13`).
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Machines (`CLAUDE.md` section 3a, as on `4128f4f`)

- **VM101 only:** `tests/test_step23_auto_proof.py` (host name; item 19's and item 25's lists).
- Every other file: VM101; the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at start); or SER8 (a fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together). Peaks are not measured here; the builder ran line 1 under a 6 GB address-space cap. A file killed at the limit on the Kamrui is told to the owner at once and may be rerun on VM101 alone.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=` (the builder also hid HIP and ROCr devices).

| # | Group | File | Form | git | Fixed paths found | Notes |
|---|---|---|---|---|---|---|
| 1 | A | `tests/test_item41_watcher_step2_argv.py` | pytest | 0 | none | NEW. 14 passed on `496fa25` (builder) and `36c0a3b` (l076a). Its pytest `tmp_path` must not hold `"; "` (NIT-2). With `-B` or `PYTHONDONTWRITEBYTECODE=1` it writes no `.pyc` in the tree (Gemini Q4) |
| 2 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | — | — | Always NEW |
| 3 | B | `tests/test_why_report_flags.py` | pytest | 7 | none |  |
| 4 | B | `tests/test_switch_check.py` | pytest | 10 | `~/tfm_test_fixtures/switch_check` `:11`, `:34`; `/dev/shm` `:13`; `~/distributed_prng_analysis` `:36` | `E2E_SELFTEST_DIR` under the NEW copy |
| 5 | B | `tests/test_registry_repair.py` | pytest | 2 | `~/distributed_prng_analysis` `:33` |  |
| 6 | B | `tests/test_registry_ll_register.py` | pytest | 3 | none | Red on main: `test_ll_argv_behaviour` |
| 7 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | 2 | none |  |
| 8 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | 0 | none |  |
| 9 | B | `tests/test_b107_trial_end_flush.py` | pytest | 0 | none |  |
| 10 | B | `tests/test_step23_auto_proof.py` | pytest | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553` | **VM101 only** (host name) |
| 11 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | 0 | none |  |
| 12 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | 0 | none |  |
| 13 | B | `tests/test_benching_switch.py` | pytest | 7 | none | Alone; needs a clone with history |
| 14 | B | `tests/test_r19_score_carryover.py` | pytest | 1 | none |  |
| 15 | B | `tests/test_walk_forward_gate_core.py` | pytest | 0 | `/tmp/gate_STOP` `:64` |  |
| 16 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | 1 | `~/d` `:24`; `/tmp/x` `:60`, `:61` |  |
| 17 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | 2 | none |  |
| 18 | C | `tests/test_proof_select_measured.py` | pytest | 2 | `/tmp/input` `:124`, `:236` |  |
| 19 | C | `tests/test_proof_select.py` | pytest | 1 | none |  |
| 20 | C | `tests/test_s81b_stale_chunk_off.py` | script | 2 | `/dev/shm` `:36` | `--out <NEW>/logs/...`. Alone |
| 21 | C | `tests/test_selfplay_trend_record.py` | script | 1 | none |  |
| 22 | C | `tests/test_step3_stale_chunk_repro.py` | script | 2 | `/dev/shm/prng/step3` `:44-48`; `/dev/shm` `:17` | `--out logs/...` (relative). Alone |
| 23 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | 2 | none | Alone (LightGBM) |
| 24 | C | `tests/test_todo_landing_check.py` | pytest | 2 | none | Always NEW |
| 25 | L | the relay's own test file in `tests/` (names `GEMINI_LEDGER`) | not read | — | not read | **The lead decides.** Commit E changes the ledger by one line, documents only; the file was found by name and not opened (refused, see above). Item 19's list left the same group open |

## Files that are not run

- `tests/test_walk_forward_gate_apply.py`, `tests/test_walk_forward_gate_e2e.py`, `tests/test_walk_forward_gate_loop_hook.py`: name no changed path. The request's proof table gives l076a's runs of the first two on `36c0a3b`, with and without the package; the third was read, not run.
- `tests/test_b35_step2_pin_default.py`: names no changed path; row B203 names its `:433` test as one that turns red when B203 is done; the package does not touch it.
- `tests/test_loop_entry_replay.py` (E09, E28 red on main) and `tests/test_c13_audit_result_g.py` (GA2 without its base tree), named in item 25's list; `tests/test_grading_link.py` and `tests/test_watcher_loop_lane_a.py`, named in item 19's list: they name no changed path here.
- The builder's replay scripts (`/tmp/lm41-proof/replant.py`, `early_red.py`) and l076a's probes (`out/…`): not in the repository.
- `land_defaults`: Step 5 and the landing path do not change.

## Known reds, to compare with BASE

- From earlier records on main: `test_registry_ll_register.py::test_ll_argv_behaviour` (line 6). `test_step23_auto_proof.py` is red off VM101.
- Line 1 is new: compare it with the package's own result (14 passed), not with BASE.
- Line 1 runs WATCHER's real `run_step` (`agents/watcher_agent.py`, unchanged since `496fa25`). If item 43 or another landing changes `agents/watcher_agent.py`, `agents/walk_forward_gate_apply.py` or either manifest before this one, its result on the new base is unknown until it runs (`REBASE.md` of s778a, "Other packages").

Nothing here measures hit rate.
