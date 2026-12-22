# B167 landing: targeted proof list (s533a)

Base: 2ae040cc9d070ab981d22f1045c8b561102753df

For the owner, before anything runs. Runner: `run_b167_proof.sh` (same folder). Not run by s533a. Rule: CLAUDE.md
proof routine item 1 (owner 2026-12-15): every test file that imports or names a changed path, every test file the
package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE comes from the main-sha cache.

What lands: `package_s533a.diff` (two paths: `tests/test_u34b_allocation.py` and `docs/TODO_CONSOLIDATED.md`; the
second is `todo_edit.diff`) and `READY_B167.md`. Full path list: `landing_paths.txt`. No file under `miner/` changes.

## How each run form was checked

In a scratch clone of BASE with the package applied (`~/s533a_scratch/new`), per file:
`~/venvs/torch/bin/python3 -B -m pytest --collect-only -q -p no:cacheprovider <file>`, with `OMP_NUM_THREADS=2
MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1`.
At least one test collected: **py**. None collected (rc 5): **sc** (script form). Logs: `~/s533a_scratch/collect/`.
Arguments and environment: read with `grep -n` for `subprocess`, `Popen`, `git show|status`, `os.environ`, `getenv`,
`sys.argv`, `add_argument`, then the lines read. Group B and C forms and arguments are the B193 list's
(`PROOF_LIST_B193.md`, s528a), checked again here by collection: same forms.

## The greps per changed path

Run in the scratch clone (package applied):
- `grep -rlE '\btest_u34b_allocation\b' tests/ scripts/ --include=*.py --include=*.sh` → 12 files: the file itself,
  `test_u34b_step1.py`, `test_u34b_fix3_s407a.py`, `test_s172_phase4_coordinator.py`,
  `attack_lead_q4/test_beta_r2_q4_reaper_start.py`, `attack_s385a/test_attack_s385a.py`,
  `attack_s401a/test_attack_s401a.py`, `attack_s408a/test_attack_s408a.py`, `attack_s408a/probe_f4_race.py`,
  `attack_s408a/mutants_s408a.py`, `verify_s405a/test_verify_s405a.py`, `verify_s406a/test_verify_s406a.py`.
- `grep -rlE 'TODO_CONSOLIDATED' tests/ --include=*.py` → 8 files (group C below).

## The list (32 files)

Group A: test files that import or name `tests/test_u34b_allocation.py`, and the file itself. Group B:
`docs/PROOF_CORE_LIST.md`. Group C: test files that name `docs/TODO_CONSOLIDATED.md` (added under the CLAUDE.md rule,
"names a changed path", as the B193 and U2 proofs did). The owner may drop C: `PROOF_GROUPS="A B"`.

Marks: **D** starts child processes (`Popen`); **G** needs a GPU (none: every run sets `CUDA_VISIBLE_DEVICES=''`);
**R** opens a real file (none found). "Reads git/docs": the BASE cache cannot stand in for it.

| # | Grp | File | Form | Collected | Arguments / environment | Marks | Reads git/docs | Phase |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_u34b_allocation.py` (changed) | py | 44 | none; loopback sockets | D (`:288` python child) | git (`:670` `git show`) | 1 |
| 2 | A | `tests/test_u34b_step1.py` | py | 29 | none | D (`:88`, `:520`) | git (`:803` `git show`) | 1 |
| 3 | A | `tests/test_u34b_fix3_s407a.py` | py | 14 | none | — | no | 1 |
| 4 | A | `tests/attack_lead_q4/test_beta_r2_q4_reaper_start.py` | py | 3 | none | — | no | 1 |
| 5 | A | `tests/attack_s385a/test_attack_s385a.py` | py | 6 | none | — | no | 1 |
| 6 | A | `tests/attack_s401a/test_attack_s401a.py` | py | 12 | sets `CUPY_CACHE_DIR` itself (`:196`) | — | no | 1 |
| 7 | A | `tests/attack_s408a/test_attack_s408a.py` | py | 6 | none | — | no | 1 |
| 8 | A | `tests/verify_s405a/test_verify_s405a.py` (names it in a comment, `:31`) | py | 11 | none | — | no | 1 |
| 9 | A | `tests/verify_s406a/test_verify_s406a.py` | py | 8 | none | D (`:277`, `:359`) | no | 1 |
| 10 | A | `tests/test_s172_phase4_coordinator.py` (names it, `:2430`) | **sc** | 0 | none. Reads `git status --porcelain` (`:1626`, Gate 22): runs alone | D | git | 2 |
| 11 | B | `scripts/todo_landing_check.py` | sc | — | `--base <BASE> --include-untracked`. Always NEW | — | git + docs | 1 |
| 12 | B | `tests/test_why_report_flags.py` | py | 32 | none | — | — | 1 |
| 13 | B | `tests/test_switch_check.py` | py | 15 | `E2E_SELFTEST_DIR` under OUT (runner) | — | — | 1 |
| 14 | B | `tests/test_registry_repair.py` | py | 5 | none | — | — | 1 |
| 15 | B | `tests/test_registry_ll_register.py` | py | 9 | none | — | — | 1 |
| 16 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | — | — | 1 |
| 17 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | — | 1 |
| 18 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | none | — | — | 1 |
| 19 | B | `tests/test_step23_auto_proof.py` | py | 21 | none | — | — | 1 |
| 20 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | none | — | — | 1 |
| 21 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | none | — | — | 1 |
| 22 | B | `tests/test_benching_switch.py` | py | 30 | none. LightGBM: runs alone | — | — | 2 |
| 23 | B | `tests/test_r19_score_carryover.py` | py | 17 | none | — | — | 1 |
| 24 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | none | — | — | 1 |
| 25 | C | `tests/test_b136_step5_all_families_failed.py` | py | 210 | none | — | git | 1 |
| 26 | C | `tests/test_proof_select.py` | py | 287 | none | — | git + docs | 1 |
| 27 | C | `tests/test_proof_select_measured.py` | py | 34 | none | — | git + docs | 1 |
| 28 | C | `tests/test_s81b_stale_chunk_off.py` | **sc** | 0 | `--out <NEW_ROOT>/logs/proof_b167/s81b`. Checks git status; runs alone | — | git | 2 |
| 29 | C | `tests/test_selfplay_trend_record.py` | **sc** | 0 | none | — | git | 1 |
| 30 | C | `tests/test_step3_stale_chunk_repro.py` | **sc** | 0 | `--out logs/proof_b167/step3_stale_chunk_repro`. Runs alone | — | git | 2 |
| 31 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | none. LightGBM ignores the thread limit: runs alone | — | git | 2 |
| 32 | C | `tests/test_todo_landing_check.py` | py | 23 | none. Always NEW | — | git + docs | 1 |

**Named but not in the list** (not test files; no pass/fail on this change):
- `tests/attack_s408a/probe_f4_race.py`: a measurement script (`main`, `:67-79`): needs `N BASE` arguments, always
  exits 0, prints `DISAGREE k of N`. It imports only `_alloc`, which the package does not change. s533a ran it with
  N=3 in BASE and NEW to check the import: `DISAGREE 0 of 3` both (`~/s533a_scratch/logs/probe_*.log`).
- `tests/attack_s408a/mutants_s408a.py`: a mutant runner (`sys.argv` at import, `:18`; 8 workers, `:64`); pytest
  collection errors on it (rc 2). It runs whole suites per mutant: not a landing suite. s473a also left both out.

The core suites read `daily3*.json` and `schemas/field_mappings.json` at the clone's root, as in the B193 and U2
proofs: the lead copies them into NEW_ROOT. s533a did not open them.

## Known reds on main (compare against the BASE cache)

- `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (core; from the B193 list, not re-measured here).
- `scripts/todo_landing_check.py`: three C2 findings on BASE `2ae040c`, measured by s533a: rows B78, B192, C25 say
  "this commit" from the U2 landing `92813f9`. Unless the lead fills those hashes first, NEW shows the same three.

## Measured by s533a (not the runner)

Group A, BASE against NEW, whole files, two at a time, in scratch clones (`~/s533a_scratch/base`, `new`):
all rc 0 in both; `test_u34b_allocation.py` 42 passed (BASE) and 44 passed (NEW); the other eight pytest files the same
in both; `test_s172_phase4_coordinator.py` 63/63 checks green in both. Logs `~/s533a_scratch/logs/suites/`.
`todo_landing_check.py`: BASE rc 1 (the three C2 above); NEW rc 1, the same three (lines +2) and one C2 note for
row B167 ("hash to fill in after landing"). No NEW-only red. Groups B and C were collected only, not run.

## The runner

`run_b167_proof.sh NEW_ROOT BASE_ROOT OUT`. Refuses before anything is created: NEW_ROOT or BASE_ROOT the main checkout
or inside it, or not the top of a git work tree; the two the same folder; BASE_ROOT HEAD not `2ae040c…`, not clean, or
holding the package (`_gate_engaged`); BASE not an ancestor of NEW_ROOT HEAD; F3, a25c or the to-do note absent from
NEW_ROOT; OUT under /tmp, /var/tmp, /dev/shm, inside any work tree, or already holding a SUMMARY.
Then: a refusing ssh/scp/rsync shim first on PATH; the venv; per file `TMPDIR` and `--basetemp` under OUT; the thread
limits, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `python3 -B`; `timeout -k 30 $GUARD` (default 7200 s).
Phase 1: 27 files, at most two at once. Phase 2: 5 files one at a time (#10, #22, #28, #30, #31). Output:
`OUT/logs/<name>.log`, `OUT/rc/<name>.rc`, `OUT/results.txt`, `OUT/events.txt`, `OUT/SUMMARY.md`.
Adapted from `run_b193_proof.sh` (s528a): the job table, the guards, the base sha; the B193-only settings (g_base,
the self-test folders of the grading suites, `S514A_BASE_TREE`) are dropped because no file here reads them.
`bash -n`: clean. Not run, not even the refusal paths.
