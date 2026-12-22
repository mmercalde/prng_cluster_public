# U0-label (row B201) landing: targeted proof list (s539a)

Base: 1cf593dbfd5d7e0a5c40f6e84b42f4baed68a4f6

For the owner, before anything runs. Runner: `run_u0label_proof.sh NEW_ROOT OUT BASE_SHA` (same folder). Not run by
s539a (`bash -n` clean). Rule: CLAUDE.md proof routine item 1 (owner 2026-12-15): every test file that imports or names
a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE
comes from the main-sha cache. The form follows `PROOF_LIST_K3_B189.md` (s531a).

What lands: `package_s539a.diff` (adds `utils/staged_label.py`, `tests/test_staged_label_u0.py`,
`tests/test_staged_label_attack_s526a.py`; changes `docs/TODO_CONSOLIDATED.md`). Full path list: `landing_paths.txt`.

## How each run form was checked

In a fresh clone of BASE with `package_s539a.diff` applied (`~/s539a_scratch/fresh`), per file:
`~/venvs/torch/bin/python3 -B -m pytest --collect-only -q -p no:cacheprovider <file>`, at most two at once, with the
thread limits, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`. At least one test collected: **py**. None
collected (rc 5): **sc**. Logs: `~/s539a_scratch/collect/`. Environment and arguments: `grep -ohE` for `os.environ`,
`getenv`, `add_argument` in each of the 23 files (this session). Every count below equals the K3/B189 list's count for
the same file. For groups B and C the settings are that list's; the grep found no variable it does not cover except
variables the tests set themselves or read as optional overrides (named in the table).

## The greps per changed path

Run in the fresh clone (package applied):

- `grep -rlE staged_label tests/ scripts/ --include=*.py` → the two added test files only. Nothing else imports or
  names `utils/staged_label.py` (no caller is wired; row B201, "Left of U0"). Group A.
- `docs/TODO_CONSOLIDATED.md`: `grep -rlE "TODO_CONSOLIDATED|todo_landing_check" tests/ scripts/ --include=*.py` →
  9 test files and two scripts (`scripts/proof_select.py`, `scripts/todo_landing_check.py`). Group C below.
- No existing test file is changed.

**Left out by name:** `tests/attack_s387a/test_s387a_attacks.py` (names `scripts/todo_landing_check.py` in a docstring
only; left out by the U2, B193 and K3/B189 lists too).

## The list (24 lines)

Group A: added by the package. Group B: `docs/PROOF_CORE_LIST.md`. Group C: names `docs/TODO_CONSOLIDATED.md` (the
earlier lists' rule; the owner may drop it with `PROOF_GROUPS="A B"`). Marks: **W** starts a Step 2/3 script or a worker
(stubs); **D** a daemon or long-lived child; **G** needs a GPU (none: the runner sets `CUDA_VISIBLE_DEVICES=''`);
**R** opens a real file (none found). **X** starts `/usr/bin/python3 -I -S` children. "Reads git/docs": the BASE cache
cannot stand in for it.

| # | Grp | File | Form | Collected | Arguments / environment | Marks | Reads git/docs | Phase |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_staged_label_u0.py` (new) | py | 9 | none | — | no | 1 |
| 2 | A | `tests/test_staged_label_attack_s526a.py` (new) | py | 20 | `S526A_UNIT_ROOT` optional (unset: found from the file); `TMPDIR` (runner) for GAP-3 and GAP-4 temp folders | X (GAP-3; skip with reason if `/usr/bin/python3` is absent) | no (reads `scripts/gate12_parity_gate.py` and its governed files, copies them to TMPDIR) | 1 |
| 3 | B | `scripts/todo_landing_check.py` | sc (not a test file) | — | `--base <BASE_SHA> --include-untracked`. Always NEW | — | git + docs | 1 |
| 4 | B | `tests/test_why_report_flags.py` | py | 32 | none (`WHY_CODE_ROOT` optional) | — | git + docs | 1 |
| 5 | B | `tests/test_switch_check.py` | py | 15 | `E2E_SELFTEST_DIR=<OUT>/fixtures/switch_check_run` (runner) | — | git | 1 |
| 6 | B | `tests/test_registry_repair.py` | py | 5 | none | — | git + docs | 1 |
| 7 | B | `tests/test_registry_ll_register.py` | py | 9 | none (its `E2E_*` are set by the test) | — | git + docs | 1 |
| 8 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | — | git | 1 |
| 9 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | no | 1 |
| 10 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | none | — | no | 1 |
| 11 | B | `tests/test_step23_auto_proof.py` | py | 21 | none (its `STEP23_*` are set by the test) | **W** (CPU stubs, fake ssh) | git + docs | 1 |
| 12 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | none | — | no | 1 |
| 13 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | none | — | no | 1 |
| 14 | B | `tests/test_benching_switch.py` | py | 30 | none. Snapshots the clone's git status: runs alone | — | git | 2 |
| 15 | B | `tests/test_r19_score_carryover.py` | py | 17 | none (`R19_BASE_REV` default) | — | git | 1 |
| 16 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | none (`WF_GATE_U2_KEEP` optional) | — | no | 1 |
| 17 | C | `tests/test_b136_step5_all_families_failed.py` | py | 210 | none | — | git | 1 |
| 18 | C | `tests/test_proof_select.py` | py | 287 | none | — | git + docs | 1 |
| 19 | C | `tests/test_proof_select_measured.py` | py | 34 | none | — | git + docs | 1 |
| 20 | C | `tests/test_s81b_stale_chunk_off.py` | **sc** | 0 | `--out <NEW_ROOT>/logs/proof_u0label/s81b`. Checks git status: runs alone | — | git | 2 |
| 21 | C | `tests/test_selfplay_trend_record.py` | **sc** | 0 | none | — | git | 1 |
| 22 | C | `tests/test_step3_stale_chunk_repro.py` | **sc** | 0 | `--out logs/proof_u0label/step3_stale_chunk_repro` (relative, under `logs/`). Runs alone | — | git | 2 |
| 23 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | none. LightGBM ignores the thread limit: runs alone | — | git | 2 |
| 24 | C | `tests/test_todo_landing_check.py` | py | 23 | none. Always NEW | — | git + docs | 1 |

Real files (**R**): the two new files use synthetic names only. The core suites read `daily3*.json` and
`schemas/field_mappings.json` at the clone's root, as in the earlier proofs; the lead copies them into NEW_ROOT.
s539a did not open them.

## Known reds on main (compare against the BASE cache)

- `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (core; from the K3/B189 list, not remeasured).
- `scripts/todo_landing_check.py`: measured by s539a in fresh clones. BASE rc 1: FAIL C2 at lines 328, 442, 476
  (rows B78, B192, C25). NEW rc 1: the same three rows at 330, 444, 479, plus `NOTE C2 line 447` for B201 ("hash to
  fill in after landing"). No NEW-only FAIL. Logs: `~/s539a_scratch/logs/tlc_{base,new}.log`.
- Gate 22 red from the new untracked test files is expected (brief).
- The two group-A files are new: no BASE result exists for them.

## What s539a measured (not this runner)

Group A only, in the worktree and again in the fresh clone: pytest form `26 passed, 3 xfailed, 331 subtests passed`;
script form `Ran 9 tests … OK` and `Ran 20 tests … OK (expected failures=3)`. Nothing in groups B and C was run.

## The runner

`run_u0label_proof.sh NEW_ROOT OUT BASE_SHA`. Refuses before anything is created: BASE_SHA not
`1cf593dbfd5d7e0a5c40f6e84b42f4baed68a4f6`; NEW_ROOT the main checkout or inside it, or not the top of a git work
tree; BASE_SHA absent from NEW_ROOT or not an ancestor of its HEAD; the package absent (`tests/test_staged_label_u0.py`
missing, `utils/staged_label.py` not sha256 `96e9c1d0…690f3`, the s539a GAP-1 marker or row B201 missing); OUT under
/tmp, /var/tmp, /dev/shm, inside any work tree, or already holding a SUMMARY. Then a refusing ssh/scp/rsync shim first
on PATH; the venv; per file `TMPDIR` and `--basetemp` under OUT; the thread limits, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, `python3 -B`; `timeout -k 30 $GUARD` (default 7200 s). Phase 1: 20 lines, at most two at
once. Phase 2: 4 files one at a time. Output: `OUT/logs/<name>.log`, `OUT/rc/<name>.rc`, `OUT/results.txt`,
`OUT/events.txt`, `OUT/SUMMARY.md`. It writes nothing in the main checkout. `bash -n`: clean. Not run, by the brief.
