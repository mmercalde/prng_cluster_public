# K3 digits (row B198) + row B189 landing: targeted proof list (s531a)

Base: 2ae040cc9d070ab981d22f1045c8b561102753df

For the owner, before anything runs. Runner: `run_k3b189_proof.sh NEW_ROOT OUT BASE_SHA` (same folder). Not run by
s531a (`bash -n` clean). Rule: CLAUDE.md proof routine item 1 (owner 2026-12-15): every test file that imports or names
a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE
comes from the main-sha cache. The form follows `PROOF_LIST_B193.md` (s528a).

What lands: `package_s531a.diff` (changes `scripts/stage_release.py` and `docs/TODO_CONSOLIDATED.md`; adds four test
files). Full path list: `landing_paths.txt`.

## How each run form was checked

In a fresh clone of BASE with `package_s531a.diff` applied (`~/s531a_scratch/fresh`), per file:
`~/venvs/torch/bin/python3 -B -m pytest --collect-only -q -p no:cacheprovider <file>`, with the thread limits,
`CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`. At least one test collected: **py**. None collected (rc 5):
**sc** (script form). Logs: `~/s531a_scratch/collect/`. Environment and arguments: `grep -oE` for `os.environ`,
`getenv`, `add_argument` in each file; for the files that are also on the B193 list, the settings are that list's,
which s528a read line by line; I did not reread those lines.

**Form.** `tests/test_practice_streams.py` (33) and `tests/test_stage_release_k3.py` (13) collect, so they run in
pytest form here, as in the B193 list. K3's KX0 is a `control_` function and runs only in script form, so this proof
does not show it. Its known red (CRASH: `pool_contract_baseline` has no `key_grade_lines`,
`tests/test_stage_release_k3.py:1089`) was measured by s531a in script form, the same on BASE and NEW.

## The greps per changed path

Run in the fresh clone (package applied):

- `grep -rl stage_release tests/` → 15 files. Four of them (`test_attack_s474a.py`, `s490a`, `s495a`, `s503a`) match
  only through the name `tests/test_stage_release_k3.py` in their docstrings (`grep -rlE '\bstage_release\b'` gives 11);
  they reach `stage_release` through `test_seal_damaged_b133`. They stay in, as in s529a's list.
  `test_walk_forward_gate_core.py` is one of the 15 and runs once, in group B. Group A: 14 lines.
- `docs/TODO_CONSOLIDATED.md`: `grep -rlE "TODO_CONSOLIDATED|todo_landing_check" tests/ scripts/ --include=*.py` →
  9 test files and two scripts (`scripts/proof_select.py`, `scripts/todo_landing_check.py`). Group C below.
- The four added test files are in group A. No other test file is changed.

**Left out by name:** `tests/attack_s387a/test_s387a_attacks.py` (names `scripts/todo_landing_check.py` in a docstring
only, `:73`; left out by the U2 and B193 lists too).

## The list (36 lines)

Group A: names `stage_release`, or added by the package. Group B: `docs/PROOF_CORE_LIST.md`. Group C: names
`docs/TODO_CONSOLIDATED.md` (the U2 and B193 lists' rule; the owner may drop it with `PROOF_GROUPS="A B"`).
Marks: **W** starts a Step 2/3 script or a worker (stubs); **D** runs a daemon script or long-lived child process;
**G** needs a GPU (none: the runner sets `CUDA_VISIBLE_DEVICES=''`); **R** opens a real file (none found).
"Reads git/docs": the BASE cache cannot stand in for it.

| # | Grp | File | Form | Collected | Arguments / environment | Marks | Reads git/docs | Phase |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/attack_s439a/test_attack_s439a.py` | py | 178 | none (`K4_SIG` optional) | D (K4 children) | no | 1 |
| 2 | A | `tests/attack_s445a/test_attack_s445a.py` | py | 240 | none (`K4_SIG`, `K4_PAUSE` optional) | D | no | 1 |
| 3 | A | `tests/test_attack_s474a.py` | py | 13 | `TMPDIR` (runner), `B133_SELFTEST_DIR` (runner) | — | no | 1 |
| 4 | A | `tests/test_attack_s490a.py` | py | 6 | `B133_SELFTEST_DIR` (via SD) | — | no | 1 |
| 5 | A | `tests/test_attack_s495a.py` | py | 6 | `B133_SELFTEST_DIR` (via SD) | — | no | 1 |
| 6 | A | `tests/test_attack_s503a.py` | py | 8 | `B133_SELFTEST_DIR` (via SD) | — | no | 1 |
| 7 | A | `tests/test_b189_attack_s529a.py` (new) | py | 59 | none; pytest `tmp_path` only | — | no | 1 |
| 8 | A | `tests/test_b189_stream_id_newline.py` (new) | py | 13 | none; `tmp_path` | — | no | 1 |
| 9 | A | `tests/test_k3_lineage_ascii_digits.py` (new) | py | 124 | none | — | no | 1 |
| 10 | A | `tests/test_k3_lineage_ascii_digits_s485a.py` (new) | py | 24 | none; `tmp_path` | — | no | 1 |
| 11 | A | `tests/test_practice_streams.py` | py | 33 | none. Self-test folder under the clone's `data/`, removed at its end | — | git | 1 |
| 12 | A | `tests/test_seal_damaged_b133.py` | py | 56 | `B133_SELFTEST_DIR`, `K3_SELFTEST_DIR` (runner) | — | no | 1 |
| 13 | A | `tests/test_stage_release_k3.py` | py | 13 | `K3_SELFTEST_DIR` (runner); `K3_BASELINE_REV` default `2eb65de`. KX0 not run in this form | — | git | 1 |
| 14 | A | `tests/test_u1_attack_s476a.py` | py | 115 | none | — | no | 1 |
| 15 | B | `scripts/todo_landing_check.py` | sc (not a test file) | — | `--base <BASE_SHA> --include-untracked`. Always NEW | — | git + docs | 1 |
| 16 | B | `tests/test_why_report_flags.py` | py | 32 | none | — | git + docs | 1 |
| 17 | B | `tests/test_switch_check.py` | py | 15 | `E2E_SELFTEST_DIR=<OUT>/fixtures/switch_check_run` (runner) | — | git | 1 |
| 18 | B | `tests/test_registry_repair.py` | py | 5 | none | — | git + docs | 1 |
| 19 | B | `tests/test_registry_ll_register.py` | py | 9 | none | — | git + docs | 1 |
| 20 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | — | git | 1 |
| 21 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | no | 1 |
| 22 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | none | — | no | 1 |
| 23 | B | `tests/test_step23_auto_proof.py` | py | 21 | none (its `STEP23_*` are set by the test) | **W** (Step 2/3 scripts, CPU stubs, fake ssh) | git + docs | 1 |
| 24 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | none | — | no | 1 |
| 25 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | none | — | no | 1 |
| 26 | B | `tests/test_benching_switch.py` | py | 30 | none. Snapshots the clone's git status: runs alone | — | git | 2 |
| 27 | B | `tests/test_r19_score_carryover.py` | py | 17 | none (`R19_BASE_REV` default) | — | git | 1 |
| 28 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | none | — | no | 1 |
| 29 | C | `tests/test_b136_step5_all_families_failed.py` | py | 210 | none | — | git | 1 |
| 30 | C | `tests/test_proof_select.py` | py | 287 | none | — | git + docs | 1 |
| 31 | C | `tests/test_proof_select_measured.py` | py | 34 | none | — | git + docs | 1 |
| 32 | C | `tests/test_s81b_stale_chunk_off.py` | **sc** | 0 | `--out <NEW_ROOT>/logs/proof_k3b189/s81b` (under the clone's `logs/`). Checks git status: runs alone | — | git | 2 |
| 33 | C | `tests/test_selfplay_trend_record.py` | **sc** | 0 | none | — | git | 1 |
| 34 | C | `tests/test_step3_stale_chunk_repro.py` | **sc** | 0 | `--out logs/proof_k3b189/step3_stale_chunk_repro` (relative, under `logs/`). Runs alone | — | git | 2 |
| 35 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | none. LightGBM ignores the thread limit: runs alone | — | git | 2 |
| 36 | C | `tests/test_todo_landing_check.py` | py | 23 | none. Always NEW | — | git + docs | 1 |

Real files (**R**): none of the 36 opens a real dataset, pointer, ledger, receipt, grade or notices file by my reading
of the four new files and by the B193 list for the rest. The core suites read `daily3*.json` and
`schemas/field_mappings.json` at the clone's root, as in the U2 and B193 proofs; the lead copies them into NEW_ROOT.
s531a did not open them.

## Known reds on main (compare against the BASE cache)

- `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (core).
- `scripts/todo_landing_check.py`: C2 on rows B78, B192, C25 (they say "this commit" from the U2 landing). Measured by
  s531a: BASE rc 1, lines 328, 442, 476; NEW rc 1, the same three rows at lines 330, 444, 480, plus two C2 notes "hash
  to fill in after landing" for B189 (441) and B198 (448). No NEW-only red.
- `tests/test_stage_release_k3.py` KX0: script form only; not run here.

## What s531a measured (not this runner)

Group A only, BASE and NEW, each file in its own process: `READY_K3_B189.md`, "Suites". Nothing in groups B and C
was run.

## The runner

`run_k3b189_proof.sh NEW_ROOT OUT BASE_SHA`. Refuses before anything is created: BASE_SHA not
`2ae040cc9d070ab981d22f1045c8b561102753df`; NEW_ROOT the main checkout or inside it, or not the top of a git work
tree; BASE_SHA absent from NEW_ROOT or not an ancestor of its HEAD; the package absent (the s529a test file, the
`.fullmatch` line, the `[0-9]` line or row B198 missing); OUT under /tmp, /var/tmp, /dev/shm, inside any work tree,
or already holding a SUMMARY. Then a refusing ssh/scp/rsync shim first on PATH; the venv; per file `TMPDIR`,
`--basetemp` and self-test folders under OUT; the thread limits, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, `python3 -B`; `timeout -k 30 $GUARD` (default 7200 s). Phase 1: 32 files, at most two at
once. Phase 2: 4 files one at a time. Output: `OUT/logs/<name>.log`, `OUT/rc/<name>.rc`, `OUT/results.txt`,
`OUT/events.txt`, `OUT/SUMMARY.md` (table, NEW git status before against after, the known reds). It writes nothing in
the main checkout. `bash -n`: clean. Guards not exercised by a refused call (not run, by the brief).
