# U5a (row B200) landing: targeted proof list (s537a)

Base: e0b341cfb5d28e7e57e324cd11d1ced1704525ef (the base this list was checked on; the runner takes the base as its
third argument, and the lead passes the main of the moment).

For the owner, before anything runs. Runner: `run_u5a_proof.sh NEW_ROOT OUT BASE_SHA` (same folder). Not run by
s537a (`bash -n` clean). Rule: CLAUDE.md proof routine item 1 (owner 2026-12-15): every test file that imports or names
a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE
comes from the main-sha cache. The form follows `PROOF_LIST_K3_B189.md` (s531a), with one change: every file runs
alone, one test process at a time (s537a brief, hard rules).

What lands: `package_s537a.diff` (changes `scripts/verify_dataset_publication.py` and `docs/TODO_CONSOLIDATED.md`;
adds `tests/test_u5a_attack_s520a.py` and `tests/test_u5a_verifier_fixed_output.py`). Full path list: `landing_paths.txt`.

## How each run form was checked

In `~/s537a_scratch/clones/new` (a `git clone --shared` at BASE with `package_s537a.diff` applied), per file:
`python3 -B -m pytest --collect-only -q -p no:cacheprovider --basetemp=<scratch> <file>`, venv `~/venvs/torch`, thread
limits, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` in scratch. At least one test collected:
**py**. None collected (rc 5): **sc**. Logs: `~/s537a_scratch/collect/`. Environment and arguments: `grep -noE` for
`os.environ`, `getenv`, `sys.argv`, `add_argument`, `mkdtemp` in the four group A files; for groups B and C the settings
are the K3/B189 list's, which I did not reread line by line.

**Form change for the two U5a files.** s522a and s530a ran them as scripts. Both collect under pytest (21 and 13), so
by the rule they run in pytest form here. Measured in that form on NEW by s537a: 21 passed (1,324 subtests) and 13
passed (483 subtests).

## The greps per changed path

Run in the NEW clone (package applied):

- `git grep -l verify_dataset_publication -- tests/` plus the two new files → 4 files: the two U5a files,
  `tests/test_chapter1_p0_corrections.py` (runs the verifier on a synthetic publication, `:204-212`) and
  `tests/test_s172_phase4_coordinator.py` (names it in Gate 22's path list, `:2036`, `:2054`). Group A. s530a left
  phase4 out by its brief; this list takes it in because it names the path.
- `docs/TODO_CONSOLIDATED.md`: `git grep -l TODO_CONSOLIDATED -- tests/` → 8 test files, the same as the K3/B189
  list's group C; `scripts/todo_landing_check.py` is in group B. Group C.
- The two added test files are in group A. No other test file is changed.

## The list (26 lines)

Group A: names the verifier, or added by the package. Group B: `docs/PROOF_CORE_LIST.md`. Group C: names
`docs/TODO_CONSOLIDATED.md` (the U2, B193 and K3 lists' rule; the owner may drop it with `PROOF_GROUPS="A B"`).
Marks: **W** starts a step script or a worker (stubs); **D** runs a daemon or long-lived child process; **G** needs a
GPU (none: `CUDA_VISIBLE_DEVICES=''`); **R** opens a real file (none found); **U** writes under the repo.
"Red on main": measured by s537a on BASE `e0b341c`, or "not run".

| # | Grp | File | Form | Collected | Arguments / environment (set by the runner) | Marks | Red on main |
|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_u5a_attack_s520a.py` (new) | py | 21 | `S520A_REPO=<NEW_ROOT>`, `S520A_SCRATCH=<OUT>/st/<name>/s520a` (default would be `<repo>/s520a_tmp`). No encoding variable: the A5 test sets its child's | — | not on main (new file). On the BASE verifier it is red by design (s530a: 691 failures) |
| 2 | A | `tests/test_u5a_verifier_fixed_output.py` (new) | py | 13 | none. Its scratch root is `<repo>/u5a_scratch`, removed by the suite (s537a: absent after the run) | **U** (transient) | not on main (new file); red on the BASE verifier by design (s530a) |
| 3 | A | `tests/test_chapter1_p0_corrections.py` | **sc** | 0 | `TMPDIR` (runner; its fixtures use `mkdtemp`) | **W** (`window_optimizer.py` children; the coordinator dies on the missing config in the temp work folder) | no: SENTINEL PASS on BASE and NEW (VM101; s530a's 4 reds were the Kamrui host name) |
| 4 | A | `tests/test_s172_phase4_coordinator.py` | **sc** | 0 | none | **D** (loopback coordinator and worker sessions, stubbed transfer) | no: green on BASE. NEW: Gate 22 red only, on the two untracked U5a files (expected; brief). Green if the landing tree is a local commit |
| 5 | B | `scripts/todo_landing_check.py` | sc (not a test file) | — | `--base <BASE_SHA> --include-untracked`. Always NEW | — | yes: C2 on B78, B192, C25 (BASE rc 1 at lines 328, 442, 476; NEW rc 1 at 330, 444, 479, plus the B200 note at 447) |
| 6 | B | `tests/test_why_report_flags.py` | py | 32 | none | — | not run |
| 7 | B | `tests/test_switch_check.py` | py | 15 | `E2E_SELFTEST_DIR=<OUT>/fixtures/switch_check_run` | — | not run |
| 8 | B | `tests/test_registry_repair.py` | py | 5 | none | — | not run |
| 9 | B | `tests/test_registry_ll_register.py` | py | 9 | none | — | not run; the K3 list records `test_ll_argv_behaviour` red on main |
| 10 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | — | not run |
| 11 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | not run |
| 12 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | none | — | not run |
| 13 | B | `tests/test_step23_auto_proof.py` | py | 21 | none | **W** (Step 2/3 scripts, CPU stubs, fake ssh) | not run |
| 14 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | none | — | not run |
| 15 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | none | — | not run |
| 16 | B | `tests/test_benching_switch.py` | py | 30 | none. Snapshots the clone's git status | — | not run |
| 17 | B | `tests/test_r19_score_carryover.py` | py | 17 | none | — | not run |
| 18 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | none | — | not run |
| 19 | C | `tests/test_b136_step5_all_families_failed.py` | py | 210 | none | — | not run |
| 20 | C | `tests/test_proof_select.py` | py | 287 | none | — | not run |
| 21 | C | `tests/test_proof_select_measured.py` | py | 34 | none | — | not run |
| 22 | C | `tests/test_s81b_stale_chunk_off.py` | **sc** | 0 | `--out <NEW_ROOT>/logs/proof_u5a/s81b` (under the clone's ignored `logs/`) | **U** (`logs/`) | not run |
| 23 | C | `tests/test_selfplay_trend_record.py` | **sc** | 0 | none | — | not run |
| 24 | C | `tests/test_step3_stale_chunk_repro.py` | **sc** | 0 | `--out logs/proof_u5a/step3_stale_chunk_repro` (relative, under `logs/`) | **U** (`logs/`) | not run |
| 25 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | none. LightGBM ignores the thread limit | — | not run |
| 26 | C | `tests/test_todo_landing_check.py` | py | 23 | none. Always NEW | — | not run |

Every job also gets: venv `~/venvs/torch`, the thread limits, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`,
`python3 -B`, `PYTHONIOENCODING` and `PYTHONUTF8` unset, its own `TMPDIR`, `--basetemp` (py), `B133_SELFTEST_DIR` and
`K3_SELFTEST_DIR` under OUT, an ssh/scp/rsync shim that refuses, and `timeout -k 30 $GUARD` (default 7200 s).

Real files (**R**): none of the 26 opens a real dataset, pointer, alias or version file by my reading of the four group
A files. The core suites read `daily3*.json` and `schemas/field_mappings.json` at the clone's root, as in the U2, B193
and K3 proofs; the lead copies them into NEW_ROOT. s537a did not open them.

## The runner

`run_u5a_proof.sh NEW_ROOT OUT BASE_SHA`. Refuses before anything is created: BASE_SHA not a full 40-hex sha, absent
from NEW_ROOT, or not an ancestor of its HEAD; NEW_ROOT the main checkout or inside it, or not the top of a git work
tree; the package absent (either U5a test file, the s537a relative-alias test, the verifier's sha256 not
`4ad750fc...b7bf91e3a`, or row B200 missing); OUT under /tmp, /var/tmp, /dev/shm, inside any work tree, or already
holding a SUMMARY. Then the 26 files one after another, in table order. Output: `OUT/logs/<name>.log`,
`OUT/rc/<name>.rc`, `OUT/results.txt`, `OUT/events.txt`, `OUT/SUMMARY.md` (table, NEW git status before against
after, the known reds). It writes nothing in the main checkout. Under NEW_ROOT it writes only what rows 2, 22 and 24
write. `bash -n`: clean. Not run, and its refusals not exercised (brief).
