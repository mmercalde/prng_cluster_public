# Owner-notice writer landing: targeted proof list (s602a; brought to `aafa0c0` by s642a)

Base: aafa0c09e7b9eacc56762ff55225ef9f1540bbb7

**What s642a changed (2026-12-23).** The base, the to-do wording and the lines on OUT and memory. The 27 lines of the list are
the same: no file on it changed between `eb11b1b` and `aafa0c0`, and the greps below, repeated on `aafa0c0`, give the same
files. **BASE results must be those of `aafa0c0`:** B166 changed code (`window_optimizer*.py`,
`utils/checkpoint_folder_lock.py`), so a cache made for `eb11b1b` does not stand in.

For the owner, before anything runs. Runner: `run_nw_proof.sh NEW_ROOT OUT BASE_SHA` (same folder). **Not run by s602a or s642a.**
`bash -n` is clean, and its guards were tried twice with a wrong base and a missing NEW_ROOT: both stopped with `ABORT`
before anything was made. Rule: CLAUDE.md proof routine item 1 (owner 2026-12-15): every test file that imports or names a
changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE comes from
the main-sha cache. The form and the runner follow `docs/drafts/u0_label_fix_20261222/` (s539a).

What lands: `package_nw_land.diff` adds `utils/owner_notice.py`, `tests/test_owner_notice.py`,
`tests/test_owner_notice_attack_s572a.py`, `tests/test_owner_notice_attack_s581a.py`. No existing file changes. `todo_edit.diff`
changes `docs/TODO_CONSOLIDATED.md`; that is why group C is in the list. The runner checks the four
files and main's `utils/staged_label.py` by sha256 and stops if one differs. It warns (does not stop) when the to-do is
unchanged against BASE.

## The greps

Run in this worktree with the package laid down (`/bin/grep`, which reads every file type):

- `/bin/grep -rlE 'owner_notice\.py|utils\.owner_notice|import owner_notice|utils/owner_notice|staged_label' --include='*.py' --include='*.sh' --include='*.json' --include='*.md' .`
  (without `docs/drafts/` and `docs/exchange/`) → the module, `utils/staged_label.py`, `docs/TODO_CONSOLIDATED.md` and five test
  files: the three this package adds, `tests/test_staged_label_u0.py` and `tests/test_staged_label_attack_s526a.py`. Group A.
- **Left out by name:** a wider grep for the bare word `owner_notice` also hits `tests/test_attack_s514a.py`,
  `tests/test_attack_s519a.py`, `tests/test_lost_receipt_b193.py`, `tests/test_proof_select_measured.py` and
  `tests/test_seal_damaged_b133.py`. Each was read at its hits: they name main's v1 functions in `pool_contract.py`
  (`append_owner_notice`, `owner_notice_for_grade`) or result keys (`owner_notice_failures`, `owner_notices`). None imports
  or names `utils/owner_notice.py`, and `pool_contract.py` does not change. (`test_proof_select_measured.py` is in group C anyway.)
- `docs/TODO_CONSOLIDATED.md`: `/bin/grep -rlE "TODO_CONSOLIDATED|todo_landing_check" tests/ scripts/ --include=*.py` → nine test
  files and two scripts (`scripts/proof_select.py`, `scripts/todo_landing_check.py`), the same as for the U0 list. Group C is
  eight of the nine, and the script is in group B.
  `tests/attack_s387a/test_s387a_attacks.py` names the script in a docstring only; left out, as by the U2, B193, K3/B189 and U0 lists.
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Forms and counts

s602a ran only the notice writer's three files (the brief's rule; a proof job of the lead's ran beside it). Their forms
and counts are measured: both forms collect, so they run as pytest. For every other line, the form, the settings and
the marks are the U0 list's (`PROOF_LIST_U0_label.md`, s539a, base 1cf593d), and the "Collected" count is that list's.
**Not re-collected by s602a.** Two of those files changed since 1cf593d: `tests/test_why_report_flags.py` and
`tests/test_b136_step5_all_families_failed.py` (`git diff --stat 1cf593d eb11b1b`), so their counts may differ.
`utils/staged_label.py` at BASE has sha256 `96e9c1d0...90f3`, the module of the U0 proof.

Marks: **W** starts a Step 2/3 script or a worker (stubs); **P** starts child processes; **X** starts `/usr/bin/python3 -I -S`
children. "Reads git/docs": the BASE cache cannot stand in for it. The runner sets `CUDA_VISIBLE_DEVICES=''`, the thread
limits of 2, `PYTHONDONTWRITEBYTECODE=1`, an ssh/scp/rsync shim that refuses, a TMPDIR per file, and unsets
`OWNER_NOTICE_ROOT`, `TFM_REPO`, `S572A_FULL` and `S526A_UNIT_ROOT` so every file reads NEW_ROOT.

| # | Grp | File | Form | Collected | Arguments / environment | Marks | Reads git/docs | Phase |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_owner_notice.py` (new) | py | 23 (measured) | none | — | no | 1 |
| 2 | A | `tests/test_owner_notice_attack_s572a.py` (new) | py | 19 (measured): 18 pass, 1 xfail (F9) | `OWNER_NOTICE_ROOT`, `TFM_REPO` optional (unset: found from the file); `S572A_FULL` optional (unset: the concurrency test uses n = 25, not 200; s581a ran it at 200 on round 1) | P (eight writer processes) | no (imports `pool_contract.py`) | 1 |
| 3 | A | `tests/test_owner_notice_attack_s581a.py` (new) | py | 21 (measured): 19 pass, 2 xfail (A2, A4) | `OWNER_NOTICE_ROOT` optional | — (uses SIGALRM, 20 s per test) | no | 1 |
| 4 | A | `tests/test_staged_label_u0.py` (names `utils/staged_label.py`) | py | 9 | none | — | no | 1 |
| 5 | A | `tests/test_staged_label_attack_s526a.py` (names `utils/staged_label.py`) | py | 20 | `S526A_UNIT_ROOT` optional; `TMPDIR` (runner) | X | no (reads `scripts/gate12_parity_gate.py` and its governed files) | 1 |
| 6 | B | `scripts/todo_landing_check.py` | sc (not a test file) | — | `--base <BASE_SHA> --include-untracked`. Always NEW | — | git + docs | 1 |
| 7 | B | `tests/test_why_report_flags.py` | py | 32 (U0 list; changed since) | none | — | git + docs | 1 |
| 8 | B | `tests/test_switch_check.py` | py | 15 | `E2E_SELFTEST_DIR=<OUT>/fixtures/switch_check_run` (runner) | — | git | 1 |
| 9 | B | `tests/test_registry_repair.py` | py | 5 | none | — | git + docs | 1 |
| 10 | B | `tests/test_registry_ll_register.py` | py | 9 | none | — | git + docs | 1 |
| 11 | B | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | — | git | 1 |
| 12 | B | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | no | 1 |
| 13 | B | `tests/test_b107_trial_end_flush.py` | py | 26 | none | — | no | 1 |
| 14 | B | `tests/test_step23_auto_proof.py` | py | 21 | none | **W** (CPU stubs, fake ssh) | git + docs | 1 |
| 15 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | 35 | none | — | no | 1 |
| 16 | B | `tests/test_watcher_retries_zero_r18.py` | py | 32 | none | — | no | 1 |
| 17 | B | `tests/test_benching_switch.py` | py | 30 | none. Snapshots the clone's git status: runs alone | — | git | 2 |
| 18 | B | `tests/test_r19_score_carryover.py` | py | 17 | none | — | git | 1 |
| 19 | B | `tests/test_walk_forward_gate_core.py` | py | 28 | none | — | no | 1 |
| 20 | C | `tests/test_b136_step5_all_families_failed.py` | py | 210 (U0 list; changed since) | none | — | git | 1 |
| 21 | C | `tests/test_proof_select.py` | py | 287 | none | — | git + docs | 1 |
| 22 | C | `tests/test_proof_select_measured.py` | py | 34 | none | — | git + docs | 1 |
| 23 | C | `tests/test_s81b_stale_chunk_off.py` | **sc** | 0 | `--out <NEW_ROOT>/logs/proof_nw/s81b`. Checks git status: runs alone | — | git | 2 |
| 24 | C | `tests/test_selfplay_trend_record.py` | **sc** | 0 | none | — | git | 1 |
| 25 | C | `tests/test_step3_stale_chunk_repro.py` | **sc** | 0 | `--out logs/proof_nw/step3_stale_chunk_repro` (relative, under `logs/`). Runs alone | — | git | 2 |
| 26 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | 7 | none. LightGBM ignores the thread limit: runs alone | — | git | 2 |
| 27 | C | `tests/test_todo_landing_check.py` | py | 23 | none. Always NEW | — | git + docs | 1 |

## Known reds to compare against the BASE cache

- `tests/test_registry_ll_register.py::test_ll_argv_behaviour` (red on main; B150 record, `docs/drafts/b150_landing_prep_20261222/PROOF_RECORD.md:38`).
- `tests/test_step23_auto_proof.py` is host-dependent: red off VM101 (the committed rig map names VM101's host name), green on VM101 (same record, line 43).
- Gate 22 of the Phase-4 coexistence gate goes red on untracked `.py` files. In a NEW_ROOT where the package is applied but
  not committed, the four new files are untracked. This list has no gate-22 suite; if the lead adds one, read that red as the
  package's untracked files.

## Memory and machine

Measured on VM101 by s602a (one file at a time, thread limits of 2): each of the three package files ran in under 15 s.
s642a measured the three on the Kamrui under 4G, with the runner's own scope function: peaks 38, 253 and 37 MB, no kill.
**OUT may be at most 47 characters:** two package tests bind a Unix socket under TMPDIR; the runner stops if OUT is longer. Before a proof starts, state free memory (CLAUDE.md section 3a); the runner puts each file in
its own 4G scope, on SER8 through `~/tfm_proofs/capjob.sh`.

Nothing here measures hit rate.
