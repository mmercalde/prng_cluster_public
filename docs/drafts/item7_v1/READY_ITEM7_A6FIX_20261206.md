# READY: item 7 Lane 1, root fix for s109s ATTACK6 (A6-1, A6-2) (s109t, 2026-12-06)

## Prior record
- Base: clone at `1637ebe` with s109r's set laid on top; `sha256sum -c` of s109r's list gave 0 non-OK lines (before any edit).
- s109s ATTACK6: root `governed_config(..., committed=False)` (no F5). Its `test_attack6.py` copied unchanged (sha256 `2d79b453…`, = s109s).
- Before = s109r READY §2 "After" (`READY_ITEM7_A42D_20261206.md:49-61`); attack6 before = s109s's 4 failed/2 passed (s109p tree).
## 1. Change
- `agents/walk_forward_gate.py:464`: `committed` parameter removed; F5 always runs first (`:488-495`); docstring `:470-478`.
- The 8 former `committed=False` sites now call plain `governed_config(cfg, where=…)`: `seed_inspected :1358`,
  `sync_closed_slices :2043`, `reconcile_open_tries :2335`, `read_sealed :2384`, `set_intake_state :2427`,
  `intake_poll :2516`, `serve :2661`, `test_once :2681`. A named config is now refused `CONFIG_NOT_COMMITTED` before any
  lock is taken or anything is written.
- `scripts/walk_forward_gate.py:150-153`: the CLI runs `G.governed_config(cfg, where="cli")` right after load and
  `require_state_root`, so every mode gets F5 first. That covers status, reconcile, read-sealed, rollback, clear-stop,
  restore-active, adopt-journal-head, cancel-intent, calibrate, serve and test. U3's `ap.reconcile` is also covered.
  Docstring `:31-32`. **Exception: `--stop`.** It is the one stop switch and must work even when the config does not
  load (P-8, `:90-110`), so it gets no F5. Owner decision if this should change.

## 2. Test-side changes, needed because of the CLI F5
In-process tests stand their own config in for the committed one with monkeypatch (`test_walk_forward_gate_blind.py:141-145`).
A CLI **child process** did not get that patch, so 7 blind tests and 3 apply/owner tests went red under the new CLI F5
(rc 2, `CONFIG_NOT_COMMITTED` / `RESERVATION_INVALID`). New helper `tests/fixtures/wf_gate/cli_as_committed.py`
gives the child the same stand-in. It is used in `test_walk_forward_gate_blind.py:491-500` (`run_cli`),
`test_walk_forward_gate_apply.py:930-934` and `test_walk_forward_gate_owner_s104a.py:71-75`. No test assertion changed.
New `tests/test_walk_forward_gate_a6fix_s109t.py` (21): each entry point and CLI mode under a named config is refused and writes nothing; 2 controls.

## 3. Before / after (one suite per process, at most 2 lanes; `tmp/one.sh`, logs `tmp/res/`)
| Suite | Before | After |
|---|---|---|
| attack6 (s109s) | 4 failed, 2 passed | **6 passed** (A6-1 api+cli, A6-2 both: refused) |
| attack5 (s109z) | 12 passed | 12 passed |
| attack4 (s109y) | 2 failed, 74 passed | 2 failed, 74 passed (same A4_2d, C4_3a) |
| attack3 (s106x) | 8 passed | 8 passed |
| a42d_s109r / fixpass3_s109p | 10 / 51 | 10 / 51 |
| blind / core | 226 / 28 | 226 / 28 (blind was 7 failed before the helper) |
| owner_s104a / attack_apply / attack_res | 15 / 47+1 xf / 24 | same |
| **new** a6fix_s109t | n/a | 21 passed |

Mutants (`fixt_s109t/mutants_s109t.py`, s109r's runner, 2 lanes): **12 of 12 killed**, none NOT_APPLIED
(`fixt_s109t/mutants_result.txt`). One mutant per site (T01-T08 put back the no-F5 reload), CLI F5 removed (T09), and
the root F5 skipped (T10). T11/T12 show s109s's own attack6 also kills read_sealed / reconcile_open_tries.

## 4. Files to land
`fixt_s109t/landing_sha256.txt`: s109r's paths at final versions (5 changed: 2 gate files, blind/apply/owner tests) + s109r's
list, attack6, new test, helper, mutants + result, this report. Check: `sha256sum -c` from the tree root.

## UNVERIFIED
- `tests/test_walk_forward_gate_apply.py` after the helper edit. Its fixture needs a scratch folder outside any git tree
  (`U3_TEST_TMP`, default `/var/tmp`, `:41`), and the rules forbid writing there. An in-folder lane is refused by the gate
  (STATE_ROOT_REFUSED; `tmp/res/apply.log` shows 58 env errors). For the same reason `tests/attack2_item7` gave
  60 passed + 17 env errors. Before the helper edit, apply ran once with the default `/var/tmp`: 2 failed (the two
  CLI tests), 75 passed. **That run, and the first attack_apply run, wrote temp folders in `/var/tmp`, against the rules.**
  Both fixtures delete their folders; afterwards `find /var/tmp -maxdepth 1 -newer tmp/res/attack6.log -user michael` returned nothing.
- Not re-run: e2e (by reading it writes the committed path in its own tree copy, `test_walk_forward_gate_e2e.py:417`);
  stats, crosscheck, final3, s99f3, loop_hook, attack_bar/failopen/leak/stats (none spawns the CLI, grep run).
- U3's in-process API (rollback, restore_active, cancel_intent) still takes any dict; the CLI now F5s first (owner Q2).

**Proposed TODO row:** `A6-1/A6-2 (s109s → s109t, 2026-12-06): governed_config has no committed=False any more (F5 always); CLI runs F5 before
every mode but --stop. attack6 6/6, mutants 12/12. Status: FIXED-PENDING-REVIEW.`
