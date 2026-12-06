# READY — Step 5 health retries set to 0 (fix-list row R1-8) — s109k, 2026-12-05

Work folder: `/home/michael/tfm_worktrees/s109k` (clone of `/home/michael/distributed_prng_analysis`, `--shared`, HEAD `1637ebe`).
Kind: build. Nothing committed, nothing pushed, no GPU, no LLM, no pipeline run, no real Telegram (fake notifier).

## Prior record

| Item | Record | Label |
|---|---|---|
| Set `max_training_retries` to 0 | `logs/e2e_session/OWNER_RULING_step5_retries_0_20261205.txt` (owner 22:19 "Go to 0 -add the todo row") | ALREADY DECIDED; this change carries it out |
| A health flag must not stop the run | same file, owner 22:22 "No I don't want the run stopped" | ALREADY DECIDED; tested below |
| Row R1-8 "Step 5 retry settings never reach Step 5", status "OPEN. Retries set to 0 meanwhile." | `logs/e2e_session/TODO_ROWS_PENDING_20261205.md:18` | ALREADY RECORDED (pending row) |
| Why a retry is only a re-roll: the step-scoped filter is a deliberate boundary; the retry names must not be wired through | `docs/CHAPTER_14_AUDIT.md:246-251` (S1) | ALREADY RECORDED (ruling) — not touched here |
| `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md` | `grep -n -i 'max_retries\|max_training_retries\|R1-8'`: no hit | no row there yet (proposed text below) |
| Chapter 14 says "retries capped at 2 from policy" and shows `"max_retries": 2` | `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:1702`, `:1352` | ALREADY RECORDED; becomes stale when this lands (question 3) |
| The ruling cites the code at `agents/watcher_agent.py:3478-3531` | true on `1637ebe` (main: the two DEGRADED texts at `:3494` and `:3524`, "Max training retries ({_max_retries}) exhausted") | on the laid set the same block is `:3683-3748` (below) |

## Laying s109b and s109h (sha256 checked)

1. s109b's 7 listed files, checked in `../s109b` against its report's sha256 (`READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md:297-305`): **7 OK**; copied. Its 26 fixtures: `sha256sum -c` against the 26 lines in that report: **26 OK**.
2. s109h's 19 listed files (with sha256), checked in `../s109h` against `READY_DISPATCH_NOLLM_NOTIFY_20261205.md:149-168`: **19 OK**; copied over s109b's where both list a file. s109h's fixture folder: `diff -r` identical to s109b's.
3. Command used: `echo "<sha>  <file>" | sha256sum -c --quiet -` per file (output kept in this session; all "OK").

## The change

**One value, one file.** `watcher_policies.json:136`, path `training_diagnostics.severity_thresholds.critical.max_retries`: `2` → `0`.

- Text diff against s109h's policy: exactly line 136 (`diff ../s109h/watcher_policies.json watcher_policies.json`).
- Decoded-structure diff (both files loaded with `json.load`, walked key by key): exactly one difference,
  `/training_diagnostics/severity_thresholds/critical/max_retries 2 -> 0`. No re-serialisation; the `—` escapes are untouched.
- `action` stays `RETRY_OR_SKIP`; the health check still says RETRY; only WATCHER's retry count is 0.

### Every place the value is read, and its defaults

| Where | What | Default |
|---|---|---|
| `agents/watcher_agent.py:3256-3271` `_get_max_training_retries` | the **only reader**. Reads `watcher_policies.json` in the working directory (the run tree), returns `critical.get("max_retries", 2)` (`:3268`) | `2` when the key is missing (`:3268`) or the file is missing/unreadable (`:3271`). A value of `0` is returned as `0` (`.get`, not `or`; tested, and a mutant that reads 0 as missing is killed) |
| `agents/watcher_agent.py:3694` | the one call, in `run_pipeline`'s post-Step-5 health block | — |
| `agents/watcher_agent.py:3698` | `if training_health_retries < _max_retries:` — with 0, `0 < 0` is False, so the first RETRY goes straight to the "exhausted" branch `:3735-3748` | — |
| `training_health_check.py:1609` | a fallback `severity_thresholds` dict holding `'max_retries': 2`, used only when the policy has no `severity_thresholds` section. Its `max_retries` is **never read**: `_map_severity_to_action` reads only `action` (`:1145-1147`) | not a reader |
| `agents/watcher_agent.py:4004` | `training_health_retries = 0` in the daemon set-up; never read after (`awk` over the rest of the file: no hit) | not a reader |
| `watcher_agent.py` (repo root), `apply_s76_retry_threading.sh`, `apply_s93_*.py`, `*.WITH_*`/`before_*` backups | old copies and applied patch scripts | not live |

Search: `grep -rn -e max_training_retries -e training_retries` over `*.py *.json *.sh *.yaml`, `grep -rn severity_thresholds\|"max_retries"` over `*.py`, `git ls-files | xargs grep -l max_retries` for non-Python files, and `grep check_training_health\|_handle_training_health` in `agents/` and `chapter_13*.py` (one call site only: `:3690`). Chapter 13 relearn and `watcher_dispatch` reach this through `run_pipeline`, so the same block applies (UNVERIFIED by test: not driven through dispatch here).

### What happens under 0 (laid set, `agents/watcher_agent.py`)

`:3683-3686` health block runs (Step 5 proceeded, not freshness-skipped) → `:3690` health check → `:3694` reads 0 → `:3695` `_handle_training_health` returns `"retry"` for action RETRY (`:2917-2922`) → `:3698` false → `:3735-3748`: logs "Max training retries (0) exhausted -- proceeding to Step 6", sends one DEGRADED text, falls through. `_handle_proceed` had already advanced `current_step` to 6 (comment `:3717`; the retry branch puts it back at `:3721`), so the loop runs Step 6. No halt file, no escalation. `_build_retry_params` is not called, so no retry settings are built.

## Tests

New file `tests/test_watcher_retries_zero_r18.py` (374 lines). Drives the **real** `run_pipeline` and the **real** `_get_max_training_retries` (reading the policy copy in the test's run folder). Fakes only: `run_step` (no subprocess/GPU), `evaluate_results` (fixture "proceed", no LLM), `check_training_health` (scripted sequence; raises if asked more often than scripted), `subprocess.Popen` inside `notify_telegram` (recorder, no Telegram network). Writes only under `--basetemp`.

| Test | Asserts |
|---|---|
| `test_shipped_policy_holds_zero` | shipped policy `critical.max_retries == 0` (an `int`), action still `RETRY_OR_SKIP` |
| `test_reader_returns_zero_from_shipped_policy` | real reader returns 0 from the shipped file; control: no file → 2 |
| `test_zero_critical_no_rerun_one_message_proceeds_to_step6` | shipped policy, health CRITICAL/RETRY: steps dispatched `[5, 6]`; 1 health check; exactly **one** Step 5 text, `[WATCHER][DEGRADED]`, "Next: proceeding to Step 6 … confidence REDUCED", no "re-running Step 5"; no halt file; no CRITICAL/ACTION REQUIRED text; the only other text is Step 6's own pass text |
| `test_one_retry_path_still_runs_once` | test-only policy copy with 1, CRITICAL twice: steps `[5, 5, 6]`; 2 health checks; texts "Retry 1/1 … re-running Step 5 (retry 1 of 1)" then "all 1 health retries used … proceeding to Step 6"; no halt |
| `test_one_retry_then_healthy` | 1, CRITICAL then healthy: `[5, 5, 6]`; retry text, then `[WATCHER][OK]` Step 5 pass text |
| `test_mutant_patterns_present_once` | each mutant's pattern occurs exactly once in the real source (a missing pattern can never count as "killed") |
| `test_unmutated_copy_passes_same_checks` | base control: an exec'd copy of the unmutated module passes every check the mutants must fail |
| `test_mutant_killed[M1…M10]` | each mutant makes its named check(s) fail |

Mutants are in the same file (I own one new test file): a `watcher_agent.py` mutant is an exact text replacement in an **in-memory** copy exec'd as a separate module (the real file and module are never written); a policy mutant is applied to the policy text copied into the test's run folder. Reason each mutant failed (printed by a throwaway script in `tmp/`, not shipped):

| Mutant | Target | Check(s) | Failed with |
|---|---|---|---|
| M1 policy back to 2 | policy | shipped, zero | AssertionError (`max_retries: 2`); zero: Step 5 re-run (asked for a 2nd health check) |
| M2 policy key removed | policy | shipped, zero | KeyError; zero: reader default 2 → Step 5 re-run |
| M3 reader ignores policy (`return 2`) | WA `:3268` | zero | Step 5 re-run |
| M4 reader treats 0 as missing (`or 2`) | WA `:3268` | zero | Step 5 re-run |
| M5 guard `<` → `<=` | WA `:3698` | zero, one | Step 5 re-run / one extra re-run |
| M6 exhausted branch sends no text | WA `:3741` | zero | AssertionError: only the Step 6 text was sent |
| M7 exhausted branch stops the run (`break`) | WA `:3736-3739` | zero | AssertionError: steps `[5]` |
| M8 retry does not go back to Step 5 | WA `:3721` | one | AssertionError: steps `[5, 6]` |
| M9 retry counter not counted | WA `:3699` | one | Step 5 re-run past the limit |
| M10 retry sends no text | WA `:3708` | one | AssertionError: only the exhausted text |

### Suites, before (laid set, policy 2) and after (policy 0)

venv `~/venvs/torch`, `TMPDIR` and `--basetemp` under `tmp/` in the work folder (git-ignored). Two lanes at once.

| Suite | Before | After |
|---|---|---|
| Lane A: `test_watcher_fixes_r14_r15_r17_b21`, `test_watcher_dispatch_nollm_notify`, `test_why_report_flags`, `test_watcher_applied_record` | 144 passed | 144 passed |
| Lane B (policy readers): `test_ch14_diag_wave1`, `test_ch14_diag_wave2`, `test_benching_switch`, `test_g2_grade_scope_fix`, `test_ch14_diag_land_defaults`, `test_switch_check` | 142 passed | 142 passed |
| `tests/test_watcher_safety_repairs.py` | 21/21 PASS, sentinel PASS | 21/21 PASS, sentinel PASS |
| `tests/test_watcher_followup_repairs.py` | 17/17 PASS, sentinel PASS | 17/17 PASS, sentinel PASS |
| `tests/test_watcher_retries_zero_r18.py` (new) | — | 18 passed |

(The first lane-B "before" start failed to launch because of a race on the log folder in my command; it was rerun alone, result above.) No existing test pins the value 2: the s109b driver stubs `_get_max_training_retries` (`tests/test_watcher_fixes_r14_r15_r17_b21.py:370`), s109h's stubs it to 1 (`tests/test_watcher_dispatch_nollm_notify.py:293`). s109b's and s109h's mutant runners have no pattern on this line (`tests/s109b_watcher_fixes_mutants.py:21-22`, `tests/s109h_dispatch_nollm_notify_mutants.py:65`); not rerun.

## The Telegram text sent under 0 (exact, from the test, run folder `run_r18_s109k`)

```
[WATCHER][DEGRADED] run run_r18_s109k
Step 5: Anti-Overfit Training
Why:
- all 0 health retries used; the check still fails
- Step 5 itself finished (exit 0) run id s5-r18-1; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY
- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12
- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting
Changed: no further change. Last retry: none
Next: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED
```

Then, because `notifications.classes.info.enabled` is `true` in the shipped policy, Step 6 sends its own pass text when it passes (`[WATCHER][OK] … Step 6: Prediction Generator …`). So "one message" means one Step 5 message; the run as a whole sends one more if Step 6 passes.

**Does it read sensibly?** Mostly. The run, step, model, numbers and "Next: proceeding to Step 6 … confidence REDUCED" are right and match the owner's 22:22 wish. Three parts read wrong under 0:

1. "all 0 health retries used; the check still fails" — nothing was used, and "still" suggests a re-check that never happened.
2. "action RETRY" in the health line, while WATCHER does not retry. A reader may think a retry is under way.
3. "Changed: no further change. Last retry: none" — "further" implies something changed earlier. It also does not say *why* there is no retry.

**Proposed wording (not applied; `agents/watcher_agent.py` is not mine).** In the exhausted branch (`:3741-3748`), when `_max_retries == 0`:

- first Why line: `no retry: max_training_retries is 0 in watcher_policies.json (owner ruling 2026-12-05, row R1-8: a retry re-runs Step 5 with the same settings)`
- `Changed: nothing (retries are off)`
- keep `Next:` as it is.

When `_max_retries > 0`, keep today's text. Optionally add `(WATCHER retries are off)` after `action RETRY` in `_health_why` when the count is 0.

## Files to land (final versions; sha256 in the work folder)

| File | sha256 | From |
|---|---|---|
| `agents/watcher_dispatch.py` | `3a6fbc4dc4f0c5d0305e7ac0880153064c04dbdb3cea8989a32e5b126f633a91` | s109h, unchanged |
| `agents/watcher_agent.py` | `5af140fc0162a2549206216e620b52e2012274c9ca63b53bbc50be11f25bf3c4` | s109b + s109h, unchanged |
| `watcher_policies.json` | `520be288e135f0f4a0df2ac44f1c1faddcce56c67ad83320bd1dee34f609b37c` | **s109k** (s109h's `187451b5…` + line 136 `2` → `0`). Tracked although `*.json` is ignored; lands as a modification |
| `tests/test_watcher_retries_zero_r18.py` | `84355dab5d4e1e8c5c0217fec6965885ab96ad0b7e42f06aac05b81ab0909af6` | **s109k, new** |
| `tests/test_watcher_fixes_r14_r15_r17_b21.py` | `8b3c806809e2d2ee701d4a7a77c0d65c0ff02853122f1f4e9fee2e6f0368fce2` | s109h, unchanged |
| `tests/s109b_watcher_fixes_mutants.py` | `86041a86d79f5178d713f4d03000515c0ff0323c52a693ab667f977a33713cdc` | s109b, unchanged |
| `tests/test_why_report_flags.py` | `d4268148186ff0e166c00d0e729a7e5ccf27e62eb9ee1f86163744de733d165a` | s109h, unchanged |
| `tests/test_watcher_applied_record.py` | `43c6aba0a36eaf9614ed52021f5d5a438c36e460888c3075c0060f61404b001a` | s109h, unchanged |
| `tests/test_watcher_dispatch_nollm_notify.py` | `f0b6caf5c4f358318a8c45c113fe1a6e640d1941291e82d0d262d53faee2b3ae` | s109h, unchanged |
| `tests/s109h_dispatch_nollm_notify_mutants.py` | `481648ebf57d5a435a889d72baa89d9d34b154b57bcd7e4ad4ab0edef52a7f0d` | s109h, unchanged |
| `tests/fixtures/run06r1b_20261205/` (26 files) | as listed in s109b's report; `sha256sum -c` 26 OK | s109b, unchanged |
| `docs/drafts/item7_v1/S109B_WATCHER_FIXES_watcher_agent.patch` | `55dfb4df2e0021cdc02e8e291e564cebf9214c22e54feef6269f0b2e352fe1d5` | s109h's regenerated version |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_why_report_flags.diff` | `939507a0d8561bbdd9c86fec335f3467c4159a82c0639d7dac531a5355e221dd` | s109b |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_watcher_applied_record.diff` | `f257adea078da016a5eb406acf32cd6a51ae284fb356dd13137d8d221e7ff66b` | s109b |
| `docs/drafts/item7_v1/READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md` | `68b356c03ab42ab34a0b9554499621f75320745c65dc6ab169d404248cec5a8a` | s109b report |
| `docs/drafts/item7_v1/S109H_watcher_dispatch.patch` | `92477c84732434fefb19ad2fbab35e65c631e661a6b94823b7088a4c056dd6e4` | s109h |
| `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_agent.diff` | `fbdd1ef10825ca5e89652ffa887dde9671cb3f463900db8506d939734920072c` | s109h |
| `docs/drafts/item7_v1/S109H_delta_over_s109b_watcher_policies.diff` | `3e981548dbe80d1c6b2c398a07a7b771f66b9e424de1a6c7605c83d94b6f1bc9` | s109h (review aid; describes s109h's policy, not mine) |
| `docs/drafts/item7_v1/S109H_EDIT_s109b_test_watcher_fixes.diff` | `4ed7daf05e42b4a90e30c283a8c18d21e771f8de7d302363974c75613a533f9b` | s109h |
| `docs/drafts/item7_v1/S109H_mutants_s109h.json.txt` | `95cadf710ee414880997c5afe34b53e942be0a399cba939f1f6d52cf7d23a3e6` | s109h (`*.json` ignored: needs `git add -f`) |
| `docs/drafts/item7_v1/S109H_mutants_s109b_rerun.json.txt` | `cc8118a39ec03d1b5f5bfc3d8d9f012bbb707d43ddac9a65377549687c9e1b58` | s109h (same) |
| `docs/drafts/item7_v1/READY_DISPATCH_NOLLM_NOTIFY_20261205.md` | `0fcfa2f45d0cf2321e6eaa26664d219163b028c1a80354e00c3a2abbad9d1179` | s109h report |
| `docs/drafts/item7_v1/READY_RETRIES_ZERO_R18_20261205.md` | (this file) | s109k report |

The whole set must land together: s109b's test diffs and s109h's tests depend on `agents/watcher_agent.py` (their reports say so).

## Proposed row text (for `docs/TODO_CONSOLIDATED.md`; not edited)

> | R1-8 | Step 5 health retries never change Step 5's inputs (retry settings are dropped at the step boundary, `docs/CHAPTER_14_AUDIT.md:246-251`), so a retry only re-rolls randomness. Owner 2026-12-05 22:19: `max_training_retries` = 0 until the settings reach Step 5; 22:22: a health flag must not stop the run. Done in s109k: `watcher_policies.json` `training_diagnostics.severity_thresholds.critical.max_retries` 2 → 0; a CRITICAL health result now sends one DEGRADED text and WATCHER goes on to Step 6 (`tests/test_watcher_retries_zero_r18.py`). Still open: route the retry settings to Step 5 (owner to rule on the boundary), then restore retries; DEGRADED wording under 0 (s109k report). | OPEN (retries 0 meanwhile) |

## UNVERIFIED

- The Chapter 13 relearn and `watcher_dispatch` paths reach the same block through `run_pipeline`; not driven by a test here.
- Behaviour on a real run tree: the tests use fakes; no pipeline run was made (not allowed). A real run tree holds its **own** `watcher_policies.json` copy (s109b report, run06r1b); an existing run tree keeps its old value 2 until its copy is replaced.
- Whether Step 5 run-to-run randomness is the cause of the winner changes in run 1 (row R1-8 already marks its source UNVERIFIED); not examined.

## Questions

1. Apply the DEGRADED wording fix for the 0 case (proposed above)? It is a change to `agents/watcher_agent.py`, which this task may not edit.
2. Existing run trees (for example `/home/michael/run06r1b_20261205`) carry their own policy copy with 2. Should the next run's tree be built from the landed file, or should old trees be updated too?
3. `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:1352` and `:1702` will say 2. Correct them when this lands, or leave them for the chapter audit?
