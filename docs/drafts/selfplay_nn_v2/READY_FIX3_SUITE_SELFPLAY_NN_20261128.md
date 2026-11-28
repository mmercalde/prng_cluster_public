# READY: third fix pass, suite agent, item 3 lane 1 (H1, H2, H3)

Date 2026-11-28. Team Alpha suite agent. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261128-051638-s3p-fix3suite`, base main `33f21ea`, landing set v2
copied byte for byte from `/home/michael/tfm_worktrees/_land_item3_v2`, then `tests/test_selfplay_nn.py` (sha256
`ec406f6a`) from the mockgate worktree. Every other .py sha256 prefix matched the lead's list (inner_episode_trainer
df01c84b, modules/learning_telemetry 430dd19c, selfplay_fold_worker 773cd2e8, selfplay_orchestrator 92e0067f,
tests/ch14_wave2_mutants 087cf3c1, tests/test_ch14_diag_land_defaults 69caf4ad, tests/test_ll8_attribution_cycle
79b7d07b, tests/test_registry_ll_register 732089ab, train_single_trial 37cb744c, utils/nn_feature_scaler e9d92cc3).
Nothing committed, pushed or launched. No WATCHER, no relay, no GPU (`CUDA_VISIBLE_DEVICES=""` on every python
command), no rigs, no ssh. Only `tests/test_selfplay_nn.py` and `tests/test_ll8_attribution_cycle.py` were edited.
No production file was edited.

**Null result first.** This pass says nothing about hit rate. All inputs are synthetic, CPU only.
On the code as copied (landing set v2) the two new selfplay gates FAIL, as expected: 34 of 36 gates pass, the 4 new
mutants are not creditable. On the fix3code production files all 36 of 36 gates pass and 48 of 48 mutants are killed.

## Prior record

1. **Searches run.** No new repository search. This pass tests three lead rulings (H1, H2, H3) on findings already
   in attack2. Sources read: `CLAUDE.md`; Beta reviews `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md`,
   `X-SELFPLAY-NN_R2_BETA_REVIEW.md` (as copied in); `docs/drafts/selfplay_nn_v2/` (READY_FIX_*, READY_FIX2_*,
   ATTACK_*); the attack2 report (worktree `20261128-004943-s3m-attack2`, sections B-1, B-3, A3, A4, L1, L2); the
   fix3code report `READY_FIX3_CODE_SELFPLAY_NN_20261128.md` (worktree `20261128-051638-s3o-fix3code`).
2. **Documents that decide this subject.** Lead rulings H1, H2, H3 (this brief); attack2 B-1, B-3, A3, A4; fix2
   code report section 1 (TrainerConfig path, UNVERIFIED residual).
3. **Labels.** H1, H2, H3 gaps: ALREADY RECORDED (attack2). The gates and mutants: NEW. CHANGES A RULING: none.
4. **Not searched.** The host, ser8 archives, the private repository, project files outside the repository, other
   worktrees except those named above.

## 1. Gates added

### tests/test_selfplay_nn.py

| Gate | Where | Credited ids | What it asserts |
|---|---|---|---|
| G-CONFIG-FAIL (H1) | `gate_config_fail` `:2582`; tamper `cfgbuildfail` `:471` | CFGFAIL-RECORD, -EPISODE, -TELEMETRY, -NO-CAND, -DEFAULT-SAME | Config file `model_types [lightgbm, neural_net]`, `top_features_n 0`: one record in the run folder; `episodes` holds one entry, status `no_winner`, nn_arm `incomplete`, cause_code `config_failure`, cause names `top_features_n`, device_fallback bool; a telemetry entry with that nn_arm, `run_storage_id` and `episode_record_path`; no `not_requested` nn_arm in telemetry; no candidate. Trees-only default: tracked `configs/selfplay_config.json` (read live), nothing opted in, the episode build of `TrainerConfig` made to raise by tamper `cfgbuildfail` (main()'s up-front check is let through): exit 1, `Episode 1 failed: ...` line, no record, no telemetry nn_arm, no candidate (landing set v2 behaviour) |
| G-CONFIG-NAMES (H2) | `gate_config_names` `:2626`; `_model_rule_ok` above it | CFGNAMES-EXIT, -ERROR, -BEFORE, -NO-RECORD, -NO-CAND, -TRACKED | Three config files: `[random_forest, neural_net]` (NN path), `[lightgbm, "neural_net "]` (NN path, no strip), `[lightgbm, random_forest]` (trees only, no lane-1 option): exit exactly 1; an output line naming the bad name and "model"; no `Episode N/` line and no `Episode 1 failed`; no `episode_record*.json`, no telemetry nn_arm; no candidate. Every tracked `configs/*.json` `model_types` list passes the `--model-types` rule as written (no strip), and `configs/selfplay_config.json` (max_episodes 1) runs one episode with exit 0 |

Both are in `GATES` (`:2679`) and in the module docstring ("Third fix pass").

Design note on H1: `top_features_n` is itself a lane-1 field (`LANE1_CONFIG_FIELDS`, fix3code
`selfplay_orchestrator.py:344-347`), so a bad `top_features_n` opts the run in. My first draft compared the
trees-only run with `top_features_n 0`; that is not the default, so the draft was wrong. The final gate gets a
build failure on the true default from the tamper instead. It also cannot use 33f21ea as the reference: 33f21ea's
`SelfplayConfig` has no `top_features_n` field (`git show 33f21ea:selfplay_orchestrator.py` has no match).

### tests/test_ll8_attribution_cycle.py (H3)

`LL8.nothing_imports_attribution_cycle` (`:945-978`) now also lists every tracked .py that names
`attribution_cycle` (`git grep -lF`) and fails on any that imports it (`ac_imports`, `:1027`), the two W3-allowed
files included. `ac_imports` parses with `ast`: `import x.attribution_cycle`, `from x import attribution_cycle`,
`from x.attribution_cycle import y`, and `import_module` / `__import__` with such a string, at any depth (in a
function too). Comments, strings and paths do not count. `test_ll8_attribution_cycle` is a different module name and
does not count (`tests/test_why_report_runner.py:160,213,1084` import it). A file that does not parse counts as an
import. The two files `attribution_cycle.py` and the test itself stay excluded, as before. A built-in negative
control runs inside the gate: the runner's text plus an in-process import in a function must be caught, plus a
`from scripts.diagnostics.attribution_cycle import main` must be caught, and the text as it is must not be.

## 2. Mutants (applied, ran, killed)

| Mutant | Where | Edit | Credited | Result on fix3code |
|---|---|---|---|---|
| M-CONFIG-FAIL-CODE | `:3000` | every `'config_failure'` literal -> `'not_requested'` | G-CONFIG-FAIL CFGFAIL-EPISODE | `KILLED ... failed_at=CFGFAIL-EPISODE applied=True ran=True origin=True 5.4s` |
| M-CONFIG-FAIL-RAISE | `:3004` | the bare `raise` under `if not self._lane1_details_wanted():` always taken (landing set v2 behaviour) | G-CONFIG-FAIL CFGFAIL-EPISODE | `KILLED ... failed_at=CFGFAIL-EPISODE applied=True ran=True origin=True 5.5s` |
| M-CONFIG-FAIL-DEFAULT | `:3008` | same anchor, never taken (default turned into a no-winner result too) | G-CONFIG-FAIL CFGFAIL-DEFAULT-SAME | `KILLED ... failed_at=CFGFAIL-DEFAULT-SAME applied=True ran=True origin=True 8.0s` |
| M-CONFIG-NAMES-OFF | `:3012` | `check_config_model_types` returns its input unchecked | G-CONFIG-NAMES CFGNAMES-BEFORE | `KILLED ... failed_at=CFGNAMES-BEFORE applied=True ran=True origin=True 2.8s` |
| H3 scratch clone | clone of 33f21ea + this LL-8 test under `data/fix3suite/ll8_clone` (deleted) | `def _h3_inproc_probe():\n    import attribution_cycle as _ac_inproc` appended to `scripts/diagnostics/why_report_runner.py` | LL8.nothing_imports_attribution_cycle | `[FAIL] ... importing it: ['scripts/diagnostics/why_report_runner.py'] ... -> FAIL` (control clone: `[PASS] ... importing it: [] ... H3 negative control (... caught True, ... caught True, as-is clean True)`, `3/3 gates ... -> PASS`) |

The mutant anchors were checked against fix3code `selfplay_orchestrator.py` (sha256 `66c3c708`): each regex
matches once. They do not exist in the copied code, so there the 4 rows read `NOT_CREDITABLE (clean gate not green)`.
Logs: `data/fix3suite/ll8_clone_control.log`, `data/fix3suite/ll8_clone_inproc.log`.

## 3. Suite results (exact lines)

Selfplay, this worktree (landing set v2 as copied, suite sha256 `1e07c6b2`), log `data/fix3suite/selfplay_here.log`:

    GATE_FAIL G-CONFIG-FAIL CFGFAIL-EPISODE [CFGFAIL-EPISODE] record 'episodes' should hold one entry for the episode, got 0 (run_finished=True)
    GATE_FAIL G-CONFIG-NAMES CFGNAMES-BEFORE [CFGNAMES-BEFORE] ['random_forest', 'neural_net']: an episode started before the refusal: ...
    RESULT gates 34 passed, 2 failed, 0 skipped of 36 (skipped: none); mutants 44 killed, 4 not killed, 0 skipped of 48; wall 601s; summary .../data/selfplay_nn_v2_tests/run_20261128_053629/summary.json

The 2 failures are the new gates (the H1 and H2 faults attack2 found); the 4 not killed are the 4 new mutants, not
creditable. All 34 earlier gates and 44 earlier mutants hold.

Selfplay, scratch copy (clone of 33f21ea, landing set test files from this worktree, production files
`inner_episode_trainer.py`, `modules/learning_telemetry.py`, `selfplay_fold_worker.py`, `selfplay_orchestrator.py`,
`train_single_trial.py`, `utils/nn_feature_scaler.py` from the fix3code worktree), log
`data/fix3suite/selfplay_fix3code.log`, summary copied to `data/fix3suite/summary_fix3code.json`:

    GATE_PASS G-CONFIG-FAIL
    GATE_PASS G-CONFIG-NAMES
    RESULT gates 36 passed, 0 failed, 0 skipped of 36 (skipped: none); mutants 48 killed, 0 not killed, 0 skipped of 48; wall 638s

G-CONFIG-NAMES lines on fix3code (first run, same gate code):

    CFGNAMES ['random_forest', 'neural_net']: exit 1, error "❌ Config error in cfg.json: Unknown model types ['random_forest']; known ['catboost', 'lightgbm', 'neural_net', 'xgboost']", no episode, no record, no candidate (traceback in stderr: False)
    CFGNAMES ['lightgbm', 'neural_net ']: exit 1, error "❌ Config error in cfg.json: model_types in config file ['lightgbm', 'neural_net '] reads as ['lightgbm', 'neural_net']: every name must be e", ...
    CFGNAMES ['lightgbm', 'random_forest']: exit 1, error "❌ Config error in cfg.json: Unknown model types ['random_forest']; ..."
    CFGNAMES ok: tracked config lists [('configs/selfplay_config.json', ['lightgbm', 'xgboost', 'catboost'])] pass the rule; tracked configs/selfplay_config.json ran one episode, exit 0

H2 and the trees-only default: the only tracked `configs/*.json` with `model_types` is `configs/selfplay_config.json`
and it passes the rule and runs (CFGNAMES-TRACKED). So no tracked config changes behaviour. `random_forest` is
refused as "Unknown" (it is not in `MODEL_BUILDERS`), not as "Forbidden"; both are refusals.

Run history, stated in full. Run 1 of both selfplay runs used an earlier draft of G-CONFIG-FAIL whose tamper keyed
on `episode_tag`; main()'s up-front `TrainerConfig` check (fix3code `selfplay_orchestrator.py` main) also tripped it,
so CFGFAIL-DEFAULT-SAME failed on fix3code (`(1, False, False, [], 0)`). That was a suite fault. I changed the tamper
to let main()'s check through (caller frame `main`) and reran both once. Logs of run 1:
`data/fix3suite/selfplay_here_run1.log`, `selfplay_fix3code_run1.log`. An earlier run was stopped by its recorded
PID when I found the first-draft fault; it is not counted.

LL-8, this worktree, `--out data/fix3suite/ll8_full3 --boundary data/fix3suite`, log
`data/fix3suite/logs/ll8_full3.log`:

    [PASS] LL8.nothing_imports_attribution_cycle tracked .py naming it (or, for the W3-allowed files, importing it): []; importing it: []; untracked .py (outside data/) naming it: []; Step 6 import probe: []; H3 negative control (runner text + in-process import caught True, + from-import caught True, as-is clean True)
    LL-8 self-test: 30/30 gates, 23/23 mutants killed, 336.4 s, RSS 629 MB (largest child 626 MB) -> PASS

LL-8 run history, stated in full (3 runs, the cap). Run 1 (`--out data/fix3suite/ll8_full`, log moved to
`data/fix3suite_logs/ll8_full_run1.log`): `29/30 gates, 23/23 mutants killed -> FAIL`, the one failure
`LL8.no_write_outside_out`: `['git: ?? docs/drafts/.../READY_FIX3_SUITE_SELFPLAY_NN_20261128.md', 'data:
data/fix3suite/ll8_full.log changed']`, my own report write and my own log during the run. Run 2 (log
`data/fix3suite_logs/ll8_full2.log`): `29/30 ... -> FAIL`, same gate, `data/fix3suite_logs/ll8_full2.log changed`
(the log was outside the boundary). Run 3 put the log inside `--boundary` and nothing was edited while it ran: PASS.
H3 gate passed in all three runs. These were operator faults, not suite or code faults.

## 4. sha256

- `tests/test_selfplay_nn.py` `1e07c6b20e15d42a367d70d3362dc235afd76914c6ab3d7dc4e138a22d4afcf2`
- `tests/test_ll8_attribution_cycle.py` `a0fd3853bf5715ec2921a90c858c2880fe26c0532f9aea2e5da99fdbbf78a050`

## 5. Limits and UNVERIFIED

- H2 with `--model-types` overriding a bad file value, and with `--dry-run`: not gated here (fix3code E5, E8 report
  them refused; UNVERIFIED by this suite).
- H2 in-process (`SelfplayConfig.from_file` raising) is not asserted; the gate is on the CLI path.
- The CFGNAMES-ERROR check wants a line naming the bad name and "model"; it does not judge wording.
- CPU only. Card behaviour is UNVERIFIED. Hit rate is not touched.
- Other suites (ch14, wave-2, registry) not run: this pass did not touch them.

## Cleanup

The LL-8 clone and the selfplay scratch copy under `data/fix3suite/` were deleted. `find data -name '*.py'` result
is in the final message.
