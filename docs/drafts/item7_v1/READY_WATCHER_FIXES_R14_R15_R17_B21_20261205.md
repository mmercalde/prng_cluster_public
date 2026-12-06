# READY: WATCHER fixes R1-4, R1-5(c), R1-7 and B21 (run 1 fix list), 2026-12-05

Task s109b-watcher-fixes. Team Alpha. Work folder `/home/michael/tfm_worktrees/s109b` (= `/mnt/scratch/tfm_worktrees/s109b`),
a `git clone --shared` of main at `1637ebe`. Nothing committed or pushed. No GPU, no pipeline, no LLM, no relay was run.
Owner rulings this works under: 2026-12-05 20:20 (Telegram texts "totally out of context"), 20:35 B21 on
(`logs/e2e_session/OWNER_RULING_B21_on_20261205.txt`), 21:12 fix all before run 2 (from the brief; see UNVERIFIED).

## Prior record

**Searches run** (clone of `1637ebe`, read-only):

- `grep -rln -i "<pattern>" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
  for each of: `notify_telegram\|Telegram text\|telegram message`; `use_llm\|--no-llm\|no-llm`; `dropout`; `B21\b`; `R1-4\|R1-5\|R1-7`.
- `grep -rl READY_LAND_CH14_DIAG docs` → `docs/drafts/loop_v1/READY_LAND_CH14_DIAG_20261125.md`.
- Read: `logs/e2e_session/TODO_ROWS_PENDING_20261205.md` (rows R1-4, R1-5, R1-7 and the lead's prior-record notes, lines 8-17),
  `logs/e2e_session/OWNER_RULING_B21_on_20261205.txt`, `OWNER_RULING_fixpass_during_run1_20261205.txt` (head).
- Hits read in context: `docs/CHAPTER_14_AUDIT.md:223, :228, :246-251`; `docs/CHAPTER_10_AUDIT.md:304`;
  `docs/CHAPTER_13_AUDIT.md:279`; `docs/TODO_CONSOLIDATED.md:175`; `READY_LAND_CH14_DIAG_20261125.md:330-350`.

**Documents that already decide or record the subject:**

| Item | Record | Label |
|---|---|---|
| B21 (policy flips `grading_rules: fixed`, `early_stop_round_base: 1`) | `docs/TODO_CONSOLIDATED.md:175` (OPEN, awaiting owner yes); planned text `docs/drafts/loop_v1/READY_LAND_CH14_DIAG_20261125.md:348-350`; owner yes 20:35 `OWNER_RULING_B21_on_20261205.txt` | ALREADY RECORDED; this change carries it out |
| Legacy grading reads `best_round`, producer writes `best_val_round` (CD-01) | `docs/CHAPTER_14_AUDIT.md:223` (B1) | ALREADY RECORDED |
| Winner override reads the wrong summary file/key (CD-06) | `docs/CHAPTER_14_AUDIT.md:228` (B6) | ALREADY RECORDED |
| Retry suggestions (dropout, normalize_features, use_leaky_relu) never reach Step 5; only `model_type` passes and `--compare-models` ignores it; "a retry is the same Step 5 again" | `docs/CHAPTER_14_AUDIT.md:246-251` (S1, a ruling: the step-scoped filter is a deliberate boundary; the six names must not be wired through) | ALREADY RECORDED. This change does **not** touch that boundary; WATCHER's text now says it |
| R1-5(c) dropout raised for tree winners | `TODO_ROWS_PENDING_20261205.md:9` ("(c) has no row yet") | NEW (as a row) |
| `--no-llm` sets `use_llm=False` | `docs/CHAPTER_10_AUDIT.md:304` (C29) | ALREADY RECORDED (mode) |
| R1-7 retry LLM ignores `use_llm` | `TODO_ROWS_PENDING_20261205.md:11, :17` | ALREADY RECORDED as OPEN by the lead; cause confirmed below |
| R1-4 Telegram text | `TODO_ROWS_PENDING_20261205.md:8, :16` (lead: NEW; TODO :485/:635 are other subjects) | ALREADY RECORDED as OPEN |
| Escalation sends Telegram | `docs/CHAPTER_13_AUDIT.md:279` (B19, done) | status only |
| Other ungated LLM starts in `agents/watcher_dispatch.py` (below) | no hit for `use_llm` + `ensure_running` in the searched scope | NEW |
| Run 1 attempt 3 winner's score equals attempt 2's (below) | no hit | NEW (observation, not investigated) |

**CHANGES A RULING:** none. The S1 ruling (CHAPTER_14_AUDIT.md:246-251) is kept: no key was added to
`agent_manifests/reinforcement.json`.

**Not searched:** the host outside the two run trees and the repository clone; ser8 archives; the private repository;
project files not in the repository; `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:349` was cited by the pending row and not re-read.

## What was done, in short

1. **B21:** `watcher_policies.json` now carries `grading_rules: "fixed"` and `early_stop_round_base: 1`. On the real
   archived reports of run06r1b the three catboost grades go from `critical, 'Early stop ratio 0.00 (peaked at round 0/200)'`
   to `ok` (ratios 131/200, 82/200, 80/200). With the real compare pointer the check grades the winner named in
   `winner_best_effort` (neural_net in attempt 3), not the last-written catboost.
2. **R1-5(c):** a Step 5 health retry changes a neural-net-only setting only when the graded model is neural_net.
3. **R1-7:** the Step 5 retry LLM analysis now also needs `config.use_llm`. Three other ungated LLM starts are listed (not mine to fix).
4. **R1-4:** every WATCHER Telegram text names the run; step texts carry step and name, the step's own error lines,
   what changed, what happens next; a text is sent when each step passes; texts are capped at 4000 characters.
5. 33 new tests, 17 of 17 mutants killed. Six existing tests pin the old behaviour on purpose; two small edits to them
   are proposed (files not mine), and pass when applied in a throwaway copy.

## Changes (file:line in the work folder)

### `watcher_policies.json` (B21)

- `:120` `"grading_rules": "fixed",` and `:121` `"early_stop_round_base": 1,` inside `training_diagnostics`. Nothing else.
  `training_health_check.py` is unchanged (sha256 `bfdaee82…` = `1637ebe`); it already implements both
  (`training_health_check.py:76-87`, `:188-206`, `:645-684` CD-01 reader, `:775-783` CD-06 `winner_best_effort` reader).
- In effect for a run whose tree holds this file. run06r1b holds its own copy, identical to `1637ebe` (sha256 `5cef1e41…`, command: `sha256sum`).

### `agents/watcher_agent.py`

| Lines | What | Row |
|---|---|---|
| `:53` | `import re` at module level | R1-4 |
| `:137-155` | `notify_telegram`: every text goes through `_tg_finish` (run name prefix when missing, cap) | R1-4 |
| `:158-238` | `TELEGRAM_MAX_CHARS = 4000`, `TELEGRAM_REASON_LINES = 6`, `TELEGRAM_REASON_LINE_CHARS = 600`, `TELEGRAM_TAIL_LINES = 200`; `safe_text` (a text that fails to build gives a short fallback, never stops WATCHER); `watcher_run_name` (basename of the directory WATCHER runs in = the run tree); `_tg_finish`; `step_reason_lines` (the step's own `ERROR/REFUSED/MISMATCH/FATAL/CRITICAL/Traceback/...` lines from the last 200 output lines, logging prefix removed, duplicates dropped, last 6, each cut to 600 chars); `build_step_message` | R1-4 |
| `:1907-1928` | `_handle_escalate`: text = step's own lines + WATCHER's verdict + exit code + "no setting changed" + "pipeline HALTED … --start-step N" | R1-4 |
| `:2770-2783` | `run_step` failure return: adds `reason_lines` (the merged stdout tail held the reason; `stderr` is always `''` because `_run_step_streaming` merges it, see the run 1 logs: `stderr: ` empty at `gate12_20261205_192947.log:1798` and `gate12_20261205_195135.log:6490`) and logs each line | R1-4 |
| `:2976-3006` | R1-5(c) rule: `_nn_ok = _graded_family == "neural_net"`; dropout / normalize_features / use_leaky_relu change only then; otherwise logged "Not changing X: graded model Y does not use it" and recorded for the text | R1-5(c) |
| `:3021-3031` | R1-7: `_use_llm = config.use_llm` (default True when no config); gate is `LLM_DIAGNOSTICS_AVAILABLE and _use_llm and action == 'RETRY'`; logs "skipped: LLM disabled (--no-llm)" | R1-7 |
| `:3164-3211` | `_last_retry_changed`; `_step_declared_defaults(5)`; `_retry_change_summary`: says which changed settings reach Step 5 (declared keys), which `run_step` drops (undeclared), and that `model_type` has no effect while `compare_models` is on (manifest default `true`; all four families train: `meta_prediction_optimizer_anti_overfit.py:148`) | R1-4 |
| `:3213-3245` | `_health_why` (Step 5 finished, run id, graded model, source, grading rules, severity/action, "best held-out round B of R captured", the check's own issue texts); `_step_pass_message` | R1-4 |
| `:3646-3652` | text when a step passes (Step 5's waits for its health check) | R1-4 |
| `:3694-3750` | Step 5 RETRY / retries exhausted / SKIP / health pass texts | R1-4 |

Unchanged on purpose: the INFO "pipeline complete" text stays gated by `notifications.info_on_complete`
(`_notify_complete`); daemon and approval texts keep their wording and get the run prefix from `notify_telegram`.

### R1-5(c): the rule and why it is the smallest

**Rule (recorded):** *A Step 5 health retry changes a neural-net-only setting (`dropout`, `use_leaky_relu`,
`normalize_features`) only when the graded model (`health['model_type']`) is `neural_net`. For any other or unknown
family it changes none of them and says so.*

- One condition at the only place the three are set (`_build_retry_params`). The NN→catboost `model_type` switch,
  the LLM proposal path and the step-scoped filter are untouched.
- Under B21 the graded model is the compare-models winner (CD-06), so the rule follows the winner. Under legacy it is the last-written family.
- `use_leaky_relu` and `normalize_features` are included because they are suggested only from NN metrics (dead neurons,
  gradient spread: `training_health_check.py:1650-1670`) and the NN is the only family that uses them
  (`docs/CHAPTER_14_AUDIT.md:251`: normalisation/LeakyReLU forced on for the NN).
- Effect today: none of the three reaches Step 5 anyway (not declared in `agent_manifests/reinforcement.json`
  `default_params`, filtered at `run_step`; S1 ruling). The rule makes WATCHER's record, log and text true; it does not change what Step 5 runs.

### R1-7: other LLM starts that ignore `use_llm`

Searched: `agents/watcher_agent.py`, `agents/watcher_dispatch.py`, `agents/watcher_loop.py`, `why_report_flags.py`, `why_report_auto.py`
(`grep -n -i "use_llm\|lifecycle\|request_llm\|llm_router\|ensure_running\|start_server\|.session()"`).

| Site | Gated on `use_llm`? |
|---|---|
| `agents/watcher_agent.py:3021-3031` retry analysis | yes (this change) |
| `agents/watcher_agent.py` `evaluate_results` → `_evaluate_with_llm` (`if self.config.use_llm`) | yes (already) |
| `agents/watcher_agent.py` LLMRouter init (`if LLM_ROUTER_AVAILABLE and self.config.use_llm`) | yes (already) |
| `agents/watcher_agent.py:1262-1270` lifecycle manager created | not gated, but creating it does not start the server (`llm_services/llm_lifecycle.py:487-498`) |
| `agents/watcher_dispatch.py:231-233` `dispatch_selfplay` `finally: self.llm_lifecycle.ensure_running()` | **no** |
| `agents/watcher_dispatch.py:357-358, :374-375, :380-381` `dispatch_learning_loop` restarts the LLM after GPU-heavy steps | **no** |
| `agents/watcher_dispatch.py:246, :399, :508` LLM evaluation calls | yes (`getattr(self.config, 'use_llm', False)`) |

The three `ensure_running()` sites start the server under `--no-llm` (Chapter 13 / learning-loop dispatch only, not
`--run-pipeline`). Not fixed here: `agents/watcher_dispatch.py` is not in my file list. Proposed row below.

## Findings from the real run 1 reports (B21 replay)

Graded with the new policy (`grade_report`, `check_training_health`; tests in `tests/test_watcher_fixes_r14_r15_r17_b21.py`).
Per-attempt reports come from the run tree's `diagnostics_outputs/s5-*/cmp-*/` (kept per dispatch).

| Attempt (Step 5 run id) | Winner (`winner_best_effort`) | Winner grade, fixed | Other families | Check result |
|---|---|---|---|---|
| 1 `s5-20261206T040343Z-1807ef7d` | catboost | ok (131/200) | lightgbm warning 0.30, neural_net critical 0.06 | PROCEED_WITH_NOTE |
| 2 `s5-20261206T041624Z-a5082311` | xgboost | ok | neural_net critical 0.06 | PROCEED_WITH_NOTE |
| 3 `s5-20261206T042800Z-31cd6cfe` | neural_net | **critical** ((1+1)/17 = 0.12 < 0.15) | xgboost critical (0+1)/130 | RETRY |

- With B21, run 1 would have passed Step 5 at attempt 1 with a note instead of three CRITICAL grades and two retries.
  (Attempts 1-2 were graded with their own compare summary stamped with their dispatch id, because only attempt 3's pointer survives in the tree.)
- B21 does **not** make Step 5 always pass: a neural_net or xgboost winner whose best held-out round is at the start still grades critical,
  and the retry cannot change anything (S1). See question 4.
- **Observation, not investigated (lead):** attempt 3's winner neural_net has score `0.007290482521057129`, the same
  digits as attempt 2's winner xgboost (`compare_models_summary_S88_20261206_041628.json` vs `…_042804.json`, `winner_best_effort.score`).
  Two different families with an identical score to 16 digits is unexpected. Not explained here; not concluded to be chance.

## R1-4: captured texts (fake notifier, `pytest -s`, test `test_r14_zz_show_captured`)

Run name is the test's run directory `run06r1b_20261205`. Steps 2 and 6 use the **real** output tails of run 1
(fixtures `step2_output_tail_run06r1.txt` = `~/run06r1_20261205/logs/gate12_20261205_192947.log:1906-1928`,
`step6_output_tail_run06r1b.txt` = `~/run06r1b_20261205/logs/gate12_20261205_195135.log:6500-6503`);
`test_r14_run_step_failure_keeps_step_reason` drives the real `run_step` failure branch with them. The Step 5 numbers are
attempt 3's real neural_net and xgboost numbers.

```
===== step pass (Step 3) (187 chars) =====
[WATCHER][OK] run run06r1b_20261205
Step 3: Full Scoring
Why: step finished; WATCHER evaluation: proceed (fixture: outputs valid)
Changed: nothing
Next: starting Step 4: ML Meta-Optimizer

===== Step 2 fail (1198 chars) =====
[WATCHER][CRITICAL][ACTION REQUIRED] run run06r1b_20261205
Step 2: Scorer Meta-Optimizer
Exit code: 4
Why:
- Step's own words: ERROR: 75 of 100 trials not collected (first: [1, 2, 3, 5, 6, 7, 9, 10, 11, 13]); 25 < minimum 100
- Step's own words: ERROR: STEP2 SURVIVORS HASH MISMATCH: 75 trial results scored a survivor file other than this run's NPZ (artifact_sha256 42b9ef694543cf57286af21b9c4b4e6774cafb757b194735e78543430d9da67c); (trial, host, recorded survivors_sha256; None = not recorded): [(1, 'rrig6600', None), (5, 'rrig6600', None), (9, 'rrig6600', None), (13, 'rrig6600', None), (17, 'rrig6600', None), (21, 'rrig6600', None), (25, 'rrig6600', None), (29, 'rrig6600', None), (33, 'rrig6600', None), (37, 'rrig6600', None)]
- Step's own words: ERROR: Step 2 collection incomplete; optimal_scorer_config.json NOT written.
- WATCHER: Step 2 (Scorer Meta-Optimizer) reported success=False: return_code=4 — explicit step failure overrides output-file evaluation
Changed: no setting changed by WATCHER on a halt; retries used for this step: 0
Next: pipeline HALTED (halt file written). Human review required; to resume after review: watcher_agent.py --clear-halt --run-pipeline --start-step 2

===== Step 6 refusal (654 chars) =====
[WATCHER][CRITICAL][ACTION REQUIRED] run run06r1b_20261205
Step 6: Prediction Generator
Exit code: 1
Why:
- Step's own words: STEP 6 REFUSED: the model's label history ends at draw 3892 (holdout_window), but the history before the target has 3615 draws; the model may have seen the target
- WATCHER: Step 6 (Prediction Generator) reported success=False: return_code=1 — explicit step failure overrides output-file evaluation
Changed: no setting changed by WATCHER on a halt; retries used for this step: 0
Next: pipeline HALTED (halt file written). Human review required; to resume after review: watcher_agent.py --clear-halt --run-pipeline --start-step 6

===== Step 5 retry (1/2, NN winner) (864 chars) =====
[WATCHER][DEGRADED] run run06r1b_20261205
Step 5: Anti-Overfit Training
Retry 1/2
Why:
- Step 5 itself finished (exit 0) run id s5-A; the WATCHER training health check graded model neural_net (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY
- best held-out round 1 of 17 captured (best_val_round); early-stop ratio 0.12
- health check: WATCHER: Early stop ratio 0.12 (best best_val_round=1 of 17 rounds, base 1) — severe overfitting
Changed: passed to Step 5 but no effect (compare-models trains all four families): model_type (unset) -> 'catboost'; NOT passed to Step 5 (not declared in its manifest): dropout (unset) -> 0.4; no setting Step 5 reads changed; Step 5 re-runs with the same settings
Next: re-running Step 5 (retry 1 of 2). If the check still fails after retry 2, WATCHER proceeds to Step 6 with confidence REDUCED.

===== Step 5 retry (2/2, xgboost winner) (760 chars) =====
[WATCHER][DEGRADED] run run06r1b_20261205
Step 5: Anti-Overfit Training
Retry 2/2
Why:
- Step 5 itself finished (exit 0) run id s5-B; the WATCHER training health check graded model xgboost (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY
- best held-out round 0 of 130 captured (best_val_round); early-stop ratio 0.01
- health check: WATCHER: Early stop ratio 0.01 (best best_val_round=0 of 130 rounds, base 1) — severe overfitting
Changed: dropout (overfitting): not changed, xgboost does not use it (neural-net setting); no setting Step 5 reads changed; Step 5 re-runs with the same settings
Next: re-running Step 5 (retry 2 of 2). If the check still fails after retry 2, WATCHER proceeds to Step 6 with confidence REDUCED.

===== Step 5 retries exhausted (784 chars) =====
[WATCHER][DEGRADED] run run06r1b_20261205
Step 5: Anti-Overfit Training
Why:
- all 2 health retries used; the check still fails
- Step 5 itself finished (exit 0) run id s5-C; the WATCHER training health check graded model xgboost (source compare_pointer_winner_report, grading rules fixed): critical, action RETRY
- best held-out round 0 of 130 captured (best_val_round); early-stop ratio 0.01
- health check: WATCHER: Early stop ratio 0.01 (best best_val_round=0 of 130 rounds, base 1) — severe overfitting
Changed: no further change. Last retry: dropout (overfitting): not changed, xgboost does not use it (neural-net setting); no setting Step 5 reads changed; Step 5 re-runs with the same settings
Next: proceeding to Step 6 with this Step 5 model (best effort); confidence REDUCED

===== Step 5 pass (health NOTE) (554 chars) =====
[WATCHER][NOTE] run run06r1b_20261205
Step 5: Anti-Overfit Training
Why:
- Step 5 itself finished (exit 0) run id s5-X; the WATCHER training health check graded model catboost (source compare_pointer_winner_report, grading rules fixed): warning, action PROCEED_WITH_NOTE
- best held-out round 130 of 200 captured (best_val_round); early-stop ratio 0.66
- health check: [neural_net] WATCHER: Early stop ratio 0.06 (best best_val_round=0 of 16 rounds, base 1) — severe overfitting
Changed: nothing
Next: this run's last step (end step 5); pipeline finished
```

Other texts (daemon start/stop, approvals, why-report flags' own sender is separate) keep their wording and get
`[run <name>] ` in front (`test_r14_every_text_named_and_capped`).

## Tests

All runs: `~/venvs/torch` python, `nice -n 10`, `CUDA_VISIBLE_DEVICES=""`, `TMPDIR` and `--basetemp` under the work folder,
3 lanes at most. Output files `results/before_*.txt`, `results/after_*.txt` (work folder, not for landing).

### Before / after

| Lane | Files | Before (main `1637ebe`) | After (final code) |
|---|---|---|---|
| A | `test_watcher_safety_repairs`, `test_watcher_followup_repairs`, `test_watcher_applied_record`, `test_s172_run4_routing_patch`, `test_step5_old_vmap_guard` | 77 passed | 75 passed, **2 failed**: `test_watcher_applied_record::test_gate[N03]`, `[N04]` |
| B | `test_why_report_flags`, `test_flag_model_binding`, `test_why_report_auto`, `test_step1_search_record_stage1` (+ new file after) | 92 passed | 121 passed (incl. 33 new), **4 failed**: `test_why_report_flags::test_no_flags_identical_to_base[proceed / retry_exhausted / retry_retry_then_healthy]`, `::test_argv_builders_unchanged` |
| C | `test_ch14_diag_wave1`, `test_ch14_diag_wave2`, `test_g2_grade_scope_fix`, `test_benching_switch`, `test_s172_phase4_coordinator` | 127 passed | 127 passed |
| new | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | — | 33 passed |

**Why the six fail, and the proposed edits (both verified):** they pin the old behaviour on purpose.

- `test_watcher_applied_record` N03/N04 build the agent with `use_llm=False` (`tests/test_watcher_applied_record.py:103`)
  and expect the stubbed retry LLM to run — the R1-7 behaviour this task removes. Proposed: one line in `mk_agent`,
  `a.config.use_llm = True` (the LLM there is a stub). Diff: `docs/drafts/item7_v1/S109B_PROPOSED_test_watcher_applied_record.diff`.
- `test_why_report_flags::test_argv_builders_unchanged` pins `run_step` and `_build_retry_params` to their base text and
  counts every added line of `agents/watcher_agent.py`, with one exemption per landed patch (W2, W3, Step 0, N1, item 6, WATCHER V2).
  `test_no_flags_identical_to_base` requires the same Telegram texts as the base WATCHER. Proposed: an s109b exemption of
  the same kind — reverse-apply this patch's hunks (`docs/drafts/item7_v1/S109B_WATCHER_FIXES_watcher_agent.patch`) before
  the function pins, remove its `+` lines from the count, and compare Telegram texts by kind in order with the new pass
  texts left out (log, stdout, run_step calls and return value still compared exactly; they are identical).
  Diff: `docs/drafts/item7_v1/S109B_PROPOSED_test_why_report_flags.diff`.
- Verified by applying both diffs in a throwaway hard-link copy of the work tree (`tmp/proptree`, with `.git`):
  `test_why_report_flags.py` 32 passed, `test_watcher_applied_record.py` 44 passed, on the final code (`results/prop_why.txt`, `results/prop_applied.txt`).

During development two other things showed up and were fixed in my code, not in tests: a Telegram text that read
`decision.reasoning` crashed `run_pipeline` when the decision was a test double without it (`test_flag_model_binding`
W3, 6 why-report tests); now every new text is built inside `safe_text` and `notify_telegram` always gets a plain string.

An earlier after-run of lane C showed one failure, `test_benching_switch::test_zz_nothing_written_outside_basetemp`:
it saw my proposal files appear under the git-ignored `tmp/` while it ran. The final run was done with the tree left alone: 127 passed.

### New tests (`tests/test_watcher_fixes_r14_r15_r17_b21.py`, 33)

- B21: policy keys on; fixture is the real archive (three graded reports, each `critical` with the 0.00 text); each archived
  report grades `ok` with ratio `(best_val_round+1)/rounds_captured`, legacy still reproduces the run-1 text; each attempt's
  winner graded; the full check with the real pointer grades neural_net, not catboost (legacy control grades catboost);
  the graded report follows `winner_best_effort` when it is swapped to xgboost or lightgbm; attempts 1-2 would have proceeded.
- R1-5(c): tree/unknown winners change no NN setting (4 cases); NN winner changes them, the text says dropout is not passed to Step 5.
- R1-7: LLM spy called 0 times with `use_llm` False, once with True; `main()` still maps `--no-llm`.
- R1-4: real `run_step` failure keeps Step 2's and Step 6's own lines; texts for step pass, Step 2 fail, Step 6 refusal,
  Step 5 retry ×2, retries exhausted, Step 5 pass; every text named and capped; reason lines limited; single-model mode
  says `model_type` reaches Step 5; a text that fails to build never stops WATCHER.

### Mutants (`tests/s109b_watcher_fixes_mutants.py --work tmp/mut`, `results/mutants.json`)

Each mutant = one text replacement in a hard-link copy of the tree; the new test file is run against it. Unmutated copy: 33 passed.

| Mutant | File | Result (first failing test) |
|---|---|---|
| B21a_policy_legacy (key removed) | watcher_policies.json | KILLED (`test_b21_policy_keys_on`) |
| B21b_base_0 | watcher_policies.json | KILLED (`test_b21_policy_keys_on`) |
| CD06_winner_not_read | training_health_check.py | KILLED (`test_b21_cd06_real_pointer_grades_winner_not_last_written`) |
| R15c_nn_rule_off | watcher_agent.py | KILLED (`test_r15c_tree_winner…[catboost]`) |
| R17_use_llm_gate_off | watcher_agent.py | KILLED (`test_r17_retry_llm_gated_on_use_llm[False-0]`) |
| R14_no_run_prefix | watcher_agent.py | KILLED |
| R14_no_truncation | watcher_agent.py | KILLED |
| R14_run_step_drops_reason | watcher_agent.py | KILLED (`…keeps_step_reason[step2]`) |
| R14_escalation_ignores_reason | watcher_agent.py | KILLED (`test_r14_step2_fail_text`) |
| R14_no_pass_text | watcher_agent.py | KILLED |
| R14_no_step5_pass_text | watcher_agent.py | KILLED |
| R14_step5_double_text | watcher_agent.py | KILLED |
| R14_change_summary_claims_reach | watcher_agent.py | KILLED |
| R14_compare_models_ignored | watcher_agent.py | KILLED |
| R14_build_not_guarded | watcher_agent.py | KILLED |
| R14_reasoning_attr_required | watcher_agent.py | KILLED |
| R14_retry_text_old (old "RETRY with modified params") | watcher_agent.py | KILLED |

17 of 17 killed. The runner uses `pytest -x`, so the B21 mutants stop at the first (key) test; the archived-report tests
also read the repo policy and would fail on their own.

## Files to land (sha256, work folder)

| File | sha256 | Kind |
|---|---|---|
| `agents/watcher_agent.py` | `133d5fe491473deb8ed12f67dea960c3c2c35508d6061476e32b7e2f851902f0` | code (main `1637ebe`: `3f988a1e…`) |
| `watcher_policies.json` | `08718b03ee10d9ffbd82cea0e39a354888e1814b09891e2b28a189445bc87e3e` | policy (main: `5cef1e41…`). Matches `*.json` in `.gitignore:41` but is tracked; lands as a modification |
| `tests/test_watcher_fixes_r14_r15_r17_b21.py` | `aaa22ff5e29c88bd1c2e3d8117f874ec30e36ace6be2cf661010d9465cad59d7` | new test |
| `tests/s109b_watcher_fixes_mutants.py` | `86041a86d79f5178d713f4d03000515c0ff0323c52a693ab667f977a33713cdc` | new mutant runner |
| `docs/drafts/item7_v1/S109B_WATCHER_FIXES_watcher_agent.patch` | `9349b19aaaaf6efbffa8ecc65810bcdb4a9b51e0c264668fd32723d9f0480ec1` | `git diff 1637ebe -- agents/watcher_agent.py`; read by the proposed pin-test exemption |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_why_report_flags.diff` | `939507a0d8561bbdd9c86fec335f3467c4159a82c0639d7dac531a5355e221dd` | proposed edit (owner/lead applies) |
| `docs/drafts/item7_v1/S109B_PROPOSED_test_watcher_applied_record.diff` | `f257adea078da016a5eb406acf32cd6a51ae284fb356dd13137d8d221e7ff66b` | proposed edit (owner/lead applies) |
| `docs/drafts/item7_v1/READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md` | (this file) | report |
| `tests/fixtures/run06r1b_20261205/` (26 files, below) | | test fixtures |

Fixtures: real files of `/home/michael/run06r1b_20261205/diagnostics_outputs/` renamed `*.json` → `*.json.txt` (the repo's
fixture convention; `*.json` is git-ignored). Content checked identical to the run tree with `sha256sum -c` (0 mismatches)
before the rename. They hold training metrics only (keys checked); no draw values.

```
cdd50604d3a32cad30dfe74635d91b40e32588a1cf7ee96a516a9e5255870cc1  diagnostics_outputs/catboost_diagnostics.json.txt
fc71eeea36a0eff3784237260f819dd2e57356a6d72740ec62b8d45de649f262  diagnostics_outputs/compare_models_summary_latest.json.txt
f6bf3cf4900d0c94a039fd21f2fc30ea0d460756e6cc6445a3ecd4a8c1f7b52d  diagnostics_outputs/compare_models_summary_S88_20261206_040347.json.txt
e3cac6999e56f7a90ff963551cdc80705eed2c55467bd29c881e6cceba3303bd  diagnostics_outputs/compare_models_summary_S88_20261206_041628.json.txt
baa48f7b14d6e1a8950ae36abcef9ee0f6e4a73c0580dafaa37855287424e0c6  diagnostics_outputs/compare_models_summary_S88_20261206_042804.json.txt
02df003a6c88d672c592bb8418a300f1c7303ccffb55534a5cad89e0cb676336  diagnostics_outputs/history/catboost_20261206_041529.json.txt
648557a6348c1e543b63d2c77b794273818eda9187b5575ee8208a11f1ce573e  diagnostics_outputs/history/catboost_20261206_042709.json.txt
e5ce535c5ffddd60c07bd6be4705a35c6a14d995f35fa892180e75179c0421e7  diagnostics_outputs/history/catboost_20261206_043843.json.txt
eeb700f9437c21818fa1c752bc496a90bc93b2fbeebfe84c12bef1a6f7b6ab97  diagnostics_outputs/lightgbm_diagnostics.json.txt
30906689a55bc48cff5dea9868cd0b3dfbcddb12829d14031b73d14e8f5b51fb  diagnostics_outputs/neural_net_diagnostics.json.txt
b61dc1d204f20e20fa80123f7b7e576ba00c8bd57b178100287120b864eab07f  diagnostics_outputs/s5-20261206T040343Z-1807ef7d/cmp-catboost/catboost_diagnostics.json.txt
29f391585162a469d70ddd97e1d5fa9e2339cf185a35d47d97a59bc0a43730a0  diagnostics_outputs/s5-20261206T040343Z-1807ef7d/cmp-lightgbm/lightgbm_diagnostics.json.txt
7e89b59cee810bf41972acde2adb164c27faf01651123bf50c6384997eedfc39  diagnostics_outputs/s5-20261206T040343Z-1807ef7d/cmp-neural_net/neural_net_diagnostics.json.txt
030c4f5d0b70b1b8fe83b128f593c963dfc375cdea3c2714cabdcadda5bf8c13  diagnostics_outputs/s5-20261206T040343Z-1807ef7d/cmp-xgboost/xgboost_diagnostics.json.txt
beb8a12d920db8948852cd373415e916aba0db6d6713bfc384c5f96716790bb3  diagnostics_outputs/s5-20261206T041624Z-a5082311/cmp-catboost/catboost_diagnostics.json.txt
b3dcf1a0c20130720810418eff032a1b3b07cb6bccb203b3dc7c738e5193bc06  diagnostics_outputs/s5-20261206T041624Z-a5082311/cmp-lightgbm/lightgbm_diagnostics.json.txt
15330e98a68a6012b2221e68fb115b80f6da51c9a43ac2666c429a62d950346e  diagnostics_outputs/s5-20261206T041624Z-a5082311/cmp-neural_net/neural_net_diagnostics.json.txt
7da05e7706b7320640aab35873c11f56ea409299752bf4a68204998a2dfc0dbf  diagnostics_outputs/s5-20261206T041624Z-a5082311/cmp-xgboost/xgboost_diagnostics.json.txt
cdd50604d3a32cad30dfe74635d91b40e32588a1cf7ee96a516a9e5255870cc1  diagnostics_outputs/s5-20261206T042800Z-31cd6cfe/cmp-catboost/catboost_diagnostics.json.txt
eeb700f9437c21818fa1c752bc496a90bc93b2fbeebfe84c12bef1a6f7b6ab97  diagnostics_outputs/s5-20261206T042800Z-31cd6cfe/cmp-lightgbm/lightgbm_diagnostics.json.txt
30906689a55bc48cff5dea9868cd0b3dfbcddb12829d14031b73d14e8f5b51fb  diagnostics_outputs/s5-20261206T042800Z-31cd6cfe/cmp-neural_net/neural_net_diagnostics.json.txt
75fdc430ed8cd07fdf31fb773111ca1d6e58c7eef4e566776589a8b9a9551a66  diagnostics_outputs/s5-20261206T042800Z-31cd6cfe/cmp-xgboost/xgboost_diagnostics.json.txt
cdd50604d3a32cad30dfe74635d91b40e32588a1cf7ee96a516a9e5255870cc1  diagnostics_outputs/training_diagnostics.json.txt
75fdc430ed8cd07fdf31fb773111ca1d6e58c7eef4e566776589a8b9a9551a66  diagnostics_outputs/xgboost_diagnostics.json.txt
67b6e2d17cc2e84a71464ec8419918e151f51cd3cc5ecc247b0db0b360365795  step2_output_tail_run06r1.txt
4d895a5884c625614999774974310bcae46bd12adfa0364c1f0c379237bff949  step6_output_tail_run06r1b.txt
```

`git check-ignore --no-index` over all 33 files: only `watcher_policies.json` matches a pattern (tracked). Not changed:
`training_health_check.py` (sha256 `bfdaee82…` = main), `preflight_check.py`, `gpu_cleanup.py`, `meta_prediction_optimizer_anti_overfit.py`.

The two proposed test diffs must land in the same set as `agents/watcher_agent.py`, or lanes A and B stay red.

## Proposed to-do rows (text for `docs/TODO_CONSOLIDATED.md`; not edited)

- **B21:** `DONE (s109b, lands with this set): grading_rules fixed, early_stop_round_base 1 in watcher_policies.json (:120-121). Owner yes 2026-12-05 20:35 (logs/e2e_session/OWNER_RULING_B21_on_20261205.txt). Real run06r1b reports: archived catboost grades critical -> ok; winner read from winner_best_effort (READY_WATCHER_FIXES_R14_R15_R17_B21_20261205.md).`
- **R1-4:** `DONE (s109b): every WATCHER Telegram text names the run; step texts carry step, the step's own error lines, what changed, next action; a text per passed step; cap 4000 chars.`
- **R1-5:** `(a), (b) DONE by B21. (c) DONE (s109b): a Step 5 retry changes dropout / LeakyReLU / normalization only when the graded model is neural_net; WATCHER now says none of them reaches Step 5 (CHAPTER_14_AUDIT S1 ruling kept).`
- **R1-7:** `DONE (s109b) for the Step 5 retry analysis (gated on config.use_llm). New row below for the dispatch sites.`
- **NEW (fix):** `agents/watcher_dispatch.py:231-233, :357-358, :374-375, :380-381 restart the LLM server (ensure_running) without checking config.use_llm; under --no-llm the Chapter 13 / learning-loop dispatch still starts it.`
- **NEW (lead):** `run06r1b Step 5 attempt 3 winner neural_net has winner_best_effort.score 0.007290482521057129, identical to attempt 2's winner xgboost. Unexplained; check how meta_prediction_optimizer_anti_overfit.py picks winner_best_effort.`
- **NEW (question, owner):** see question 4 (retries that cannot change anything).

## UNVERIFIED

- The 21:12 ruling "fix all before run 2" is taken from the brief; no ruling file for it was found in `logs/e2e_session/` (listing of `OWNER_RULING_*20261205*`). The 20:20 text is quoted in `TODO_ROWS_PENDING_20261205.md:8`.
- The run name is the basename of WATCHER's working directory. That run 1's WATCHER ran with the run tree as its directory is inferred from its relative paths (`diagnostics_outputs/...`, log under the tree), not checked from the process.
- No real Telegram was sent and no real WATCHER run was made; texts are from tests with a fake notifier. Telegram's 4096 limit is from Telegram's documentation as I know it, not checked here.
- How the N1 applied record (`agents/watcher_applied_record.py`) shows a suggestion that the R1-5(c) rule did not apply was not inspected beyond `test_watcher_applied_record.py` passing (with the proposed edit).
- The attempt 1-2 replays use each attempt's own compare summary stamped with its dispatch id; the real pointers of those attempts were overwritten.
- `model_type` having no effect under compare-models is read from `meta_prediction_optimizer_anti_overfit.py:148` (fixed model list) and the audit; not run.

## Questions

1. May the two proposed test edits land with this set (`S109B_PROPOSED_test_why_report_flags.diff`, `S109B_PROPOSED_test_watcher_applied_record.diff`)? Without them six existing tests fail by design.
2. Step pass texts are sent always. Policy `notifications.classes.info.enabled` is `false` and `info_on_complete` is `false`; should the per-step pass texts follow one of those switches instead?
3. Who fixes the three ungated `ensure_running()` calls in `agents/watcher_dispatch.py` (not in my file list)?
4. With B21 on, a winner whose best held-out round is at the start (run 1 attempt 3: neural_net 2/17; xgboost 1/130) still grades critical, and under the S1 ruling a retry is the same Step 5 again (about 11 minutes each in run 1, log 20:16→20:27→20:38). Keep `max_retries: 2`, set it to 0, or change what WATCHER does on a critical winner while S1 holds?
5. The identical winner score in attempts 2 and 3: open a lead to check the winner pick?
