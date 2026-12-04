BREAK count: 1 (low likelihood). WEAK: 9. NOTE: 4.

# ATTACK s90dx-attack on build s90d-random-screen (base f66b534)

Agent: s90dx-attack (attack agent; did not write the build). Build copied into this worktree
with `git diff HEAD | git apply` plus the untracked `utils/step1_sampler.py`,
`tests/test_step1_random_screen.py` and the READY report. Nothing written in the build
worktree. No commit, no push, no pipeline, no relay, no GPU, no rig, no real draws.
Evidence: `docs/drafts/item6_v1/s90dx_logs/` (SHA256SUMS in the folder).

## Findings

| # | Class | Likelihood | Anchor | One line |
|---|---|---|---|---|
| 1 | BREAK | low | utils/step1_sampler.py:43 | A seed >= 2^32 passes all three validators and every CLI refusal, reaches fleet resolution, and fails only inside the search at `RandomSampler(seed)` (window_optimizer_bayesian.py:1034) |
| 2 | WEAK | n/a (test) | window_optimizer_integration_final.py:3821-3827 | The post-search "study recorded the requested sampler and seed" check is executed by no gate; mutant A1 (check off) survives |
| 3 | WEAK | n/a (test) | window_optimizer_integration_final.py:3771-3772 | The swap's seed wiring is executed by no gate; mutant A9 (swap builds with seed 0) survives |
| 4 | WEAK | n/a (test) | tests/test_step1_random_screen.py:204-205,220-221 | "pruning and n_parallel carried" is vacuous: the inner object uses the same values a hardcoded mutant would; mutant A4 survives |
| 5 | WEAK | n/a (test) | window_optimizer.py:1214-1216 | The `optimal_config['step1_sampler']` content is checked by no gate; mutant A7 (always the class-less fallback record) survives |
| 6 | WEAK | low | utils/step1_sampler.py:96-116 | The pre-study label wall checks the class name only: a wrong `sampler_seed`, an unseeded RandomSampler, and a TPE subclass named `RandomSampler` all pass (brief item 3 names the seed) |
| 7 | WEAK | n/a (test) | utils/step1_sampler.py:43 | The negative-seed refusal is tested by no gate; mutant A2 survives G-HOP2, G-HOP3, G-CLI |
| 8 | WEAK | n/a | utils/step1_sampler.py:75-76 | The sampler's own `--config-file` refusal can never fire on the CLI (Brief II fires first); mutant A5 survives G-CLI. The docstring reason "so the refusal names the sampler too" does not hold |
| 9 | WEAK | n/a (test) | window_optimizer_integration_final.py:3583, 3743 | Brief item 2 "test each refusal under random": the plan-stage refusals (reserved confirmation blocks, repeated date+session) are tested only on the sampler-agnostic plan builder plus an AST order check; no gate runs `optimize_window` with the random sampler as far as the plan build |
| 10 | WEAK | n/a (test) | tests/test_step1_random_screen.py G-DEFAULT-OBJ / G-DEFAULT-CLI | The pristine-HEAD comparison covers `window_optimizer.py` and `window_optimizer_bayesian.py` only; the default-path edits in `window_optimizer_integration_final.py` (2743-2744, 2896-2908) are not compared with pristine. By reading they change nothing |
| 11 | NOTE | very low | window_optimizer.py:1908-1918 | Default-path difference with the option absent: `--step1-s abc` (an argparse abbreviation of `--step1-search-id`) is accepted at f66b534 and refused by the build as ambiguous. Fails closed; no in-repo caller uses it |
| 12 | NOTE | medium for A/B work | window_optimizer_bayesian.py:316-337; database_system.py:148, 493; window_optimizer_integration_final.py:2957 | Random-screen trials go into `step1_trial_history` with no sampler label, under the same `run_id` as a TPE run at the same seed_start; `INSERT OR IGNORE` drops the second arm's rows, and the n_parallel>1 warm start ranks them. Pre-existing for the bayesian screen; the random arm widens it |
| 13 | NOTE | low | window_optimizer_integration_final.py:3797-3837 | The post-search refusal (finding 2) raises outside the `try` that records `search_raised`, after per-trial incremental files were written. Moot while `--step1-search-id` is refused under random |
| 14 | NOTE | n/a | scope | Nothing found outside the brief. Grid, evolutionary and legacy random untouched; `STRATEGY_CLASSES['random']` still `RandomSearch` |

## Claims re-checked (reproduced)

- Suite: GATES 11/11, MUTANTS 12/12 DETECTED, COMPLETION SENTINEL PASS. I re-ran it in this
  worktree (`s90dx_logs/baseline.log`, sha256 6a61fb5a...).
- The touched suites, each in its own `git clone --shared` with the build applied, six lanes side
  by side: test_step1_screen (15/15 mutants), test_window_anchor_brief2 (12/12 mutants),
  test_s172_d6_2_checkpoint_reconciliation (PASS, with `optuna_studies/` present),
  test_step0_switches_item6c (16/16), test_miner_skip_switch (PASS),
  test_step1_bayes_storage_path (PASS). All rc 0 (`s90dx_logs/suite_*.log`). No new file
  appeared in the live `~/distributed_prng_analysis/optuna_studies/`.
- Line counts (116 and 859) are correct. The report's file:line anchors land on the lines they
  describe. The final log sha256 prefix 9cd210f1b77df8e3 matches, and every entry in the build's
  `s90d_logs/SHA256SUMS` verifies.
- The default path at hop 2 and the CLI: kwargs travel only inside the non-default conditional
  (confirmed by reading `window_optimizer.py:1143-1145, 2327-2331`). G-DEFAULT-OBJ and
  G-DEFAULT-CLI pass.
- `--strategy random` still fails closed (G-CLI `CLI-strategy`).
- Not reproducible here, and the report says so itself: the claim that the two early runs
  which passed the refusals without the stub issued no ssh. It rests on reading only.

## Details

### 1. BREAK (low likelihood): an out-of-range seed passes every refusal

`validate_step1_sampler` accepts any int >= 0 (utils/step1_sampler.py:43). Optuna 4.4.0's
`RandomSampler` accepts only 0..2^32-1. Reproduced with the build's own CLI wrapper, which stops
at `resolve_execution_set`:

```
seed -1                    -> rc 2  "needs an explicit non-negative integer seed (got -1)"
seed 4294967295            -> rc 97 S90D-STOPPED-AFTER-REFUSALS
seed 4294967296            -> rc 97 S90D-STOPPED-AFTER-REFUSALS
seed 99999999999999999999  -> rc 97 S90D-STOPPED-AFTER-REFUSALS
```

`build_sampler_entrypoint('optuna_random_control', 2**32, inner)` returns an `OptunaRandomSearch`
with seed 4294967296. Its `.search(...)` raises `ValueError: Seed must be between 0 and 2**32 - 1`
at window_optimizer_bayesian.py:1034. Without the stub, the run would therefore get through
execution-set resolution, dataset verification (the per-node ssh check), the run context and the
plan build, and stop only at `optimizer.optimize` (integration_final:3797-3815, recorded as
`search_raised`). The failure is loud, not silent. What is lost is the brief's "refused before
any study or dispatch" (the validator's own message). Real use: an operator would have to type a
seed of 2^32 or more, so this is unlikely.
Fix (one line): bound the seed at `2**32 - 1` in `validate_step1_sampler` and add the case to
G-HOP2 and G-CLI.

Repro command (from this worktree, venv active):
`S90D_SCRATCH=<dir> python3 -c "...t._cli(os.path.abspath('window_optimizer.py'), t.SCREEN_ARGV+['--step1-sampler','optuna_random_control','--step1-sampler-seed','4294967296'])"`
(t = tests/test_step1_random_screen.py loaded as a module).

### 2-5, 7, 8. Mutants that survive

My mutants are in `s90dx_logs/run_mutants.py`. Each ran in its own clone with the build applied,
one exact-string edit, and the named gates run with `--only`. Output: `s90dx_logs/mutants.log`.

| Mutant | Edit | Gates run | Result |
|---|---|---|---|
| A1 | post-search record check off (`if False and (...)`, integration_final:3823) | G-ORDER, G-HOP3, G-RANDOM-ARM | SURVIVED |
| A2 | `or seed < 0` removed (utils:43) | G-HOP2, G-HOP3, G-CLI | SURVIVED |
| A3 | label with no `sampler_class` accepted (utils:111) | G-LABEL | detected |
| A4 | build hardcodes `enable_pruning=False, n_parallel=1` (utils:93) | G-RANDOM-ARM | SURVIVED |
| A5 | `config_file` refusal off (utils:75) | G-CLI | SURVIVED |
| A6 | `strategy_name != "bayesian"` refusal off (utils:67) | G-HOP2, G-HOP3, G-CLI | detected (G-HOP2 only) |
| A7 | `optimal_config['step1_sampler']` always the fallback dict (window_optimizer.py:1215) | G-DEFAULT-WIRING, G-HOP2 | SURVIVED |
| A8 | label check reads the class from the metadata | G-LABEL | detected |
| A9 | swap builds with seed 0 instead of the operator's seed (integration_final:3771) | G-ORDER, G-HOP3, G-RANDOM-ARM | SURVIVED |
| A10 | CLI condition `or seed is not None` removed | G-CLI | detected |

- **A1 and A9 together:** no gate executes `optimize_window` past the run-context sentinel
  (`_prepare_checkpoint_run_context`, integration_final:3583) with the random sampler on. The
  swap and the post-search check are proved only by the AST (G-ORDER) and by calling the
  entrypoint directly (G-RANDOM-ARM). If A1 and A9 both land, the run records seed 0 while the
  operator asked for another seed, and no gate goes red. The study's own record would be
  truthful about the object; it would not match the request.
- **A4:** `_arm` builds the inner object with `enable_pruning=False, n_parallel=1`
  (test:204-205), which are the values the mutant hardcodes. So ARM-carried (test:220-221) cannot
  tell carried from hardcoded. Real effect: a `--enable-pruning` random screen would silently
  run without pruning. The code is right today (utils:92-93); only the gate is vacuous.
- **A7:** `results.get('sampler') or {strategy, sampler_seed}` (window_optimizer.py:1215-1216)
  also writes a class-less fallback when the study returned no record, rather than refusing.
  No gate checks what lands in `optimal_window_config.json`.
- **A2:** low impact. `RandomSampler(-1)` would also raise later, like finding 1.
- **A5:** Brief II refuses `--config-file` first (window_optimizer.py:2090-2109). The sampler's
  repeat (utils:75-76) is dead code on the CLI and never reached at hop 2 or hop 3 (the
  parameter is not passed there). This is harmless, but the docstring's reason does not hold.

### 6. The label wall does not check the seed

The brief says the recorded metadata "names the random sampler and its seed, and a label that
does not match the sampler object fails before the study is created". Probe:

```
RandomSampler(seed=6) + describe_sampler(seed=5, strategy=optuna_random_control) -> ACCEPTED
class RandomSampler(TPESampler) (module __main__) labelled optuna_random_control  -> ACCEPTED
RandomSampler(seed=None) labelled optuna_random_control, sampler_seed None         -> ACCEPTED
```

On the CLI route, the object and the label are built from the same `self.seed`
(window_optimizer_bayesian.py:1034-1039), so no operator input reaches this gap. It is open to a
direct caller of `run_optimization` only. The seed can be compared before the study: the sampler
keeps a `RandomState` (`sampler._rng._rng`) whose state equals `RandomState(seed)` before any
draw. UNVERIFIED as a fix; it is not applied. The class is compared by `__name__`, not by module.

### 9. Plan-stage refusals under random

G-PLAN-REFUSALS (test:276-292) calls the screen plan builder directly; the sampler is not
involved. G-HOP3 stops at integration_final:3583, before the plan build at :3743. The claim that
these refusals "still fire under random" rests on code order (G-ORDER, AST) and not on running
them. By reading, the claim holds: the swap sits after the plan build (integration_final:3764),
and the plan is built the same way under both samplers.

### 10. The default-path proof leaves out one file

The G-DEFAULT-OBJ and G-DEFAULT-CLI loops use pristine copies of `window_optimizer.py` and
`window_optimizer_bayesian.py` only. The integration file's default branch runs
`validate_step1_sampler` (which returns the name) and `step1_sampler_refusals` (which returns
`[]` for the default). Its swap and post-check are both guarded by `!= 'optuna_bayesian'`. I found
no default-path change by reading. The brief asks for that proof "in a test against a pristine
copy of HEAD", and that test does not include this file.

### 11. Argparse abbreviation

At f66b534 the CLI resolves `--step1-s abc` to `--step1-search-id` (rc 97 at the stub). The build
refuses it: `ambiguous option: --step1-s could match --step1-search-id, --step1-sampler,
--step1-sampler-seed` (rc 2). `--step1-se` still resolves. `/bin/grep` over *.py, *.sh and *.json
found no caller using the abbreviation. This differs from main with the option absent, and it
fails closed.

### 12. Trial history carries no sampler

The per-trial write (window_optimizer_bayesian.py:316-337) records params and `trial.value`
under `run_id = f"step1_{prng}_{seed_start}"` (integration_final, `_trial_history_ctx`). It
records no sampler or objective. The table has `UNIQUE(run_id, trial_number)`
(database_system.py:148), and the write is `INSERT OR IGNORE` (:493). So a TPE arm and a random
arm run at the same seed_start (the natural A/B layout) collide, and the second arm's rows are
dropped without a message. `get_best_step1_params` (used for the n_parallel>1 warm start,
integration_final:2957) ranks every row by `trial_score` with no sampler or objective filter.
This is pre-existing for the bayesian screen; I did not find it recorded in the screen drafts I
searched (`git grep` over utils/step1_screen.py and docs/drafts/; UNVERIFIED elsewhere).

Tie to hit rate: an arm comparison drawn from `step1_trial_history` would compare the wrong
rows. Use the study files and the results JSON, which do carry the sampler record, and score
the pools on draws the screen did not select on.

### 13. A post-search refusal is not recorded as uncredited

The search's `try`/`except` (integration_final:3797-3815) records `search_raised`. The new check
at 3821-3827 sits after it, so its raise is not recorded that way. The per-trial callback has
already written the incremental `optimal_window_config.json` and the survivors file. While random
is refused with `--step1-search-id` (utils:72-74), there is no chunk to record, so this is moot
today.

## Scope

The brief asked for: random through the screen path (done, via `--step1-sampler` under
`--strategy bayesian`), the refusals kept, a truthful label checked before the study, grid and
evolutionary not revived. The label check now runs on every study, including the default. That
is brief item 3's requirement, and the existing callers stay green (the six suites above). I
found nothing outside the brief.

## Not done

I did not run tests/test_chapter1_p0_corrections.py or tests/phase6/sampler_control_arm.py, for
the build report's reasons (the first runs the real CLI into coordinator construction). I did not
check the build's account of its two early unstubbed runs.
